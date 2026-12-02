use super::request::BodiesRequestFuture;
use crate::metrics::BodyDownloaderMetrics;
use alloy_consensus::BlockHeader;
use alloy_primitives::BlockNumber;
use futures::{stream::FuturesUnordered, Stream};
use futures_util::StreamExt;
use reth_consensus::Consensus;
use reth_network_p2p::{
    bodies::{client::BodiesClient, response::BlockResponse},
    error::DownloadResult,
};
use reth_primitives_traits::{Block, SealedHeader};
use std::{
    pin::Pin,
    sync::Arc,
    task::{Context, Poll},
};

/// The wrapper around [`FuturesUnordered`] that keeps information
/// about the blocks currently being requested.
#[derive(Debug)]
pub(crate) struct BodiesRequestQueue<B: Block, C: BodiesClient<Body = B::Body>> {
    /// Inner body request queue.
    inner: FuturesUnordered<BodiesRequestFuture<B, C>>,
    /// The downloader metrics.
    metrics: BodyDownloaderMetrics,
    /// Last requested block number.
    pub(crate) last_requested_block_number: Option<BlockNumber>,
}

impl<B, C> BodiesRequestQueue<B, C>
where
    B: Block,
    C: BodiesClient<Body = B::Body> + 'static,
{
    /// Create new instance of request queue.
    pub(crate) fn new(metrics: BodyDownloaderMetrics) -> Self {
        Self { metrics, inner: Default::default(), last_requested_block_number: None }
    }

    /// Returns `true` if the queue is empty.
    pub(crate) fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }

    /// Returns the number of queued requests.
    pub(crate) fn len(&self) -> usize {
        self.inner.len()
    }

    /// Clears the inner queue and related data.
    pub(crate) fn clear(&mut self) {
        self.inner.clear();
        self.last_requested_block_number.take();
        self.metrics.clear();
    }
    /// Add new request to the queue.
    /// Expects a sorted list of headers.
    pub(crate) fn push_new_request(
        &mut self,
        client: Arc<C>,
        consensus: Arc<dyn Consensus<B>>,
        request: Vec<SealedHeader<B::Header>>,
    ) {
        // Set last max requested block number
        self.last_requested_block_number = request
            .last()
            .map(|last| match self.last_requested_block_number {
                Some(num) => last.number().max(num),
                None => last.number(),
            })
            .or(self.last_requested_block_number);

        // Create request and push into the queue.
        self.inner.push(
            BodiesRequestFuture::new(client, consensus, self.metrics.clone()).with_headers(request),
        )
    }
}

impl<B, C> Stream for BodiesRequestQueue<B, C>
where
    B: Block + 'static,
    C: BodiesClient<Body = B::Body> + 'static,
{
    type Item = DownloadResult<Vec<BlockResponse<B>>>;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = self.get_mut();
        match this.inner.poll_next_unpin(cx) {
            Poll::Pending => {
                // One slow suffix must not withhold its already validated prefix from the
                // ordered consumer. Keep the original request alive to finish that suffix.
                let prefix = this.inner.iter_mut().find_map(|request| request.take_ready_prefix());
                if let Some(prefix) = prefix {
                    // The downloader decrements this gauge for every yielded item. A partial
                    // yield does not remove its request from FuturesUnordered.
                    this.metrics.in_flight_requests.increment(1.);
                    this.metrics.partial_responses.increment(1);
                    Poll::Ready(Some(Ok(prefix)))
                } else {
                    Poll::Pending
                }
            }
            ready => ready,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloy_primitives::{map::B256Map, B256};
    use futures::FutureExt;
    use reth_consensus::test_utils::TestConsensus;
    use reth_ethereum_primitives::{Block, BlockBody};
    use reth_network_p2p::{
        bodies::client::BodiesFut, download::DownloadClient, error::PeerRequestResult,
        priority::Priority,
    };
    use reth_network_peers::PeerId;
    use reth_testing_utils::generators::{self, random_block_range, BlockRangeParams};
    use std::{collections::VecDeque, ops::RangeInclusive, sync::Mutex, time::Duration};
    use tokio::sync::oneshot;

    #[derive(Debug)]
    struct Request {
        hashes: Vec<B256>,
        range: Option<RangeInclusive<u64>>,
        response: oneshot::Sender<PeerRequestResult<Vec<BlockBody>>>,
    }

    #[derive(Debug, Default)]
    struct ControlledClient(Mutex<VecDeque<Request>>);

    impl DownloadClient for ControlledClient {
        fn report_bad_message(&self, _: PeerId) {}
        fn num_connected_peers(&self) -> usize {
            1
        }
    }

    impl BodiesClient for ControlledClient {
        type Body = BlockBody;
        type Output = BodiesFut;

        fn get_block_bodies_with_priority_and_range_hint(
            &self,
            hashes: Vec<B256>,
            _: Priority,
            range: Option<RangeInclusive<u64>>,
        ) -> Self::Output {
            let (tx, rx) = oneshot::channel();
            self.0.lock().unwrap().push_back(Request { hashes, range, response: tx });
            Box::pin(async move { rx.await.expect("test response sender dropped") })
        }
    }

    fn generate_bodies(range: RangeInclusive<u64>) -> (Vec<SealedHeader>, B256Map<BlockBody>) {
        let blocks = random_block_range(
            &mut generators::rng(),
            range,
            BlockRangeParams { parent: Some(B256::ZERO), tx_count: 1..2, ..Default::default() },
        );
        let headers = blocks.iter().map(|b| b.clone_sealed_header()).collect();
        let bodies = blocks.into_iter().map(|b| (b.hash(), b.into_body())).collect();
        (headers, bodies)
    }

    fn next_request(client: &ControlledClient) -> Request {
        client.0.lock().unwrap().pop_front().expect("request must be submitted")
    }

    /// A stalled suffix must not withhold the validated prefix, and continuation must
    /// preserve every block exactly once, including after an empty response retry.
    #[tokio::test]
    async fn releases_prefix_before_stalled_suffix_and_recovers_empty_response() {
        let (headers, bodies) = generate_bodies(0..=19);
        let headers: Vec<_> = headers.into_iter().filter(|h| !h.is_empty()).take(4).collect();
        assert_eq!(headers.len(), 4);
        let client = Arc::new(ControlledClient::default());
        let mut queue = BodiesRequestQueue::<Block, _>::new(BodyDownloaderMetrics::default());
        queue.push_new_request(client.clone(), Arc::new(TestConsensus::default()), headers.clone());
        let first = next_request(&client);
        assert_eq!(first.range, Some(headers[0].number()..=headers[3].number()));
        assert_eq!(first.hashes.len(), 4);
        first
            .response
            .send(Ok((PeerId::default(), vec![bodies[&headers[0].hash()].clone()]).into()))
            .unwrap();
        let prefix = tokio::time::timeout(Duration::from_secs(1), queue.next())
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert_eq!(prefix.len(), 1);
        assert_eq!(prefix[0].block_number(), headers[0].number());
        assert_eq!(queue.len(), 1);
        let second = next_request(&client);
        assert_eq!(second.range, Some(headers[1].number()..=headers[3].number()));
        assert_eq!(second.hashes.len(), 3);
        second.response.send(Ok((PeerId::default(), vec![]).into())).unwrap();
        assert!(queue.next().now_or_never().is_none());
        let retry = next_request(&client);
        assert_eq!(retry.hashes.len(), 2);
        assert_eq!(retry.range, Some(headers[1].number()..=headers[2].number()));
        retry
            .response
            .send(Ok((
                PeerId::default(),
                headers[1..3].iter().map(|h| bodies[&h.hash()].clone()).collect(),
            )
                .into()))
            .unwrap();
        let middle = queue.next().await.unwrap().unwrap();
        assert_eq!(middle.len(), 2);
        let last = next_request(&client);
        assert_eq!(last.hashes, vec![headers[3].hash()]);
        last.response
            .send(Ok((PeerId::default(), vec![bodies[&headers[3].hash()].clone()]).into()))
            .unwrap();
        let suffix = queue.next().await.unwrap().unwrap();
        let numbers: Vec<_> =
            prefix.into_iter().chain(middle).chain(suffix).map(|b| b.block_number()).collect();
        assert_eq!(numbers, headers.iter().map(|h| h.number()).collect::<Vec<_>>());
        assert!(queue.next().await.is_none());
    }

    #[tokio::test]
    async fn clearing_queue_cancels_pending_suffix_without_reemitting_prefix() {
        let (headers, bodies) = generate_bodies(0..=19);
        let headers: Vec<_> = headers.into_iter().filter(|h| !h.is_empty()).take(2).collect();
        let client = Arc::new(ControlledClient::default());
        let mut queue = BodiesRequestQueue::<Block, _>::new(BodyDownloaderMetrics::default());
        queue.push_new_request(client.clone(), Arc::new(TestConsensus::default()), headers.clone());
        next_request(&client)
            .response
            .send(Ok((PeerId::default(), vec![bodies[&headers[0].hash()].clone()]).into()))
            .unwrap();
        assert_eq!(queue.next().await.unwrap().unwrap().len(), 1);
        let pending = next_request(&client);
        queue.clear();
        assert!(pending.response.is_closed());
        assert!(queue.next().await.is_none());
        assert_eq!(queue.last_requested_block_number, None);
    }

    #[tokio::test]
    async fn retries_reach_one_block_then_recover_batching_after_success() {
        let (headers, bodies) = generate_bodies(0..=7);
        let client = Arc::new(ControlledClient::default());
        let mut queue = BodiesRequestQueue::<Block, _>::new(BodyDownloaderMetrics::default());
        queue.push_new_request(client.clone(), Arc::new(TestConsensus::default()), headers.clone());
        for expected in [8, 4, 2, 1] {
            let request = next_request(&client);
            assert_eq!(request.hashes.len(), expected);
            request.response.send(Ok((PeerId::default(), vec![]).into())).unwrap();
            assert!(queue.next().now_or_never().is_none());
        }
        let mut emitted = Vec::new();
        for expected in [1, 2, 4, 1] {
            let request = next_request(&client);
            assert_eq!(request.hashes.len(), expected);
            let response = request.hashes.iter().map(|h| bodies[h].clone()).collect();
            request.response.send(Ok((PeerId::default(), response).into())).unwrap();
            emitted.extend(queue.next().await.unwrap().unwrap());
        }
        assert_eq!(
            emitted.iter().map(|b| b.block_number()).collect::<Vec<_>>(),
            (0..=7).collect::<Vec<_>>()
        );
        assert!(queue.next().await.is_none());
    }

    #[tokio::test]
    async fn releases_validated_prefix_with_interleaved_empty_headers_on_validation_error() {
        let mut rng = generators::rng();
        let blocks = random_block_range(
            &mut rng,
            0..=3,
            BlockRangeParams { parent: Some(B256::ZERO), tx_count: 1..2, ..Default::default() },
        );
        // Make block 1 empty while blocks 0, 2, 3 are non-empty.
        let mut empty_header_1 = blocks[1].header().clone();
        empty_header_1.ommers_hash = alloy_consensus::EMPTY_OMMER_ROOT_HASH;
        empty_header_1.transactions_root = alloy_consensus::EMPTY_ROOT_HASH;
        empty_header_1.withdrawals_root = None;
        let empty_1 = SealedHeader::seal_slow(empty_header_1);
        assert!(empty_1.is_empty());

        let headers = vec![
            blocks[0].clone_sealed_header(),
            empty_1.clone(),
            blocks[2].clone_sealed_header(),
            blocks[3].clone_sealed_header(),
        ];
        let mut bodies: B256Map<BlockBody> =
            blocks.into_iter().map(|b| (b.hash(), b.into_body())).collect();

        let client = Arc::new(ControlledClient::default());
        let consensus = Arc::new(TestConsensus::default());
        let mut queue = BodiesRequestQueue::<Block, _>::new(BodyDownloaderMetrics::default());
        queue.push_new_request(client.clone(), consensus.clone(), headers.clone());

        // First request asks for the 3 non-empty blocks (0, 2, 3) with range 0..=3.
        let first = next_request(&client);
        assert_eq!(first.hashes, vec![headers[0].hash(), headers[2].hash(), headers[3].hash()]);
        assert_eq!(first.range, Some(0..=3));

        // Respond with valid body 0 only; empty block 1 is also buffered alongside block 0.
        first
            .response
            .send(Ok((PeerId::default(), vec![bodies[&headers[0].hash()].clone()]).into()))
            .unwrap();
        let prefix = queue.next().await.unwrap().unwrap();
        assert_eq!(
            prefix.iter().map(|b| (b.block_number(), matches!(b, BlockResponse::Empty(_)))).collect::<Vec<_>>(),
            vec![(0, false), (1, true)]
        );

        // Next request covers the remaining non-empty suffix (2..=3). Inject a validation error.
        let second = next_request(&client);
        assert_eq!(second.hashes, vec![headers[2].hash(), headers[3].hash()]);
        assert_eq!(second.range, Some(2..=3));
        consensus.set_fail_validation(true);
        second
            .response
            .send(Ok((
                PeerId::default(),
                vec![bodies[&headers[2].hash()].clone(), bodies[&headers[3].hash()].clone()],
            )
                .into()))
            .unwrap();
        assert!(queue.next().now_or_never().is_none());

        // Validation failure halves request_limit (2 -> 1), retrying block 2 first.
        consensus.set_fail_validation(false);
        let retry_2 = next_request(&client);
        assert_eq!(retry_2.hashes, vec![headers[2].hash()]);
        assert_eq!(retry_2.range, Some(2..=2));
        retry_2
            .response
            .send(Ok((PeerId::default(), vec![bodies.remove(&headers[2].hash()).unwrap()]).into()))
            .unwrap();
        let mid = queue.next().await.unwrap().unwrap();
        assert_eq!(mid.iter().map(|b| b.block_number()).collect::<Vec<_>>(), vec![2]);

        let retry_3 = next_request(&client);
        assert_eq!(retry_3.hashes, vec![headers[3].hash()]);
        assert_eq!(retry_3.range, Some(3..=3));
        retry_3
            .response
            .send(Ok((PeerId::default(), vec![bodies.remove(&headers[3].hash()).unwrap()]).into()))
            .unwrap();
        let tail = queue.next().await.unwrap().unwrap();
        assert_eq!(tail.iter().map(|b| b.block_number()).collect::<Vec<_>>(), vec![3]);
        assert!(queue.next().await.is_none());
    }
}
