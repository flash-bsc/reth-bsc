//! Read immutable blocks on an independent provider; consume only completed reads.
use super::state_prefetch::{lookahead, StatePrefetchHandle};
use alloy_consensus::BlockHeader;
use reth_primitives_traits::{Block, InMemorySize, RecoveredBlock};
use reth_provider::ProviderResult;
use std::{
    collections::BTreeMap,
    fmt,
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Arc, Condvar, Mutex,
    },
    thread::{self, JoinHandle},
};

const MAX_BUFFER_BYTES: usize = 64 * 1024 * 1024;
type Fetch<B> = dyn Fn(u64) -> ProviderResult<Option<RecoveredBlock<B>>> + Send + Sync;

pub(super) struct BlockPrefetchFactory<B: Block>(Arc<Fetch<B>>);
impl<B: Block> Clone for BlockPrefetchFactory<B> {
    fn clone(&self) -> Self {
        Self(self.0.clone())
    }
}
impl<B: Block> fmt::Debug for BlockPrefetchFactory<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BlockPrefetchFactory").finish_non_exhaustive()
    }
}
impl<B: Block> BlockPrefetchFactory<B> {
    pub(super) fn new<F>(factory: F) -> Self
    where
        F: Fn(u64) -> ProviderResult<Option<RecoveredBlock<B>>> + Send + Sync + 'static,
    {
        Self(Arc::new(factory))
    }
}

pub(super) struct BlockPrefetchWorker<B: Block> {
    shared: Arc<Shared<B>>,
    worker: Option<JoinHandle<()>>,
}
struct Shared<B: Block> {
    current: AtomicU64,
    cancelled: AtomicBool,
    cache: Mutex<Cache<B>>,
    ready: Condvar,
    fetched: AtomicU64,
    hits: AtomicU64,
    misses: AtomicU64,
    errors: AtomicU64,
}
struct Cache<B: Block> {
    blocks: BTreeMap<u64, CachedBlock<B>>,
    bytes: usize,
}
struct CachedBlock<B: Block> {
    block: RecoveredBlock<B>,
    size: usize,
}

impl<B: Block + 'static> BlockPrefetchWorker<B> {
    pub(super) fn start(
        factory: &BlockPrefetchFactory<B>,
        start: u64,
        end: u64,
        state: StatePrefetchHandle,
    ) -> Option<Self> {
        let shared = Arc::new(Shared {
            current: AtomicU64::new(start),
            cancelled: AtomicBool::new(false),
            cache: Mutex::new(Cache { blocks: BTreeMap::new(), bytes: 0 }),
            ready: Condvar::new(),
            fetched: AtomicU64::new(0),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            errors: AtomicU64::new(0),
        });
        let worker_shared = shared.clone();
        let fetch = factory.0.clone();
        let worker = thread::Builder::new().name("execution-block-read".into()).spawn(move || {
            let shared = worker_shared; let mut next = start;
            loop {
                let number = {
                    let mut cache = shared.cache.lock().unwrap_or_else(|e| e.into_inner());
                    loop {
                        if shared.cancelled.load(Ordering::Relaxed) { return }
                        let current = shared.current.load(Ordering::Relaxed);
                        next = next.max(current);
                        if next > end { return }
                        if next.saturating_sub(current) < lookahead() && cache.bytes < MAX_BUFFER_BYTES { break next }
                        cache = shared.ready.wait(cache).unwrap_or_else(|e| e.into_inner());
                    }
                };
                // A provider is created and dropped inside fetch. No read transaction spans
                // the queue wait, and no borrowed execution write transaction crosses threads.
                let block = match fetch(number) {
                    Ok(Some(block)) => block,
                    Ok(None) => return,
                    Err(error) => {
                        shared.errors.fetch_add(1, Ordering::Relaxed);
                        tracing::debug!(target: "sync::stages::execution", %error, number, "Optional block lookahead stopped; execution will read normally");
                        return
                    }
                };
                if block.number() != number {
                    shared.errors.fetch_add(1, Ordering::Relaxed);
                    tracing::debug!(target: "sync::stages::execution", number, received = block.number(), "Optional block lookahead returned a different height");
                    return
                }
                shared.fetched.fetch_add(1, Ordering::Relaxed);
                if shared.cancelled.load(Ordering::Relaxed) { return }
                state.submit_block(number, &block);
                let size = block.size();
                {
                    let mut cache = shared.cache.lock().unwrap_or_else(|e| e.into_inner());
                    if number >= shared.current.load(Ordering::Relaxed) && size <= MAX_BUFFER_BYTES.saturating_sub(cache.bytes) {
                        cache.bytes += size; cache.blocks.insert(number, CachedBlock { block, size });
                    }
                }
                // An oversized block is not retained; the executor falls back to its own reader.
                // Advancing still bounds optional work to the configured block window.
                if number == u64::MAX { return }
                next = number + 1;
            }
        }).ok()?;
        Some(Self { shared, worker: Some(worker) })
    }

    /// Advances the execution window to `number` and consumes the prefetched block if ready,
    /// using a single short critical section (no disk IO ever occurs while holding `cache`).
    pub(super) fn advance_and_take_ready(&self, number: u64) -> Option<RecoveredBlock<B>> {
        self.shared.current.store(number, Ordering::Relaxed);
        let mut cache = self.shared.cache.lock().unwrap_or_else(|e| e.into_inner());
        while cache.blocks.first_key_value().is_some_and(|(&n, _)| n < number) {
            let (_, block) = cache.blocks.pop_first().unwrap();
            cache.bytes -= block.size;
        }
        let ready = cache.blocks.remove(&number).map(|cached| {
            cache.bytes -= cached.size;
            cached.block
        });
        drop(cache);
        if ready.is_some() {
            self.shared.hits.fetch_add(1, Ordering::Relaxed);
        } else {
            self.shared.misses.fetch_add(1, Ordering::Relaxed);
        }
        self.shared.ready.notify_one();
        ready
    }

    #[cfg(test)]
    pub(super) fn advance_to(&self, number: u64) {
        self.shared.current.store(number, Ordering::Relaxed);
        // Taking this tiny critical section cannot wait for disk IO: all reads happen outside it.
        let mut cache = self.shared.cache.lock().unwrap_or_else(|e| e.into_inner());
        while cache.blocks.first_key_value().is_some_and(|(&n, _)| n < number) {
            let (_, block) = cache.blocks.pop_first().unwrap();
            cache.bytes -= block.size;
        }
        drop(cache);
        self.shared.ready.notify_one();
    }

    /// Completed background reads, consumed cached blocks, cache misses, and optional errors.
    pub(super) fn stats(&self) -> (u64, u64, u64, u64) {
        (
            self.shared.fetched.load(Ordering::Relaxed),
            self.shared.hits.load(Ordering::Relaxed),
            self.shared.misses.load(Ordering::Relaxed),
            self.shared.errors.load(Ordering::Relaxed),
        )
    }

    #[cfg(test)]
    pub(super) fn take_ready(&self, number: u64) -> Option<RecoveredBlock<B>> {
        // Never await an optional read: the normal reader remains authoritative on cache miss.
        let Ok(mut cache) = self.shared.cache.try_lock() else {
            self.shared.misses.fetch_add(1, Ordering::Relaxed);
            return None
        };
        let Some(block) = cache.blocks.remove(&number) else {
            self.shared.misses.fetch_add(1, Ordering::Relaxed);
            return None
        };
        cache.bytes -= block.size;
        self.shared.hits.fetch_add(1, Ordering::Relaxed);
        drop(cache);
        self.shared.ready.notify_one();
        Some(block.block)
    }
}
impl<B: Block> Drop for BlockPrefetchWorker<B> {
    fn drop(&mut self) {
        self.shared.cancelled.store(true, Ordering::Relaxed);
        {
            drop(self.shared.cache.lock().unwrap_or_else(|e| e.into_inner()));
        }
        self.shared.ready.notify_one();
        if let Some(worker) = self.worker.take() &&
            worker.join().is_err()
        {
            self.shared.errors.fetch_add(1, Ordering::Relaxed);
        }
        tracing::info!(target: "sync::stages::execution", fetched_blocks = self.shared.fetched.load(Ordering::Relaxed),
            ready_hits = self.shared.hits.load(Ordering::Relaxed), errors = self.shared.errors.load(Ordering::Relaxed), "Execution block lookahead stopped");
    }
}

#[cfg(test)]
mod tests {
    use super::{
        super::state_prefetch::{StatePrefetchFactory, StatePrefetchWorkers},
        *,
    };
    use reth_ethereum_primitives::Block as TestBlock;
    use std::{
        sync::mpsc,
        time::{Duration, Instant},
    };

    fn empty(number: u64) -> RecoveredBlock<TestBlock> {
        let mut block = TestBlock::default();
        block.header.number = number;
        RecoveredBlock::new_unhashed(block, Vec::new())
    }
    fn state() -> StatePrefetchWorkers {
        StatePrefetchWorkers::start(&StatePrefetchFactory::new(|| {
            panic!("empty blocks must not request state")
        }))
        .unwrap()
    }
    fn wait_until(mut predicate: impl FnMut() -> bool) {
        let deadline = Instant::now() + Duration::from_secs(3);
        while !predicate() {
            assert!(Instant::now() < deadline, "background work did not complete");
            thread::sleep(Duration::from_millis(1));
        }
    }

    #[test]
    fn window_is_bounded_and_completed_blocks_are_consumed_once() {
        let state = state();
        state.advance_to(1);
        let reader = BlockPrefetchFactory::new(|number| Ok(Some(empty(number))));
        let worker = BlockPrefetchWorker::start(&reader, 1, 20, state.handle()).unwrap();
        wait_until(|| {
            worker.shared.fetched.load(Ordering::Relaxed) == lookahead() &&
                worker.shared.cache.lock().unwrap().blocks.len() == lookahead() as usize
        });
        assert_eq!(worker.shared.fetched.load(Ordering::Relaxed), lookahead());
        assert_eq!(worker.shared.cache.lock().unwrap().blocks.len(), lookahead() as usize);
        assert_eq!(worker.take_ready(1).unwrap().header().number, 1);
        assert!(worker.take_ready(1).is_none());
        state.advance_to(2);
        worker.advance_to(2);
        wait_until(|| {
            worker.shared.fetched.load(Ordering::Relaxed) == lookahead() + 1 &&
                worker.shared.cache.lock().unwrap().blocks.len() == lookahead() as usize
        });
        assert_eq!(worker.shared.fetched.load(Ordering::Relaxed), lookahead() + 1);
        assert_eq!(worker.shared.cache.lock().unwrap().blocks.len(), lookahead() as usize);
        drop(worker);
        drop(state);
    }

    #[test]
    fn missing_or_failed_optional_read_does_not_become_an_execution_error() {
        for missing in [false, true] {
            let state = state();
            state.advance_to(1);
            let reader = BlockPrefetchFactory::<TestBlock>::new(move |_| {
                if missing {
                    Ok(None)
                } else {
                    Err(reth_provider::ProviderError::HeaderNotFound(1.into()))
                }
            });
            let mut worker = BlockPrefetchWorker::start(&reader, 1, 10, state.handle()).unwrap();
            worker.worker.take().unwrap().join().unwrap();
            assert!(worker.take_ready(1).is_none());
            assert_eq!(worker.shared.errors.load(Ordering::Relaxed), u64::from(!missing));
            drop(worker);
            drop(state);
        }
    }

    #[test]
    fn pending_read_does_not_hold_queue_lock_and_shutdown_joins_it() {
        let state = state();
        state.advance_to(1);
        let gate = Arc::new((Mutex::new(false), Condvar::new()));
        let (entered_tx, entered_rx) = mpsc::channel();
        let reader = BlockPrefetchFactory::new({
            let gate = gate.clone();
            move |number| {
                entered_tx.send(thread::current().name().unwrap_or_default().to_owned()).unwrap();
                let mut released = gate.0.lock().unwrap();
                while !*released {
                    released = gate.1.wait(released).unwrap();
                }
                Ok(Some(empty(number)))
            }
        });
        let worker = BlockPrefetchWorker::start(&reader, 1, 10, state.handle()).unwrap();
        let entered = entered_rx.recv_timeout(Duration::from_secs(2));
        // Neither operation waits for the simulated IO, and neither supplies speculative state.
        assert!(worker.take_ready(1).is_none());
        worker.advance_to(2);
        let (done_tx, done_rx) = mpsc::channel();
        let join = thread::spawn(move || {
            drop(worker);
            done_tx.send(()).unwrap();
        });
        let premature = done_rx.recv_timeout(Duration::from_millis(30));
        *gate.0.lock().unwrap() = true;
        gate.1.notify_all();
        let done = done_rx.recv_timeout(Duration::from_secs(2));
        join.join().unwrap();
        assert_eq!(entered.unwrap(), "execution-block-read");
        assert!(matches!(premature, Err(mpsc::RecvTimeoutError::Timeout)));
        assert!(done.is_ok());
        drop(state);
    }

    #[test]
    fn mismatched_height_is_not_returned_to_execution() {
        let state = state();
        state.advance_to(1);
        let reader = BlockPrefetchFactory::new(|number| Ok(Some(empty(number + 1))));
        let mut worker = BlockPrefetchWorker::start(&reader, 1, 10, state.handle()).unwrap();
        worker.worker.take().unwrap().join().unwrap();
        assert!(worker.take_ready(1).is_none());
        assert_eq!(worker.shared.errors.load(Ordering::Relaxed), 1);
        drop(worker);
        drop(state);
    }

    #[test]
    fn oversized_block_is_not_retained_in_the_lookahead_cache() {
        let state = state();
        state.advance_to(1);
        let reader = BlockPrefetchFactory::new(|number| {
            let mut block = TestBlock::default();
            block.header.number = number;
            block.header.extra_data = vec![0; MAX_BUFFER_BYTES + 1].into();
            Ok(Some(RecoveredBlock::new_unhashed(block, Vec::new())))
        });
        let mut worker = BlockPrefetchWorker::start(&reader, 1, 1, state.handle()).unwrap();
        worker.worker.take().unwrap().join().unwrap();
        let cache = worker.shared.cache.lock().unwrap();
        assert_eq!(cache.bytes, 0);
        assert!(cache.blocks.is_empty());
        drop(cache);
        assert!(worker.take_ready(1).is_none());
        drop(worker);
        drop(state);
    }

    #[test]
    fn advance_and_take_ready_prunes_stale_and_consumes_once() {
        let state = state();
        state.advance_to(1);
        let reader = BlockPrefetchFactory::new(|number| Ok(Some(empty(number))));
        let worker = BlockPrefetchWorker::start(&reader, 1, 20, state.handle()).unwrap();
        wait_until(|| {
            worker.shared.fetched.load(Ordering::Relaxed) >= 4 &&
                worker.shared.cache.lock().unwrap().blocks.contains_key(&3)
        });
        // Advancing directly to 3 prunes blocks 1 and 2 and consumes block 3 in one lock.
        state.advance_to(3);
        let b3 = worker.advance_and_take_ready(3).unwrap();
        assert_eq!(b3.header().number, 3);
        assert!(worker.advance_and_take_ready(3).is_none());
        let cache = worker.shared.cache.lock().unwrap();
        assert!(cache.blocks.keys().all(|&n| n > 3));
        drop(cache);
        assert_eq!(worker.shared.hits.load(Ordering::Relaxed), 1);
        assert_eq!(worker.shared.misses.load(Ordering::Relaxed), 1);
        drop(worker);
        drop(state);
    }
}
