//! Bounded page warming. Snapshot values never cross into the execution overlay.

use alloy_consensus::{BlockHeader, Transaction};
use alloy_primitives::{
    map::{HashMap, HashSet},
    Address, B256,
};
use reth_primitives_traits::{Block, RecoveredBlock};
use reth_provider::{ProviderResult, StateProviderBox};
use std::{
    collections::{BTreeMap, VecDeque},
    fmt,
    sync::{
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
        Arc, Condvar, Mutex,
    },
    thread::{self, JoinHandle},
};

pub(super) const DEFAULT_LOOKAHEAD: u64 = 8;

/// Bounded lookahead for immutable state warming. The default preserves the
/// previous behavior; operators may tune it without changing execution or
/// commit ordering.
pub(super) fn lookahead() -> u64 {
    static VALUE: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *VALUE.get_or_init(|| {
        std::env::var("RETH_EXECUTION_PREFETCH_LOOKAHEAD")
            .ok()
            .and_then(|value| value.parse::<u64>().ok())
            .filter(|&value| (4..=64).contains(&value))
            .unwrap_or(DEFAULT_LOOKAHEAD)
    })
}
fn max_queued_keys() -> usize { MAX_KEYS_PER_BLOCK * lookahead() as usize }
const MAX_KEYS_PER_BLOCK: usize = 4096;
const MAX_CANDIDATES_PER_BLOCK: usize = 16_384;
const KEYS_PER_READER: usize = 64;
fn recent_blocks() -> u64 { lookahead() * 2 }

#[derive(Clone)]
pub(super) struct StatePrefetchFactory(
    Arc<dyn Fn() -> ProviderResult<StateProviderBox> + Send + Sync>,
);
impl StatePrefetchFactory {
    pub(super) fn new<F>(factory: F) -> Self
    where
        F: Fn() -> ProviderResult<StateProviderBox> + Send + Sync + 'static,
    {
        Self(Arc::new(factory))
    }
}
impl fmt::Debug for StatePrefetchFactory {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StatePrefetchFactory").finish_non_exhaustive()
    }
}

/// Workers share small jobs, rather than pinning an entire block shard to one reader.
pub(super) struct StatePrefetchWorkers {
    workers: Vec<JoinHandle<()>>,
    shared: Arc<Shared>,
}

impl StatePrefetchWorkers {
    pub(super) fn start(factory: &StatePrefetchFactory) -> Option<Self> {
        let factory = factory.0.clone();
        Self::start_with(move || factory())
    }

    fn start_with<F, R>(factory: F) -> Option<Self>
    where
        F: Fn() -> ProviderResult<R> + Send + Sync + 'static,
        R: WarmState,
    {
        // Keep the default conservative, but allow production operators to tune the
        // bounded reader pool without changing execution semantics.  The pool only
        // warms immutable state pages; it never supplies state values to the executor.
        // This makes increasing it safe while the ordered executor remains the source
        // of truth for all writes and state roots.
        let default_workers =
            thread::available_parallelism().map_or(2, usize::from).div_ceil(4).clamp(2, 8);
        let env_workers = std::env::var("RETH_EXECUTION_PREFETCH_WORKERS")
            .ok()
            .and_then(|value| value.parse::<usize>().ok());
        if env_workers == Some(0) {
            tracing::info!(target: "sync::stages::execution", "Execution state prefetch disabled via RETH_EXECUTION_PREFETCH_WORKERS=0");
            return None;
        }
        let workers = env_workers
            .filter(|&value| (2..=32).contains(&value))
            .unwrap_or(default_workers);
        tracing::info!(target: "sync::stages::execution", workers, "Starting bounded execution state prefetch pool");
        Self::start_with_workers(factory, workers)
    }

    fn start_with_workers<F, R>(factory: F, count: usize) -> Option<Self>
    where
        F: Fn() -> ProviderResult<R> + Send + Sync + 'static,
        R: WarmState,
    {
        let factory = Arc::new(factory);
        let shared = Arc::new(Shared::default());
        shared.workers.store(count.max(1), Ordering::Relaxed);
        let mut this = Self { workers: Vec::new(), shared };
        for index in 0..count {
            let factory = factory.clone();
            let shared = this.shared.clone();
            let worker = thread::Builder::new().name(format!("state-prefetch-{index}")).spawn(
                move || loop {
                    let job = {
                        let mut queue = shared.queue.lock().unwrap_or_else(|e| e.into_inner());
                        loop {
                            if shared.cancelled.load(Ordering::Relaxed) {
                                return
                            }
                            if let Some(job) = queue.pop(&shared) {
                                break job
                            }
                            queue = shared.ready.wait(queue).unwrap_or_else(|e| e.into_inner());
                        }
                    };
                    warm_job(&job, &shared, &*factory);
                },
            );
            match worker {
                Ok(worker) => this.workers.push(worker),
                Err(error) => {
                    tracing::debug!(target: "sync::stages::execution", %error, "State prefetch workers unavailable");
                    return None
                }
            }
        }
        Some(this)
    }

    /// Completed, skipped, coalesced, and failed optional state reads.
    pub(super) fn stats(&self) -> (u64, u64, u64, u64) {
        (
            self.shared.warmed.load(Ordering::Relaxed),
            self.shared.skipped.load(Ordering::Relaxed),
            self.shared.deduplicated.load(Ordering::Relaxed),
            self.shared.errors.load(Ordering::Relaxed),
        )
    }

    pub(super) fn handle(&self) -> StatePrefetchHandle {
        StatePrefetchHandle(self.shared.clone())
    }
    pub(super) fn advance_to(&self, number: u64) {
        self.shared.generation.store(number, Ordering::Relaxed);
    }
    pub(super) fn submit_block<B: Block>(&self, number: u64, block: &RecoveredBlock<B>) {
        self.handle().submit_block(number, block);
    }
    #[cfg(test)]
    fn submit(&self, generation: u64, keys: Vec<Key>) {
        self.handle().submit(generation, keys);
    }
}

impl Drop for StatePrefetchWorkers {
    fn drop(&mut self) {
        self.shared.cancelled.store(true, Ordering::Relaxed);
        // Synchronize the predicate with sleeping workers before notifying them.
        {
            drop(self.shared.queue.lock().unwrap_or_else(|e| e.into_inner()));
        }
        self.shared.ready.notify_all();
        let worker_count = self.workers.len();
        for worker in self.workers.drain(..) {
            if worker.join().is_err() {
                self.shared.errors.fetch_add(1, Ordering::Relaxed);
            }
        }
        tracing::info!(target: "sync::stages::execution",
            workers = worker_count,
            submitted_keys = self.shared.submitted.load(Ordering::Relaxed),
            warmed_keys = self.shared.warmed.load(Ordering::Relaxed),
            deduplicated_keys = self.shared.deduplicated.load(Ordering::Relaxed),
            skipped_keys = self.shared.skipped.load(Ordering::Relaxed),
            errors = self.shared.errors.load(Ordering::Relaxed), "Execution state prefetch stopped");
    }
}

#[derive(Clone)]
pub(super) struct StatePrefetchHandle(Arc<Shared>);
impl StatePrefetchHandle {
    pub(super) fn submit_block<B: Block>(&self, number: u64, block: &RecoveredBlock<B>) {
        if !self.0.current(number) {
            return
        }
        self.submit(number, block_requests(block));
    }
    fn submit(&self, generation: u64, keys: Vec<Key>) {
        if !self.0.current(generation) {
            return
        }
        // Optional work must not stall execution behind a worker updating the queue.
        let Ok(mut queue) = self.0.queue.try_lock() else {
            self.0.skipped.fetch_add(keys.len() as u64, Ordering::Relaxed);
            return
        };
        queue.prune(&self.0);
        if !self.0.current(generation) {
            self.0.skipped.fetch_add(keys.len() as u64, Ordering::Relaxed);
            return
        }
        let mut accepted = Vec::new();
        for key in keys {
            if queue.recent.contains_key(&key) ||
                queue.pending.get(&key).is_some_and(|&g| g <= generation)
            {
                self.0.deduplicated.fetch_add(1, Ordering::Relaxed);
                continue
            }
            if queue.queued_keys >= max_queued_keys() && !queue.evict_later(generation, &self.0) {
                self.0.skipped.fetch_add(1, Ordering::Relaxed);
                continue
            }
            // If an earlier block needs a future reservation, promote it. The old job is
            // filtered when popped. An already-running read is allowed to finish safely.
            queue.pending.insert(key, generation);
            queue.queued_keys += 1;
            accepted.push(key);
        }
        if accepted.is_empty() {
            return
        }
        // Keep at least 8 jobs per block for fine-grained work stealing when a read stalls,
        // and scale up to the active worker count when more than 8 prefetch workers are configured.
        let job_target = self.0.workers.load(Ordering::Relaxed).max(8);
        let chunk = KEYS_PER_READER.min(accepted.len().div_ceil(job_target).max(1));
        let jobs = accepted.len().div_ceil(chunk);
        self.0.submitted.fetch_add(accepted.len() as u64, Ordering::Relaxed);
        for keys in accepted.chunks(chunk) {
            queue.jobs.entry(generation).or_default().push_back(keys.to_vec());
        }
        drop(queue);
        if jobs == 1 {
            self.0.ready.notify_one();
        } else {
            self.0.ready.notify_all();
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Key {
    Account(Address),
    Storage(Address, B256),
}
struct Job {
    generation: u64,
    keys: Vec<Key>,
}

#[derive(Default)]
struct Queue {
    jobs: BTreeMap<u64, VecDeque<Vec<Key>>>,
    pending: HashMap<Key, u64>,
    queued_keys: usize,
    recent: HashMap<Key, u64>,
    history: VecDeque<(Key, u64)>,
    pruned_floor: Option<u64>,
}
impl Queue {
    fn prune(&mut self, shared: &Shared) {
        let floor = shared.generation.load(Ordering::Relaxed);
        // Scan reservations only when execution advances, not for every small read job.
        if self.pruned_floor != Some(floor) {
            while self.jobs.first_key_value().is_some_and(|(&g, _)| g < floor) {
                let (_, jobs) = self.jobs.pop_first().unwrap();
                let removed = jobs.iter().map(Vec::len).sum::<usize>();
                self.queued_keys -= removed;
                shared.skipped.fetch_add(removed as u64, Ordering::Relaxed);
            }
            self.pending.retain(|_, g| *g >= floor);
            self.pruned_floor = Some(floor);
        }
        while self.history.front().is_some_and(|&(_, g)| floor.saturating_sub(g) > recent_blocks()) ||
            self.recent.len() > max_queued_keys()
        {
            let Some((key, generation)) = self.history.pop_front() else { break };
            if self.recent.get(&key) == Some(&generation) {
                self.recent.remove(&key);
            }
        }
    }
    fn evict_later(&mut self, generation: u64, shared: &Shared) -> bool {
        let Some((&last, _)) = self.jobs.last_key_value() else { return false };
        if last <= generation {
            return false
        }
        let jobs = self.jobs.get_mut(&last).unwrap();
        let keys = jobs.pop_back().unwrap();
        if jobs.is_empty() {
            self.jobs.remove(&last);
        }
        self.queued_keys -= keys.len();
        shared.skipped.fetch_add(keys.len() as u64, Ordering::Relaxed);
        for key in keys {
            if self.pending.get(&key) == Some(&last) {
                self.pending.remove(&key);
            }
        }
        true
    }

    fn pop(&mut self, shared: &Shared) -> Option<Job> {
        self.prune(shared);
        loop {
            let (&generation, _) = self.jobs.first_key_value()?;
            let jobs = self.jobs.get_mut(&generation).unwrap();
            let keys = jobs.pop_front().unwrap();
            if jobs.is_empty() {
                self.jobs.remove(&generation);
            }
            self.queued_keys -= keys.len();
            let keys: Vec<_> = keys
                .into_iter()
                .filter(|key| {
                    self.pending.get(key) == Some(&generation) && !self.recent.contains_key(key)
                })
                .collect();
            if !keys.is_empty() {
                return Some(Job { generation, keys })
            }
        }
    }
    fn finish(&mut self, job: &Job, completed: usize, shared: &Shared) {
        let floor = shared.generation.load(Ordering::Relaxed);
        for (index, &key) in job.keys.iter().enumerate() {
            if self.pending.get(&key) == Some(&job.generation) {
                self.pending.remove(&key);
            }
            if index < completed && !self.recent.contains_key(&key) {
                self.recent.insert(key, floor);
                self.history.push_back((key, floor));
            }
        }
        self.prune(shared);
    }
}

struct Shared {
    cancelled: AtomicBool,
    /// Execution's current block, independent of how far ahead readers have queued work.
    generation: AtomicU64,
    /// Active worker count used to scale per-block job fan-out across the pool.
    workers: AtomicUsize,
    queue: Mutex<Queue>,
    ready: Condvar,
    submitted: AtomicU64,
    warmed: AtomicU64,
    skipped: AtomicU64,
    deduplicated: AtomicU64,
    errors: AtomicU64,
}

impl Default for Shared {
    fn default() -> Self {
        Self {
            cancelled: AtomicBool::new(false),
            generation: AtomicU64::new(0),
            workers: AtomicUsize::new(8),
            queue: Mutex::new(Queue::default()),
            ready: Condvar::new(),
            submitted: AtomicU64::new(0),
            warmed: AtomicU64::new(0),
            skipped: AtomicU64::new(0),
            deduplicated: AtomicU64::new(0),
            errors: AtomicU64::new(0),
        }
    }
}
impl Shared {
    fn current(&self, generation: u64) -> bool {
        let current = self.generation.load(Ordering::Relaxed);
        !self.cancelled.load(Ordering::Relaxed) &&
            generation >= current &&
            generation.saturating_sub(current) < lookahead()
    }
}
trait WarmState {
    fn warm(&self, key: Key) -> ProviderResult<()>;
}
impl WarmState for StateProviderBox {
    fn warm(&self, key: Key) -> ProviderResult<()> {
        match key {
            Key::Account(address) => {
                let _ = self.account_code(&address)?;
            }
            Key::Storage(address, slot) => {
                let _ = self.storage(address, slot)?;
            }
        }
        Ok(())
    }
}
fn warm_job<F, R>(job: &Job, shared: &Shared, factory: &F)
where
    F: Fn() -> ProviderResult<R>,
    R: WarmState,
{
    let mut processed = 0;
    let result: ProviderResult<()> = (|| {
        for chunk in job.keys.chunks(KEYS_PER_READER) {
            if !shared.current(job.generation) {
                break
            }
            let reader = factory()?;
            for &key in chunk {
                if !shared.current(job.generation) {
                    break
                }
                reader.warm(key)?;
                processed += 1;
            }
        }
        Ok(())
    })();
    shared.warmed.fetch_add(processed as u64, Ordering::Relaxed);
    shared.skipped.fetch_add((job.keys.len() - processed) as u64, Ordering::Relaxed);
    shared.queue.lock().unwrap_or_else(|e| e.into_inner()).finish(job, processed, shared);
    if let Err(error) = result {
        shared.errors.fetch_add(1, Ordering::Relaxed);
        shared.cancelled.store(true, Ordering::Relaxed);
        {
            drop(shared.queue.lock().unwrap_or_else(|e| e.into_inner()));
        }
        shared.ready.notify_all();
        tracing::debug!(target: "sync::stages::execution", %error, "State prefetch disabled for this execution batch");
    }
}
const MAX_CALLDATA_WORDS_PER_TX: usize = 8;

/// Extracts likely ABI-encoded 20-byte addresses from calldata words after the 4-byte selector.
/// Requiring 12 leading zero bytes and a non-zero top 32 bits of the 20-byte address (`[2^128, 2^160)`)
/// filters out normal `uint256` token amounts, offsets, lengths, and deadlines while capturing
/// almost all real EVM addresses (e.g. ERC-20 recipients and DEX token/pool contracts).
fn calldata_address_hints(input: &[u8]) -> impl Iterator<Item = Key> + '_ {
    let words = input.get(4..).unwrap_or(&[]);
    words.chunks_exact(32).take(MAX_CALLDATA_WORDS_PER_TX).filter_map(|word| {
        if word[..12] == [0u8; 12] && word[12..16] != [0u8; 4] {
            Some(Key::Account(Address::from_slice(&word[12..32])))
        } else {
            None
        }
    })
}

fn block_requests<B: Block>(block: &RecoveredBlock<B>) -> Vec<Key> {
    let beneficiary = block.header().beneficiary();
    let primary = (!beneficiary.is_zero())
        .then_some(Key::Account(beneficiary))
        .into_iter()
        .chain(block.transactions_with_sender().flat_map(|(sender, tx)| {
            std::iter::once(Key::Account(*sender))
                .chain(tx.to().map(Key::Account))
                .chain(
                    tx.authorization_list()
                        .into_iter()
                        .flat_map(|list| list.iter().map(|auth| Key::Account(auth.address))),
                )
                .chain(tx.access_list().into_iter().flat_map(|list| {
                    list.0.iter().flat_map(|item| {
                        std::iter::once(Key::Account(item.address)).chain(
                            item.storage_keys
                                .iter()
                                .map(move |&slot| Key::Storage(item.address, slot)),
                        )
                    })
                }))
        }));
    let calldata_hints = block
        .transactions_with_sender()
        .flat_map(|(_, tx)| calldata_address_hints(tx.input().as_ref()));
    bounded_unique(primary.chain(calldata_hints))
}
fn bounded_unique(keys: impl IntoIterator<Item = Key>) -> Vec<Key> {
    let mut seen = HashSet::new();
    let mut result = Vec::new();
    for key in keys.into_iter().take(MAX_CANDIDATES_PER_BLOCK) {
        if seen.insert(key) {
            result.push(key);
            if result.len() == MAX_KEYS_PER_BLOCK {
                break
            }
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloy_primitives::{keccak256, U256};
    use reth_db_api::{models::StorageSettings, tables, transaction::DbTxMut};
    use reth_primitives_traits::{Account, StorageEntry};
    use reth_provider::{
        test_utils::create_test_provider_factory, AccountReader, LatestStateProviderRef,
        StateProvider, StorageSettingsCache,
    };
    use std::{
        sync::{mpsc, Condvar, Mutex},
        time::{Duration, Instant},
    };

    struct TestReader {
        read: Arc<dyn Fn(Key) -> ProviderResult<()> + Send + Sync>,
        drops: Arc<AtomicU64>,
    }

    impl WarmState for TestReader {
        fn warm(&self, key: Key) -> ProviderResult<()> {
            (self.read)(key)
        }
    }

    impl Drop for TestReader {
        fn drop(&mut self) {
            self.drops.fetch_add(1, Ordering::Relaxed);
        }
    }

    fn key(index: u64) -> Key {
        Key::Storage(Address::ZERO, B256::from(U256::from(index)))
    }

    #[test]
    fn key_budget_bounds_unique_and_duplicate_input() {
        let keys = bounded_unique((0..u64::MAX).map(key));
        assert_eq!(keys.len(), MAX_KEYS_PER_BLOCK);
        let scanned = AtomicU64::new(0);
        let keys = bounded_unique(std::iter::repeat_with(|| {
            scanned.fetch_add(1, Ordering::Relaxed);
            key(0)
        }));
        assert_eq!(keys, vec![key(0)]);
        assert_eq!(scanned.load(Ordering::Relaxed), MAX_CANDIDATES_PER_BLOCK as u64);
        assert_eq!(bounded_unique([key(1), key(1), key(2)]), vec![key(1), key(2)]);
    }

    #[test]
    fn workers_overlap_reads_and_queue_never_blocks_execution() {
        let gate = Arc::new((Mutex::new(false), Condvar::new()));
        let drops = Arc::new(AtomicU64::new(0));
        let (entered_tx, entered_rx) = mpsc::channel();
        let read: Arc<dyn Fn(Key) -> ProviderResult<()> + Send + Sync> = {
            let gate = gate.clone();
            Arc::new(move |_| {
                entered_tx.send(()).unwrap();
                let (lock, cv) = &*gate;
                let mut released = lock.lock().unwrap();
                while !*released {
                    released = cv.wait(released).unwrap();
                }
                Ok(())
            })
        };
        let workers = StatePrefetchWorkers::start_with({
            let drops = drops.clone();
            move || Ok(TestReader { read: read.clone(), drops: drops.clone() })
        })
        .unwrap();
        workers.submit(1, vec![key(1), key(2)]);
        // Both must enter before either can finish. This fails for a serial prefetch
        // implementation.
        let first = entered_rx.recv_timeout(Duration::from_secs(2));
        let second = entered_rx.recv_timeout(Duration::from_secs(2));
        for generation in 2..8 {
            workers.submit(
                generation,
                (0..MAX_KEYS_PER_BLOCK as u64).map(|i| key(i + generation * 10000)).collect(),
            );
        }
        workers.submit(1, (90000..130000).map(key).collect());
        let skipped = workers.shared.skipped.load(Ordering::Relaxed);
        // Release even if the assertion below fails, so worker destruction cannot deadlock.
        *gate.0.lock().unwrap() = true;
        gate.1.notify_all();
        drop(workers);
        assert!(first.is_ok() && second.is_ok());
        assert!(skipped > 0, "full queues must drop optional work");
        assert!(drops.load(Ordering::Relaxed) >= 2);
    }

    #[test]
    fn readers_are_refreshed_and_dropped_in_bounded_chunks() {
        let shared = Shared::default();
        shared.generation.store(1, Ordering::Relaxed);
        let drops = Arc::new(AtomicU64::new(0));
        let reads = Arc::new(AtomicU64::new(0));
        let factory = || {
            Ok(TestReader {
                read: {
                    let reads = reads.clone();
                    Arc::new(move |_| {
                        reads.fetch_add(1, Ordering::Relaxed);
                        Ok(())
                    })
                },
                drops: drops.clone(),
            })
        };
        warm_job(&Job { generation: 1, keys: (0..129).map(key).collect() }, &shared, &factory);
        assert_eq!(reads.load(Ordering::Relaxed), 129);
        assert_eq!(drops.load(Ordering::Relaxed), 3);
        assert_eq!(shared.warmed.load(Ordering::Relaxed), 129);
    }

    #[test]
    fn obsolete_job_does_not_open_reader_and_generation_change_cancels_reads() {
        let shared = Arc::new(Shared::default());
        shared.generation.store(3, Ordering::Relaxed);
        assert!(shared.current(3));
        assert!(shared.current(10));
        assert!(!shared.current(11));
        assert!(!shared.current(1), "older block prefetch must stop");
        let drops = Arc::new(AtomicU64::new(0));
        let factory = || {
            Ok(TestReader {
                read: {
                    let shared = shared.clone();
                    Arc::new(move |_| {
                        shared.generation.store(4, Ordering::Relaxed);
                        Ok(())
                    })
                },
                drops: drops.clone(),
            })
        };
        warm_job(&Job { generation: 1, keys: vec![key(1)] }, &shared, &factory);
        assert_eq!(drops.load(Ordering::Relaxed), 0);
        warm_job(&Job { generation: 3, keys: vec![key(1), key(2)] }, &shared, &factory);
        assert_eq!(shared.warmed.load(Ordering::Relaxed), 1);
        assert_eq!(shared.skipped.load(Ordering::Relaxed), 2);
        assert_eq!(drops.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn read_error_disables_only_prefetch_and_releases_reader() {
        let shared = Shared::default();
        shared.generation.store(1, Ordering::Relaxed);
        let drops = Arc::new(AtomicU64::new(0));
        warm_job(&Job { generation: 1, keys: vec![key(1), key(2)] }, &shared, &|| {
            Ok(TestReader {
                read: Arc::new(|_| Err(reth_provider::ProviderError::HeaderNotFound(1.into()))),
                drops: drops.clone(),
            })
        });
        assert!(shared.cancelled.load(Ordering::Relaxed));
        assert_eq!(shared.errors.load(Ordering::Relaxed), 1);
        assert_eq!(shared.warmed.load(Ordering::Relaxed), 0);
        assert_eq!(drops.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn dropping_idle_workers_joins_without_opening_readers() {
        let opened = Arc::new(AtomicU64::new(0));
        let workers = StatePrefetchWorkers::start_with({
            let opened = opened.clone();
            move || {
                opened.fetch_add(1, Ordering::Relaxed);
                Ok(TestReader { read: Arc::new(|_| Ok(())), drops: Arc::default() })
            }
        })
        .unwrap();
        drop(workers);
        assert_eq!(opened.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn dropping_active_workers_waits_for_readers_before_returning() {
        let gate = Arc::new((Mutex::new(false), Condvar::new()));
        let drops = Arc::new(AtomicU64::new(0));
        let (entered_tx, entered_rx) = mpsc::channel();
        let workers = StatePrefetchWorkers::start_with({
            let gate = gate.clone();
            let drops = drops.clone();
            move || {
                let gate = gate.clone();
                let entered_tx = entered_tx.clone();
                Ok(TestReader {
                    read: Arc::new(move |_| {
                        entered_tx.send(()).unwrap();
                        let mut released = gate.0.lock().unwrap();
                        while !*released {
                            released = gate.1.wait(released).unwrap();
                        }
                        Ok(())
                    }),
                    drops: drops.clone(),
                })
            }
        })
        .unwrap();
        workers.submit(1, vec![key(1)]);
        let entered = entered_rx.recv_timeout(Duration::from_secs(2));
        let (finished_tx, finished_rx) = mpsc::channel();
        let join = thread::spawn(move || {
            drop(workers);
            finished_tx.send(()).unwrap();
        });
        let premature = finished_rx.recv_timeout(Duration::from_millis(30));
        // Release the simulated in-flight IO before any assertion, including failure paths.
        *gate.0.lock().unwrap() = true;
        gate.1.notify_all();
        let finished = finished_rx.recv_timeout(Duration::from_secs(2));
        join.join().unwrap();
        assert!(entered.is_ok());
        assert!(matches!(premature, Err(mpsc::RecvTimeoutError::Timeout)));
        assert!(finished.is_ok());
        assert_eq!(drops.load(Ordering::Relaxed), 1);
    }

    /// Measures worker overlap with controlled read latency, not real disk throughput.
    #[test]
    #[ignore = "synthetic IO-overlap microbenchmark; run explicitly with --ignored --nocapture"]
    fn benchmark_overlapping_read_latency() {
        const READS: u64 = 128;
        let read: Arc<dyn Fn(Key) -> ProviderResult<()> + Send + Sync> = Arc::new(|_| {
            thread::sleep(Duration::from_millis(2));
            Ok(())
        });
        let serial_start = Instant::now();
        for index in 0..READS {
            read(key(index)).unwrap();
        }
        let serial = serial_start.elapsed();
        for count in [2, 8] {
            let read = read.clone();
            let workers = StatePrefetchWorkers::start_with_workers(
                move || Ok(TestReader { read: read.clone(), drops: Arc::default() }),
                count,
            )
            .unwrap();
            let parallel_start = Instant::now();
            workers.submit(1, (0..READS).map(key).collect());
            let deadline = Instant::now() + Duration::from_secs(10);
            while workers.shared.warmed.load(Ordering::Relaxed) < READS && Instant::now() < deadline
            {
                thread::sleep(Duration::from_millis(1));
            }
            let completed = workers.shared.warmed.load(Ordering::Relaxed);
            drop(workers);
            let parallel = parallel_start.elapsed();
            assert_eq!(completed, READS);
            eprintln!("synthetic {READS} reads: serial={serial:?}, workers={count}, parallel={parallel:?}");
        }
        // No timing-ratio assertion: scheduler noise is not a correctness failure.
    }

    #[test]
    fn stale_read_snapshot_cannot_replace_uncommitted_execution_state() {
        verify_snapshot_isolation(false);
    }

    #[test]
    fn hashed_state_snapshot_cannot_replace_uncommitted_execution_state() {
        verify_snapshot_isolation(true);
    }

    fn verify_snapshot_isolation(hashed: bool) {
        let factory = create_test_provider_factory();
        factory.set_storage_settings_cache(if hashed {
            StorageSettings::v2()
        } else {
            StorageSettings::v1()
        });
        let address = Address::with_last_byte(1);
        let slot = B256::with_last_byte(2);
        let initial = Account { balance: U256::from(1), ..Default::default() };
        let changed = Account { balance: U256::from(2), ..Default::default() };
        let provider = factory.provider_rw().unwrap();
        if hashed {
            provider.tx_ref().put::<tables::HashedAccounts>(keccak256(address), initial).unwrap();
            provider
                .tx_ref()
                .put::<tables::HashedStorages>(
                    keccak256(address),
                    StorageEntry { key: keccak256(slot), value: U256::from(1) },
                )
                .unwrap();
        } else {
            provider.tx_ref().put::<tables::PlainAccountState>(address, initial).unwrap();
            provider
                .tx_ref()
                .put::<tables::PlainStorageState>(
                    address,
                    StorageEntry { key: slot, value: U256::from(1) },
                )
                .unwrap();
        }
        provider.commit().unwrap();

        let provider = factory.provider_rw().unwrap();
        if hashed {
            provider.tx_ref().put::<tables::HashedAccounts>(keccak256(address), changed).unwrap();
            provider.tx_ref().delete::<tables::HashedStorages>(keccak256(address), None).unwrap();
            provider
                .tx_ref()
                .put::<tables::HashedStorages>(
                    keccak256(address),
                    StorageEntry { key: keccak256(slot), value: U256::from(2) },
                )
                .unwrap();
        } else {
            provider.tx_ref().put::<tables::PlainAccountState>(address, changed).unwrap();
            provider.tx_ref().delete::<tables::PlainStorageState>(address, None).unwrap();
            provider
                .tx_ref()
                .put::<tables::PlainStorageState>(
                    address,
                    StorageEntry { key: slot, value: U256::from(2) },
                )
                .unwrap();
        }
        let workers = StatePrefetchWorkers::start_with({
            let factory = factory.clone();
            move || {
                let reader = factory.latest()?;
                assert_eq!(reader.basic_account(&address)?, Some(initial));
                assert_eq!(reader.storage(address, slot)?, Some(U256::from(1)));
                Ok(reader)
            }
        })
        .unwrap();
        workers.submit(1, vec![Key::Account(address), Key::Storage(address, slot)]);
        let deadline = Instant::now() + Duration::from_secs(3);
        while workers.shared.warmed.load(Ordering::Relaxed) < 2 && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(1));
        }
        let warmed = workers.shared.warmed.load(Ordering::Relaxed);
        drop(workers);
        assert_eq!(warmed, 2);
        let authoritative = LatestStateProviderRef::new(&*provider);
        assert_eq!(authoritative.basic_account(&address).unwrap(), Some(changed));
        assert_eq!(authoritative.storage(address, slot).unwrap(), Some(U256::from(2)));
        provider.commit().unwrap();
    }

    #[test]
    fn queue_prioritizes_near_blocks_and_promotes_duplicate_future_hints() {
        let shared = Arc::new(Shared::default());
        shared.generation.store(1, Ordering::Relaxed);
        let handle = StatePrefetchHandle(shared.clone());
        handle.submit(8, vec![key(1), key(2)]);
        handle.submit(1, vec![key(1), key(3)]);
        let mut q = shared.queue.lock().unwrap();
        let near = q.pop(&shared).unwrap();
        assert_eq!(near.generation, 1);
        assert_eq!(near.keys, vec![key(1)]);
        let next = q.pop(&shared).unwrap();
        assert_eq!(next.generation, 1);
        assert_eq!(next.keys, vec![key(3)]);
        let future = q.pop(&shared).unwrap();
        assert_eq!(future.generation, 8);
        assert_eq!(future.keys, vec![key(2)]);
        assert!(q.pop(&shared).is_none());
    }

    #[test]
    fn recent_warm_keys_are_deduplicated_but_expire_after_progress() {
        let shared = Arc::new(Shared::default());
        shared.generation.store(1, Ordering::Relaxed);
        let handle = StatePrefetchHandle(shared.clone());
        handle.submit(1, vec![key(1), key(1)]);
        let job = shared.queue.lock().unwrap().pop(&shared).unwrap();
        let drops = Arc::new(AtomicU64::new(0));
        warm_job(&job, &shared, &|| {
            Ok(TestReader { read: Arc::new(|_| Ok(())), drops: drops.clone() })
        });
        handle.submit(2, vec![key(1)]);
        assert!(shared.queue.lock().unwrap().pop(&shared).is_none());
        assert_eq!(shared.deduplicated.load(Ordering::Relaxed), 2);
        shared.generation.store(20, Ordering::Relaxed);
        handle.submit(20, vec![key(1)]);
        assert_eq!(shared.queue.lock().unwrap().pop(&shared).unwrap().keys, vec![key(1)]);
    }

    #[test]
    fn execution_submission_does_not_wait_for_a_busy_queue_lock() {
        let shared = Arc::new(Shared::default());
        let handle = StatePrefetchHandle(shared.clone());
        let held = shared.queue.lock().unwrap();
        // Returning here while the lock remains held proves try_lock is nonblocking.
        handle.submit(1, vec![key(1)]);
        assert_eq!(shared.skipped.load(Ordering::Relaxed), 1);
        drop(held);
    }

    #[test]
    fn saturated_future_queue_yields_space_to_the_current_block() {
        let shared = Arc::new(Shared::default());
        shared.generation.store(1, Ordering::Relaxed);
        let handle = StatePrefetchHandle(shared.clone());
        handle.submit(8, (0..max_queued_keys() as u64).map(key).collect());
        assert_eq!(shared.queue.lock().unwrap().queued_keys, max_queued_keys());
        handle.submit(1, vec![key(u64::MAX)]);
        let mut queue = shared.queue.lock().unwrap();
        assert!(queue.queued_keys <= max_queued_keys());
        let first = queue.pop(&shared).unwrap();
        assert_eq!(first.generation, 1);
        assert_eq!(first.keys, vec![key(u64::MAX)]);
    }

    #[test]
    fn idle_worker_steals_remaining_jobs_while_another_read_is_stalled() {
        let gate = Arc::new((Mutex::new(false), Condvar::new()));
        let completed = Arc::new(AtomicU64::new(0));
        let workers = StatePrefetchWorkers::start_with_workers(
            {
                let gate = gate.clone();
                let completed = completed.clone();
                move || {
                    let gate = gate.clone();
                    let completed = completed.clone();
                    Ok(TestReader {
                        drops: Arc::default(),
                        read: Arc::new(move |k| {
                            if k == key(0) {
                                let mut released = gate.0.lock().unwrap();
                                while !*released {
                                    released = gate.1.wait(released).unwrap();
                                }
                            }
                            completed.fetch_add(1, Ordering::Relaxed);
                            Ok(())
                        }),
                    })
                }
            },
            2,
        )
        .unwrap();
        workers.submit(1, (0..16).map(key).collect());
        let deadline = Instant::now() + Duration::from_secs(2);
        while completed.load(Ordering::Relaxed) < 14 && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(1));
        }
        let before_release = completed.load(Ordering::Relaxed);
        *gate.0.lock().unwrap() = true;
        gate.1.notify_all();
        let deadline = Instant::now() + Duration::from_secs(2);
        while completed.load(Ordering::Relaxed) < 16 && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(1));
        }
        let total = completed.load(Ordering::Relaxed);
        drop(workers);
        assert_eq!(before_release, 14);
        assert_eq!(total, 16);
    }

    #[test]
    fn block_requests_extracts_beneficiary_primary_and_filtered_calldata_hints() {
        use alloy_consensus::{Signed, TxEip1559};
        use alloy_primitives::{Bytes, Signature, TxKind};
        use reth_ethereum_primitives::{Block as EthBlock, BlockBody, TransactionSigned};

        // Empty block with zero beneficiary must produce zero prefetch keys.
        let empty = RecoveredBlock::new_unhashed(EthBlock::default(), Vec::new());
        assert!(block_requests(&empty).is_empty());

        let beneficiary = Address::repeat_byte(0xBB);
        let sender = Address::repeat_byte(0x11);
        let token = Address::repeat_byte(0x22);
        let recipient = Address::from([
            0xde, 0xad, 0xbe, 0xef, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1,
        ]);

        // ABI calldata: selector + recipient address + amount (1e18 < 2^128) + offset (0x40) + random hash.
        let mut input = vec![0xa9, 0x05, 0x9c, 0xbb];
        let mut word_addr = [0u8; 32];
        word_addr[12..].copy_from_slice(recipient.as_slice());
        input.extend_from_slice(&word_addr);
        input.extend_from_slice(&U256::from(1_000_000_000_000_000_000u128).to_be_bytes::<32>());
        input.extend_from_slice(&U256::from(0x40u64).to_be_bytes::<32>());
        input.extend_from_slice(&[0xffu8; 32]);

        let tx = TransactionSigned::Eip1559(Signed::new_unhashed(
            TxEip1559 {
                to: TxKind::Call(token),
                input: Bytes::from(input),
                ..Default::default()
            },
            Signature::test_signature(),
        ));
        let mut block = EthBlock {
            body: BlockBody { transactions: vec![tx], ..Default::default() },
            ..Default::default()
        };
        block.header.beneficiary = beneficiary;
        let recovered = RecoveredBlock::new_unhashed(block, vec![sender]);

        let requests = block_requests(&recovered);
        assert_eq!(
            requests,
            vec![
                Key::Account(beneficiary),
                Key::Account(sender),
                Key::Account(token),
                Key::Account(recipient),
            ]
        );
    }

    #[test]
    fn chunk_fanout_scales_with_configured_worker_count() {
        let shared = Arc::new(Shared::default());
        shared.generation.store(1, Ordering::Relaxed);
        shared.workers.store(16, Ordering::Relaxed);
        let handle = StatePrefetchHandle(shared.clone());
        handle.submit(1, (0..256u64).map(key).collect());
        let queue = shared.queue.lock().unwrap();
        let jobs = queue.jobs.get(&1).unwrap();
        assert_eq!(jobs.len(), 16);
    }
}
