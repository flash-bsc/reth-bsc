//! Utils for `stages`.
use alloy_primitives::{
    map::{AddressMap, HashMap as FastHashMap},
    Address, BlockNumber, TxNumber, B256,
};
use rayon::prelude::*;
use reth_config::config::EtlConfig;
use reth_db::static_file::{AccountChangesetMask, StorageChangesetMask};
use reth_db_api::{
    cursor::{DbCursorRO, DbCursorRW},
    models::{
        sharded_key::NUM_OF_INDICES_IN_SHARD, storage_sharded_key::StorageShardedKey,
        AddressStorageKey, ShardedKey,
    },
    table::{Decode, Decompress, Table},
    transaction::DbTx,
    BlockNumberList,
};
use reth_etl::Collector;
use reth_primitives_traits::NodePrimitives;
use reth_provider::{
    providers::StaticFileProvider, to_range, BlockReader, DBProvider, EitherWriter, ProviderError,
    StaticFileProviderFactory,
};
use reth_stages_api::StageError;
use reth_static_file_types::StaticFileSegment;
use reth_storage_api::{ChangeSetReader, StorageChangeSetReader};
use std::{hash::Hash, ops::RangeBounds};
use tracing::info;

/// Number of blocks before pushing indices from cache to [`Collector`]
const DEFAULT_CACHE_THRESHOLD: u64 = 100_000;

/// Minimum block span before engaging parallel static-file changeset collection.
const COLLECT_HISTORY_PARALLEL_MIN_BLOCKS: u64 = 256;
/// Block chunk size per Rayon worker when collecting storage history indices from static files.
const COLLECT_STORAGE_CHUNK_BLOCKS: u64 = 2_500;
/// Block chunk size per Rayon worker when collecting account history indices from static files.
const COLLECT_ACCOUNT_CHUNK_BLOCKS: u64 = 4_096;
/// Maximum parallel chunks collected in one wave (bounds peak RAM & concurrent static-file cursors).
const COLLECT_HISTORY_MAX_CHUNKS_PER_WAVE: usize = 16;

/// Number of distinct keys to prefetch/prepare history shards for in one bounded parallel `RocksDB` wave.
const HISTORY_LOAD_PREFETCH_BATCH_KEYS: usize = 3_072;
/// Cap buffered block numbers across a pending prefetch batch (~4 MiB of `u64`s) to bound RAM.
const HISTORY_LOAD_PREFETCH_MAX_INDICES: usize = 524_288;

/// Collects all history (`H`) indices for a range of changesets (`CS`) and stores them in a
/// [`Collector`].
///
/// ## Process
/// The function utilizes a `HashMap` cache with a structure of `PartialKey` (`P`) (Address or
/// Address.StorageKey) to `BlockNumberList`. When the cache exceeds its capacity, its contents are
/// moved to a [`Collector`]. Here, each entry's key is a concatenation of `PartialKey` and the
/// highest block number in its list.
///
/// ## Example
/// 1. Initial Cache State: `{ Address1: [1,2,3], ... }`
/// 2. Cache is flushed to the `Collector`.
/// 3. Updated Cache State: `{ Address1: [100,300], ... }`
/// 4. Cache is flushed again.
///
/// As a result, the `Collector` will contain entries such as `(Address1.3, [1,2,3])` and
/// `(Address1.300, [100,300])`. The entries may be stored across one or more files.
pub(crate) fn collect_history_indices<Provider, CS, H, P>(
    provider: &Provider,
    range: impl RangeBounds<CS::Key>,
    sharded_key_factory: impl Fn(P, BlockNumber) -> H::Key,
    partial_key_factory: impl Fn((CS::Key, CS::Value)) -> (u64, P),
    etl_config: &EtlConfig,
) -> Result<Collector<H::Key, H::Value>, StageError>
where
    Provider: DBProvider,
    CS: Table,
    H: Table<Value = BlockNumberList>,
    P: Copy + Eq + Hash,
{
    let mut changeset_cursor = provider.tx_ref().cursor_read::<CS>()?;

    let mut collector = Collector::new(etl_config.file_size, etl_config.dir.clone());
    let mut cache: FastHashMap<P, Vec<u64>> = FastHashMap::default();

    let mut collect = |cache: &mut FastHashMap<P, Vec<u64>>| {
        for (key, indices) in cache.drain() {
            let last = *indices.last().expect("qed");
            collector
                .insert(sharded_key_factory(key, last), BlockNumberList::new_pre_sorted(indices))?;
        }
        Ok::<(), StageError>(())
    };

    // observability
    let total_changesets = provider.tx_ref().entries::<CS>()?;
    let interval = (total_changesets / 1000).max(1);

    let mut flush_counter = 0;
    let mut current_block_number = u64::MAX;
    for (idx, entry) in changeset_cursor.walk_range(range)?.enumerate() {
        let (block_number, key) = partial_key_factory(entry?);
        cache.entry(key).or_default().push(block_number);

        if idx > 0 && idx.is_multiple_of(interval) && total_changesets > 1000 {
            info!(target: "sync::stages::index_history", progress = %format!("{:.4}%", (idx as f64 / total_changesets as f64) * 100.0), "Collecting indices");
        }

        // Make sure we only flush the cache every DEFAULT_CACHE_THRESHOLD blocks.
        if current_block_number != block_number {
            current_block_number = block_number;
            flush_counter += 1;
            if flush_counter > DEFAULT_CACHE_THRESHOLD {
                collect(&mut cache)?;
                flush_counter = 0;
            }
        }
    }
    collect(&mut cache)?;

    Ok(collector)
}

/// Partitions an inclusive block range `[start, end]` into contiguous ordered chunks.
fn split_inclusive_chunks(
    start: BlockNumber,
    end: BlockNumber,
    chunk_blocks: u64,
) -> Vec<(BlockNumber, BlockNumber)> {
    if start > end {
        return Vec::new();
    }
    let chunk_blocks = chunk_blocks.max(1);
    let mut chunks = Vec::new();
    let mut cur = start;
    while cur <= end {
        let chunk_end = cur.saturating_add(chunk_blocks - 1).min(end);
        chunks.push((cur, chunk_end));
        if chunk_end == u64::MAX {
            break;
        }
        cur = chunk_end + 1;
    }
    chunks
}

/// Clamps a half-open block range against existing static-file bounds for `segment`.
fn clamp_static_file_block_range<N: NodePrimitives>(
    static_file_provider: &StaticFileProvider<N>,
    segment: StaticFileSegment,
    range: std::ops::Range<BlockNumber>,
) -> Option<(BlockNumber, BlockNumber)> {
    if range.is_empty() {
        return None;
    }
    let sf_tip = static_file_provider.get_highest_static_file_block(segment)?;
    let end_incl = range.end.saturating_sub(1).min(sf_tip);
    let start_incl = static_file_provider
        .get_lowest_range(segment)
        .map_or(range.start, |lowest| range.start.max(lowest.start()));
    (start_incl <= end_incl).then_some((start_incl, end_incl))
}

/// Reads account changesets across an inclusive block chunk by reusing one `StaticFileCursor`
/// per jar boundary, then encodes each key's block list into `(ShardedKey, BlockNumberList)`.
fn collect_account_changeset_chunk<N: NodePrimitives>(
    static_file_provider: &StaticFileProvider<N>,
    chunk_start: BlockNumber,
    chunk_end: BlockNumber,
) -> Result<Vec<(ShardedKey<Address>, BlockNumberList)>, StageError> {
    let mut cache: AddressMap<Vec<u64>> = AddressMap::default();
    let mut block = chunk_start;
    while block <= chunk_end {
        let jar_provider = match static_file_provider.get_segment_provider_for_block(
            StaticFileSegment::AccountChangeSets,
            block,
            None,
        ) {
            Ok(p) => p,
            Err(ProviderError::MissingStaticFileBlock(_, _)) => {
                if block == chunk_end {
                    break;
                }
                block += 1;
                continue;
            }
            Err(err) => return Err(err.into()),
        };
        let jar_end = jar_provider
            .user_header()
            .block_range()
            .map(|r| r.end())
            .unwrap_or(block)
            .max(block)
            .min(chunk_end);
        let mut cursor = jar_provider.cursor()?;
        for b in block..=jar_end {
            if let Some(offset) = jar_provider.read_changeset_offset(b)? {
                for i in offset.changeset_range() {
                    if let Some(change) = cursor.get_one::<AccountChangesetMask>(i.into())? {
                        cache.entry(change.address).or_default().push(b);
                    }
                }
            }
        }
        if jar_end == u64::MAX {
            break;
        }
        block = jar_end + 1;
    }

    let mut entries = Vec::with_capacity(cache.len());
    for (address, indices) in cache {
        let last = *indices.last().expect("indices is non-empty");
        entries.push((ShardedKey::new(address, last), BlockNumberList::new_pre_sorted(indices)));
    }
    Ok(entries)
}

/// Reads storage changesets across an inclusive block chunk by reusing one `StaticFileCursor`
/// per jar boundary, then encodes each key's block list into `(StorageShardedKey, BlockNumberList)`.
fn collect_storage_changeset_chunk<N: NodePrimitives>(
    static_file_provider: &StaticFileProvider<N>,
    chunk_start: BlockNumber,
    chunk_end: BlockNumber,
) -> Result<Vec<(StorageShardedKey, BlockNumberList)>, StageError> {
    let mut cache: FastHashMap<AddressStorageKey, Vec<u64>> = FastHashMap::default();
    let mut block = chunk_start;
    while block <= chunk_end {
        let jar_provider = match static_file_provider.get_segment_provider_for_block(
            StaticFileSegment::StorageChangeSets,
            block,
            None,
        ) {
            Ok(p) => p,
            Err(ProviderError::MissingStaticFileBlock(_, _)) => {
                if block == chunk_end {
                    break;
                }
                block += 1;
                continue;
            }
            Err(err) => return Err(err.into()),
        };
        let jar_end = jar_provider
            .user_header()
            .block_range()
            .map(|r| r.end())
            .unwrap_or(block)
            .max(block)
            .min(chunk_end);
        let mut cursor = jar_provider.cursor()?;
        for b in block..=jar_end {
            if let Some(offset) = jar_provider.read_changeset_offset(b)? {
                for i in offset.changeset_range() {
                    if let Some(change) = cursor.get_one::<StorageChangesetMask>(i.into())? {
                        cache
                            .entry(AddressStorageKey((change.address, change.key)))
                            .or_default()
                            .push(b);
                    }
                }
            }
        }
        if jar_end == u64::MAX {
            break;
        }
        block = jar_end + 1;
    }

    let mut entries = Vec::with_capacity(cache.len());
    for (key, indices) in cache {
        let last = *indices.last().expect("indices is non-empty");
        entries.push((
            StorageShardedKey::new(key.0 .0, key.0 .1, last),
            BlockNumberList::new_pre_sorted(indices),
        ));
    }
    Ok(entries)
}

/// Runs bounded parallel wave collection over contiguous static-file block chunks, overlapping
/// wave `N+1` collection with inserting wave `N` into the ETL [`Collector`].
fn collect_static_file_history_waves<N, K, F>(
    static_file_provider: StaticFileProvider<N>,
    start_block: BlockNumber,
    start_incl: BlockNumber,
    end_incl: BlockNumber,
    etl_config: &EtlConfig,
    chunk_blocks: u64,
    chunks_per_wave: usize,
    parallel_min_blocks: u64,
    collect_chunk: F,
) -> Result<Collector<K, BlockNumberList>, StageError>
where
    N: NodePrimitives,
    K: reth_db_api::table::Key + Send,
    F: Fn(&StaticFileProvider<N>, BlockNumber, BlockNumber) -> Result<Vec<(K, BlockNumberList)>, StageError>
        + Sync,
{
    let mut collector = Collector::new(etl_config.file_size, etl_config.dir.clone());
    let total_blocks = end_incl.saturating_sub(start_incl).saturating_add(1);

    if total_blocks < parallel_min_blocks {
        for (chunk_start, chunk_end) in split_inclusive_chunks(start_incl, end_incl, DEFAULT_CACHE_THRESHOLD) {
            for (k, v) in collect_chunk(&static_file_provider, chunk_start, chunk_end)? {
                collector.insert(k, v)?;
            }
        }
        return Ok(collector);
    }

    let chunks = split_inclusive_chunks(start_incl, end_incl, chunk_blocks);
    let waves: Vec<&[(BlockNumber, BlockNumber)]> =
        chunks.chunks(chunks_per_wave.max(1)).collect();
    if waves.is_empty() {
        return Ok(collector);
    }

    let run_wave = |wave: &[(BlockNumber, BlockNumber)]| -> Result<Vec<Vec<(K, BlockNumberList)>>, StageError> {
        let results: Vec<Result<Vec<(K, BlockNumberList)>, StageError>> = wave
            .par_iter()
            .map(|&(s, e)| collect_chunk(&static_file_provider, s, e))
            .collect();
        // Join all workers first and return the earliest error in block order.
        results.into_iter().collect()
    };

    let insert_wave = |collector: &mut Collector<K, BlockNumberList>,
                       wave_entries: Vec<Vec<(K, BlockNumberList)>>,
                       wave_end: BlockNumber,
                       log_progress: bool|
     -> Result<(), StageError> {
        for chunk_entries in wave_entries {
            for (k, v) in chunk_entries {
                collector.insert(k, v)?;
            }
        }
        if log_progress {
            info!(
                target: "sync::stages::index_history",
                processed_blocks = wave_end.saturating_sub(start_block) + 1,
                current_block = wave_end,
                "Collecting indices"
            );
        }
        Ok(())
    };

    let mut current_wave = run_wave(waves[0])?;
    let mut current_wave_end = waves[0].last().expect("wave non-empty").1;

    for next_wave_ranges in &waves[1..] {
        let next_wave_end = next_wave_ranges.last().expect("wave non-empty").1;
        let to_insert = std::mem::take(&mut current_wave);
        let (insert_res, next_res) = std::thread::scope(|scope| {
            let next_job = scope.spawn(|| run_wave(next_wave_ranges));
            let insert_res = insert_wave(&mut collector, to_insert, current_wave_end, true);
            let next_res = next_job.join().expect("history collection wave thread panicked");
            (insert_res, next_res)
        });
        insert_res?;
        current_wave = next_res?;
        current_wave_end = next_wave_end;
    }

    insert_wave(&mut collector, current_wave, current_wave_end, waves.len() > 1)?;
    Ok(collector)
}

/// Collects account history indices using a provider that implements `ChangeSetReader`.
pub(crate) fn collect_account_history_indices<Provider>(
    provider: &Provider,
    range: impl RangeBounds<BlockNumber>,
    etl_config: &EtlConfig,
) -> Result<Collector<ShardedKey<Address>, BlockNumberList>, StageError>
where
    Provider: DBProvider + ChangeSetReader + StaticFileProviderFactory,
{
    collect_account_history_indices_with_params(
        provider,
        range,
        etl_config,
        COLLECT_ACCOUNT_CHUNK_BLOCKS,
        COLLECT_HISTORY_MAX_CHUNKS_PER_WAVE,
        COLLECT_HISTORY_PARALLEL_MIN_BLOCKS,
    )
}

fn collect_account_history_indices_with_params<Provider>(
    provider: &Provider,
    range: impl RangeBounds<BlockNumber>,
    etl_config: &EtlConfig,
    chunk_blocks: u64,
    chunks_per_wave: usize,
    parallel_min_blocks: u64,
) -> Result<Collector<ShardedKey<Address>, BlockNumberList>, StageError>
where
    Provider: DBProvider + ChangeSetReader + StaticFileProviderFactory,
{
    let range = to_range(range);
    let start_block = range.start;
    let static_file_provider = provider.static_file_provider();
    let Some((start_incl, end_incl)) = clamp_static_file_block_range(
        &static_file_provider,
        StaticFileSegment::AccountChangeSets,
        range,
    ) else {
        return Ok(Collector::new(etl_config.file_size, etl_config.dir.clone()));
    };

    collect_static_file_history_waves(
        static_file_provider,
        start_block,
        start_incl,
        end_incl,
        etl_config,
        chunk_blocks,
        chunks_per_wave,
        parallel_min_blocks,
        collect_account_changeset_chunk,
    )
}

/// Collects storage history indices using a provider that implements `StorageChangeSetReader`.
pub(crate) fn collect_storage_history_indices<Provider>(
    provider: &Provider,
    range: impl RangeBounds<BlockNumber>,
    etl_config: &EtlConfig,
) -> Result<Collector<StorageShardedKey, BlockNumberList>, StageError>
where
    Provider: DBProvider + StorageChangeSetReader + StaticFileProviderFactory,
{
    collect_storage_history_indices_with_params(
        provider,
        range,
        etl_config,
        COLLECT_STORAGE_CHUNK_BLOCKS,
        COLLECT_HISTORY_MAX_CHUNKS_PER_WAVE,
        COLLECT_HISTORY_PARALLEL_MIN_BLOCKS,
    )
}

fn collect_storage_history_indices_with_params<Provider>(
    provider: &Provider,
    range: impl RangeBounds<BlockNumber>,
    etl_config: &EtlConfig,
    chunk_blocks: u64,
    chunks_per_wave: usize,
    parallel_min_blocks: u64,
) -> Result<Collector<StorageShardedKey, BlockNumberList>, StageError>
where
    Provider: DBProvider + StorageChangeSetReader + StaticFileProviderFactory,
{
    let range = to_range(range);
    let start_block = range.start;
    let static_file_provider = provider.static_file_provider();
    let Some((start_incl, end_incl)) = clamp_static_file_block_range(
        &static_file_provider,
        StaticFileSegment::StorageChangeSets,
        range,
    ) else {
        return Ok(Collector::new(etl_config.file_size, etl_config.dir.clone()));
    };

    collect_static_file_history_waves(
        static_file_provider,
        start_block,
        start_incl,
        end_incl,
        etl_config,
        chunk_blocks,
        chunks_per_wave,
        parallel_min_blocks,
        collect_storage_changeset_chunk,
    )
}

/// Loads account history indices into the database via `EitherWriter`.
///
/// Works with [`EitherWriter`] to support both MDBX and `RocksDB` backends.
///
/// ## Process
/// Iterates over elements, grouping indices by their address. It flushes indices to disk
/// when reaching a shard's max length (`NUM_OF_INDICES_IN_SHARD`) or when the address changes,
/// ensuring the last previous address shard is stored.
///
/// Uses `Option<Address>` instead of `Address::default()` as the sentinel to avoid
/// incorrectly treating `Address::ZERO` as "no previous address".
/// Next decoded ETL batch produced for overlapped `RocksDB` shard preparation.
enum NextHistoryBatch<K> {
    /// Normal wave of distinct keys ready for parallel `RocksDB` prepare.
    Wave { pending: Vec<(K, Vec<u64>)>, eof: bool },
    /// Giant single key (`> max_indices`): flush `earlier_pending` first, then stream this key.
    GiantKey { earlier_pending: Vec<(K, Vec<u64>)>, key: K, initial_list: Vec<u64> },
}

/// Incremental ETL iterator reader that groups entries by key into bounded waves.
struct HistoryEtlReader<'a, K, F> {
    iter: reth_etl::EtlIter<'a>,
    total_entries: usize,
    interval: usize,
    index: usize,
    current_key: Option<K>,
    current_list: Vec<u64>,
    eof: bool,
    decode_key: F,
}

impl<'a, K, F> HistoryEtlReader<'a, K, F>
where
    K: Copy + Eq,
    F: Fn(Vec<u8>) -> Result<K, StageError>,
{
    fn new(iter: reth_etl::EtlIter<'a>, total_entries: usize, decode_key: F) -> Self {
        Self {
            iter,
            total_entries,
            interval: (total_entries / 10).max(1),
            index: 0,
            current_key: None,
            current_list: Vec::new(),
            eof: false,
            decode_key,
        }
    }

    fn next_decoded(&mut self) -> Result<Option<(K, BlockNumberList)>, StageError> {
        let Some(element) = self.iter.next() else {
            self.eof = true;
            return Ok(None);
        };
        let (k, v) = element?;
        let key = (self.decode_key)(k)?;
        let new_list = BlockNumberList::decompress_owned(v)?;
        let idx = self.index;
        self.index += 1;
        if idx > 0 && idx.is_multiple_of(self.interval) && self.total_entries > 10 {
            info!(target: "sync::stages::index_history", progress = %format!("{:.2}%", (idx as f64 / self.total_entries as f64) * 100.0), "Writing indices");
        }
        Ok(Some((key, new_list)))
    }

    fn read_next_wave(
        &mut self,
        batch_keys: usize,
        max_indices: usize,
    ) -> Result<NextHistoryBatch<K>, StageError> {
        let mut pending = Vec::<(K, Vec<u64>)>::with_capacity(batch_keys);
        let mut pending_indices: usize = 0;

        if self.current_list.len() > max_indices {
            let key = self.current_key.take().expect("key present when list non-empty");
            let initial_list = std::mem::take(&mut self.current_list);
            return Ok(NextHistoryBatch::GiantKey { earlier_pending: pending, key, initial_list });
        }

        if self.eof {
            if let Some(key) = self.current_key.take() {
                pending.push((key, std::mem::take(&mut self.current_list)));
            }
            return Ok(NextHistoryBatch::Wave { pending, eof: true });
        }

        while let Some((key, new_list)) = self.next_decoded()? {
            if self.current_key != Some(key) {
                if let Some(prev_key) = self.current_key.take() {
                    let list = std::mem::take(&mut self.current_list);
                    pending_indices += list.len();
                    pending.push((prev_key, list));
                    self.current_key = Some(key);
                    self.current_list.extend(new_list.iter());
                    if pending.len() >= batch_keys || pending_indices >= max_indices {
                        return Ok(NextHistoryBatch::Wave { pending, eof: false });
                    }
                    if self.current_list.len() > max_indices {
                        let giant_key = self.current_key.take().expect("just set");
                        let initial_list = std::mem::take(&mut self.current_list);
                        return Ok(NextHistoryBatch::GiantKey {
                            earlier_pending: pending,
                            key: giant_key,
                            initial_list,
                        });
                    }
                    continue;
                }
                self.current_key = Some(key);
                self.current_list.clear();
            }

            self.current_list.extend(new_list.iter());
            if self.current_list.len() > max_indices {
                let giant_key = self.current_key.take().expect("just set");
                let initial_list = std::mem::take(&mut self.current_list);
                return Ok(NextHistoryBatch::GiantKey {
                    earlier_pending: pending,
                    key: giant_key,
                    initial_list,
                });
            }
        }

        if let Some(key) = self.current_key.take() {
            pending.push((key, std::mem::take(&mut self.current_list)));
        }
        Ok(NextHistoryBatch::Wave { pending, eof: true })
    }
}

pub(crate) fn load_account_history<N, CURSOR>(
    collector: Collector<ShardedKey<Address>, BlockNumberList>,
    append_only: bool,
    writer: &mut EitherWriter<'_, CURSOR, N>,
) -> Result<(), StageError>
where
    N: NodePrimitives,
    CURSOR: DbCursorRW<reth_db_api::tables::AccountsHistory>
        + DbCursorRO<reth_db_api::tables::AccountsHistory>,
{
    if writer.is_rocksdb() {
        return load_account_history_rocksdb_batched(
            collector,
            append_only,
            writer,
            HISTORY_LOAD_PREFETCH_BATCH_KEYS,
            HISTORY_LOAD_PREFETCH_MAX_INDICES,
        );
    }
    load_account_history_serial(collector, append_only, writer)
}

fn load_account_history_rocksdb_batched<N, CURSOR>(
    mut collector: Collector<ShardedKey<Address>, BlockNumberList>,
    append_only: bool,
    writer: &mut EitherWriter<'_, CURSOR, N>,
    batch_keys: usize,
    max_indices: usize,
) -> Result<(), StageError>
where
    N: NodePrimitives,
    CURSOR: DbCursorRW<reth_db_api::tables::AccountsHistory>
        + DbCursorRO<reth_db_api::tables::AccountsHistory>,
{
    let rocksdb_provider = writer.rocksdb_provider().expect("rocksdb writer").clone();
    let total_entries = collector.len();
    let mut reader = HistoryEtlReader::new(collector.iter()?, total_entries, |k| {
        Ok(ShardedKey::<Address>::decode_owned(k)?.key)
    });

    let mut next_batch = reader.read_next_wave(batch_keys, max_indices)?;
    loop {
        match next_batch {
            NextHistoryBatch::Wave { pending, eof } => {
                if pending.is_empty() {
                    break;
                }
                if eof {
                    let puts =
                        rocksdb_provider.prepare_account_history_puts(&pending, append_only)?;
                    writer.put_raw_account_history_entries(puts)?;
                    break;
                }
                // Overlap pure read-only RocksDB shard prepare for wave N with decoding wave N+1
                // from ETL. Writes to `writer` happen strictly after the worker joins so reads
                // never race with `maybe_auto_commit`.
                let (prepare_res, next_res) = std::thread::scope(|scope| {
                    let prep = scope.spawn(|| {
                        rocksdb_provider.prepare_account_history_puts(&pending, append_only)
                    });
                    let next_res = reader.read_next_wave(batch_keys, max_indices);
                    let prepare_res =
                        prep.join().expect("account history prepare thread panicked");
                    (prepare_res, next_res)
                });
                let puts = prepare_res?;
                writer.put_raw_account_history_entries(puts)?;
                next_batch = next_res?;
            }
            NextHistoryBatch::GiantKey { earlier_pending, key: address, mut initial_list } => {
                if !earlier_pending.is_empty() {
                    let puts = rocksdb_provider
                        .prepare_account_history_puts(&earlier_pending, append_only)?;
                    writer.put_raw_account_history_entries(puts)?;
                }
                if !append_only &&
                    let Some(last_shard) = writer.get_last_account_history_shard(address)?
                {
                    let mut merged =
                        Vec::with_capacity(last_shard.len() as usize + initial_list.len());
                    merged.extend(last_shard.iter());
                    merged.extend(initial_list.drain(..));
                    initial_list = merged;
                }
                flush_account_history_shards_partial(address, &mut initial_list, append_only, writer)?;

                let mut hit_eof = true;
                while let Some((next_addr, new_list)) = reader.next_decoded()? {
                    if next_addr == address {
                        initial_list.extend(new_list.iter());
                        flush_account_history_shards_partial(
                            address,
                            &mut initial_list,
                            append_only,
                            writer,
                        )?;
                    } else {
                        flush_account_history_shards(
                            address,
                            &mut initial_list,
                            append_only,
                            writer,
                        )?;
                        reader.current_key = Some(next_addr);
                        reader.current_list.clear();
                        reader.current_list.extend(new_list.iter());
                        hit_eof = false;
                        break;
                    }
                }
                if hit_eof {
                    flush_account_history_shards(
                        address,
                        &mut initial_list,
                        append_only,
                        writer,
                    )?;
                    break;
                }
                next_batch = reader.read_next_wave(batch_keys, max_indices)?;
            }
        }
    }

    Ok(())
}

fn load_account_history_serial<N, CURSOR>(
    mut collector: Collector<ShardedKey<Address>, BlockNumberList>,
    append_only: bool,
    writer: &mut EitherWriter<'_, CURSOR, N>,
) -> Result<(), StageError>
where
    N: NodePrimitives,
    CURSOR: DbCursorRW<reth_db_api::tables::AccountsHistory>
        + DbCursorRO<reth_db_api::tables::AccountsHistory>,
{
    let mut current_address: Option<Address> = None;
    // Accumulator for block numbers where the current address changed.
    let mut current_list = Vec::<u64>::new();

    let total_entries = collector.len();
    let interval = (total_entries / 10).max(1);

    for (index, element) in collector.iter()?.enumerate() {
        let (k, v) = element?;
        let sharded_key = ShardedKey::<Address>::decode_owned(k)?;
        let new_list = BlockNumberList::decompress_owned(v)?;

        if index > 0 && index.is_multiple_of(interval) && total_entries > 10 {
            info!(target: "sync::stages::index_history", progress = %format!("{:.2}%", (index as f64 / total_entries as f64) * 100.0), "Writing indices");
        }

        let address = sharded_key.key;

        // When address changes, flush the previous address's shards and start fresh.
        if current_address != Some(address) {
            // Flush all remaining shards for the previous address (uses u64::MAX for last shard).
            if let Some(prev_addr) = current_address {
                flush_account_history_shards(prev_addr, &mut current_list, append_only, writer)?;
            }

            current_address = Some(address);
            current_list.clear();

            // On incremental sync, merge with the existing last shard from the database.
            // The last shard is stored with key (address, u64::MAX) so we can find it.
            if !append_only &&
                let Some(last_shard) = writer.get_last_account_history_shard(address)?
            {
                current_list.extend(last_shard.iter());
            }
        }

        // Append new block numbers to the accumulator.
        current_list.extend(new_list.iter());

        // Flush complete shards, keeping the last (partial) shard buffered.
        flush_account_history_shards_partial(address, &mut current_list, append_only, writer)?;
    }

    // Flush the final address's remaining shard.
    if let Some(addr) = current_address {
        flush_account_history_shards(addr, &mut current_list, append_only, writer)?;
    }

    Ok(())
}

/// Flushes complete shards for account history, keeping the trailing partial shard buffered.
///
/// Only flushes when we have more than one shard's worth of data, keeping the last
/// (possibly partial) shard for continued accumulation. This avoids writing a shard
/// that may need to be updated when more indices arrive.
fn flush_account_history_shards_partial<N, CURSOR>(
    address: Address,
    list: &mut Vec<u64>,
    append_only: bool,
    writer: &mut EitherWriter<'_, CURSOR, N>,
) -> Result<(), StageError>
where
    N: NodePrimitives,
    CURSOR: DbCursorRW<reth_db_api::tables::AccountsHistory>
        + DbCursorRO<reth_db_api::tables::AccountsHistory>,
{
    // Nothing to flush if we haven't filled a complete shard yet.
    if list.len() <= NUM_OF_INDICES_IN_SHARD {
        return Ok(());
    }

    let num_full_shards = list.len() / NUM_OF_INDICES_IN_SHARD;

    // Always keep at least one shard buffered for continued accumulation.
    // If len is exact multiple of shard size, keep the last full shard.
    let shards_to_flush = if list.len().is_multiple_of(NUM_OF_INDICES_IN_SHARD) {
        num_full_shards - 1
    } else {
        num_full_shards
    };

    if shards_to_flush == 0 {
        return Ok(());
    }

    // Split: flush the first N shards, keep the remainder buffered.
    let flush_len = shards_to_flush * NUM_OF_INDICES_IN_SHARD;
    let remainder = list.split_off(flush_len);

    // Write each complete shard with its highest block number as the key.
    for chunk in list.chunks(NUM_OF_INDICES_IN_SHARD) {
        let highest = *chunk.last().expect("chunk is non-empty");
        let key = ShardedKey::new(address, highest);
        let value = BlockNumberList::new_pre_sorted(chunk.iter().copied());

        if append_only {
            writer.append_account_history(key, &value)?;
        } else {
            writer.upsert_account_history(key, &value)?;
        }
    }

    // Keep the remaining indices for the next iteration.
    *list = remainder;
    Ok(())
}

/// Flushes all remaining shards for account history, using `u64::MAX` for the last shard.
///
/// The `u64::MAX` key for the final shard is an invariant that allows `seek_exact(address,
/// u64::MAX)` to find the last shard during incremental sync for merging with new indices.
fn flush_account_history_shards<N, CURSOR>(
    address: Address,
    list: &mut Vec<u64>,
    append_only: bool,
    writer: &mut EitherWriter<'_, CURSOR, N>,
) -> Result<(), StageError>
where
    N: NodePrimitives,
    CURSOR: DbCursorRW<reth_db_api::tables::AccountsHistory>
        + DbCursorRO<reth_db_api::tables::AccountsHistory>,
{
    if list.is_empty() {
        return Ok(());
    }

    let num_chunks = list.len().div_ceil(NUM_OF_INDICES_IN_SHARD);

    for (i, chunk) in list.chunks(NUM_OF_INDICES_IN_SHARD).enumerate() {
        let is_last = i == num_chunks - 1;

        // Use u64::MAX for the final shard's key. This invariant allows incremental sync
        // to find the last shard via seek_exact(address, u64::MAX) for merging.
        let highest = if is_last { u64::MAX } else { *chunk.last().expect("chunk is non-empty") };

        let key = ShardedKey::new(address, highest);
        let value = BlockNumberList::new_pre_sorted(chunk.iter().copied());

        if append_only {
            writer.append_account_history(key, &value)?;
        } else {
            writer.upsert_account_history(key, &value)?;
        }
    }

    list.clear();
    Ok(())
}

/// Called when database is ahead of static files. Attempts to find the first block we are missing
/// transactions for.
pub(crate) fn missing_static_data_error<Provider>(
    last_tx_num: TxNumber,
    static_file_provider: &StaticFileProvider<Provider::Primitives>,
    provider: &Provider,
    segment: StaticFileSegment,
) -> Result<StageError, ProviderError>
where
    Provider: BlockReader + StaticFileProviderFactory,
{
    let mut last_block =
        static_file_provider.get_highest_static_file_block(segment).unwrap_or_default();

    // To be extra safe, we make sure that the last tx num matches the last block from its indices.
    // If not, get it.
    loop {
        if let Some(indices) = provider.block_body_indices(last_block)? &&
            indices.last_tx_num() <= last_tx_num
        {
            break
        }
        if last_block == 0 {
            break
        }
        last_block -= 1;
    }

    let missing_block = Box::new(provider.sealed_header(last_block + 1)?.unwrap_or_default());

    Ok(StageError::MissingStaticFileData {
        block: Box::new(missing_block.block_with_parent()),
        segment,
    })
}

/// Loads storage history indices into the database via `EitherWriter`.
///
/// Works with [`EitherWriter`] to support both MDBX and `RocksDB` backends.
///
/// ## Process
/// Iterates over elements, grouping indices by their (address, `storage_key`) pairs. It flushes
/// indices to disk when reaching a shard's max length (`NUM_OF_INDICES_IN_SHARD`) or when the
/// (address, `storage_key`) pair changes, ensuring the last previous shard is stored.
///
/// Uses `Option<(Address, B256)>` instead of default values as the sentinel to avoid
/// incorrectly treating `(Address::ZERO, B256::ZERO)` as "no previous key".
pub(crate) fn load_storage_history<N, CURSOR>(
    collector: Collector<StorageShardedKey, BlockNumberList>,
    append_only: bool,
    writer: &mut EitherWriter<'_, CURSOR, N>,
) -> Result<(), StageError>
where
    N: NodePrimitives,
    CURSOR: DbCursorRW<reth_db_api::tables::StoragesHistory>
        + DbCursorRO<reth_db_api::tables::StoragesHistory>,
{
    if writer.is_rocksdb() {
        return load_storage_history_rocksdb_batched(
            collector,
            append_only,
            writer,
            HISTORY_LOAD_PREFETCH_BATCH_KEYS,
            HISTORY_LOAD_PREFETCH_MAX_INDICES,
        );
    }
    load_storage_history_serial(collector, append_only, writer)
}

fn load_storage_history_rocksdb_batched<N, CURSOR>(
    mut collector: Collector<StorageShardedKey, BlockNumberList>,
    append_only: bool,
    writer: &mut EitherWriter<'_, CURSOR, N>,
    batch_keys: usize,
    max_indices: usize,
) -> Result<(), StageError>
where
    N: NodePrimitives,
    CURSOR: DbCursorRW<reth_db_api::tables::StoragesHistory>
        + DbCursorRO<reth_db_api::tables::StoragesHistory>,
{
    let rocksdb_provider = writer.rocksdb_provider().expect("rocksdb writer").clone();
    let total_entries = collector.len();
    let mut reader = HistoryEtlReader::new(collector.iter()?, total_entries, |k| {
        let sk = StorageShardedKey::decode_owned(k)?;
        Ok((sk.address, sk.sharded_key.key))
    });

    let mut next_batch = reader.read_next_wave(batch_keys, max_indices)?;
    loop {
        match next_batch {
            NextHistoryBatch::Wave { pending, eof } => {
                if pending.is_empty() {
                    break;
                }
                if eof {
                    let puts =
                        rocksdb_provider.prepare_storage_history_puts(&pending, append_only)?;
                    writer.put_raw_storage_history_entries(puts)?;
                    break;
                }
                // Overlap pure read-only RocksDB shard prepare for wave N with decoding wave N+1
                // from ETL. Writes to `writer` happen strictly after the worker joins so reads
                // never race with `maybe_auto_commit`.
                let (prepare_res, next_res) = std::thread::scope(|scope| {
                    let prep = scope.spawn(|| {
                        rocksdb_provider.prepare_storage_history_puts(&pending, append_only)
                    });
                    let next_res = reader.read_next_wave(batch_keys, max_indices);
                    let prepare_res =
                        prep.join().expect("storage history prepare thread panicked");
                    (prepare_res, next_res)
                });
                let puts = prepare_res?;
                writer.put_raw_storage_history_entries(puts)?;
                next_batch = next_res?;
            }
            NextHistoryBatch::GiantKey {
                earlier_pending,
                key: (addr, storage_key),
                mut initial_list,
            } => {
                if !earlier_pending.is_empty() {
                    let puts = rocksdb_provider
                        .prepare_storage_history_puts(&earlier_pending, append_only)?;
                    writer.put_raw_storage_history_entries(puts)?;
                }
                if !append_only &&
                    let Some(last_shard) =
                        writer.get_last_storage_history_shard(addr, storage_key)?
                {
                    let mut merged =
                        Vec::with_capacity(last_shard.len() as usize + initial_list.len());
                    merged.extend(last_shard.iter());
                    merged.extend(initial_list.drain(..));
                    initial_list = merged;
                }
                flush_storage_history_shards_partial(
                    addr,
                    storage_key,
                    &mut initial_list,
                    append_only,
                    writer,
                )?;

                let mut hit_eof = true;
                while let Some((next_key, new_list)) = reader.next_decoded()? {
                    if next_key == (addr, storage_key) {
                        initial_list.extend(new_list.iter());
                        flush_storage_history_shards_partial(
                            addr,
                            storage_key,
                            &mut initial_list,
                            append_only,
                            writer,
                        )?;
                    } else {
                        flush_storage_history_shards(
                            addr,
                            storage_key,
                            &mut initial_list,
                            append_only,
                            writer,
                        )?;
                        reader.current_key = Some(next_key);
                        reader.current_list.clear();
                        reader.current_list.extend(new_list.iter());
                        hit_eof = false;
                        break;
                    }
                }
                if hit_eof {
                    flush_storage_history_shards(
                        addr,
                        storage_key,
                        &mut initial_list,
                        append_only,
                        writer,
                    )?;
                    break;
                }
                next_batch = reader.read_next_wave(batch_keys, max_indices)?;
            }
        }
    }

    Ok(())
}

fn load_storage_history_serial<N, CURSOR>(
    mut collector: Collector<StorageShardedKey, BlockNumberList>,
    append_only: bool,
    writer: &mut EitherWriter<'_, CURSOR, N>,
) -> Result<(), StageError>
where
    N: NodePrimitives,
    CURSOR: DbCursorRW<reth_db_api::tables::StoragesHistory>
        + DbCursorRO<reth_db_api::tables::StoragesHistory>,
{
    let mut current_key: Option<(Address, B256)> = None;
    // Accumulator for block numbers where the current (address, storage_key) changed.
    let mut current_list = Vec::<u64>::new();

    let total_entries = collector.len();
    let interval = (total_entries / 10).max(1);

    for (index, element) in collector.iter()?.enumerate() {
        let (k, v) = element?;
        let sharded_key = StorageShardedKey::decode_owned(k)?;
        let new_list = BlockNumberList::decompress_owned(v)?;

        if index > 0 && index.is_multiple_of(interval) && total_entries > 10 {
            info!(target: "sync::stages::index_history", progress = %format!("{:.2}%", (index as f64 / total_entries as f64) * 100.0), "Writing indices");
        }

        let partial_key = (sharded_key.address, sharded_key.sharded_key.key);

        // When (address, storage_key) changes, flush the previous key's shards and start fresh.
        if current_key != Some(partial_key) {
            // Flush all remaining shards for the previous key (uses u64::MAX for last shard).
            if let Some((prev_addr, prev_storage_key)) = current_key {
                flush_storage_history_shards(
                    prev_addr,
                    prev_storage_key,
                    &mut current_list,
                    append_only,
                    writer,
                )?;
            }

            current_key = Some(partial_key);
            current_list.clear();

            // On incremental sync, merge with the existing last shard from the database.
            // The last shard is stored with key (address, storage_key, u64::MAX) so we can find it.
            if !append_only &&
                let Some(last_shard) =
                    writer.get_last_storage_history_shard(partial_key.0, partial_key.1)?
            {
                current_list.extend(last_shard.iter());
            }
        }

        // Append new block numbers to the accumulator.
        current_list.extend(new_list.iter());

        // Flush complete shards, keeping the last (partial) shard buffered.
        flush_storage_history_shards_partial(
            partial_key.0,
            partial_key.1,
            &mut current_list,
            append_only,
            writer,
        )?;
    }

    // Flush the final key's remaining shard.
    if let Some((addr, storage_key)) = current_key {
        flush_storage_history_shards(addr, storage_key, &mut current_list, append_only, writer)?;
    }

    Ok(())
}

/// Flushes complete shards for storage history, keeping the trailing partial shard buffered.
///
/// Only flushes when we have more than one shard's worth of data, keeping the last
/// (possibly partial) shard for continued accumulation. This avoids writing a shard
/// that may need to be updated when more indices arrive.
fn flush_storage_history_shards_partial<N, CURSOR>(
    address: Address,
    storage_key: B256,
    list: &mut Vec<u64>,
    append_only: bool,
    writer: &mut EitherWriter<'_, CURSOR, N>,
) -> Result<(), StageError>
where
    N: NodePrimitives,
    CURSOR: DbCursorRW<reth_db_api::tables::StoragesHistory>
        + DbCursorRO<reth_db_api::tables::StoragesHistory>,
{
    // Nothing to flush if we haven't filled a complete shard yet.
    if list.len() <= NUM_OF_INDICES_IN_SHARD {
        return Ok(());
    }

    let num_full_shards = list.len() / NUM_OF_INDICES_IN_SHARD;

    // Always keep at least one shard buffered for continued accumulation.
    // If len is exact multiple of shard size, keep the last full shard.
    let shards_to_flush = if list.len().is_multiple_of(NUM_OF_INDICES_IN_SHARD) {
        num_full_shards - 1
    } else {
        num_full_shards
    };

    if shards_to_flush == 0 {
        return Ok(());
    }

    // Split: flush the first N shards, keep the remainder buffered.
    let flush_len = shards_to_flush * NUM_OF_INDICES_IN_SHARD;
    let remainder = list.split_off(flush_len);

    // Write each complete shard with its highest block number as the key.
    for chunk in list.chunks(NUM_OF_INDICES_IN_SHARD) {
        let highest = *chunk.last().expect("chunk is non-empty");
        let key = StorageShardedKey::new(address, storage_key, highest);
        let value = BlockNumberList::new_pre_sorted(chunk.iter().copied());

        if append_only {
            writer.append_storage_history(key, &value)?;
        } else {
            writer.upsert_storage_history(key, &value)?;
        }
    }

    // Keep the remaining indices for the next iteration.
    *list = remainder;
    Ok(())
}

/// Flushes all remaining shards for storage history, using `u64::MAX` for the last shard.
///
/// The `u64::MAX` key for the final shard is an invariant that allows
/// `seek_exact(address, storage_key, u64::MAX)` to find the last shard during incremental
/// sync for merging with new indices.
fn flush_storage_history_shards<N, CURSOR>(
    address: Address,
    storage_key: B256,
    list: &mut Vec<u64>,
    append_only: bool,
    writer: &mut EitherWriter<'_, CURSOR, N>,
) -> Result<(), StageError>
where
    N: NodePrimitives,
    CURSOR: DbCursorRW<reth_db_api::tables::StoragesHistory>
        + DbCursorRO<reth_db_api::tables::StoragesHistory>,
{
    if list.is_empty() {
        return Ok(());
    }

    let num_chunks = list.len().div_ceil(NUM_OF_INDICES_IN_SHARD);

    for (i, chunk) in list.chunks(NUM_OF_INDICES_IN_SHARD).enumerate() {
        let is_last = i == num_chunks - 1;

        // Use u64::MAX for the final shard's key. This invariant allows incremental sync
        // to find the last shard via seek_exact(address, storage_key, u64::MAX) for merging.
        let highest = if is_last { u64::MAX } else { *chunk.last().expect("chunk is non-empty") };

        let key = StorageShardedKey::new(address, storage_key, highest);
        let value = BlockNumberList::new_pre_sorted(chunk.iter().copied());

        if append_only {
            writer.append_storage_history(key, &value)?;
        } else {
            writer.upsert_storage_history(key, &value)?;
        }
    }

    list.clear();
    Ok(())
}


#[cfg(test)]
mod tests {
    use super::*;
    use alloy_primitives::U256;
    use reth_db_api::{
        mock::CursorMock,
        tables,
    };
    use reth_ethereum_primitives::EthPrimitives;
    use reth_provider::providers::RocksDBBuilder;
    use tempfile::TempDir;

    fn test_addr(idx: u64) -> Address {
        let mut bytes = [0u8; 20];
        bytes[12..].copy_from_slice(&idx.to_be_bytes());
        Address::from(bytes)
    }

    fn dump_table<T: Table>(provider: &reth_provider::providers::RocksDBProvider) -> Vec<(T::Key, T::Value)> {
        provider
            .iter::<T>()
            .unwrap()
            .collect::<Result<Vec<_>, _>>()
            .unwrap()
    }

    #[test]
    fn batched_rocksdb_load_account_history_matches_serial_exact() {
        let dir_serial = TempDir::new().unwrap();
        let dir_batched = TempDir::new().unwrap();
        let db_serial = RocksDBBuilder::new(dir_serial.path()).with_default_tables().build().unwrap();
        let db_batched = RocksDBBuilder::new(dir_batched.path()).with_default_tables().build().unwrap();

        for db in [&db_serial, &db_batched] {
            let mut seed = db.batch();
            for idx in 0..160u64 {
                let addr = test_addr(idx);
                match idx % 5 {
                    0 => {}
                    1 => {
                        seed.put::<tables::AccountsHistory>(
                            ShardedKey::last(addr),
                            &BlockNumberList::empty(),
                        )
                        .unwrap();
                    }
                    2 => {
                        seed.put::<tables::AccountsHistory>(
                            ShardedKey::last(addr),
                            &BlockNumberList::new_pre_sorted(1..=1999u64),
                        )
                        .unwrap();
                    }
                    3 => {
                        seed.put::<tables::AccountsHistory>(
                            ShardedKey::last(addr),
                            &BlockNumberList::new_pre_sorted(1..=2000u64),
                        )
                        .unwrap();
                    }
                    _ => {
                        seed.put::<tables::AccountsHistory>(
                            ShardedKey::new(addr, 2000),
                            &BlockNumberList::new_pre_sorted(1..=2000u64),
                        )
                        .unwrap();
                        seed.put::<tables::AccountsHistory>(
                            ShardedKey::last(addr),
                            &BlockNumberList::new_pre_sorted(2001..=2500u64),
                        )
                        .unwrap();
                    }
                }
            }
            seed.commit().unwrap();
        }

        let build_collector = || {
            let mut collector = Collector::<ShardedKey<Address>, BlockNumberList>::new(1 << 20, None);
            for idx in 0..160u64 {
                let addr = test_addr(idx);
                if idx == 77 {
                    collector
                        .insert(
                            ShardedKey::new(addr, 10_000),
                            BlockNumberList::new_pre_sorted(5001..=10_000u64),
                        )
                        .unwrap();
                    collector
                        .insert(
                            ShardedKey::new(addr, 15_000),
                            BlockNumberList::new_pre_sorted(10_001..=15_000u64),
                        )
                        .unwrap();
                } else {
                    let base = 3000u64;
                    let len1 = match idx % 4 {
                        0 => 1u64,
                        1 => 2,
                        2 => 2000,
                        _ => 2001,
                    };
                    collector
                        .insert(
                            ShardedKey::new(addr, base + len1 - 1),
                            BlockNumberList::new_pre_sorted(base..(base + len1)),
                        )
                        .unwrap();
                    collector
                        .insert(
                            ShardedKey::new(addr, base + len1 + 49),
                            BlockNumberList::new_pre_sorted((base + len1)..(base + len1 + 50)),
                        )
                        .unwrap();
                }
            }
            collector
        };

        {
            let mut writer: EitherWriter<'_, CursorMock, EthPrimitives> =
                EitherWriter::RocksDB(db_serial.batch());
            load_account_history_serial(build_collector(), false, &mut writer).unwrap();
            db_serial.commit_batch(writer.into_raw_rocksdb_batch().unwrap()).unwrap();
        }
        {
            let mut writer: EitherWriter<'_, CursorMock, EthPrimitives> =
                EitherWriter::RocksDB(db_batched.batch());
            load_account_history_rocksdb_batched(build_collector(), false, &mut writer, 32, 4_000).unwrap();
            db_batched.commit_batch(writer.into_raw_rocksdb_batch().unwrap()).unwrap();
        }

        assert_eq!(
            dump_table::<tables::AccountsHistory>(&db_batched),
            dump_table::<tables::AccountsHistory>(&db_serial)
        );
    }

    #[test]
    fn batched_rocksdb_load_storage_history_matches_serial_exact() {
        let dir_serial = TempDir::new().unwrap();
        let dir_batched = TempDir::new().unwrap();
        let db_serial = RocksDBBuilder::new(dir_serial.path()).with_default_tables().build().unwrap();
        let db_batched = RocksDBBuilder::new(dir_batched.path()).with_default_tables().build().unwrap();

        for db in [&db_serial, &db_batched] {
            let mut seed = db.batch();
            for idx in 0..160u64 {
                let addr = test_addr(idx / 4);
                let slot = B256::from(U256::from(idx));
                match idx % 5 {
                    0 => {}
                    1 => {
                        seed.put::<tables::StoragesHistory>(
                            StorageShardedKey::last(addr, slot),
                            &BlockNumberList::empty(),
                        )
                        .unwrap();
                    }
                    2 => {
                        seed.put::<tables::StoragesHistory>(
                            StorageShardedKey::last(addr, slot),
                            &BlockNumberList::new_pre_sorted(1..=1999u64),
                        )
                        .unwrap();
                    }
                    3 => {
                        seed.put::<tables::StoragesHistory>(
                            StorageShardedKey::last(addr, slot),
                            &BlockNumberList::new_pre_sorted(1..=2000u64),
                        )
                        .unwrap();
                    }
                    _ => {
                        seed.put::<tables::StoragesHistory>(
                            StorageShardedKey::new(addr, slot, 2000),
                            &BlockNumberList::new_pre_sorted(1..=2000u64),
                        )
                        .unwrap();
                        seed.put::<tables::StoragesHistory>(
                            StorageShardedKey::last(addr, slot),
                            &BlockNumberList::new_pre_sorted(2001..=2500u64),
                        )
                        .unwrap();
                    }
                }
            }
            seed.commit().unwrap();
        }

        let build_collector = || {
            let mut collector = Collector::<StorageShardedKey, BlockNumberList>::new(1 << 20, None);
            for idx in 0..160u64 {
                let addr = test_addr(idx / 4);
                let slot = B256::from(U256::from(idx));
                if idx == 83 {
                    collector
                        .insert(
                            StorageShardedKey::new(addr, slot, 10_000),
                            BlockNumberList::new_pre_sorted(5001..=10_000u64),
                        )
                        .unwrap();
                    collector
                        .insert(
                            StorageShardedKey::new(addr, slot, 15_000),
                            BlockNumberList::new_pre_sorted(10_001..=15_000u64),
                        )
                        .unwrap();
                } else {
                    let base = 3000u64;
                    let len1 = match idx % 4 {
                        0 => 1u64,
                        1 => 2,
                        2 => 2000,
                        _ => 2001,
                    };
                    collector
                        .insert(
                            StorageShardedKey::new(addr, slot, base + len1 - 1),
                            BlockNumberList::new_pre_sorted(base..(base + len1)),
                        )
                        .unwrap();
                    collector
                        .insert(
                            StorageShardedKey::new(addr, slot, base + len1 + 49),
                            BlockNumberList::new_pre_sorted((base + len1)..(base + len1 + 50)),
                        )
                        .unwrap();
                }
            }
            collector
        };

        {
            let mut writer: EitherWriter<'_, CursorMock, EthPrimitives> =
                EitherWriter::RocksDB(db_serial.batch());
            load_storage_history_serial(build_collector(), false, &mut writer).unwrap();
            db_serial.commit_batch(writer.into_raw_rocksdb_batch().unwrap()).unwrap();
        }
        {
            let mut writer: EitherWriter<'_, CursorMock, EthPrimitives> =
                EitherWriter::RocksDB(db_batched.batch());
            load_storage_history_rocksdb_batched(build_collector(), false, &mut writer, 32, 4_000).unwrap();
            db_batched.commit_batch(writer.into_raw_rocksdb_batch().unwrap()).unwrap();
        }

        assert_eq!(
            dump_table::<tables::StoragesHistory>(&db_batched),
            dump_table::<tables::StoragesHistory>(&db_serial)
        );
    }

    #[test]
    fn batched_rocksdb_load_append_only_and_back_to_back_giants_match_serial_exact() {
        let dir_serial = TempDir::new().unwrap();
        let dir_batched = TempDir::new().unwrap();
        let db_serial = RocksDBBuilder::new(dir_serial.path()).with_default_tables().build().unwrap();
        let db_batched = RocksDBBuilder::new(dir_batched.path()).with_default_tables().build().unwrap();

        let build_acc_collector = || {
            let mut collector = Collector::<ShardedKey<Address>, BlockNumberList>::new(1 << 20, None);
            for idx in 0..90u64 {
                let addr = test_addr(idx);
                if matches!(idx, 0 | 1 | 44 | 45 | 89) {
                    // Back-to-back giant keys at start, middle, and end
                    collector
                        .insert(
                            ShardedKey::new(addr, 5_000),
                            BlockNumberList::new_pre_sorted(1..=5_000u64),
                        )
                        .unwrap();
                    collector
                        .insert(
                            ShardedKey::new(addr, 9_500),
                            BlockNumberList::new_pre_sorted(5_001..=9_500u64),
                        )
                        .unwrap();
                } else {
                    collector
                        .insert(
                            ShardedKey::new(addr, 200),
                            BlockNumberList::new_pre_sorted([10, 50, 200]),
                        )
                        .unwrap();
                }
            }
            collector
        };

        let build_sto_collector = || {
            let mut collector = Collector::<StorageShardedKey, BlockNumberList>::new(1 << 20, None);
            for idx in 0..90u64 {
                let addr = test_addr(idx / 3);
                let slot = B256::from(U256::from(idx));
                if matches!(idx, 0 | 1 | 44 | 45 | 89) {
                    collector
                        .insert(
                            StorageShardedKey::new(addr, slot, 5_000),
                            BlockNumberList::new_pre_sorted(1..=5_000u64),
                        )
                        .unwrap();
                    collector
                        .insert(
                            StorageShardedKey::new(addr, slot, 9_500),
                            BlockNumberList::new_pre_sorted(5_001..=9_500u64),
                        )
                        .unwrap();
                } else {
                    collector
                        .insert(
                            StorageShardedKey::new(addr, slot, 200),
                            BlockNumberList::new_pre_sorted([10, 50, 200]),
                        )
                        .unwrap();
                }
            }
            collector
        };

        {
            let mut w_s: EitherWriter<'_, CursorMock, EthPrimitives> =
                EitherWriter::RocksDB(db_serial.batch());
            load_account_history_serial(build_acc_collector(), true, &mut w_s).unwrap();
            db_serial.commit_batch(w_s.into_raw_rocksdb_batch().unwrap()).unwrap();

            let mut w_b: EitherWriter<'_, CursorMock, EthPrimitives> =
                EitherWriter::RocksDB(db_batched.batch());
            load_account_history_rocksdb_batched(build_acc_collector(), true, &mut w_b, 16, 4_000)
                .unwrap();
            db_batched.commit_batch(w_b.into_raw_rocksdb_batch().unwrap()).unwrap();
        }
        assert_eq!(
            db_batched.raw_iter::<tables::AccountsHistory>().unwrap().map(Result::unwrap).collect::<Vec<_>>(),
            db_serial.raw_iter::<tables::AccountsHistory>().unwrap().map(Result::unwrap).collect::<Vec<_>>()
        );

        {
            let mut w_s: EitherWriter<'_, CursorMock, EthPrimitives> =
                EitherWriter::RocksDB(db_serial.batch());
            load_storage_history_serial(build_sto_collector(), true, &mut w_s).unwrap();
            db_serial.commit_batch(w_s.into_raw_rocksdb_batch().unwrap()).unwrap();

            let mut w_b: EitherWriter<'_, CursorMock, EthPrimitives> =
                EitherWriter::RocksDB(db_batched.batch());
            load_storage_history_rocksdb_batched(build_sto_collector(), true, &mut w_b, 16, 4_000)
                .unwrap();
            db_batched.commit_batch(w_b.into_raw_rocksdb_batch().unwrap()).unwrap();
        }
        assert_eq!(
            db_batched.raw_iter::<tables::StoragesHistory>().unwrap().map(Result::unwrap).collect::<Vec<_>>(),
            db_serial.raw_iter::<tables::StoragesHistory>().unwrap().map(Result::unwrap).collect::<Vec<_>>()
        );
    }

    #[test]
    fn parallel_static_file_history_collection_matches_serial_exact() {
        use crate::test_utils::TestStageDB;
        use reth_db_api::models::{AccountBeforeTx, StorageBeforeTx, StorageSettings};
        use reth_provider::{providers::StaticFileWriter, DatabaseProviderFactory, StorageSettingsCache};

        let db = TestStageDB::default();
        db.factory.set_storage_settings_cache(StorageSettings::v2());
        let sf = db.factory.static_file_provider();
        let total_blocks = 260u64;

        {
            let mut acc_writer = sf.latest_writer(StaticFileSegment::AccountChangeSets).unwrap();
            let mut sto_writer = sf.latest_writer(StaticFileSegment::StorageChangeSets).unwrap();
            for block in 0..=total_blocks {
                if block % 9 == 0 {
                    acc_writer.append_account_changeset(Vec::new(), block).unwrap();
                    sto_writer.append_storage_changeset(Vec::new(), block).unwrap();
                    continue;
                }
                let a1 = test_addr(block % 17);
                let a2 = test_addr((block * 3 + 1) % 23);
                let mut accs = vec![AccountBeforeTx { address: a1, info: None }];
                if a2 != a1 {
                    accs.push(AccountBeforeTx { address: a2, info: None });
                }
                acc_writer.append_account_changeset(accs, block).unwrap();
                sto_writer
                    .append_storage_changeset(
                        vec![
                            StorageBeforeTx {
                                address: a1,
                                key: B256::from(U256::from(block % 11)),
                                value: U256::from(block),
                            },
                            StorageBeforeTx {
                                address: a2,
                                key: B256::from(U256::from((block * 7) % 13 + 100)),
                                value: U256::from(block + 1),
                            },
                        ],
                        block,
                    )
                    .unwrap();
            }
            acc_writer.commit().unwrap();
            sto_writer.commit().unwrap();
        }

        let provider = db.factory.database_provider_ro().unwrap();
        let etl_config = EtlConfig::default();

        // Compare serial (large parallel_min_blocks) vs multi-chunk multi-wave parallel collection
        // across full range + beyond sf_tip (missing blocks).
        let range = 0..=total_blocks + 10;
        let acc_serial_col = collect_account_history_indices_with_params(
            &provider,
            range.clone(),
            &etl_config,
            100_000,
            1,
            u64::MAX,
        )
        .unwrap();
        let acc_par_col = collect_account_history_indices_with_params(
            &provider,
            range.clone(),
            &etl_config,
            17,
            4,
            1,
        )
        .unwrap();

        let sto_serial_col = collect_storage_history_indices_with_params(
            &provider,
            range.clone(),
            &etl_config,
            100_000,
            1,
            u64::MAX,
        )
        .unwrap();
        let sto_par_col = collect_storage_history_indices_with_params(
            &provider,
            range,
            &etl_config,
            17,
            4,
            1,
        )
        .unwrap();

        let dir_serial = TempDir::new().unwrap();
        let dir_par = TempDir::new().unwrap();
        let rdb_serial = RocksDBBuilder::new(dir_serial.path()).with_default_tables().build().unwrap();
        let rdb_par = RocksDBBuilder::new(dir_par.path()).with_default_tables().build().unwrap();

        {
            let mut ws: EitherWriter<'_, CursorMock, EthPrimitives> =
                EitherWriter::RocksDB(rdb_serial.batch());
            load_account_history(acc_serial_col, true, &mut ws).unwrap();
            rdb_serial.commit_batch(ws.into_raw_rocksdb_batch().unwrap()).unwrap();

            let mut wp: EitherWriter<'_, CursorMock, EthPrimitives> =
                EitherWriter::RocksDB(rdb_par.batch());
            load_account_history(acc_par_col, true, &mut wp).unwrap();
            rdb_par.commit_batch(wp.into_raw_rocksdb_batch().unwrap()).unwrap();
        }
        assert_eq!(
            rdb_par.raw_iter::<tables::AccountsHistory>().unwrap().map(Result::unwrap).collect::<Vec<_>>(),
            rdb_serial.raw_iter::<tables::AccountsHistory>().unwrap().map(Result::unwrap).collect::<Vec<_>>()
        );

        {
            let mut ws: EitherWriter<'_, CursorMock, EthPrimitives> =
                EitherWriter::RocksDB(rdb_serial.batch());
            load_storage_history(sto_serial_col, true, &mut ws).unwrap();
            rdb_serial.commit_batch(ws.into_raw_rocksdb_batch().unwrap()).unwrap();

            let mut wp: EitherWriter<'_, CursorMock, EthPrimitives> =
                EitherWriter::RocksDB(rdb_par.batch());
            load_storage_history(sto_par_col, true, &mut wp).unwrap();
            rdb_par.commit_batch(wp.into_raw_rocksdb_batch().unwrap()).unwrap();
        }
        assert_eq!(
            rdb_par.raw_iter::<tables::StoragesHistory>().unwrap().map(Result::unwrap).collect::<Vec<_>>(),
            rdb_serial.raw_iter::<tables::StoragesHistory>().unwrap().map(Result::unwrap).collect::<Vec<_>>()
        );
    }
}
