//! Invariant checking for `RocksDB` tables.
//!
//! This module provides consistency checks for tables stored in `RocksDB`, similar to the
//! consistency checks for static files. The goal is to detect and potentially heal
//! inconsistencies between `RocksDB` data and MDBX checkpoints.

use super::RocksDBProvider;
use crate::{providers::StaticFileProvider, StaticFileProviderFactory};
use alloy_eips::eip2718::Encodable2718;
use alloy_primitives::{map::DefaultHashBuilder, Address, BlockNumber, B256};
use rayon::prelude::*;
use reth_chainspec::{ChainSpecProvider, EthChainSpec};
use reth_db::{
    models::{storage_sharded_key::StorageShardedKey, ShardedKey},
    static_file::{AccountChangesetMask, StorageChangesetMask},
};
use reth_db_api::tables;
use reth_node_types::NodePrimitives;
use reth_stages_types::StageId;
use reth_static_file_types::StaticFileSegment;
use reth_storage_api::{
    BlockBodyIndicesProvider, ChangeSetReader, DBProvider, StageCheckpointReader,
    StorageChangeSetReader, StorageSettingsCache, TransactionsProvider,
};
use reth_storage_errors::provider::{ProviderError, ProviderResult};
use std::{
    hash::{BuildHasher, Hash},
    time::{Duration, Instant},
};

/// Batch size for changeset iteration during history healing.
/// Balances memory usage against iteration overhead.
const HEAL_HISTORY_BATCH_SIZE: u64 = 10_000;

/// Block chunk size for bounded parallel static-file changeset reads during healing.
/// Splits a 10,000-block batch into at most 8 parallel jar-cursor-reusing workers.
const HEAL_CHANGESET_READ_CHUNK_BLOCKS: u64 = 1_250;

/// Fixed-size, full-key cache: roughly 430 MiB on 64-bit targets, independent of chain length.
const STORAGE_HISTORY_HEALED_CACHE_SLOTS: usize = 1 << 23;

/// Account keys use roughly 48 MiB; the cache lives only for one healing invocation.
const ACCOUNT_HISTORY_HEALED_CACHE_SLOTS: usize = 1 << 21;

/// Transaction batch size during startup pruning to amortize durable WAL syncs.
const HEAL_TX_HASH_BATCH_SIZE: u64 = 250_000;

impl RocksDBProvider {
    /// Checks consistency of `RocksDB` tables against MDBX stage checkpoints.
    ///
    /// Returns an unwind target block number if the pipeline needs to unwind to rebuild
    /// `RocksDB` data. Returns `None` if all invariants pass or if inconsistencies were healed.
    ///
    /// # Invariants checked
    ///
    /// For `TransactionHashNumbers`:
    /// - The maximum `TxNumber` value should not exceed what the `TransactionLookup` stage
    ///   checkpoint indicates has been processed.
    /// - If `RocksDB` is ahead, excess entries are pruned (healed).
    /// - If `RocksDB` is behind, an unwind is required.
    ///
    /// For `StoragesHistory` and `AccountsHistory`:
    /// - Uses changesets to heal stale entries when static file tip > checkpoint.
    ///
    /// # Requirements
    ///
    /// For pruning `TransactionHashNumbers`, the provider must be able to supply transaction
    /// data (typically from static files) so that transaction hashes can be computed. This
    /// implies that static files should be ahead of or in sync with `RocksDB`.
    pub fn check_consistency<Provider>(
        &self,
        provider: &Provider,
    ) -> ProviderResult<Option<BlockNumber>>
    where
        Provider: DBProvider
            + StageCheckpointReader
            + StorageSettingsCache
            + StaticFileProviderFactory
            + BlockBodyIndicesProvider
            + StorageChangeSetReader
            + ChangeSetReader
            + TransactionsProvider<Transaction: Encodable2718>
            + ChainSpecProvider,
    {
        let mut unwind_target: Option<BlockNumber> = None;

        // Heal TransactionHashNumbers if stored in RocksDB
        if provider.cached_storage_settings().storage_v2 &&
            let Some(target) = self.heal_transaction_hash_numbers(provider)?
        {
            unwind_target = Some(unwind_target.map_or(target, |t| t.min(target)));
        }

        // Heal StoragesHistory if stored in RocksDB
        if provider.cached_storage_settings().storage_v2 &&
            let Some(target) = self.heal_storages_history(provider)?
        {
            unwind_target = Some(unwind_target.map_or(target, |t| t.min(target)));
        }

        // Heal AccountsHistory if stored in RocksDB
        if provider.cached_storage_settings().storage_v2 &&
            let Some(target) = self.heal_accounts_history(provider)?
        {
            unwind_target = Some(unwind_target.map_or(target, |t| t.min(target)));
        }

        Ok(unwind_target)
    }

    /// Heals the `TransactionHashNumbers` table.
    ///
    /// - Fast path: if checkpoint == 0, clear any stale data and return
    /// - If `sf_tip` < checkpoint, return unwind target (static files behind)
    /// - If `sf_tip` == checkpoint, nothing to do
    /// - If `sf_tip` > checkpoint, heal via transaction ranges in batches
    fn heal_transaction_hash_numbers<Provider>(
        &self,
        provider: &Provider,
    ) -> ProviderResult<Option<BlockNumber>>
    where
        Provider: DBProvider
            + StageCheckpointReader
            + StaticFileProviderFactory
            + BlockBodyIndicesProvider
            + TransactionsProvider<Transaction: Encodable2718>,
    {
        let checkpoint = provider
            .get_stage_checkpoint(StageId::TransactionLookup)?
            .map(|cp| cp.block_number)
            .unwrap_or(0);

        let sf_tip = provider
            .static_file_provider()
            .get_highest_static_file_block(StaticFileSegment::Transactions)
            .unwrap_or(0);

        // Fast path: clear any stale data and return.
        if checkpoint == 0 {
            if self.first::<tables::TransactionHashNumbers>()?.is_some() {
                tracing::info!(
                    target: "reth::providers::rocksdb",
                    "TransactionHashNumbers: checkpoint is 0, clearing stale data"
                );
                self.clear::<tables::TransactionHashNumbers>()?;
            }

            return Ok(None);
        }

        if sf_tip < checkpoint {
            // This should never happen in normal operation - static files are always committed
            // before RocksDB. If we get here, something is seriously wrong. The unwind is a
            // best-effort attempt but is probably futile.
            tracing::warn!(
                target: "reth::providers::rocksdb",
                sf_tip,
                checkpoint,
                "TransactionHashNumbers: static file tip behind checkpoint, unwind needed"
            );
            return Ok(Some(sf_tip));
        }

        // sf_tip == checkpoint - nothing to do
        if sf_tip == checkpoint {
            return Ok(None);
        }

        // Get end tx from static files (authoritative for sf_tip)
        let sf_tip_end_tx = provider
            .static_file_provider()
            .get_highest_static_file_tx(StaticFileSegment::Transactions)
            .unwrap_or(0);

        // Get the first tx after the checkpoint block from MDBX (authoritative up to checkpoint)
        let checkpoint_next_tx = provider
            .block_body_indices(checkpoint)?
            .map(|indices| indices.next_tx_num())
            .unwrap_or(0);

        if sf_tip_end_tx < checkpoint_next_tx {
            // This should never happen in normal operation - static files should have all
            // transactions up to sf_tip. If we get here, something is seriously wrong.
            // The unwind is a best-effort attempt but is probably futile.
            tracing::warn!(
                target: "reth::providers::rocksdb",
                sf_tip_end_tx,
                checkpoint_next_tx,
                checkpoint,
                sf_tip,
                "TransactionHashNumbers: static file tx tip behind checkpoint, unwind needed"
            );
            return Ok(Some(sf_tip));
        }

        tracing::info!(
            target: "reth::providers::rocksdb",
            checkpoint,
            sf_tip,
            checkpoint_next_tx,
            sf_tip_end_tx,
            "TransactionHashNumbers: healing via transaction ranges"
        );

        self.prune_transaction_hash_numbers_in_range(
            provider,
            checkpoint_next_tx..=sf_tip_end_tx,
            HEAL_TX_HASH_BATCH_SIZE,
        )?;

        Ok(None)
    }

    /// Prunes `TransactionHashNumbers` entries for transactions in the given range.
    ///
    /// This fetches transactions from the provider, computes their hashes in parallel,
    /// and deletes the corresponding entries from `RocksDB` by key. Static-file reads for
    /// the next batch overlap hashing of the current batch, with at most one batch of
    /// lookahead. `RocksDB` commits remain ordered by transaction range.
    ///
    /// # Requirements
    ///
    /// The provider must be able to supply transaction data (typically from static files)
    /// so that transaction hashes can be computed. This implies that static files should
    /// be ahead of or in sync with `RocksDB`.
    fn prune_transaction_hash_numbers_in_range<Provider>(
        &self,
        provider: &Provider,
        tx_range: std::ops::RangeInclusive<u64>,
        batch_size: u64,
    ) -> ProviderResult<()>
    where
        Provider: TransactionsProvider<Transaction: Encodable2718>,
    {
        if tx_range.is_empty() {
            return Ok(());
        }
        assert!(batch_size > 0, "transaction pruning batch size must be nonzero");

        let range_end = *tx_range.end();
        let mut batch_start = *tx_range.start();
        let mut batch_end = batch_start.saturating_add(batch_size - 1).min(range_end);
        let mut transactions = provider.transactions_by_tx_range(batch_start..=batch_end)?;

        loop {
            tracing::debug!(
                target: "reth::providers::rocksdb",
                batch_start,
                batch_end,
                "Pruning TransactionHashNumbers batch"
            );

            let next_range = (batch_end < range_end).then(|| {
                let start = batch_end + 1;
                let end = start.saturating_add(batch_size - 1).min(range_end);
                start..=end
            });

            // Only transaction data is passed to the hashing thread. The provider stays
            // on this thread, so providers with a non-Sync read transaction still work.
            let (hashes, next_transactions) = std::thread::scope(|scope| {
                let hash_job = scope.spawn(move || {
                    transactions.into_par_iter().map(|tx| tx.trie_hash()).collect::<Vec<B256>>()
                });
                let next_transactions = next_range
                    .as_ref()
                    .map(|range| provider.transactions_by_tx_range(range.clone()))
                    .transpose();
                let hashes = hash_job.join().expect("transaction hashing thread panicked");
                (hashes, next_transactions)
            });

            if !hashes.is_empty() {
                tracing::info!(
                    target: "reth::providers::rocksdb",
                    deleted_count = hashes.len(),
                    tx_range_start = batch_start,
                    tx_range_end = batch_end,
                    "Pruning TransactionHashNumbers entries by tx range"
                );

                let mut batch = self.batch();
                batch.delete_transaction_hash_numbers(hashes)?;
                batch.commit()?;
            }

            // Return a read error only after committing the current batch, matching the
            // committed prefix of the sequential implementation.
            match next_range {
                Some(range) => {
                    transactions = next_transactions?.expect("range was requested");
                    batch_start = *range.start();
                    batch_end = *range.end();
                }
                None => break,
            }
        }

        Ok(())
    }

    /// Heals the `StoragesHistory` table by removing stale entries.
    ///
    /// Returns an unwind target if static file tip is behind checkpoint (cannot heal).
    /// Otherwise iterates changesets in batches to identify and unwind affected keys.
    fn heal_storages_history<Provider>(
        &self,
        provider: &Provider,
    ) -> ProviderResult<Option<BlockNumber>>
    where
        Provider: DBProvider
            + StageCheckpointReader
            + StaticFileProviderFactory
            + StorageChangeSetReader
            + ChainSpecProvider,
    {
        let checkpoint = provider
            .get_stage_checkpoint(StageId::IndexStorageHistory)?
            .map(|cp| cp.block_number)
            .unwrap_or(0);

        // Fast path: clear and re-insert genesis history.
        if checkpoint == 0 {
            tracing::info!(
                target: "reth::providers::rocksdb",
                "StoragesHistory: checkpoint is 0, clearing stale data"
            );
            self.clear::<tables::StoragesHistory>()?;

            let chain_spec = provider.chain_spec();
            let genesis = chain_spec.genesis();
            let list = tables::BlockNumberList::new([0]).expect("single block always fits");
            for (addr, account) in &genesis.alloc {
                if let Some(storage) = &account.storage {
                    for key in storage.keys() {
                        self.put::<tables::StoragesHistory>(
                            StorageShardedKey::last(*addr, *key),
                            &list,
                        )?;
                    }
                }
            }

            return Ok(None);
        }

        let sf_tip = provider
            .static_file_provider()
            .get_highest_static_file_block(StaticFileSegment::StorageChangeSets)
            .unwrap_or(0);

        if sf_tip < checkpoint {
            // This should never happen in normal operation - static files are always
            // committed before RocksDB. If we get here, something is seriously wrong.
            // The unwind is a best-effort attempt but is probably futile.
            tracing::warn!(
                target: "reth::providers::rocksdb",
                sf_tip,
                checkpoint,
                "StoragesHistory: static file tip behind checkpoint, unwind needed"
            );
            return Ok(Some(sf_tip));
        }

        if sf_tip == checkpoint {
            return Ok(None);
        }

        let total_blocks = sf_tip - checkpoint;
        tracing::info!(
            target: "reth::providers::rocksdb",
            checkpoint,
            sf_tip,
            total_blocks,
            "StoragesHistory: healing via changesets"
        );

        let mut batch_start = checkpoint + 1;
        let mut batch_end = (batch_start + HEAL_HISTORY_BATCH_SIZE - 1).min(sf_tip);
        let mut batch_num = 1u64;
        let total_batches = total_blocks.div_ceil(HEAL_HISTORY_BATCH_SIZE);
        // This invocation has one immutable checkpoint and no concurrent history writer.
        // Remember only keys whose batch was successfully committed. A restart starts empty.
        let mut healed = HealedHistoryKeys::new(STORAGE_HISTORY_HEALED_CACHE_SLOTS);

        let sf_provider = provider.static_file_provider();

        // Keep the provider on this thread: its read transaction need not be Sync. Only
        // RocksDB repair and the committed-key cache move to the scoped worker. At most one
        // next batch is read while the current batch is repaired and committed.
        let read_batch = |start, end| -> ProviderResult<_> {
            read_unique_storage_changeset_keys(&sf_provider, start, end)
        };
        let (mut indices, mut read_elapsed, mut collect_elapsed) =
            read_batch(batch_start, batch_end)?;

        loop {
            let next_range = (batch_end < sf_tip).then(|| {
                let start = batch_end + 1;
                let end = (start + HEAL_HISTORY_BATCH_SIZE - 1).min(sf_tip);
                (start, end)
            });
            let batch_started = Instant::now();
            let current_indices = &mut indices;
            let healed_cache = &mut healed;

            let (repair_result, next_batch) = std::thread::scope(|scope| {
                let repair = scope.spawn(move || -> ProviderResult<()> {
                    let indices_count = current_indices.len();
                    if indices_count == 0 {
                        return Ok(());
                    }
                    tracing::info!(
                        target: "reth::providers::rocksdb",
                        batch_num,
                        total_batches,
                        batch_start,
                        batch_end,
                        indices_count,
                        "StoragesHistory: unwinding batch"
                    );

                    let mut prepare_elapsed = std::time::Duration::ZERO;
                    let mut commit_elapsed = std::time::Duration::ZERO;
                    healed_cache.heal_batch(current_indices, |keys| {
                        let started = Instant::now();
                        let batch = self.unwind_storage_history_keys(keys, checkpoint)?;
                        prepare_elapsed = started.elapsed();
                        let started = Instant::now();
                        if !batch.is_empty() {
                            self.commit_batch(batch)?;
                        }
                        commit_elapsed = started.elapsed();
                        Ok(())
                    })?;
                    tracing::info!(
                        target: "reth::providers::rocksdb",
                        batch_num,
                        total_batches,
                        indices_count,
                        cached_keys = indices_count - current_indices.len(),
                        checked_keys = current_indices.len(),
                        read_ms = read_elapsed.as_millis() as u64,
                        collect_ms = collect_elapsed.as_millis() as u64,
                        prepare_ms = prepare_elapsed.as_millis() as u64,
                        commit_ms = commit_elapsed.as_millis() as u64,
                        repair_ms = batch_started.elapsed().as_millis() as u64,
                        "StoragesHistory: completed batch"
                    );
                    Ok(())
                });
                let next_batch = next_range.map(|(start, end)| read_batch(start, end));
                (repair.join().expect("StoragesHistory repair thread panicked"), next_batch)
            });

            // A speculative read error must not skip the current batch's ordered commit.
            repair_result?;
            match next_range {
                Some((start, end)) => {
                    (indices, read_elapsed, collect_elapsed) =
                        next_batch.expect("next range was requested")?;
                    batch_start = start;
                    batch_end = end;
                    batch_num += 1;
                }
                None => break,
            }
        }

        Ok(None)
    }

    /// Heals the `AccountsHistory` table by removing stale entries.
    ///
    /// Returns an unwind target if static file tip is behind checkpoint (cannot heal).
    /// Otherwise iterates changesets in batches to identify and unwind affected keys.
    fn heal_accounts_history<Provider>(
        &self,
        provider: &Provider,
    ) -> ProviderResult<Option<BlockNumber>>
    where
        Provider: DBProvider
            + StageCheckpointReader
            + StaticFileProviderFactory
            + ChangeSetReader
            + ChainSpecProvider,
    {
        let checkpoint = provider
            .get_stage_checkpoint(StageId::IndexAccountHistory)?
            .map(|cp| cp.block_number)
            .unwrap_or(0);

        // Fast path: clear and re-insert genesis history.
        if checkpoint == 0 {
            tracing::info!(
                target: "reth::providers::rocksdb",
                "AccountsHistory: checkpoint is 0, clearing stale data"
            );
            self.clear::<tables::AccountsHistory>()?;

            let chain_spec = provider.chain_spec();
            let genesis = chain_spec.genesis();
            let list = tables::BlockNumberList::new([0]).expect("single block always fits");
            for addr in genesis.alloc.keys() {
                self.put::<tables::AccountsHistory>(ShardedKey::last(*addr), &list)?;
            }

            return Ok(None);
        }

        let sf_tip = provider
            .static_file_provider()
            .get_highest_static_file_block(StaticFileSegment::AccountChangeSets)
            .unwrap_or(0);

        if sf_tip < checkpoint {
            // This should never happen in normal operation - static files are always
            // committed before RocksDB. If we get here, something is seriously wrong.
            // The unwind is a best-effort attempt but is probably futile.
            tracing::warn!(
                target: "reth::providers::rocksdb",
                sf_tip,
                checkpoint,
                "AccountsHistory: static file tip behind checkpoint, unwind needed"
            );
            return Ok(Some(sf_tip));
        }

        if sf_tip == checkpoint {
            return Ok(None);
        }

        let total_blocks = sf_tip - checkpoint;
        tracing::info!(
            target: "reth::providers::rocksdb",
            checkpoint,
            sf_tip,
            total_blocks,
            "AccountsHistory: healing via changesets"
        );

        let mut batch_start = checkpoint + 1;
        let mut batch_end = (batch_start + HEAL_HISTORY_BATCH_SIZE - 1).min(sf_tip);
        let mut batch_num = 1u64;
        let total_batches = total_blocks.div_ceil(HEAL_HISTORY_BATCH_SIZE);
        let mut healed = HealedHistoryKeys::new(ACCOUNT_HISTORY_HEALED_CACHE_SLOTS);
        let sf_provider = provider.static_file_provider();

        let read_batch = |start, end| -> ProviderResult<_> {
            read_unique_account_changeset_keys(&sf_provider, start, end)
        };
        let (mut indices, mut read_elapsed, mut collect_elapsed) =
            read_batch(batch_start, batch_end)?;

        loop {
            let next_range = (batch_end < sf_tip).then(|| {
                let start = batch_end + 1;
                let end = (start + HEAL_HISTORY_BATCH_SIZE - 1).min(sf_tip);
                (start, end)
            });
            let batch_started = Instant::now();
            let current_indices = &mut indices;
            let healed_cache = &mut healed;

            let (repair_result, next_batch) = std::thread::scope(|scope| {
                let repair = scope.spawn(move || -> ProviderResult<()> {
                    let indices_count = current_indices.len();
                    if indices_count == 0 {
                        return Ok(());
                    }
                    tracing::info!(
                        target: "reth::providers::rocksdb",
                        batch_num,
                        total_batches,
                        batch_start,
                        batch_end,
                        indices_count,
                        "AccountsHistory: unwinding batch"
                    );

                    let mut prepare_elapsed = Duration::ZERO;
                    let mut commit_elapsed = Duration::ZERO;
                    healed_cache.heal_batch(current_indices, |keys| {
                        let started = Instant::now();
                        let batch = self.unwind_account_history_keys(keys, checkpoint)?;
                        prepare_elapsed = started.elapsed();
                        let started = Instant::now();
                        if !batch.is_empty() {
                            self.commit_batch(batch)?;
                        }
                        commit_elapsed = started.elapsed();
                        Ok(())
                    })?;
                    tracing::info!(
                        target: "reth::providers::rocksdb",
                        batch_num,
                        total_batches,
                        indices_count,
                        cached_keys = indices_count - current_indices.len(),
                        checked_keys = current_indices.len(),
                        read_ms = read_elapsed.as_millis() as u64,
                        collect_ms = collect_elapsed.as_millis() as u64,
                        prepare_ms = prepare_elapsed.as_millis() as u64,
                        commit_ms = commit_elapsed.as_millis() as u64,
                        repair_ms = batch_started.elapsed().as_millis() as u64,
                        "AccountsHistory: completed batch"
                    );
                    Ok(())
                });
                let next_batch = next_range.map(|(start, end)| read_batch(start, end));
                (repair.join().expect("AccountsHistory repair thread panicked"), next_batch)
            });

            // A speculative read error must not skip the current batch's ordered commit.
            repair_result?;
            match next_range {
                Some((start, end)) => {
                    (indices, read_elapsed, collect_elapsed) =
                        next_batch.expect("next range was requested")?;
                    batch_start = start;
                    batch_end = end;
                    batch_num += 1;
                }
                None => break,
            }
        }

        Ok(None)
    }
}

/// Exact membership for successfully healed keys during one startup check.
///
/// Hash collisions evict entries and only cause extra reads; they never skip a different key.
/// The cache is bounded, is not persisted, and must not be reused across checkpoints or writers.
/// Partitions an inclusive block range into contiguous sub-ranges of at most `chunk_blocks`.
fn split_inclusive_block_range(
    start: BlockNumber,
    end: BlockNumber,
    chunk_blocks: u64,
) -> Vec<(BlockNumber, BlockNumber)> {
    if start > end {
        return Vec::new();
    }
    let chunk_blocks = chunk_blocks.max(1);
    let mut ranges = Vec::new();
    let mut cur = start;
    while cur <= end {
        let chunk_end = cur.saturating_add(chunk_blocks - 1).min(end);
        ranges.push((cur, chunk_end));
        if chunk_end == u64::MAX {
            break;
        }
        cur = chunk_end + 1;
    }
    ranges
}

/// Reads and deduplicates storage changeset keys across `start..=end` from static files by
/// reusing one `StaticFileCursor` per jar boundary across bounded parallel block chunks.
fn read_unique_storage_changeset_keys<N: NodePrimitives>(
    sf_provider: &StaticFileProvider<N>,
    start: BlockNumber,
    end: BlockNumber,
) -> ProviderResult<(Vec<(Address, B256)>, Duration, Duration)> {
    let started = Instant::now();
    let read_chunk = |(chunk_start, chunk_end): (BlockNumber, BlockNumber)| -> ProviderResult<Vec<(Address, B256)>> {
        let mut keys = Vec::new();
        let mut block = chunk_start;
        while block <= chunk_end {
            let jar_provider = match sf_provider.get_segment_provider_for_block(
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
                Err(err) => return Err(err),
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
                            keys.push((change.address, change.key));
                        }
                    }
                }
            }
            if jar_end == u64::MAX {
                break;
            }
            block = jar_end + 1;
        }
        keys.sort_unstable();
        keys.dedup();
        Ok(keys)
    };

    let chunks = split_inclusive_block_range(start, end, HEAL_CHANGESET_READ_CHUNK_BLOCKS);
    let mut chunk_results: Vec<Vec<(Address, B256)>> = if chunks.len() <= 1 {
        chunks.into_iter().map(read_chunk).collect::<ProviderResult<Vec<_>>>()?
    } else {
        let results: Vec<ProviderResult<Vec<(Address, B256)>>> =
            chunks.into_par_iter().map(read_chunk).collect();
        results.into_iter().collect::<ProviderResult<Vec<_>>>()?
    };
    let read_elapsed = started.elapsed();

    let merge_started = Instant::now();
    let merged = if chunk_results.len() <= 1 {
        chunk_results.pop().unwrap_or_default()
    } else {
        let total: usize = chunk_results.iter().map(Vec::len).sum();
        let mut all = Vec::with_capacity(total);
        for chunk in chunk_results {
            all.extend(chunk);
        }
        if all.len() >= 32_768 {
            all.par_sort_unstable();
        } else {
            all.sort_unstable();
        }
        all.dedup();
        all
    };
    Ok((merged, read_elapsed, merge_started.elapsed()))
}

/// Reads and deduplicates account changeset addresses across `start..=end` from static files by
/// reusing one `StaticFileCursor` per jar boundary across bounded parallel block chunks.
fn read_unique_account_changeset_keys<N: NodePrimitives>(
    sf_provider: &StaticFileProvider<N>,
    start: BlockNumber,
    end: BlockNumber,
) -> ProviderResult<(Vec<Address>, Duration, Duration)> {
    let started = Instant::now();
    let read_chunk = |(chunk_start, chunk_end): (BlockNumber, BlockNumber)| -> ProviderResult<Vec<Address>> {
        let mut keys = Vec::new();
        let mut block = chunk_start;
        while block <= chunk_end {
            let jar_provider = match sf_provider.get_segment_provider_for_block(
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
                Err(err) => return Err(err),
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
                            keys.push(change.address);
                        }
                    }
                }
            }
            if jar_end == u64::MAX {
                break;
            }
            block = jar_end + 1;
        }
        keys.sort_unstable();
        keys.dedup();
        Ok(keys)
    };

    let chunks = split_inclusive_block_range(start, end, HEAL_CHANGESET_READ_CHUNK_BLOCKS);
    let mut chunk_results: Vec<Vec<Address>> = if chunks.len() <= 1 {
        chunks.into_iter().map(read_chunk).collect::<ProviderResult<Vec<_>>>()?
    } else {
        let results: Vec<ProviderResult<Vec<Address>>> =
            chunks.into_par_iter().map(read_chunk).collect();
        results.into_iter().collect::<ProviderResult<Vec<_>>>()?
    };
    let read_elapsed = started.elapsed();

    let merge_started = Instant::now();
    let merged = if chunk_results.len() <= 1 {
        chunk_results.pop().unwrap_or_default()
    } else {
        let total: usize = chunk_results.iter().map(Vec::len).sum();
        let mut all = Vec::with_capacity(total);
        for chunk in chunk_results {
            all.extend(chunk);
        }
        if all.len() >= 32_768 {
            all.par_sort_unstable();
        } else {
            all.sort_unstable();
        }
        all.dedup();
        all
    };
    Ok((merged, read_elapsed, merge_started.elapsed()))
}

struct HealedHistoryKeys<K> {
    slots: Vec<Option<K>>,
    hasher: DefaultHashBuilder,
}

impl<K: Copy + Ord + Hash + Send> HealedHistoryKeys<K> {
    fn new(capacity: usize) -> Self {
        assert!(capacity.is_power_of_two());
        Self { slots: vec![None; capacity], hasher: DefaultHashBuilder::default() }
    }

    fn index(&self, key: &K) -> usize {
        self.hasher.hash_one(key) as usize & (self.slots.len() - 1)
    }

    fn contains(&self, key: &K) -> bool {
        self.slots[self.index(key)].as_ref() == Some(key)
    }

    /// Only publish cache entries after the caller's durable batch commit succeeds.
    fn heal_batch(
        &mut self,
        keys: &mut Vec<K>,
        prepare_and_commit: impl FnOnce(&[K]) -> ProviderResult<()>,
    ) -> ProviderResult<()> {
        keys.retain(|key| !self.contains(key));
        if !keys.windows(2).all(|pair| pair[0] < pair[1]) {
            if keys.len() >= 32_768 {
                keys.par_sort_unstable();
            } else {
                keys.sort_unstable();
            }
            keys.dedup();
        }
        if keys.is_empty() {
            return Ok(());
        }
        prepare_and_commit(keys)?;
        for &key in keys.iter() {
            let index = self.index(&key);
            self.slots[index] = Some(key);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::{
        init::insert_genesis_history,
        providers::{rocksdb::RocksDBBuilder, static_file::StaticFileWriter},
        test_utils::{create_test_provider_factory, create_test_provider_factory_with_chain_spec},
        BlockWriter, DatabaseProviderFactory, RocksDBProviderFactory, StageCheckpointWriter,
        TransactionsProvider,
    };
    use alloy_primitives::{Address, B256};
    use reth_chainspec::MAINNET;
    use reth_db::cursor::{DbCursorRO, DbCursorRW};
    use reth_db_api::{
        models::{storage_sharded_key::StorageShardedKey, StorageSettings},
        tables::{self, BlockNumberList},
        transaction::DbTxMut,
    };
    use reth_stages_types::StageCheckpoint;
    use reth_testing_utils::generators::{self, BlockRangeParams};
    use tempfile::TempDir;

    #[test]
    fn healed_keys_collisions_only_evict_and_failed_commits_are_not_cached() {
        use reth_storage_errors::{db::DatabaseError, provider::ProviderError};
        let a = (Address::repeat_byte(1), B256::ZERO);
        let b = (Address::repeat_byte(2), B256::ZERO);
        let mut cache = HealedHistoryKeys::new(1); // Every distinct key collides.
        let mut first = vec![a, a];
        let result =
            cache.heal_batch(&mut first, |_| Err(ProviderError::Database(DatabaseError::Decode)));
        assert!(result.is_err());
        assert!(!cache.contains(&a));
        cache.heal_batch(&mut vec![a], |_| Ok(())).unwrap();
        assert!(cache.contains(&a));
        cache.heal_batch(&mut vec![a, a], |_| panic!("already committed key")).unwrap();
        cache
            .heal_batch(&mut vec![b], |keys| {
                assert_eq!(keys, &[b]);
                Ok(())
            })
            .unwrap();
        assert!(cache.contains(&b));
        assert!(!cache.contains(&a), "hash collisions must compare the complete key");
        cache
            .heal_batch(&mut vec![a], |keys| {
                assert_eq!(keys, &[a]);
                Ok(())
            })
            .unwrap();
        assert_eq!(cache.slots.len(), 1);
        assert!(!HealedHistoryKeys::new(1).contains(&a), "each healing invocation starts empty");
    }

    #[test]
    fn healed_keys_reuse_committed_repairs_with_real_rocksdb() {
        let temp_dir = TempDir::new().unwrap();
        let rocksdb = RocksDBBuilder::new(temp_dir.path()).with_default_tables().build().unwrap();
        let a = (Address::repeat_byte(1), B256::ZERO);
        let b = (Address::repeat_byte(2), B256::ZERO);
        let absent = (Address::repeat_byte(3), B256::ZERO);
        for (address, slot) in [a, b] {
            rocksdb
                .put::<tables::StoragesHistory>(
                    StorageShardedKey::last(address, slot),
                    &BlockNumberList::new_pre_sorted([1, 10, 11, 20]),
                )
                .unwrap();
        }
        let mut cache = HealedHistoryKeys::new(1);
        let mut calls = 0;
        for mut keys in [vec![a, a], vec![a], vec![b, a, absent], vec![a, b, absent]] {
            cache
                .heal_batch(&mut keys, |pending| {
                    calls += 1;
                    let batch = rocksdb.unwind_storage_history_keys(pending, 10)?;
                    rocksdb.commit_batch(batch)
                })
                .unwrap();
        }
        assert_eq!(calls, 3, "the second identical batch must skip database access");
        for (address, slot) in [a, b] {
            assert_eq!(
                rocksdb
                    .get::<tables::StoragesHistory>(StorageShardedKey::last(address, slot))
                    .unwrap(),
                Some(BlockNumberList::new_pre_sorted([1, 10]))
            );
        }
        assert!(rocksdb.storage_history_shards(absent.0, absent.1).unwrap().is_empty());
        // A new invocation at a lower checkpoint must recheck keys, even if previously healed.
        HealedHistoryKeys::new(1)
            .heal_batch(&mut vec![a], |keys| {
                rocksdb.commit_batch(rocksdb.unwind_storage_history_keys(keys, 1)?)
            })
            .unwrap();
        assert_eq!(
            rocksdb.get::<tables::StoragesHistory>(StorageShardedKey::last(a.0, a.1)).unwrap(),
            Some(BlockNumberList::new_pre_sorted([1]))
        );
    }

    #[test]
    fn storage_healing_repeated_keys_across_static_file_batches() {
        use alloy_primitives::U256;
        use reth_db_api::models::StorageBeforeTx;
        let factory = create_test_provider_factory();
        factory.set_storage_settings_cache(StorageSettings::v2());
        let rocksdb = factory.rocksdb_provider();
        let address = Address::repeat_byte(1);
        let slot = B256::ZERO;
        let tip = HEAL_HISTORY_BATCH_SIZE * 2 + 2;
        {
            let sf = factory.static_file_provider();
            let mut writer = sf.latest_writer(StaticFileSegment::StorageChangeSets).unwrap();
            for block in 0..=tip {
                writer
                    .append_storage_changeset(
                        vec![StorageBeforeTx { address, key: slot, value: U256::from(block) }],
                        block,
                    )
                    .unwrap();
            }
            writer.commit().unwrap();
            drop(writer);
            let provider = factory.database_provider_rw().unwrap();
            provider
                .save_stage_checkpoint(StageId::IndexStorageHistory, StageCheckpoint::new(1))
                .unwrap();
            provider.commit().unwrap();
        }
        rocksdb
            .put::<tables::StoragesHistory>(
                StorageShardedKey::last(address, slot),
                &BlockNumberList::new_pre_sorted([0, 1, 2, tip]),
            )
            .unwrap();
        let provider = factory.database_provider_ro().unwrap();
        assert_eq!(rocksdb.heal_storages_history(&provider).unwrap(), None);
        assert_eq!(
            rocksdb.get::<tables::StoragesHistory>(StorageShardedKey::last(address, slot)).unwrap(),
            Some(BlockNumberList::new_pre_sorted([0, 1]))
        );
        // A second independent startup still produces the same result.
        assert_eq!(rocksdb.heal_storages_history(&provider).unwrap(), None);
        assert_eq!(
            provider
                .get_stage_checkpoint(StageId::IndexStorageHistory)
                .unwrap()
                .unwrap()
                .block_number,
            1
        );
    }

    #[test]
    fn account_healing_repeated_keys_across_static_file_batches() {
        use reth_db::models::AccountBeforeTx;
        let factory = create_test_provider_factory();
        factory.set_storage_settings_cache(StorageSettings::v2());
        let rocksdb = factory.rocksdb_provider();
        let address = Address::repeat_byte(1);
        let tip = HEAL_HISTORY_BATCH_SIZE * 2 + 2;
        {
            let sf = factory.static_file_provider();
            let mut writer = sf.latest_writer(StaticFileSegment::AccountChangeSets).unwrap();
            for block in 0..=tip {
                writer
                    .append_account_changeset(vec![AccountBeforeTx { address, info: None }], block)
                    .unwrap();
            }
            writer.commit().unwrap();
            drop(writer);
            let provider = factory.database_provider_rw().unwrap();
            provider
                .save_stage_checkpoint(StageId::IndexAccountHistory, StageCheckpoint::new(1))
                .unwrap();
            provider.commit().unwrap();
        }
        rocksdb
            .put::<tables::AccountsHistory>(
                ShardedKey::last(address),
                &BlockNumberList::new_pre_sorted([0, 1, 2, tip]),
            )
            .unwrap();
        let provider = factory.database_provider_ro().unwrap();
        for _ in 0..2 {
            assert_eq!(rocksdb.heal_accounts_history(&provider).unwrap(), None);
            assert_eq!(
                rocksdb.get::<tables::AccountsHistory>(ShardedKey::last(address)).unwrap(),
                Some(BlockNumberList::new_pre_sorted([0, 1]))
            );
        }
        assert_eq!(
            provider
                .get_stage_checkpoint(StageId::IndexAccountHistory)
                .unwrap()
                .unwrap()
                .block_number,
            1
        );
    }

    #[test]
    #[ignore = "manual account history cache benchmark"]
    fn benchmark_account_history_cross_batch_cache() {
        use std::hint::black_box;
        let temp_dir = TempDir::new().unwrap();
        let rocksdb = RocksDBBuilder::new(temp_dir.path()).with_default_tables().build().unwrap();
        let mut addresses = Vec::new();
        let mut seed = rocksdb.batch();
        for index in 0..4096u64 {
            let mut bytes = [0u8; 20];
            bytes[12..].copy_from_slice(&index.to_be_bytes());
            let address = Address::from(bytes);
            addresses.push(address);
            seed.put::<tables::AccountsHistory>(
                ShardedKey::last(address),
                &BlockNumberList::new_pre_sorted([1, 2, 10]),
            )
            .unwrap();
        }
        seed.commit().unwrap();
        let indices: Vec<_> = addresses.iter().map(|&address| (address, 11)).collect();
        let iterations = 30;
        let start = Instant::now();
        for _ in 0..iterations {
            rocksdb
                .commit_batch(rocksdb.unwind_account_history_indices(black_box(&indices)).unwrap())
                .unwrap();
        }
        let previous = start.elapsed();
        let mut cache = HealedHistoryKeys::new(ACCOUNT_HISTORY_HEALED_CACHE_SLOTS);
        let start = Instant::now();
        let mut checked = 0;
        for _ in 0..iterations {
            cache
                .heal_batch(&mut addresses.clone(), |pending| {
                    checked += pending.len();
                    rocksdb.commit_batch(rocksdb.unwind_account_history_keys(pending, 10)?)
                })
                .unwrap();
        }
        let cached = start.elapsed();
        let mut zero_hit = std::time::Duration::ZERO;
        for _ in 0..iterations {
            cache.slots.fill(None); // Artificial reset is outside the timed region.
            let start = Instant::now();
            cache
                .heal_batch(&mut addresses.clone(), |pending| {
                    assert_eq!(pending.len(), addresses.len());
                    rocksdb.commit_batch(rocksdb.unwind_account_history_keys(pending, 10)?)
                })
                .unwrap();
            zero_hit += start.elapsed();
        }
        println!("account_history keys={} batches={iterations} previous={previous:?} zero_hit={zero_hit:?} cached={cached:?} previous_checked={} cached_checked={checked} cache_bytes={}",
            addresses.len(), addresses.len() * iterations,
            cache.slots.capacity() * std::mem::size_of::<Option<Address>>());
    }

    #[test]
    #[ignore = "manual storage history repeated-key benchmark"]
    fn benchmark_storage_history_cross_batch_cache() {
        use std::hint::black_box;
        let temp_dir = TempDir::new().unwrap();
        let rocksdb = RocksDBBuilder::new(temp_dir.path()).with_default_tables().build().unwrap();
        let mut keys = Vec::new();
        let mut seed = rocksdb.batch();
        for i in 0..4096u64 {
            let key = (Address::repeat_byte(1), B256::from(alloy_primitives::U256::from(i)));
            keys.push(key);
            seed.put::<tables::StoragesHistory>(
                StorageShardedKey::last(key.0, key.1),
                &BlockNumberList::new_pre_sorted([1, 2, 10]),
            )
            .unwrap();
        }
        seed.commit().unwrap();
        let indices: Vec<_> = keys.iter().map(|&(a, s)| (a, s, 11)).collect();
        let iterations = 30;
        let start = Instant::now();
        for _ in 0..iterations {
            rocksdb
                .commit_batch(rocksdb.unwind_storage_history_indices(black_box(&indices)).unwrap())
                .unwrap();
        }
        let previous = start.elapsed();
        // Also measure the specialized path with zero cache reuse, isolating iterator reuse.
        let start = Instant::now();
        for _ in 0..iterations {
            rocksdb
                .commit_batch(rocksdb.unwind_storage_history_keys(black_box(&keys), 10).unwrap())
                .unwrap();
        }
        let specialized = start.elapsed();
        let mut cache = HealedHistoryKeys::new(STORAGE_HISTORY_HEALED_CACHE_SLOTS);
        let start = Instant::now();
        let mut checked = 0;
        for _ in 0..iterations {
            cache
                .heal_batch(&mut keys.clone(), |pending| {
                    checked += pending.len();
                    rocksdb.commit_batch(rocksdb.unwind_storage_history_keys(pending, 10)?)
                })
                .unwrap();
        }
        let cached = start.elapsed();
        let mut cold_cache_elapsed = std::time::Duration::ZERO;
        for _ in 0..iterations {
            // Reset outside the timed region to measure the full zero-hit path, including
            // filtering, sorting and publishing keys, without timing this artificial reset.
            cache.slots.fill(None);
            let start = Instant::now();
            cache
                .heal_batch(&mut keys.clone(), |pending| {
                    assert_eq!(pending.len(), keys.len());
                    rocksdb.commit_batch(rocksdb.unwind_storage_history_keys(pending, 10)?)
                })
                .unwrap();
            cold_cache_elapsed += start.elapsed();
        }
        println!("keys={} batches={iterations} previous={previous:?} specialized_no_cache={specialized:?} zero_hit_cache={cold_cache_elapsed:?} cached={:?} previous_checked={} cached_checked={checked} cache_bytes={}",
            keys.len(), cached, keys.len() * iterations,
            cache.slots.capacity() * std::mem::size_of::<Option<(Address, B256)>>());
    }

    #[test]
    fn test_first_last_empty_rocksdb() {
        let temp_dir = TempDir::new().unwrap();
        let provider = RocksDBBuilder::new(temp_dir.path())
            .with_table::<tables::TransactionHashNumbers>()
            .with_table::<tables::StoragesHistory>()
            .build()
            .unwrap();

        // Empty RocksDB, no checkpoints - should be consistent
        let first = provider.first::<tables::TransactionHashNumbers>().unwrap();
        let last = provider.last::<tables::TransactionHashNumbers>().unwrap();

        assert!(first.is_none());
        assert!(last.is_none());
    }

    #[test]
    fn test_first_last_with_data() {
        let temp_dir = TempDir::new().unwrap();
        let provider = RocksDBBuilder::new(temp_dir.path())
            .with_table::<tables::TransactionHashNumbers>()
            .build()
            .unwrap();

        // Insert some data
        let tx_hash = B256::from([1u8; 32]);
        provider.put::<tables::TransactionHashNumbers>(tx_hash, &100).unwrap();

        // RocksDB has data
        let last = provider.last::<tables::TransactionHashNumbers>().unwrap();
        assert!(last.is_some());
        assert_eq!(last.unwrap().1, 100);
    }

    #[test]
    fn test_check_consistency_empty_rocksdb_no_checkpoint_is_ok() {
        let temp_dir = TempDir::new().unwrap();
        let rocksdb = RocksDBBuilder::new(temp_dir.path()).with_default_tables().build().unwrap();

        // Create a test provider factory for MDBX
        let factory = create_test_provider_factory();
        factory.set_storage_settings_cache(StorageSettings::v2());

        let provider = factory.database_provider_ro().unwrap();

        // Empty RocksDB and no checkpoints - should be consistent (None = no unwind needed)
        let result = rocksdb.check_consistency(&provider).unwrap();
        assert_eq!(result, None);
    }

    /// Tests that `checkpoint=0` with empty `RocksDB` returns early without attempting
    /// an expensive healing loop. Previously, when `sf_tip` > `checkpoint=0`, the healer
    /// would iterate billions of transactions from static files for no effect, causing
    /// the node to hang on startup with MDBX read transaction timeouts.
    #[test]
    fn test_check_consistency_checkpoint_zero_empty_rocksdb_returns_early() {
        let temp_dir = TempDir::new().unwrap();
        let rocksdb = RocksDBBuilder::new(temp_dir.path()).with_default_tables().build().unwrap();

        let factory = create_test_provider_factory();
        factory.set_storage_settings_cache(StorageSettings::v2());

        // No checkpoints set — all default to 0 via unwrap_or(0).
        // RocksDB tables are empty.
        let provider = factory.database_provider_ro().unwrap();

        let result = rocksdb.heal_transaction_hash_numbers(&provider).unwrap();
        assert_eq!(result, None, "TransactionHashNumbers should return early at checkpoint 0");
        assert!(rocksdb.first::<tables::TransactionHashNumbers>().unwrap().is_none());

        let result = rocksdb.heal_storages_history(&provider).unwrap();
        assert_eq!(result, None, "StoragesHistory should return early at checkpoint 0");

        let result = rocksdb.heal_accounts_history(&provider).unwrap();
        assert_eq!(result, None, "AccountsHistory should return early at checkpoint 0");
        // Genesis account history entries are re-inserted
        assert_eq!(
            rocksdb.iter::<tables::AccountsHistory>().unwrap().count(),
            factory.chain_spec().genesis().alloc.len()
        );
    }

    #[test]
    fn test_check_consistency_empty_rocksdb_with_checkpoint_is_first_run() {
        let temp_dir = TempDir::new().unwrap();
        let rocksdb = RocksDBBuilder::new(temp_dir.path()).with_default_tables().build().unwrap();

        // Create a test provider factory for MDBX
        let factory = create_test_provider_factory();
        factory.set_storage_settings_cache(StorageSettings::v2());

        // Set a checkpoint indicating we should have processed up to block 100
        {
            let provider = factory.database_provider_rw().unwrap();
            provider
                .save_stage_checkpoint(StageId::TransactionLookup, StageCheckpoint::new(100))
                .unwrap();
            provider.commit().unwrap();
        }

        let provider = factory.database_provider_ro().unwrap();

        // RocksDB is empty but checkpoint says block 100 was processed.
        // Since static file tip defaults to 0 when None, and 0 < 100, an unwind is triggered.
        let result = rocksdb.check_consistency(&provider).unwrap();
        assert_eq!(result, Some(0), "Static file tip (0) behind checkpoint (100) triggers unwind");
    }

    /// Tests that when checkpoint=0 and `RocksDB` has data, all entries are pruned.
    /// This simulates a crash recovery scenario where the checkpoint was lost.
    #[test]
    fn test_check_consistency_checkpoint_zero_with_rocksdb_data_prunes_all() {
        let temp_dir = TempDir::new().unwrap();
        let rocksdb = RocksDBBuilder::new(temp_dir.path()).with_default_tables().build().unwrap();

        let factory = create_test_provider_factory();
        factory.set_storage_settings_cache(StorageSettings::v2());

        // Generate blocks with real transactions and insert them
        let mut rng = generators::rng();
        let blocks = generators::random_block_range(
            &mut rng,
            0..=2,
            BlockRangeParams { parent: Some(B256::ZERO), tx_count: 2..3, ..Default::default() },
        );

        let mut tx_hashes = Vec::new();
        {
            let provider = factory.database_provider_rw().unwrap();
            let mut tx_count = 0u64;
            for block in &blocks {
                provider
                    .insert_block(&block.clone().try_recover().expect("recover block"))
                    .unwrap();
                for tx in &block.body().transactions {
                    let hash = tx.trie_hash();
                    tx_hashes.push(hash);
                    rocksdb.put::<tables::TransactionHashNumbers>(hash, &tx_count).unwrap();
                    tx_count += 1;
                }
            }
            provider.commit().unwrap();
        }

        // Explicitly clear the checkpoints to simulate crash recovery
        {
            let provider = factory.database_provider_rw().unwrap();
            provider
                .save_stage_checkpoint(StageId::TransactionLookup, StageCheckpoint::new(0))
                .unwrap();
            provider
                .save_stage_checkpoint(StageId::IndexStorageHistory, StageCheckpoint::new(0))
                .unwrap();
            provider
                .save_stage_checkpoint(StageId::IndexAccountHistory, StageCheckpoint::new(0))
                .unwrap();
            provider.commit().unwrap();
        }

        // Verify RocksDB data exists
        assert!(rocksdb.last::<tables::TransactionHashNumbers>().unwrap().is_some());

        let provider = factory.database_provider_ro().unwrap();

        // checkpoint = 0 but RocksDB has data.
        // This means RocksDB has stale data that should be cleared.
        let result = rocksdb.check_consistency(&provider).unwrap();
        assert_eq!(result, None, "Should heal by clearing, no unwind needed");

        // Verify data was cleared
        for hash in &tx_hashes {
            assert!(
                rocksdb.get::<tables::TransactionHashNumbers>(*hash).unwrap().is_none(),
                "RocksDB should be empty after pruning"
            );
        }
    }

    #[test]
    fn test_check_consistency_storages_history_empty_with_checkpoint_is_first_run() {
        let temp_dir = TempDir::new().unwrap();
        let rocksdb = RocksDBBuilder::new(temp_dir.path()).with_default_tables().build().unwrap();

        // Create a test provider factory for MDBX
        let factory = create_test_provider_factory();
        factory.set_storage_settings_cache(StorageSettings::v2());

        // Set a checkpoint indicating we should have processed up to block 100
        {
            let provider = factory.database_provider_rw().unwrap();
            provider
                .save_stage_checkpoint(StageId::IndexStorageHistory, StageCheckpoint::new(100))
                .unwrap();
            provider.commit().unwrap();
        }

        let provider = factory.database_provider_ro().unwrap();

        // RocksDB is empty but checkpoint says block 100 was processed.
        // Since sf_tip=0 < checkpoint=100, we return unwind target of 0.
        // This should never happen in normal operation.
        let result = rocksdb.check_consistency(&provider).unwrap();
        assert_eq!(result, Some(0), "sf_tip=0 < checkpoint=100 returns unwind target");
    }

    #[test]
    fn test_check_consistency_storages_history_preserves_genesis_entries_at_checkpoint_zero(
    ) -> eyre::Result<()> {
        // Modify mainnet chainspec to include a single genesis storage slot
        let mut chain_spec = MAINNET.clone();
        Arc::make_mut(&mut chain_spec).genesis.alloc.first_entry().unwrap().get_mut().storage =
            Some(From::from([(B256::random(), B256::random())]));

        // Create a test provider factory for MDBX with NO checkpoint
        let factory = create_test_provider_factory_with_chain_spec(chain_spec);
        let rocksdb = factory.rocksdb_provider();
        factory.set_storage_settings_cache(StorageSettings::v2());

        // Insert genesis history into RocksDB
        let provider_rw = factory.database_provider_rw().unwrap();
        insert_genesis_history(&provider_rw, factory.chain_spec().genesis.alloc.iter())?;
        provider_rw.commit()?;

        let provider = factory.database_provider_ro().unwrap();

        // This should not prune anything because only genesis entries are present
        let result = rocksdb.heal_storages_history(&provider).unwrap();
        assert_eq!(result, None, "Should skip healing when only genesis entries present");

        // Verify data was NOT deleted
        assert!(
            rocksdb.iter::<tables::StoragesHistory>().unwrap().count() > 0,
            "Genesis entries should be preserved"
        );

        Ok(())
    }

    #[test]
    fn test_check_consistency_mdbx_behind_checkpoint_needs_unwind() {
        let temp_dir = TempDir::new().unwrap();
        let rocksdb = RocksDBBuilder::new(temp_dir.path()).with_default_tables().build().unwrap();

        let factory = create_test_provider_factory();
        factory.set_storage_settings_cache(StorageSettings::v2());

        // Generate blocks with real transactions (blocks 0-2, 6 transactions total)
        let mut rng = generators::rng();
        let blocks = generators::random_block_range(
            &mut rng,
            0..=2,
            BlockRangeParams { parent: Some(B256::ZERO), tx_count: 2..3, ..Default::default() },
        );

        {
            let provider = factory.database_provider_rw().unwrap();
            let mut tx_count = 0u64;
            for block in &blocks {
                provider
                    .insert_block(&block.clone().try_recover().expect("recover block"))
                    .unwrap();
                for tx in &block.body().transactions {
                    let hash = tx.trie_hash();
                    rocksdb.put::<tables::TransactionHashNumbers>(hash, &tx_count).unwrap();
                    tx_count += 1;
                }
            }
            provider.commit().unwrap();
        }

        // Set checkpoint to block 10 (beyond our actual data at block 2)
        // sf_tip is at block 2, checkpoint is at block 10
        // Since sf_tip < checkpoint, we need to unwind to sf_tip
        {
            let provider = factory.database_provider_rw().unwrap();
            provider
                .save_stage_checkpoint(StageId::TransactionLookup, StageCheckpoint::new(10))
                .unwrap();
            // Reset history checkpoints so they don't interfere
            provider
                .save_stage_checkpoint(StageId::IndexStorageHistory, StageCheckpoint::new(0))
                .unwrap();
            provider
                .save_stage_checkpoint(StageId::IndexAccountHistory, StageCheckpoint::new(0))
                .unwrap();
            provider.commit().unwrap();
        }

        let provider = factory.database_provider_ro().unwrap();

        // sf_tip (2) < checkpoint (10), so unwind to sf_tip is needed
        let result = rocksdb.check_consistency(&provider).unwrap();
        assert_eq!(result, Some(2), "sf_tip < checkpoint requires unwind to sf_tip");
    }

    #[test]
    fn test_check_consistency_rocksdb_ahead_of_checkpoint_prunes_excess() {
        let temp_dir = TempDir::new().unwrap();
        let rocksdb = RocksDBBuilder::new(temp_dir.path()).with_default_tables().build().unwrap();

        // Create a test provider factory for MDBX
        let factory = create_test_provider_factory();
        factory.set_storage_settings_cache(StorageSettings::v2());

        // Generate blocks with real transactions:
        // Blocks 0-5, each with 2 transactions = 12 total transactions (0-11)
        let mut rng = generators::rng();
        let blocks = generators::random_block_range(
            &mut rng,
            0..=5,
            BlockRangeParams { parent: Some(B256::ZERO), tx_count: 2..3, ..Default::default() },
        );

        // Track which hashes belong to which blocks
        let mut tx_hashes = Vec::new();
        let mut tx_count = 0u64;
        {
            let provider = factory.database_provider_rw().unwrap();
            // Insert ALL blocks (0-5) to write transactions to static files
            for block in &blocks {
                provider
                    .insert_block(&block.clone().try_recover().expect("recover block"))
                    .unwrap();
                for tx in &block.body().transactions {
                    let hash = tx.trie_hash();
                    tx_hashes.push(hash);
                    rocksdb.put::<tables::TransactionHashNumbers>(hash, &tx_count).unwrap();
                    tx_count += 1;
                }
            }
            provider.commit().unwrap();
        }

        // Simulate crash recovery scenario:
        // MDBX was unwound to block 2, but RocksDB and static files still have more data.
        // Remove TransactionBlocks entries for blocks 3-5 to simulate MDBX unwind.
        {
            let provider = factory.database_provider_rw().unwrap();
            // Delete TransactionBlocks entries for tx > 5 (i.e., for blocks 3-5)
            // TransactionBlocks maps last_tx_in_block -> block_number
            // After unwind, only entries for blocks 0-2 should remain (tx 5 -> block 2)
            let mut cursor = provider.tx_ref().cursor_write::<tables::TransactionBlocks>().unwrap();
            // Walk and delete entries where block > 2
            let mut to_delete = Vec::new();
            let mut walker = cursor.walk(Some(0)).unwrap();
            while let Some((tx_num, block_num)) = walker.next().transpose().unwrap() {
                if block_num > 2 {
                    to_delete.push(tx_num);
                }
            }
            drop(walker);
            for tx_num in to_delete {
                cursor.seek_exact(tx_num).unwrap();
                cursor.delete_current().unwrap();
            }

            // Set checkpoint to block 2
            provider
                .save_stage_checkpoint(StageId::TransactionLookup, StageCheckpoint::new(2))
                .unwrap();
            // Reset history checkpoints so they don't interfere
            provider
                .save_stage_checkpoint(StageId::IndexStorageHistory, StageCheckpoint::new(0))
                .unwrap();
            provider
                .save_stage_checkpoint(StageId::IndexAccountHistory, StageCheckpoint::new(0))
                .unwrap();
            provider.commit().unwrap();
        }

        let provider = factory.database_provider_ro().unwrap();

        // RocksDB has tx hashes for all blocks (0-5)
        // MDBX TransactionBlocks only goes up to tx 5 (block 2)
        // Static files have data for all txs (0-11)
        // This means RocksDB is ahead and should prune entries for tx 6-11
        let result = rocksdb.check_consistency(&provider).unwrap();
        assert_eq!(result, None, "Should heal by pruning, no unwind needed");

        // Verify: hashes for blocks 0-2 (tx 0-5) should remain, blocks 3-5 (tx 6-11) should be
        // pruned First 6 hashes should remain
        for (i, hash) in tx_hashes.iter().take(6).enumerate() {
            assert!(
                rocksdb.get::<tables::TransactionHashNumbers>(*hash).unwrap().is_some(),
                "tx {} should remain",
                i
            );
        }
        // Last 6 hashes should be pruned
        for (i, hash) in tx_hashes.iter().skip(6).enumerate() {
            assert!(
                rocksdb.get::<tables::TransactionHashNumbers>(*hash).unwrap().is_none(),
                "tx {} should be pruned",
                i + 6
            );
        }
    }

    #[test]
    fn test_check_consistency_storages_history_sentinel_only_with_checkpoint_is_first_run() {
        let temp_dir = TempDir::new().unwrap();
        let rocksdb = RocksDBBuilder::new(temp_dir.path()).with_default_tables().build().unwrap();

        // Insert ONLY sentinel entries (highest_block_number = u64::MAX)
        // This simulates a scenario where history tracking started but no shards were completed
        let key_sentinel_1 = StorageShardedKey::new(Address::ZERO, B256::ZERO, u64::MAX);
        let key_sentinel_2 = StorageShardedKey::new(Address::random(), B256::random(), u64::MAX);
        let block_list = BlockNumberList::new_pre_sorted([10, 20, 30]);
        rocksdb.put::<tables::StoragesHistory>(key_sentinel_1, &block_list).unwrap();
        rocksdb.put::<tables::StoragesHistory>(key_sentinel_2, &block_list).unwrap();

        // Verify entries exist (not empty table)
        assert!(rocksdb.first::<tables::StoragesHistory>().unwrap().is_some());

        // Create a test provider factory for MDBX
        let factory = create_test_provider_factory();
        factory.set_storage_settings_cache(StorageSettings::v2());

        // Set a checkpoint indicating we should have processed up to block 100
        {
            let provider = factory.database_provider_rw().unwrap();
            provider
                .save_stage_checkpoint(StageId::IndexStorageHistory, StageCheckpoint::new(100))
                .unwrap();
            provider.commit().unwrap();
        }

        let provider = factory.database_provider_ro().unwrap();

        // RocksDB has only sentinel entries but checkpoint is set.
        // Since sf_tip=0 < checkpoint=100, we return unwind target of 0.
        // This should never happen in normal operation.
        let result = rocksdb.check_consistency(&provider).unwrap();
        assert_eq!(result, Some(0), "sf_tip=0 < checkpoint=100 returns unwind target");
    }

    #[test]
    fn test_check_consistency_accounts_history_sentinel_only_with_checkpoint_is_first_run() {
        use reth_db_api::models::ShardedKey;

        let temp_dir = TempDir::new().unwrap();
        let rocksdb = RocksDBBuilder::new(temp_dir.path()).with_default_tables().build().unwrap();

        // Insert ONLY sentinel entries (highest_block_number = u64::MAX)
        let key_sentinel_1 = ShardedKey::new(Address::ZERO, u64::MAX);
        let key_sentinel_2 = ShardedKey::new(Address::random(), u64::MAX);
        let block_list = BlockNumberList::new_pre_sorted([10, 20, 30]);
        rocksdb.put::<tables::AccountsHistory>(key_sentinel_1, &block_list).unwrap();
        rocksdb.put::<tables::AccountsHistory>(key_sentinel_2, &block_list).unwrap();

        // Verify entries exist (not empty table)
        assert!(rocksdb.first::<tables::AccountsHistory>().unwrap().is_some());

        // Create a test provider factory for MDBX
        let factory = create_test_provider_factory();
        factory.set_storage_settings_cache(StorageSettings::v2());

        // Set a checkpoint indicating we should have processed up to block 100
        {
            let provider = factory.database_provider_rw().unwrap();
            provider
                .save_stage_checkpoint(StageId::IndexAccountHistory, StageCheckpoint::new(100))
                .unwrap();
            provider.commit().unwrap();
        }

        let provider = factory.database_provider_ro().unwrap();

        // RocksDB has only sentinel entries but checkpoint is set.
        // Since sf_tip=0 < checkpoint=100, we return unwind target of 0.
        // This should never happen in normal operation.
        let result = rocksdb.check_consistency(&provider).unwrap();
        assert_eq!(result, Some(0), "sf_tip=0 < checkpoint=100 returns unwind target");
    }

    /// Test that pruning works by fetching transactions and computing their hashes,
    /// rather than iterating all rows. This test uses random blocks with unique
    /// transactions so we can verify the correct entries are pruned.
    #[test]
    fn test_prune_transaction_hash_numbers_by_range() {
        let temp_dir = TempDir::new().unwrap();
        let rocksdb = RocksDBBuilder::new(temp_dir.path())
            .with_table::<tables::TransactionHashNumbers>()
            .build()
            .unwrap();

        // Create a test provider factory for MDBX
        let factory = create_test_provider_factory();
        factory.set_storage_settings_cache(StorageSettings::v2());

        // Generate random blocks with unique transactions
        // Block 0 (genesis) has no transactions
        // Blocks 1-5 each have 2 transactions = 10 transactions total
        let mut rng = generators::rng();
        let blocks = generators::random_block_range(
            &mut rng,
            0..=5,
            BlockRangeParams { parent: Some(B256::ZERO), tx_count: 2..3, ..Default::default() },
        );

        // Insert blocks into the database
        let mut tx_count = 0u64;
        let mut tx_hashes = Vec::new();
        {
            let provider = factory.database_provider_rw().unwrap();

            for block in &blocks {
                provider
                    .insert_block(&block.clone().try_recover().expect("recover block"))
                    .unwrap();

                // Store transaction hash -> tx_number mappings in RocksDB
                for tx in &block.body().transactions {
                    let hash = tx.trie_hash();
                    tx_hashes.push(hash);
                    rocksdb.put::<tables::TransactionHashNumbers>(hash, &tx_count).unwrap();
                    tx_count += 1;
                }
            }

            // Set checkpoint to block 2 (meaning we should only have tx hashes for blocks 0-2)
            // Blocks 0, 1, 2 have 6 transactions (2 each), so tx 0-5 should remain
            provider
                .save_stage_checkpoint(StageId::TransactionLookup, StageCheckpoint::new(2))
                .unwrap();
            provider.commit().unwrap();
        }

        // At this point:
        // - RocksDB has tx hashes for blocks 0-5 (10 total: 2 per block)
        // - Checkpoint says we only processed up to block 2
        // - We need to prune tx hashes for blocks 3, 4, 5 (tx 6-9)

        // Verify RocksDB has the expected number of entries before pruning
        let rocksdb_count_before: usize =
            rocksdb.iter::<tables::TransactionHashNumbers>().unwrap().count();
        assert_eq!(
            rocksdb_count_before, tx_count as usize,
            "RocksDB should have all {} transaction hashes before pruning",
            tx_count
        );

        let provider = factory.database_provider_ro().unwrap();

        // Verify we can fetch transactions by tx range
        let all_txs = provider.transactions_by_tx_range(0..tx_count).unwrap();
        assert_eq!(all_txs.len(), tx_count as usize, "Should be able to fetch all transactions");

        // Verify the hashes match between what we stored and what we compute from fetched txs
        for (i, tx) in all_txs.iter().enumerate() {
            let computed_hash = tx.trie_hash();
            assert_eq!(
                computed_hash, tx_hashes[i],
                "Hash mismatch for tx {}: stored {:?} vs computed {:?}",
                i, tx_hashes[i], computed_hash
            );
        }

        // Blocks 0, 1, 2 have 2 tx each = 6 tx total (indices 0-5)
        // We want to keep tx 0-5, prune tx 6-9
        let max_tx_to_keep = 5u64;
        let tx_to_prune_start = max_tx_to_keep + 1;

        // Prune transactions 6-9 (blocks 3-5)
        rocksdb
            .prune_transaction_hash_numbers_in_range(
                &provider,
                tx_to_prune_start..=(tx_count - 1),
                2,
            )
            .expect("prune should succeed");

        // Verify: transactions 0-5 should remain, 6-9 should be pruned
        let mut remaining_count = 0;
        for result in rocksdb.iter::<tables::TransactionHashNumbers>().unwrap() {
            let (_hash, tx_num) = result.unwrap();
            assert!(
                tx_num <= max_tx_to_keep,
                "Transaction {} should have been pruned (> {})",
                tx_num,
                max_tx_to_keep
            );
            remaining_count += 1;
        }
        assert_eq!(
            remaining_count,
            (max_tx_to_keep + 1) as usize,
            "Should have {} transactions (0-{})",
            max_tx_to_keep + 1,
            max_tx_to_keep
        );
    }

    #[test]
    fn test_check_consistency_accounts_history_empty_with_checkpoint_is_first_run() {
        let temp_dir = TempDir::new().unwrap();
        let rocksdb = RocksDBBuilder::new(temp_dir.path()).with_default_tables().build().unwrap();

        // Create a test provider factory for MDBX
        let factory = create_test_provider_factory();
        factory.set_storage_settings_cache(StorageSettings::v2());

        // Set a checkpoint indicating we should have processed up to block 100
        {
            let provider = factory.database_provider_rw().unwrap();
            provider
                .save_stage_checkpoint(StageId::IndexAccountHistory, StageCheckpoint::new(100))
                .unwrap();
            provider.commit().unwrap();
        }

        let provider = factory.database_provider_ro().unwrap();

        // RocksDB is empty but checkpoint says block 100 was processed.
        // Since sf_tip=0 < checkpoint=100, we return unwind target of 0.
        // This should never happen in normal operation.
        let result = rocksdb.check_consistency(&provider).unwrap();
        assert_eq!(result, Some(0), "sf_tip=0 < checkpoint=100 returns unwind target");
    }

    #[test]
    fn test_check_consistency_accounts_history_preserves_genesis_entries_at_checkpoint_zero(
    ) -> eyre::Result<()> {
        // Create a test provider factory for MDBX with NO checkpoint
        let factory = create_test_provider_factory();
        factory.set_storage_settings_cache(StorageSettings::v2());
        let rocksdb = factory.rocksdb_provider();

        // Insert genesis history into RocksDB
        let provider_rw = factory.database_provider_rw().unwrap();
        insert_genesis_history(&provider_rw, factory.chain_spec().genesis.alloc.iter())?;
        provider_rw.commit()?;

        let provider = factory.database_provider_ro().unwrap();

        // This should not prune anything because only genesis entries are present
        let result = rocksdb.check_consistency(&provider).unwrap();
        assert_eq!(result, None, "Should heal by pruning, no unwind needed");

        // Verify data was NOT deleted
        assert!(
            rocksdb.iter::<tables::AccountsHistory>().unwrap().count() > 0,
            "Genesis entries should be preserved"
        );

        Ok(())
    }

    #[test]
    fn test_check_consistency_accounts_history_sf_tip_equals_checkpoint_no_action() {
        use reth_db::models::AccountBeforeTx;
        use reth_db_api::models::ShardedKey;
        use reth_static_file_types::StaticFileSegment;

        let temp_dir = TempDir::new().unwrap();
        let rocksdb = RocksDBBuilder::new(temp_dir.path()).with_default_tables().build().unwrap();

        // Insert some AccountsHistory entries with various highest_block_numbers
        let key1 = ShardedKey::new(Address::ZERO, 50);
        let key2 = ShardedKey::new(Address::random(), 75);
        let key3 = ShardedKey::new(Address::random(), u64::MAX); // sentinel
        let block_list1 = BlockNumberList::new_pre_sorted([10, 20, 30, 50]);
        let block_list2 = BlockNumberList::new_pre_sorted([40, 60, 75]);
        let block_list3 = BlockNumberList::new_pre_sorted([80, 90, 100]);
        rocksdb.put::<tables::AccountsHistory>(key1, &block_list1).unwrap();
        rocksdb.put::<tables::AccountsHistory>(key2, &block_list2).unwrap();
        rocksdb.put::<tables::AccountsHistory>(key3, &block_list3).unwrap();

        // Capture RocksDB state before consistency check
        let entries_before: Vec<_> =
            rocksdb.iter::<tables::AccountsHistory>().unwrap().map(|r| r.unwrap()).collect();
        assert_eq!(entries_before.len(), 3, "Should have 3 entries before check");

        // Create a test provider factory for MDBX
        let factory = create_test_provider_factory();
        factory.set_storage_settings_cache(StorageSettings::v2());

        // Write account changesets to static files for blocks 0-100
        {
            let sf_provider = factory.static_file_provider();
            let mut writer =
                sf_provider.latest_writer(StaticFileSegment::AccountChangeSets).unwrap();

            for block_num in 0..=100 {
                let changeset = vec![AccountBeforeTx { address: Address::random(), info: None }];
                writer.append_account_changeset(changeset, block_num).unwrap();
            }

            writer.commit().unwrap();
        }

        // Set IndexAccountHistory checkpoint to block 100 (same as sf_tip)
        {
            let provider = factory.database_provider_rw().unwrap();
            provider
                .save_stage_checkpoint(StageId::IndexAccountHistory, StageCheckpoint::new(100))
                .unwrap();
            provider.commit().unwrap();
        }

        let provider = factory.database_provider_ro().unwrap();

        // Verify sf_tip equals checkpoint (both at 100)
        let sf_tip = provider
            .static_file_provider()
            .get_highest_static_file_block(StaticFileSegment::AccountChangeSets)
            .unwrap();
        assert_eq!(sf_tip, 100, "Static file tip should be 100");

        // Run check_consistency - should return None (no unwind needed)
        let result = rocksdb.check_consistency(&provider).unwrap();
        assert_eq!(result, None, "sf_tip == checkpoint should not require unwind");

        // Verify NO entries are deleted - RocksDB state unchanged
        let entries_after: Vec<_> =
            rocksdb.iter::<tables::AccountsHistory>().unwrap().map(|r| r.unwrap()).collect();

        assert_eq!(
            entries_after.len(),
            entries_before.len(),
            "RocksDB entry count should be unchanged when sf_tip == checkpoint"
        );

        // Verify exact entries are preserved
        for (before, after) in entries_before.iter().zip(entries_after.iter()) {
            assert_eq!(before.0.key, after.0.key, "Entry key should be unchanged");
            assert_eq!(
                before.0.highest_block_number, after.0.highest_block_number,
                "Entry highest_block_number should be unchanged"
            );
            assert_eq!(before.1, after.1, "Entry block list should be unchanged");
        }
    }

    /// Tests `StoragesHistory` changeset-based healing with enough blocks to trigger batching.
    ///
    /// Scenario:
    /// 1. Generate 15,000 blocks worth of storage changeset data (to exceed the 10k batch size)
    /// 2. Each block has 1 storage change (address + slot + value)
    /// 3. Write storage changesets to static files for all 15k blocks
    /// 4. Set `IndexStorageHistory` checkpoint to block 5000
    /// 5. Insert stale `StoragesHistory` entries in `RocksDB` for (address, slot) pairs that
    ///    changed in blocks 5001-15000
    /// 6. Run `check_consistency`
    /// 7. Verify stale entries for blocks > 5000 are pruned and batching worked
    #[test]
    fn test_check_consistency_storages_history_heals_via_changesets_large_range() {
        use alloy_primitives::U256;
        use reth_db_api::models::StorageBeforeTx;

        const TOTAL_BLOCKS: u64 = 15_000;
        const CHECKPOINT_BLOCK: u64 = 5_000;

        let temp_dir = TempDir::new().unwrap();
        let rocksdb = RocksDBBuilder::new(temp_dir.path()).with_default_tables().build().unwrap();

        let factory = create_test_provider_factory();
        factory.set_storage_settings_cache(StorageSettings::v2());

        // Helper to generate address from block number (reuses stack arrays)
        #[inline]
        fn make_address(block_num: u64) -> Address {
            let mut addr_bytes = [0u8; 20];
            addr_bytes[0..8].copy_from_slice(&block_num.to_le_bytes());
            Address::from(addr_bytes)
        }

        // Helper to generate slot from block number (reuses stack arrays)
        #[inline]
        fn make_slot(block_num: u64) -> B256 {
            let mut slot_bytes = [0u8; 32];
            slot_bytes[0..8].copy_from_slice(&block_num.to_le_bytes());
            B256::from(slot_bytes)
        }

        // Write storage changesets to static files for 15k blocks.
        // Each block has 1 storage change with a unique (address, slot) pair.
        {
            let sf_provider = factory.static_file_provider();
            let mut writer =
                sf_provider.latest_writer(StaticFileSegment::StorageChangeSets).unwrap();

            // Reuse changeset vec to avoid repeated allocations
            let mut changeset = Vec::with_capacity(1);

            for block_num in 0..TOTAL_BLOCKS {
                changeset.clear();
                changeset.push(StorageBeforeTx {
                    address: make_address(block_num),
                    key: make_slot(block_num),
                    value: U256::from(block_num),
                });

                writer.append_storage_changeset(changeset.clone(), block_num).unwrap();
            }

            writer.commit().unwrap();
        }

        // Verify static files have data up to block 14999
        {
            let sf_provider = factory.static_file_provider();
            let highest = sf_provider
                .get_highest_static_file_block(StaticFileSegment::StorageChangeSets)
                .unwrap();
            assert_eq!(highest, TOTAL_BLOCKS - 1, "Static files should have blocks 0..14999");
        }

        // Set IndexStorageHistory checkpoint to block 5000
        {
            let provider = factory.database_provider_rw().unwrap();
            provider
                .save_stage_checkpoint(
                    StageId::IndexStorageHistory,
                    StageCheckpoint::new(CHECKPOINT_BLOCK),
                )
                .unwrap();
            provider.commit().unwrap();
        }

        // Insert stale StoragesHistory entries for blocks 5001-14999
        // These are (address, slot) pairs that changed after the checkpoint
        for block_num in (CHECKPOINT_BLOCK + 1)..TOTAL_BLOCKS {
            let key =
                StorageShardedKey::new(make_address(block_num), make_slot(block_num), block_num);
            let block_list = BlockNumberList::new_pre_sorted([block_num]);
            rocksdb.put::<tables::StoragesHistory>(key, &block_list).unwrap();
        }

        // Verify RocksDB has stale entries before healing
        let count_before: usize = rocksdb.iter::<tables::StoragesHistory>().unwrap().count();
        assert_eq!(
            count_before,
            (TOTAL_BLOCKS - CHECKPOINT_BLOCK - 1) as usize,
            "Should have {} stale entries before healing",
            TOTAL_BLOCKS - CHECKPOINT_BLOCK - 1
        );

        // Run check_consistency - this should heal by pruning stale entries
        let provider = factory.database_provider_ro().unwrap();
        let result = rocksdb.check_consistency(&provider).unwrap();
        assert_eq!(result, None, "Should heal via changesets, no unwind needed");

        // Verify all stale entries were pruned
        // After healing, entries with highest_block_number > checkpoint should be gone
        let mut remaining_stale = 0;
        for result in rocksdb.iter::<tables::StoragesHistory>().unwrap() {
            let (key, _) = result.unwrap();
            if key.sharded_key.highest_block_number > CHECKPOINT_BLOCK {
                remaining_stale += 1;
            }
        }
        assert_eq!(
            remaining_stale, 0,
            "All stale entries (block > {}) should be pruned",
            CHECKPOINT_BLOCK
        );
    }

    /// Tests that healing preserves entries at exactly the checkpoint block.
    ///
    /// This catches off-by-one bugs where checkpoint block data is incorrectly deleted.
    #[test]
    fn test_check_consistency_storages_history_preserves_checkpoint_block() {
        use alloy_primitives::U256;
        use reth_db_api::models::StorageBeforeTx;

        const CHECKPOINT_BLOCK: u64 = 100;
        const SF_TIP: u64 = 200;

        let temp_dir = TempDir::new().unwrap();
        let rocksdb = RocksDBBuilder::new(temp_dir.path()).with_default_tables().build().unwrap();

        let factory = create_test_provider_factory();
        factory.set_storage_settings_cache(StorageSettings::v2());

        let checkpoint_addr = Address::repeat_byte(0xAA);
        let checkpoint_slot = B256::repeat_byte(0xBB);
        let stale_addr = Address::repeat_byte(0xCC);
        let stale_slot = B256::repeat_byte(0xDD);

        // Write storage changesets to static files
        {
            let sf_provider = factory.static_file_provider();
            let mut writer =
                sf_provider.latest_writer(StaticFileSegment::StorageChangeSets).unwrap();

            for block_num in 0..=SF_TIP {
                let changeset = if block_num == CHECKPOINT_BLOCK {
                    vec![StorageBeforeTx {
                        address: checkpoint_addr,
                        key: checkpoint_slot,
                        value: U256::from(block_num),
                    }]
                } else if block_num > CHECKPOINT_BLOCK {
                    vec![StorageBeforeTx {
                        address: stale_addr,
                        key: stale_slot,
                        value: U256::from(block_num),
                    }]
                } else {
                    vec![StorageBeforeTx {
                        address: Address::ZERO,
                        key: B256::ZERO,
                        value: U256::ZERO,
                    }]
                };
                writer.append_storage_changeset(changeset, block_num).unwrap();
            }
            writer.commit().unwrap();
        }

        // Set checkpoint
        {
            let provider = factory.database_provider_rw().unwrap();
            provider
                .save_stage_checkpoint(
                    StageId::IndexStorageHistory,
                    StageCheckpoint::new(CHECKPOINT_BLOCK),
                )
                .unwrap();
            provider.commit().unwrap();
        }

        // Insert entry AT the checkpoint block (should be preserved)
        let checkpoint_key =
            StorageShardedKey::new(checkpoint_addr, checkpoint_slot, CHECKPOINT_BLOCK);
        let checkpoint_list = BlockNumberList::new_pre_sorted([CHECKPOINT_BLOCK]);
        rocksdb.put::<tables::StoragesHistory>(checkpoint_key.clone(), &checkpoint_list).unwrap();

        // Insert stale entry AFTER the checkpoint (should be removed)
        let stale_key = StorageShardedKey::new(stale_addr, stale_slot, SF_TIP);
        let stale_list = BlockNumberList::new_pre_sorted([CHECKPOINT_BLOCK + 1, SF_TIP]);
        rocksdb.put::<tables::StoragesHistory>(stale_key.clone(), &stale_list).unwrap();

        // Run healing
        let provider = factory.database_provider_ro().unwrap();
        let result = rocksdb.check_consistency(&provider).unwrap();
        assert_eq!(result, None, "Should heal without unwind");

        // Verify checkpoint block entry is PRESERVED
        let preserved = rocksdb.get::<tables::StoragesHistory>(checkpoint_key).unwrap();
        assert!(preserved.is_some(), "Entry at checkpoint block should be preserved, not deleted");

        // Verify stale entry is removed or unwound
        let stale = rocksdb.get::<tables::StoragesHistory>(stale_key).unwrap();
        assert!(stale.is_none(), "Stale entry after checkpoint should be removed");
    }

    /// Tests `AccountsHistory` changeset-based healing with enough blocks to trigger batching.
    ///
    /// Scenario:
    /// 1. Generate 15,000 blocks worth of account changeset data (to exceed the 10k batch size)
    /// 2. Each block has 1 account change (simple - just random addresses)
    /// 3. Write account changesets to static files for all 15k blocks
    /// 4. Set `IndexAccountHistory` checkpoint to block 5000
    /// 5. Insert stale `AccountsHistory` entries in `RocksDB` for addresses that changed in blocks
    ///    5001-15000
    /// 6. Run `check_consistency`
    /// 7. Verify:
    ///    - Stale entries for blocks > 5000 are pruned
    ///    - The batching worked (no OOM, completed successfully)
    #[test]
    fn test_check_consistency_accounts_history_heals_via_changesets_large_range() {
        use reth_db::models::AccountBeforeTx;
        use reth_db_api::models::ShardedKey;
        use reth_static_file_types::StaticFileSegment;

        let temp_dir = TempDir::new().unwrap();
        let rocksdb = RocksDBBuilder::new(temp_dir.path()).with_default_tables().build().unwrap();

        // Create test provider factory
        let factory = create_test_provider_factory();
        factory.set_storage_settings_cache(StorageSettings::v2());

        const TOTAL_BLOCKS: u64 = 15_000;
        const CHECKPOINT_BLOCK: u64 = 5_000;

        // Helper to generate address from block number (avoids pre-allocating 15k addresses)
        #[inline]
        fn make_address(block_num: u64) -> Address {
            let mut addr = Address::ZERO;
            addr.0[0..8].copy_from_slice(&block_num.to_le_bytes());
            addr
        }

        // Write account changesets to static files for all 15k blocks
        {
            let sf_provider = factory.static_file_provider();
            let mut writer =
                sf_provider.latest_writer(StaticFileSegment::AccountChangeSets).unwrap();

            // Reuse changeset vec to avoid repeated allocations
            let mut changeset = Vec::with_capacity(1);

            for block_num in 0..TOTAL_BLOCKS {
                changeset.clear();
                changeset.push(AccountBeforeTx { address: make_address(block_num), info: None });
                writer.append_account_changeset(changeset.clone(), block_num).unwrap();
            }

            writer.commit().unwrap();
        }

        // Insert stale AccountsHistory entries in RocksDB for addresses that changed
        // in blocks 5001-15000 (i.e., blocks after the checkpoint)
        // These should be pruned by check_consistency
        for block_num in (CHECKPOINT_BLOCK + 1)..TOTAL_BLOCKS {
            let key = ShardedKey::new(make_address(block_num), block_num);
            let block_list = BlockNumberList::new_pre_sorted([block_num]);
            rocksdb.put::<tables::AccountsHistory>(key, &block_list).unwrap();
        }

        // Also insert some valid entries for blocks <= 5000 that should NOT be pruned
        for block_num in [100u64, 500, 1000, 2500, 5000] {
            let key = ShardedKey::new(make_address(block_num), block_num);
            let block_list = BlockNumberList::new_pre_sorted([block_num]);
            rocksdb.put::<tables::AccountsHistory>(key, &block_list).unwrap();
        }

        // Verify we have entries before healing
        let entries_before: usize = rocksdb.iter::<tables::AccountsHistory>().unwrap().count();
        let stale_count = (TOTAL_BLOCKS - CHECKPOINT_BLOCK - 1) as usize;
        let valid_count = 5usize;
        assert_eq!(
            entries_before,
            stale_count + valid_count,
            "Should have {} stale + {} valid entries before healing",
            stale_count,
            valid_count
        );

        // Set IndexAccountHistory checkpoint to block 5000
        {
            let provider = factory.database_provider_rw().unwrap();
            provider
                .save_stage_checkpoint(
                    StageId::IndexAccountHistory,
                    StageCheckpoint::new(CHECKPOINT_BLOCK),
                )
                .unwrap();
            provider.commit().unwrap();
        }

        let provider = factory.database_provider_ro().unwrap();

        // Verify sf_tip > checkpoint
        let sf_tip = provider
            .static_file_provider()
            .get_highest_static_file_block(StaticFileSegment::AccountChangeSets)
            .unwrap();
        assert_eq!(sf_tip, TOTAL_BLOCKS - 1, "Static file tip should be 14999");
        assert!(sf_tip > CHECKPOINT_BLOCK, "sf_tip should be > checkpoint to trigger healing");

        // Run check_consistency - this should trigger batched changeset-based healing
        let result = rocksdb.check_consistency(&provider).unwrap();
        assert_eq!(result, None, "Healing should succeed without requiring unwind");

        // Verify: all stale entries for blocks > 5000 should be pruned
        // Count remaining entries with highest_block_number > checkpoint
        let mut remaining_stale = 0;
        for result in rocksdb.iter::<tables::AccountsHistory>().unwrap() {
            let (key, _) = result.unwrap();
            if key.highest_block_number > CHECKPOINT_BLOCK && key.highest_block_number != u64::MAX {
                remaining_stale += 1;
            }
        }
        assert_eq!(
            remaining_stale, 0,
            "All stale entries (block > {}) should be pruned",
            CHECKPOINT_BLOCK
        );
    }

    /// Tests that accounts history healing preserves entries at exactly the checkpoint block.
    #[test]
    fn test_check_consistency_accounts_history_preserves_checkpoint_block() {
        use reth_db::models::AccountBeforeTx;
        use reth_db_api::models::ShardedKey;

        const CHECKPOINT_BLOCK: u64 = 100;
        const SF_TIP: u64 = 200;

        let temp_dir = TempDir::new().unwrap();
        let rocksdb = RocksDBBuilder::new(temp_dir.path()).with_default_tables().build().unwrap();

        let factory = create_test_provider_factory();
        factory.set_storage_settings_cache(StorageSettings::v2());

        let checkpoint_addr = Address::repeat_byte(0xAA);
        let stale_addr = Address::repeat_byte(0xCC);

        // Write account changesets to static files
        {
            let sf_provider = factory.static_file_provider();
            let mut writer =
                sf_provider.latest_writer(StaticFileSegment::AccountChangeSets).unwrap();

            for block_num in 0..=SF_TIP {
                let changeset = if block_num == CHECKPOINT_BLOCK {
                    vec![AccountBeforeTx { address: checkpoint_addr, info: None }]
                } else if block_num > CHECKPOINT_BLOCK {
                    vec![AccountBeforeTx { address: stale_addr, info: None }]
                } else {
                    vec![AccountBeforeTx { address: Address::ZERO, info: None }]
                };
                writer.append_account_changeset(changeset, block_num).unwrap();
            }
            writer.commit().unwrap();
        }

        // Set checkpoint
        {
            let provider = factory.database_provider_rw().unwrap();
            provider
                .save_stage_checkpoint(
                    StageId::IndexAccountHistory,
                    StageCheckpoint::new(CHECKPOINT_BLOCK),
                )
                .unwrap();
            provider.commit().unwrap();
        }

        // Insert entry AT the checkpoint block (should be preserved)
        let checkpoint_key = ShardedKey::new(checkpoint_addr, CHECKPOINT_BLOCK);
        let checkpoint_list = BlockNumberList::new_pre_sorted([CHECKPOINT_BLOCK]);
        rocksdb.put::<tables::AccountsHistory>(checkpoint_key.clone(), &checkpoint_list).unwrap();

        // Insert stale entry AFTER the checkpoint (should be removed)
        let stale_key = ShardedKey::new(stale_addr, SF_TIP);
        let stale_list = BlockNumberList::new_pre_sorted([CHECKPOINT_BLOCK + 1, SF_TIP]);
        rocksdb.put::<tables::AccountsHistory>(stale_key.clone(), &stale_list).unwrap();

        // Run healing
        let provider = factory.database_provider_ro().unwrap();
        let result = rocksdb.check_consistency(&provider).unwrap();
        assert_eq!(result, None, "Should heal without unwind");

        // Verify checkpoint block entry is PRESERVED
        let preserved = rocksdb.get::<tables::AccountsHistory>(checkpoint_key).unwrap();
        assert!(preserved.is_some(), "Entry at checkpoint block should be preserved, not deleted");

        // Verify stale entry is removed or unwound
        let stale = rocksdb.get::<tables::AccountsHistory>(stale_key).unwrap();
        assert!(stale.is_none(), "Stale entry after checkpoint should be removed");
    }

    #[test]
    fn test_check_consistency_storages_history_sf_tip_equals_checkpoint_no_action() {
        use alloy_primitives::U256;
        use reth_db::models::StorageBeforeTx;
        use reth_static_file_types::StaticFileSegment;

        let temp_dir = TempDir::new().unwrap();
        let rocksdb = RocksDBBuilder::new(temp_dir.path()).with_default_tables().build().unwrap();

        // Insert StoragesHistory entries into RocksDB
        let key1 = StorageShardedKey::new(Address::ZERO, B256::ZERO, 50);
        let key2 = StorageShardedKey::new(Address::random(), B256::random(), 80);
        let block_list1 = BlockNumberList::new_pre_sorted([10, 20, 30, 50]);
        let block_list2 = BlockNumberList::new_pre_sorted([40, 60, 80]);
        rocksdb.put::<tables::StoragesHistory>(key1, &block_list1).unwrap();
        rocksdb.put::<tables::StoragesHistory>(key2, &block_list2).unwrap();

        // Capture entries before consistency check
        let entries_before: Vec<_> =
            rocksdb.iter::<tables::StoragesHistory>().unwrap().map(|r| r.unwrap()).collect();

        // Create a test provider factory
        let factory = create_test_provider_factory();
        factory.set_storage_settings_cache(StorageSettings::v2());

        // Write storage changesets to static files for blocks 0-100
        {
            let sf_provider = factory.static_file_provider();
            let mut writer =
                sf_provider.latest_writer(StaticFileSegment::StorageChangeSets).unwrap();

            for block_num in 0..=100u64 {
                let changeset = vec![StorageBeforeTx {
                    address: Address::ZERO,
                    key: B256::with_last_byte(block_num as u8),
                    value: U256::from(block_num),
                }];
                writer.append_storage_changeset(changeset, block_num).unwrap();
            }
            writer.commit().unwrap();
        }

        // Set IndexStorageHistory checkpoint to block 100 (same as sf_tip)
        {
            let provider = factory.database_provider_rw().unwrap();
            provider
                .save_stage_checkpoint(StageId::IndexStorageHistory, StageCheckpoint::new(100))
                .unwrap();
            provider.commit().unwrap();
        }

        let provider = factory.database_provider_ro().unwrap();

        // Verify sf_tip equals checkpoint (both at 100)
        let sf_tip = provider
            .static_file_provider()
            .get_highest_static_file_block(StaticFileSegment::StorageChangeSets)
            .unwrap();
        assert_eq!(sf_tip, 100, "Static file tip should be 100");

        // Run check_consistency - should return None (no unwind needed)
        let result = rocksdb.check_consistency(&provider).unwrap();
        assert_eq!(result, None, "sf_tip == checkpoint should not require unwind");

        // Verify NO entries are deleted - RocksDB state unchanged
        let entries_after: Vec<_> =
            rocksdb.iter::<tables::StoragesHistory>().unwrap().map(|r| r.unwrap()).collect();

        assert_eq!(
            entries_after.len(),
            entries_before.len(),
            "RocksDB entry count should be unchanged when sf_tip == checkpoint"
        );

        // Verify exact entries are preserved
        for (before, after) in entries_before.iter().zip(entries_after.iter()) {
            assert_eq!(before.0, after.0, "Entry key should be unchanged");
            assert_eq!(before.1, after.1, "Entry block list should be unchanged");
        }
    }

    #[test]
    fn parallel_changeset_key_readers_match_provider_ranges_exact() {
        use alloy_primitives::U256;
        use reth_db::models::AccountBeforeTx;
        use reth_db_api::models::StorageBeforeTx;
        use std::collections::BTreeSet;

        let factory = create_test_provider_factory();
        factory.set_storage_settings_cache(StorageSettings::v2());
        let sf = factory.static_file_provider();
        let total_blocks = HEAL_CHANGESET_READ_CHUNK_BLOCKS * 2 + 17;

        {
            let mut sto_writer = sf.latest_writer(StaticFileSegment::StorageChangeSets).unwrap();
            let mut acc_writer = sf.latest_writer(StaticFileSegment::AccountChangeSets).unwrap();
            for block in 0..=total_blocks {
                if block % 7 == 0 {
                    // Empty block with zero changesets
                    sto_writer.append_storage_changeset(Vec::new(), block).unwrap();
                    acc_writer.append_account_changeset(Vec::new(), block).unwrap();
                    continue;
                }
                let a1 = Address::repeat_byte((block % 23) as u8);
                let a2 = Address::repeat_byte(((block * 3 + 5) % 29) as u8);
                let s1 = B256::from(U256::from(block % 19));
                let s2 = B256::from(U256::from((block * 5) % 31));
                sto_writer
                    .append_storage_changeset(
                        vec![
                            StorageBeforeTx { address: a1, key: s1, value: U256::from(block) },
                            StorageBeforeTx { address: a2, key: s2, value: U256::from(block + 1) },
                        ],
                        block,
                    )
                    .unwrap();
                let mut accs = vec![AccountBeforeTx { address: a1, info: None }];
                if a2 != a1 {
                    accs.push(AccountBeforeTx { address: a2, info: None });
                }
                acc_writer.append_account_changeset(accs, block).unwrap();
            }
            sto_writer.commit().unwrap();
            acc_writer.commit().unwrap();
        }

        let provider = factory.database_provider_ro().unwrap();

        // Storage changesets across multiple chunks + beyond sf_tip (missing blocks)
        let (par_sto, _, _) =
            read_unique_storage_changeset_keys(&sf, 3, total_blocks + 5).unwrap();
        let serial_sto: Vec<(Address, B256)> = provider
            .storage_changesets_range(3..=total_blocks + 5)
            .unwrap()
            .into_iter()
            .map(|(ba, e)| (ba.address(), e.key))
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        assert_eq!(par_sto, serial_sto);

        // Account changesets across multiple chunks + beyond sf_tip (missing blocks)
        let (par_acc, _, _) =
            read_unique_account_changeset_keys(&sf, 3, total_blocks + 5).unwrap();
        let serial_acc: Vec<Address> = provider
            .account_changesets_range(3..=total_blocks + 5)
            .unwrap()
            .into_iter()
            .map(|(_, cs)| cs.address)
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        assert_eq!(par_acc, serial_acc);

        // Empty range
        assert!(read_unique_storage_changeset_keys(&sf, 10, 5).unwrap().0.is_empty());
        assert!(read_unique_account_changeset_keys(&sf, 10, 5).unwrap().0.is_empty());
    }
}
