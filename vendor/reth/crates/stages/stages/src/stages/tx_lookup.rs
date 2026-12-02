use alloy_primitives::{BlockNumber, TxHash, TxNumber};
use num_traits::Zero;
use rayon::prelude::*;
use reth_config::config::{EtlConfig, TransactionLookupConfig};
use reth_db_api::{
    cursor::{DbCursorRO, DbCursorRW},
    models::StoredBlockBodyIndices,
    table::{Decode, Decompress, Value},
    tables,
    transaction::DbTxMut,
    RawKey, RawTable, RawValue, Tables,
};
use reth_etl::Collector;
use reth_primitives_traits::{NodePrimitives, SignedTransaction};
use reth_provider::{
    BlockReader, DBProvider, PruneCheckpointReader, PruneCheckpointWriter, RocksDBProviderFactory,
    StaticFileProviderFactory, StatsReader, StorageSettingsCache, TransactionsProviderExt,
};
use reth_prune_types::{PruneCheckpoint, PruneMode, PrunePurpose, PruneSegment};
use reth_stages_api::{
    EntitiesCheckpoint, ExecInput, ExecOutput, Stage, StageCheckpoint, StageError, StageId,
    UnwindInput, UnwindOutput,
};
use reth_storage_errors::provider::ProviderError;
use std::ops::{Range, RangeInclusive};
use tracing::*;

/// Maximum number of transactions to hash in memory per parallel batch during unwind.
/// Bounds peak RAM to a few MB even when `unwind_block_range_with_threshold` spans millions of
/// blocks while still giving rayon plenty of parallel work per batch.
const UNWIND_TX_BATCH_SIZE: u64 = 100_000;

/// The transaction lookup stage.
///
/// This stage walks over existing transactions, and sets the transaction hash of each transaction
/// in a block to the corresponding `BlockNumber` at each block. This is written to the
/// [`tables::TransactionHashNumbers`] This is used for looking up changesets via the transaction
/// hash.
///
/// It uses [`reth_etl::Collector`] to collect all entries before finally writing them to disk.
#[derive(Debug, Clone)]
pub struct TransactionLookupStage {
    /// The maximum number of lookup entries to hold in memory before pushing them to
    /// [`reth_etl::Collector`].
    chunk_size: u64,
    etl_config: EtlConfig,
    prune_mode: Option<PruneMode>,
}

impl Default for TransactionLookupStage {
    fn default() -> Self {
        Self { chunk_size: 5_000_000, etl_config: EtlConfig::default(), prune_mode: None }
    }
}

impl TransactionLookupStage {
    /// Create new instance of [`TransactionLookupStage`].
    pub const fn new(
        config: TransactionLookupConfig,
        etl_config: EtlConfig,
        prune_mode: Option<PruneMode>,
    ) -> Self {
        Self { chunk_size: config.chunk_size, etl_config, prune_mode }
    }
}

impl<Provider> Stage<Provider> for TransactionLookupStage
where
    Provider: DBProvider<Tx: DbTxMut>
        + PruneCheckpointWriter
        + BlockReader
        + PruneCheckpointReader
        + StatsReader
        + StaticFileProviderFactory<Primitives: NodePrimitives<SignedTx: Value + SignedTransaction>>
        + TransactionsProviderExt
        + StorageSettingsCache
        + RocksDBProviderFactory,
{
    /// Return the id of the stage
    fn id(&self) -> StageId {
        StageId::TransactionLookup
    }

    /// Write transaction hash -> id entries
    fn execute(
        &mut self,
        provider: &Provider,
        mut input: ExecInput,
    ) -> Result<ExecOutput, StageError> {
        if let Some((target_prunable_block, prune_mode)) = self
            .prune_mode
            .map(|mode| {
                mode.prune_target_block(
                    input.target(),
                    PruneSegment::TransactionLookup,
                    PrunePurpose::User,
                )
            })
            .transpose()?
            .flatten() &&
            target_prunable_block > input.checkpoint().block_number
        {
            input.checkpoint = Some(StageCheckpoint::new(target_prunable_block));

            // Save prune checkpoint only if we don't have one already.
            // Otherwise, pruner may skip the unpruned range of blocks.
            if provider.get_prune_checkpoint(PruneSegment::TransactionLookup)?.is_none() {
                let target_prunable_tx_number = provider
                    .block_body_indices(target_prunable_block)?
                    .ok_or(ProviderError::BlockBodyIndicesNotFound(target_prunable_block))?
                    .last_tx_num();

                provider.save_prune_checkpoint(
                    PruneSegment::TransactionLookup,
                    PruneCheckpoint {
                        block_number: Some(target_prunable_block),
                        tx_number: Some(target_prunable_tx_number),
                        prune_mode,
                    },
                )?;
            }
        }
        if input.target_reached() {
            return Ok(ExecOutput::done(input.checkpoint()));
        }

        // 500MB temporary files (only populated when the range spans multiple chunks).
        let mut hash_collector: Collector<TxHash, TxNumber> =
            Collector::new(self.etl_config.file_size, self.etl_config.dir.clone());
        let storage_v2 = provider.cached_storage_settings().storage_v2;
        let mut single_chunk_hashes: Option<Vec<(TxHash, TxNumber)>> = None;

        info!(
            target: "sync::stages::transaction_lookup",
            tx_range = ?input.checkpoint().block_number..=input.target(),
            "Updating transaction lookup"
        );

        loop {
            let Some(range_output) =
                input.next_block_range_with_transaction_threshold(provider, self.chunk_size)?
            else {
                break;
            };

            let end_block = *range_output.block_range.end();

            info!(target: "sync::stages::transaction_lookup", tx_range = ?range_output.tx_range, "Calculating transaction hashes");

            let hashes = provider.transaction_hashes_by_range(range_output.tx_range)?;

            if range_output.is_final_range && hash_collector.is_empty() {
                single_chunk_hashes = Some(hashes);
                break;
            }

            for (key, value) in hashes {
                hash_collector.insert(key, value)?;
            }

            input.checkpoint = Some(StageCheckpoint::new(end_block));

            if range_output.is_final_range {
                break;
            }
        }

        if let Some(mut hashes) = single_chunk_hashes {
            // Fast path: the entire stage run fit in one chunk already resident in memory.
            // Sort in place in parallel by (TxHash, TxNumber) — matching ETL key order while
            // avoiding per-entry Vec<u8> compress/decompress allocations and temp-file spills.
            let total_hashes = hashes.len();
            if total_hashes > 0 {
                hashes.par_sort_unstable();
                let interval = (total_hashes / 10).max(1);
                let append_only =
                    provider.count_entries::<tables::TransactionHashNumbers>()?.is_zero();

                if storage_v2 {
                    provider.with_rocksdb_batch_auto_commit(|mut rocksdb_batch| {
                        for (index, (hash, tx_num)) in hashes.into_iter().enumerate() {
                            if index > 0 && index.is_multiple_of(interval) {
                                info!(
                                    target: "sync::stages::transaction_lookup",
                                    ?append_only,
                                    progress = %format!("{:.2}%", (index as f64 / total_hashes as f64) * 100.0),
                                    "Inserting hashes"
                                );
                            }
                            rocksdb_batch.put::<tables::TransactionHashNumbers>(hash, &tx_num)?;
                        }
                        Ok(((), Some(rocksdb_batch.into_inner())))
                    })?;
                } else {
                    let mut cursor =
                        provider.tx_ref().cursor_write::<tables::TransactionHashNumbers>()?;
                    for (index, (hash, tx_num)) in hashes.into_iter().enumerate() {
                        if index > 0 && index.is_multiple_of(interval) {
                            info!(
                                target: "sync::stages::transaction_lookup",
                                ?append_only,
                                progress = %format!("{:.2}%", (index as f64 / total_hashes as f64) * 100.0),
                                "Inserting hashes"
                            );
                        }
                        if append_only {
                            cursor.append(hash, &tx_num)?;
                        } else {
                            cursor.upsert(hash, &tx_num)?;
                        }
                    }
                }
            }
            trace!(target: "sync::stages::transaction_lookup", total_hashes, "Transaction hashes inserted");
        } else if !hash_collector.is_empty() {
            let total_hashes = hash_collector.len();
            let interval = (total_hashes / 10).max(1);

            // Use append mode when table is empty (first sync) - significantly faster
            let append_only =
                provider.count_entries::<tables::TransactionHashNumbers>()?.is_zero();

            if storage_v2 {
                // Auto-commits on threshold; consistency check heals any crash.
                provider.with_rocksdb_batch_auto_commit(|mut rocksdb_batch| {
                    let iter = hash_collector
                        .iter()
                        .map_err(|e| ProviderError::other(Box::new(e)))?;

                    for (index, hash_to_number) in iter.enumerate() {
                        let (hash_bytes, number_bytes) =
                            hash_to_number.map_err(|e| ProviderError::other(Box::new(e)))?;
                        if index > 0 && index.is_multiple_of(interval) {
                            info!(
                                target: "sync::stages::transaction_lookup",
                                ?append_only,
                                progress = %format!("{:.2}%", (index as f64 / total_hashes as f64) * 100.0),
                                "Inserting hashes"
                            );
                        }

                        // Decode from raw ETL bytes
                        let hash = TxHash::decode(&hash_bytes)?;
                        let tx_num = TxNumber::decompress(&number_bytes)?;
                        rocksdb_batch.put::<tables::TransactionHashNumbers>(hash, &tx_num)?;
                    }

                    Ok(((), Some(rocksdb_batch.into_inner())))
                })?;
            } else {
                // MDBX path: write raw pre-encoded ETL bytes directly without decode/re-encode.
                let mut cursor = provider
                    .tx_ref()
                    .cursor_write::<RawTable<tables::TransactionHashNumbers>>()?;
                let iter = hash_collector
                    .iter()
                    .map_err(|e| ProviderError::other(Box::new(e)))?;

                for (index, hash_to_number) in iter.enumerate() {
                    let (hash_bytes, number_bytes) =
                        hash_to_number.map_err(|e| ProviderError::other(Box::new(e)))?;
                    if index > 0 && index.is_multiple_of(interval) {
                        info!(
                            target: "sync::stages::transaction_lookup",
                            ?append_only,
                            progress = %format!("{:.2}%", (index as f64 / total_hashes as f64) * 100.0),
                            "Inserting hashes"
                        );
                    }

                    let raw_key = RawKey::<TxHash>::from_vec(hash_bytes);
                    let raw_val = RawValue::<TxNumber>::from_vec(number_bytes);
                    if append_only {
                        cursor.append(raw_key, &raw_val)?;
                    } else {
                        cursor.upsert(raw_key, &raw_val)?;
                    }
                }
            }

            trace!(target: "sync::stages::transaction_lookup",
                total_hashes,
                "Transaction hashes inserted"
            );
        }

        if storage_v2 {
            provider.commit_pending_rocksdb_batches()?;
            provider.rocksdb_provider().flush(&[Tables::TransactionHashNumbers.name()])?;
        }

        Ok(ExecOutput {
            checkpoint: StageCheckpoint::new(input.target())
                .with_entities_stage_checkpoint(stage_checkpoint(provider)?),
            done: true,
        })
    }

    /// Unwind the stage.
    fn unwind(
        &mut self,
        provider: &Provider,
        input: UnwindInput,
    ) -> Result<UnwindOutput, StageError> {
        let (range, unwind_to, _) = input.unwind_block_range_with_threshold(self.chunk_size);

        let bodies = provider.block_body_indices_range(range.clone())?;
        let tx_ranges =
            coalesce_unwind_tx_ranges(range, bodies, unwind_to, UNWIND_TX_BATCH_SIZE);
        delete_tx_hash_ranges(provider, tx_ranges)?;

        Ok(UnwindOutput {
            checkpoint: StageCheckpoint::new(unwind_to)
                .with_entities_stage_checkpoint(stage_checkpoint(provider)?),
        })
    }
}



/// Deletes all transaction hashes in the given bounded transaction-number spans from either
/// `RocksDB` (`storage_v2`) or MDBX, hashing each span in parallel with bounded memory.
fn delete_tx_hash_ranges<Provider>(
    provider: &Provider,
    tx_ranges: Vec<Range<TxNumber>>,
) -> Result<(), StageError>
where
    Provider: DBProvider<Tx: DbTxMut>
        + TransactionsProviderExt
        + StorageSettingsCache
        + RocksDBProviderFactory,
{
    if tx_ranges.is_empty() {
        return Ok(());
    }

    if provider.cached_storage_settings().storage_v2 {
        provider.with_rocksdb_batch(|mut rocksdb_batch| {
            for tx_range in &tx_ranges {
                let hashes = provider.transaction_hashes_by_range(tx_range.clone())?;
                rocksdb_batch.delete_transaction_hash_numbers(
                    hashes.into_iter().map(|(hash, _)| hash),
                )?;
            }
            Ok(((), Some(rocksdb_batch.into_inner())))
        })?;
    } else {
        let mut cursor = provider.tx_ref().cursor_write::<tables::TransactionHashNumbers>()?;
        for tx_range in tx_ranges {
            let hashes = provider.transaction_hashes_by_range(tx_range)?;
            for (hash, _) in hashes {
                if cursor.seek_exact(hash)?.is_some() {
                    cursor.delete_current()?;
                }
            }
        }
    }

    Ok(())
}

/// Coalesces non-empty transaction ranges for all blocks strictly above `unwind_to` into
/// contiguous [`Range<TxNumber>`] batches capped at `max_batch_txs` transactions each so unwind
/// can hash transactions in parallel with strictly bounded memory.
fn coalesce_unwind_tx_ranges(
    range: RangeInclusive<BlockNumber>,
    bodies: Vec<StoredBlockBodyIndices>,
    unwind_to: BlockNumber,
    max_batch_txs: u64,
) -> Vec<Range<TxNumber>> {
    let max_batch_txs = max_batch_txs.max(1);
    let mut spans: Vec<Range<TxNumber>> = Vec::new();
    for (block_num, body) in range.zip(bodies) {
        if block_num <= unwind_to {
            continue;
        }
        let mut tx_range = body.tx_num_range();
        if tx_range.is_empty() {
            continue;
        }
        if let Some(last) = spans.last_mut() && last.end == tx_range.start {
            let room = max_batch_txs.saturating_sub(last.end - last.start);
            if room > 0 {
                let take = room.min(tx_range.end - tx_range.start);
                last.end += take;
                tx_range.start += take;
            }
        }
        while tx_range.start < tx_range.end {
            let batch_end = tx_range.start.saturating_add(max_batch_txs).min(tx_range.end);
            spans.push(tx_range.start..batch_end);
            tx_range.start = batch_end;
        }
    }
    spans
}

fn stage_checkpoint<Provider>(provider: &Provider) -> Result<EntitiesCheckpoint, StageError>
where
    Provider: PruneCheckpointReader + StaticFileProviderFactory + StatsReader,
{
    let pruned_entries = provider
        .get_prune_checkpoint(PruneSegment::TransactionLookup)?
        .and_then(|checkpoint| checkpoint.tx_number)
        // `+1` is needed because `TxNumber` is 0-indexed
        .map(|tx_number| tx_number + 1)
        .unwrap_or_default();
    Ok(EntitiesCheckpoint {
        // If `TransactionHashNumbers` table was pruned, we will have a number of entries in it not
        // matching the actual number of processed transactions. To fix that, we add the
        // number of pruned `TransactionHashNumbers` entries.
        processed: provider.count_entries::<tables::TransactionHashNumbers>()? as u64 +
            pruned_entries,
        // Count only static files entries. If we count the database entries too, we may have
        // duplicates. We're sure that the static files have all entries that database has,
        // because we run the `StaticFileProducer` before starting the pipeline.
        total: provider.static_file_provider().count_entries::<tables::Transactions>()? as u64,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_utils::{
        stage_test_suite_ext, ExecuteStageTestRunner, StageTestRunner, StorageKind,
        TestRunnerError, TestStageDB, UnwindStageTestRunner,
    };
    use alloy_primitives::{BlockNumber, B256};
    use assert_matches::assert_matches;
    use reth_db_api::{cursor::DbCursorRO, transaction::DbTx};
    use reth_ethereum_primitives::Block;
    use reth_primitives_traits::SealedBlock;
    use reth_provider::{
        providers::StaticFileWriter, BlockBodyIndicesProvider, DatabaseProviderFactory,
        TransactionsProvider,
    };
    use reth_stages_api::StageUnitCheckpoint;
    use reth_testing_utils::generators::{
        self, random_block, random_block_range, BlockParams, BlockRangeParams,
    };
    use std::ops::Sub;

    // Implement stage test suite.
    stage_test_suite_ext!(TransactionLookupTestRunner, transaction_lookup);

    #[tokio::test]
    async fn execute_single_transaction_lookup() {
        let (previous_stage, stage_progress) = (500, 100);
        let mut rng = generators::rng();

        // Set up the runner
        let runner = TransactionLookupTestRunner::default();
        let input = ExecInput {
            target: Some(previous_stage),
            checkpoint: Some(StageCheckpoint::new(stage_progress)),
        };

        // Insert blocks with a single transaction at block `stage_progress + 10`
        let non_empty_block_number = stage_progress + 10;
        let blocks = (stage_progress..=input.target())
            .map(|number| {
                random_block(
                    &mut rng,
                    number,
                    BlockParams {
                        tx_count: Some((number == non_empty_block_number) as u8),
                        ..Default::default()
                    },
                )
            })
            .collect::<Vec<_>>();
        runner
            .db
            .insert_blocks(blocks.iter(), StorageKind::Static)
            .expect("failed to insert blocks");

        let rx = runner.execute(input);

        // Assert the successful result
        let result = rx.await.unwrap();
        assert_matches!(
            result,
            Ok(ExecOutput {
                checkpoint: StageCheckpoint {
                block_number,
                stage_checkpoint: Some(StageUnitCheckpoint::Entities(EntitiesCheckpoint {
                    processed,
                    total
                }))
            }, done: true }) if block_number == previous_stage && processed == total &&
                total == runner.db.count_entries::<tables::Transactions>().unwrap() as u64
        );

        // Validate the stage execution
        assert!(runner.validate_execution(input, result.ok()).is_ok(), "execution validation");
    }

    #[tokio::test]
    async fn execute_pruned_transaction_lookup() {
        let (previous_stage, prune_target, stage_progress) = (500, 400, 100);
        let mut rng = generators::rng();

        // Set up the runner
        let mut runner = TransactionLookupTestRunner::default();
        let input = ExecInput {
            target: Some(previous_stage),
            checkpoint: Some(StageCheckpoint::new(stage_progress)),
        };

        // Seed only once with full input range
        let seed = random_block_range(
            &mut rng,
            stage_progress + 1..=previous_stage,
            BlockRangeParams { parent: Some(B256::ZERO), tx_count: 0..2, ..Default::default() },
        );
        runner
            .db
            .insert_blocks(seed.iter(), StorageKind::Static)
            .expect("failed to seed execution");

        runner.set_prune_mode(PruneMode::Before(prune_target));

        let rx = runner.execute(input);

        // Assert the successful result
        let result = rx.await.unwrap();
        assert_matches!(
            result,
            Ok(ExecOutput {
                checkpoint: StageCheckpoint {
                block_number,
                stage_checkpoint: Some(StageUnitCheckpoint::Entities(EntitiesCheckpoint {
                    processed,
                    total
                }))
            }, done: true }) if block_number == previous_stage && processed == total &&
                total == runner.db.count_entries::<tables::Transactions>().unwrap() as u64
        );

        // Validate the stage execution
        assert!(runner.validate_execution(input, result.ok()).is_ok(), "execution validation");
    }

    #[test]
    fn stage_checkpoint_pruned() {
        let db = TestStageDB::default();
        let mut rng = generators::rng();

        let blocks = random_block_range(
            &mut rng,
            0..=100,
            BlockRangeParams { parent: Some(B256::ZERO), tx_count: 0..10, ..Default::default() },
        );
        db.insert_blocks(blocks.iter(), StorageKind::Static).expect("insert blocks");

        let max_pruned_block = 30;
        let max_processed_block = 70;

        let mut tx_hash_numbers = Vec::new();
        let mut tx_hash_number = 0;
        for block in &blocks[..=max_processed_block] {
            for transaction in &block.body().transactions {
                if block.number > max_pruned_block {
                    tx_hash_numbers.push((*transaction.tx_hash(), tx_hash_number));
                }
                tx_hash_number += 1;
            }
        }
        db.insert_tx_hash_numbers(tx_hash_numbers).expect("insert tx hash numbers");

        let provider = db.factory.provider_rw().unwrap();
        provider
            .save_prune_checkpoint(
                PruneSegment::TransactionLookup,
                PruneCheckpoint {
                    block_number: Some(max_pruned_block),
                    tx_number: Some(
                        blocks[..=max_pruned_block as usize]
                            .iter()
                            .map(|block| block.transaction_count() as u64)
                            .sum::<u64>()
                            .sub(1), // `TxNumber` is 0-indexed
                    ),
                    prune_mode: PruneMode::Full,
                },
            )
            .expect("save stage checkpoint");
        provider.commit().expect("commit");

        let provider = db.factory.database_provider_rw().unwrap();
        assert_eq!(
            stage_checkpoint(&provider).expect("stage checkpoint"),
            EntitiesCheckpoint {
                processed: blocks[..=max_processed_block]
                    .iter()
                    .map(|block| block.transaction_count() as u64)
                    .sum(),
                total: blocks.iter().map(|block| block.transaction_count() as u64).sum()
            }
        );
    }

    struct TransactionLookupTestRunner {
        db: TestStageDB,
        chunk_size: u64,
        etl_config: EtlConfig,
        prune_mode: Option<PruneMode>,
    }

    impl Default for TransactionLookupTestRunner {
        fn default() -> Self {
            Self {
                db: TestStageDB::default(),
                chunk_size: 1000,
                etl_config: EtlConfig::default(),
                prune_mode: None,
            }
        }
    }

    impl TransactionLookupTestRunner {
        fn set_prune_mode(&mut self, prune_mode: PruneMode) {
            self.prune_mode = Some(prune_mode);
        }

        /// # Panics
        ///
        /// 1. If there are any entries in the [`tables::TransactionHashNumbers`] table above a
        ///    given block number.
        /// 2. If there is no requested block entry in the bodies table, but
        ///    [`tables::TransactionHashNumbers`] is    not empty.
        fn ensure_no_hash_by_block(&self, number: BlockNumber) -> Result<(), TestRunnerError> {
            let body_result = self
                .db
                .factory
                .provider_rw()?
                .block_body_indices(number)?
                .ok_or(ProviderError::BlockBodyIndicesNotFound(number));
            match body_result {
                Ok(body) => {
                    self.db.ensure_no_entry_above_by_value::<tables::TransactionHashNumbers, _>(
                        body.last_tx_num(),
                        |key| key,
                    )?
                }
                Err(_) => {
                    assert!(self.db.table_is_empty::<tables::TransactionHashNumbers>()?);
                }
            };

            Ok(())
        }
    }

    impl StageTestRunner for TransactionLookupTestRunner {
        type S = TransactionLookupStage;

        fn db(&self) -> &TestStageDB {
            &self.db
        }

        fn stage(&self) -> Self::S {
            TransactionLookupStage {
                chunk_size: self.chunk_size,
                etl_config: self.etl_config.clone(),
                prune_mode: self.prune_mode,
            }
        }
    }

    impl ExecuteStageTestRunner for TransactionLookupTestRunner {
        type Seed = Vec<SealedBlock<Block>>;

        fn seed_execution(&mut self, input: ExecInput) -> Result<Self::Seed, TestRunnerError> {
            let stage_progress = input.checkpoint().block_number;
            let end = input.target();
            let mut rng = generators::rng();

            let blocks = random_block_range(
                &mut rng,
                stage_progress + 1..=end,
                BlockRangeParams { parent: Some(B256::ZERO), tx_count: 0..2, ..Default::default() },
            );
            self.db.insert_blocks(blocks.iter(), StorageKind::Static)?;
            Ok(blocks)
        }

        fn validate_execution(
            &self,
            mut input: ExecInput,
            output: Option<ExecOutput>,
        ) -> Result<(), TestRunnerError> {
            match output {
                Some(output) => {
                    let provider = self.db.factory.provider()?;

                    if let Some((target_prunable_block, _)) = self
                        .prune_mode
                        .map(|mode| {
                            mode.prune_target_block(
                                input.target(),
                                PruneSegment::TransactionLookup,
                                PrunePurpose::User,
                            )
                        })
                        .transpose()
                        .expect("prune target block for transaction lookup")
                        .flatten() &&
                        target_prunable_block > input.checkpoint().block_number
                    {
                        input.checkpoint = Some(StageCheckpoint::new(target_prunable_block));
                    }
                    let start_block = input.next_block();
                    let end_block = output.checkpoint.block_number;

                    if start_block > end_block {
                        return Ok(())
                    }

                    let mut body_cursor =
                        provider.tx_ref().cursor_read::<tables::BlockBodyIndices>()?;
                    body_cursor.seek_exact(start_block)?;

                    while let Some((_, body)) = body_cursor.next()? {
                        for tx_id in body.tx_num_range() {
                            let transaction =
                                provider.transaction_by_id(tx_id)?.expect("no transaction entry");
                            assert_eq!(
                                Some(tx_id),
                                provider.transaction_id(*transaction.tx_hash())?
                            );
                        }
                    }
                }
                None => self.ensure_no_hash_by_block(input.checkpoint().block_number)?,
            };
            Ok(())
        }
    }

    impl UnwindStageTestRunner for TransactionLookupTestRunner {
        fn validate_unwind(&self, input: UnwindInput) -> Result<(), TestRunnerError> {
            self.ensure_no_hash_by_block(input.unwind_to)
        }
    }

    mod rocksdb_tests {
        use super::*;
        use reth_provider::RocksDBProviderFactory;
        use reth_storage_api::StorageSettings;

        /// Test that when `transaction_hash_numbers_in_rocksdb` is enabled, the stage
        /// writes transaction hash mappings to `RocksDB` instead of MDBX.
        #[tokio::test]
        async fn execute_writes_to_rocksdb_when_enabled() {
            let (previous_stage, stage_progress) = (110, 100);
            let mut rng = generators::rng();

            // Set up the runner
            let runner = TransactionLookupTestRunner::default();

            // Enable RocksDB for transaction hash numbers
            runner.db.factory.set_storage_settings_cache(StorageSettings::v2());

            let input = ExecInput {
                target: Some(previous_stage),
                checkpoint: Some(StageCheckpoint::new(stage_progress)),
            };

            // Insert blocks with transactions
            let blocks = random_block_range(
                &mut rng,
                stage_progress + 1..=previous_stage,
                BlockRangeParams {
                    parent: Some(B256::ZERO),
                    tx_count: 1..3, // Ensure we have transactions
                    ..Default::default()
                },
            );
            runner
                .db
                .insert_blocks(blocks.iter(), StorageKind::Static)
                .expect("failed to insert blocks");

            // Count expected transactions
            let expected_tx_count: usize = blocks.iter().map(|b| b.body().transactions.len()).sum();
            assert!(expected_tx_count > 0, "test requires at least one transaction");

            // Execute the stage
            let rx = runner.execute(input);
            let result = rx.await.unwrap();
            assert!(result.is_ok(), "stage execution failed: {:?}", result);

            // Verify MDBX table is empty (data should be in RocksDB)
            let mdbx_count = runner.db.count_entries::<tables::TransactionHashNumbers>().unwrap();
            assert_eq!(
                mdbx_count, 0,
                "MDBX TransactionHashNumbers should be empty when RocksDB is enabled"
            );

            // Verify RocksDB has the data
            let rocksdb = runner.db.factory.rocksdb_provider();
            let mut rocksdb_count = 0;
            for block in &blocks {
                for tx in &block.body().transactions {
                    let hash = *tx.tx_hash();
                    let result = rocksdb.get::<tables::TransactionHashNumbers>(hash).unwrap();
                    assert!(result.is_some(), "Transaction hash {:?} not found in RocksDB", hash);
                    rocksdb_count += 1;
                }
            }
            assert_eq!(
                rocksdb_count, expected_tx_count,
                "RocksDB should contain all transaction hashes"
            );
        }

        /// Test that when `transaction_hash_numbers_in_rocksdb` is enabled, the stage
        /// unwind deletes transaction hash mappings from `RocksDB` instead of MDBX.
        #[tokio::test]
        async fn unwind_deletes_from_rocksdb_when_enabled() {
            let (previous_stage, stage_progress) = (110, 100);
            let mut rng = generators::rng();

            // Set up the runner
            let runner = TransactionLookupTestRunner::default();

            // Enable RocksDB for transaction hash numbers
            runner.db.factory.set_storage_settings_cache(StorageSettings::v2());

            // Insert blocks with transactions
            let blocks = random_block_range(
                &mut rng,
                stage_progress + 1..=previous_stage,
                BlockRangeParams {
                    parent: Some(B256::ZERO),
                    tx_count: 1..3, // Ensure we have transactions
                    ..Default::default()
                },
            );
            runner
                .db
                .insert_blocks(blocks.iter(), StorageKind::Static)
                .expect("failed to insert blocks");

            // Count expected transactions
            let expected_tx_count: usize = blocks.iter().map(|b| b.body().transactions.len()).sum();
            assert!(expected_tx_count > 0, "test requires at least one transaction");

            // Execute the stage first to populate RocksDB
            let exec_input = ExecInput {
                target: Some(previous_stage),
                checkpoint: Some(StageCheckpoint::new(stage_progress)),
            };
            let rx = runner.execute(exec_input);
            let result = rx.await.unwrap();
            assert!(result.is_ok(), "stage execution failed: {:?}", result);

            // Verify RocksDB has the data before unwind
            let rocksdb = runner.db.factory.rocksdb_provider();
            for block in &blocks {
                for tx in &block.body().transactions {
                    let hash = *tx.tx_hash();
                    let result = rocksdb.get::<tables::TransactionHashNumbers>(hash).unwrap();
                    assert!(
                        result.is_some(),
                        "Transaction hash {:?} should exist before unwind",
                        hash
                    );
                }
            }

            // Now unwind to stage_progress (removing all the blocks we added)
            let unwind_input = UnwindInput {
                checkpoint: StageCheckpoint::new(previous_stage),
                unwind_to: stage_progress,
                bad_block: None,
            };
            let unwind_result = runner.unwind(unwind_input).await;
            assert!(unwind_result.is_ok(), "stage unwind failed: {:?}", unwind_result);

            // Verify RocksDB data is deleted after unwind
            let rocksdb = runner.db.factory.rocksdb_provider();
            for block in &blocks {
                for tx in &block.body().transactions {
                    let hash = *tx.tx_hash();
                    let result = rocksdb.get::<tables::TransactionHashNumbers>(hash).unwrap();
                    assert!(
                        result.is_none(),
                        "Transaction hash {:?} should be deleted from RocksDB after unwind",
                        hash
                    );
                }
            }
        }
    }

    #[test]
    fn coalesce_unwind_tx_ranges_handles_empty_contiguous_gapped_and_bounded_batches() {
        let idx = |first_tx_num, tx_count| StoredBlockBodyIndices { first_tx_num, tx_count };
        let bodies = vec![
            idx(0, 3),   // block 10 (<= unwind_to, skipped)
            idx(3, 0),   // block 11 (empty)
            idx(3, 5),   // block 12 -> 3..8
            idx(8, 0),   // block 13 (empty)
            idx(8, 4),   // block 14 -> merges to 3..12
            idx(20, 2),  // block 15 (gap) -> separate 20..22
            idx(22, 3),  // block 16 -> merges to 20..25
        ];
        // Unbounded batch size coalesces contiguous spans across empty blocks, splitting on gaps.
        assert_eq!(
            coalesce_unwind_tx_ranges(10..=16, bodies.clone(), 10, UNWIND_TX_BATCH_SIZE),
            vec![3..12, 20..25]
        );
        // Bounded batch size splits both multi-block coalesced spans and oversized single blocks.
        assert_eq!(
            coalesce_unwind_tx_ranges(10..=16, bodies, 10, 4),
            vec![3..7, 7..11, 11..12, 20..24, 24..25]
        );
        // Single block larger than max_batch_txs is sub-chunked cleanly.
        assert_eq!(
            coalesce_unwind_tx_ranges(1..=1, vec![idx(100, 11)], 0, 4),
            vec![100..104, 104..108, 108..111]
        );
        assert!(coalesce_unwind_tx_ranges(10..=10, vec![idx(0, 5)], 10, 4).is_empty());
    }

    /// Verify that the single-chunk in-memory sort fast path and multi-chunk ETL path produce
    /// byte-for-byte identical lookup tables and unwind behavior for both MDBX and RocksDB.
    #[tokio::test]
    async fn single_chunk_and_multi_chunk_etl_produce_identical_outputs() {
        use reth_storage_api::StorageSettings;

        let mut rng = generators::rng();
        let blocks = random_block_range(
            &mut rng,
            0..=60,
            BlockRangeParams { parent: Some(B256::ZERO), tx_count: 0..6, ..Default::default() },
        );

        for settings in [StorageSettings::default(), StorageSettings::v2()] {
            let single = TransactionLookupTestRunner {
                chunk_size: 10_000,
                ..Default::default()
            };
            let multi = TransactionLookupTestRunner {
                chunk_size: 25,
                ..Default::default()
            };
            single.db.factory.set_storage_settings_cache(settings);
            multi.db.factory.set_storage_settings_cache(settings);

            single.db.insert_blocks(blocks.iter(), StorageKind::Static).unwrap();
            multi.db.insert_blocks(blocks.iter(), StorageKind::Static).unwrap();

            // 1. Initial sync (append_only = true): blocks 1..=35
            let input1 = ExecInput { target: Some(35), checkpoint: Some(StageCheckpoint::new(0)) };
            let out_single_1 = single.execute(input1).await.unwrap().unwrap();
            let out_multi_1 = multi.execute(input1).await.unwrap().unwrap();
            assert_eq!(out_single_1, out_multi_1);

            // 2. Incremental sync (append_only = false): blocks 36..=60
            let input2 =
                ExecInput { target: Some(60), checkpoint: Some(out_single_1.checkpoint) };
            let out_single_2 = single.execute(input2).await.unwrap().unwrap();
            let out_multi_2 = multi.execute(input2).await.unwrap().unwrap();
            assert_eq!(out_single_2, out_multi_2);

            // Verify every transaction hash maps identically in both DBs.
            let p_single = single.db.factory.provider().unwrap();
            let p_multi = multi.db.factory.provider().unwrap();
            let mut expected_tx_num = blocks[0].transaction_count() as u64;
            for block in blocks.iter().skip(1) {
                for tx in &block.body().transactions {
                    let hash = *tx.tx_hash();
                    assert_eq!(p_single.transaction_id(hash).unwrap(), Some(expected_tx_num));
                    assert_eq!(p_multi.transaction_id(hash).unwrap(), Some(expected_tx_num));
                    expected_tx_num += 1;
                }
            }
            drop(p_single);
            drop(p_multi);

            // 3. Unwind blocks 21..=60 (multi unwinds in chunk_size=25 steps) and verify
            // identical final checkpoint and lookup table state.
            let u_single = single
                .unwind(UnwindInput {
                    checkpoint: out_single_2.checkpoint,
                    unwind_to: 20,
                    bad_block: None,
                })
                .await
                .unwrap();
            let mut multi_cp = out_multi_2.checkpoint;
            let mut u_multi = None;
            while multi_cp.block_number > 20 {
                let out = multi
                    .unwind(UnwindInput { checkpoint: multi_cp, unwind_to: 20, bad_block: None })
                    .await
                    .unwrap();
                multi_cp = out.checkpoint;
                u_multi = Some(out);
            }
            assert_eq!(u_single, u_multi.unwrap());

            let p_single = single.db.factory.provider().unwrap();
            let p_multi = multi.db.factory.provider().unwrap();
            let mut tx_num = blocks[0].transaction_count() as u64;
            for block in blocks.iter().skip(1) {
                let expected = (block.number <= 20).then_some(tx_num);
                for (offset, tx) in block.body().transactions.iter().enumerate() {
                    let hash = *tx.tx_hash();
                    let exp = expected.map(|base| base + offset as u64);
                    assert_eq!(p_single.transaction_id(hash).unwrap(), exp);
                    assert_eq!(p_multi.transaction_id(hash).unwrap(), exp);
                }
                tx_num += block.transaction_count() as u64;
            }
        }
    }

    #[tokio::test]
    async fn subchunked_unwind_deletes_identical_hashes_for_mdbx_and_rocksdb() {
        use reth_storage_api::StorageSettings;

        let mut rng = generators::rng();
        let blocks = random_block_range(
            &mut rng,
            0..=30,
            BlockRangeParams { parent: Some(B256::ZERO), tx_count: 2..5, ..Default::default() },
        );

        for settings in [StorageSettings::default(), StorageSettings::v2()] {
            let runner = TransactionLookupTestRunner { chunk_size: 10_000, ..Default::default() };
            runner.db.factory.set_storage_settings_cache(settings);
            runner.db.insert_blocks(blocks.iter(), StorageKind::Static).unwrap();

            let exec_input =
                ExecInput { target: Some(30), checkpoint: Some(StageCheckpoint::new(0)) };
            runner.execute(exec_input).await.unwrap().unwrap();

            // Unwind blocks 11..=30 using a tiny max_batch_txs=7 so multiple sub-chunks execute.
            let provider = runner.db.factory.database_provider_rw().unwrap();
            let bodies = provider.block_body_indices_range(11..=30).unwrap();
            let tx_ranges = coalesce_unwind_tx_ranges(11..=30, bodies, 10, 7);
            assert!(tx_ranges.len() > 3, "expected multiple bounded sub-chunks");
            for span in &tx_ranges {
                assert!(span.end - span.start <= 7);
            }
            delete_tx_hash_ranges(&provider, tx_ranges).unwrap();
            provider.commit().unwrap();

            // Verify blocks 1..=10 remain indexed and blocks 11..=30 are deleted.
            let reader = runner.db.factory.provider().unwrap();
            let mut tx_num = blocks[0].transaction_count() as u64;
            for block in blocks.iter().skip(1) {
                for (offset, tx) in block.body().transactions.iter().enumerate() {
                    let expected = (block.number <= 10).then_some(tx_num + offset as u64);
                    assert_eq!(reader.transaction_id(*tx.tx_hash()).unwrap(), expected);
                }
                tx_num += block.transaction_count() as u64;
            }
        }
    }
}
