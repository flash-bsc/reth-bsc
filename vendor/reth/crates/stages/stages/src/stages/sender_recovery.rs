use alloy_primitives::{Address, BlockNumber, TxNumber};
use reth_config::config::SenderRecoveryConfig;
use reth_consensus::ConsensusError;
use reth_db::static_file::TransactionMask;
use reth_db_api::{
    cursor::DbCursorRW,
    models::StoredBlockBodyIndices,
    table::Value,
    tables,
    transaction::{DbTx, DbTxMut},
};
use reth_primitives_traits::{
    FastInstant as Instant, GotExpected, NodePrimitives, SignedTransaction,
};
use reth_provider::{
    providers::StaticFileProvider, BlockReader, DBProvider, EitherWriter, HeaderProvider,
    ProviderError, PruneCheckpointReader, PruneCheckpointWriter, StaticFileProviderFactory,
    StatsReader, StorageSettingsCache, TransactionsProvider,
};
use reth_prune_types::{PruneCheckpoint, PruneMode, PrunePurpose, PruneSegment};
use reth_stages_api::{
    BlockErrorKind, EntitiesCheckpoint, ExecInput, ExecOutput, Stage, StageCheckpoint, StageError,
    StageId, UnwindInput, UnwindOutput,
};
use reth_static_file_types::StaticFileSegment;
use std::{
    fmt::Debug,
    iter::Peekable,
    ops::Range,
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
};
use thiserror::Error;
use tracing::*;

/// Maximum amount of transactions to recover per batch before moving to the next range.
const BATCH_SIZE: usize = 100_000;

/// Maximum number of senders to recover per rayon worker job.
/// Sized to amortize [`StaticFileCursor`] setup across 256 transactions while still exposing
/// ~390 parallel chunks per 100k batch across high-core machines.
const WORKER_CHUNK_SIZE: usize = 256;

/// Consecutive senders from one worker, followed by the first error, if any.
/// Successful entries have implicit transaction numbers starting at `first_tx`.
struct RecoveryChunk {
    first_tx: TxNumber,
    senders: Vec<Address>,
    error: Option<Box<SenderRecoveryStageError>>,
}

/// The sender recovery stage iterates over existing transactions,
/// recovers the transaction signer and stores them
/// in [`TransactionSenders`][reth_db_api::tables::TransactionSenders] table.
#[derive(Clone, Debug)]
pub struct SenderRecoveryStage {
    /// The size of inserted items after which the control
    /// flow will be returned to the pipeline for commit
    pub commit_threshold: u64,
    /// Prune mode for sender recovery. When set to `PruneMode::Full`, the stage will
    /// fast-forward its checkpoint to skip all work, since senders will be recovered
    /// inline by the execution stage instead.
    pub prune_mode: Option<PruneMode>,
}

impl SenderRecoveryStage {
    /// Create new instance of [`SenderRecoveryStage`].
    pub const fn new(config: SenderRecoveryConfig, prune_mode: Option<PruneMode>) -> Self {
        Self { commit_threshold: config.commit_threshold, prune_mode }
    }
}

impl Default for SenderRecoveryStage {
    fn default() -> Self {
        Self { commit_threshold: 5_000_000, prune_mode: None }
    }
}

impl<Provider> Stage<Provider> for SenderRecoveryStage
where
    Provider: DBProvider<Tx: DbTxMut>
        + BlockReader
        + StaticFileProviderFactory<Primitives: NodePrimitives<SignedTx: Value + SignedTransaction>>
        + StatsReader
        + PruneCheckpointReader
        + PruneCheckpointWriter
        + StorageSettingsCache,
{
    /// Return the id of the stage
    fn id(&self) -> StageId {
        StageId::SenderRecovery
    }

    /// Retrieve the range of transactions to iterate over by querying
    /// [`BlockBodyIndices`][reth_db_api::tables::BlockBodyIndices],
    /// collect transactions within that range, recover signer for each transaction and store
    /// entries in the [`TransactionSenders`][reth_db_api::tables::TransactionSenders] table or
    /// static files depending on configuration.
    fn execute(
        &mut self,
        provider: &Provider,
        mut input: ExecInput,
    ) -> Result<ExecOutput, StageError> {
        // TODO: when senders are fully pruned, batch recover in execution stage instead of per-tx
        // fallback
        if let Some((target_prunable_block, prune_mode)) = self
            .prune_mode
            .map(|mode| {
                mode.prune_target_block(
                    input.target(),
                    PruneSegment::SenderRecovery,
                    PrunePurpose::User,
                )
            })
            .transpose()?
            .flatten() &&
            target_prunable_block > input.checkpoint().block_number
        {
            input.checkpoint = Some(StageCheckpoint::new(target_prunable_block));

            if provider.get_prune_checkpoint(PruneSegment::SenderRecovery)?.is_none() {
                let target_prunable_tx_number = provider
                    .block_body_indices(target_prunable_block)?
                    .ok_or(ProviderError::BlockBodyIndicesNotFound(target_prunable_block))?
                    .last_tx_num();

                provider.save_prune_checkpoint(
                    PruneSegment::SenderRecovery,
                    PruneCheckpoint {
                        block_number: Some(target_prunable_block),
                        tx_number: Some(target_prunable_tx_number),
                        prune_mode,
                    },
                )?;
            }
        }

        if input.target_reached() {
            return Ok(ExecOutput::done(input.checkpoint()))
        }

        let Some(range_output) =
            input.next_block_range_with_transaction_threshold(provider, self.commit_threshold)?
        else {
            info!(target: "sync::stages::sender_recovery", "No transaction senders to recover");
            EitherWriter::new_senders(
                provider,
                provider
                    .static_file_provider()
                    .get_highest_static_file_block(StaticFileSegment::TransactionSenders)
                    .unwrap_or_default(),
            )?
            .ensure_at_block(input.target())?;
            return Ok(ExecOutput {
                checkpoint: StageCheckpoint::new(input.target())
                    .with_entities_stage_checkpoint(stage_checkpoint(provider)?),
                done: true,
            })
        };
        let end_block = *range_output.block_range.end();

        let mut writer = EitherWriter::new_senders(provider, *range_output.block_range.start())?;

        info!(target: "sync::stages::sender_recovery", tx_range = ?range_output.tx_range, "Recovering senders");

        // Iterate over transactions in batches, recover the senders and append them
        let batch = range_output
            .tx_range
            .clone()
            .step_by(BATCH_SIZE)
            .map(|start| start..std::cmp::min(start + BATCH_SIZE as u64, range_output.tx_range.end))
            .collect::<Vec<Range<u64>>>();

        let start = Instant::now();
        let block_body_indices =
            provider.block_body_indices_range(range_output.block_range.clone())?;
        let block_body_indices_elapsed = start.elapsed();
        let mut blocks_with_indices = range_output.block_range.zip(block_body_indices).peekable();

        for range in batch {
            // Pair each transaction number with its block number
            let start = Instant::now();
            let block_numbers = block_numbers_for_range(range.clone(), &mut blocks_with_indices);
            let fold_elapsed = start.elapsed();
            debug!(target: "sync::stages::sender_recovery", ?block_body_indices_elapsed, ?fold_elapsed, len = block_numbers.len(), "Calculated block numbers");
            recover_range(range, block_numbers, provider, &mut writer)?;
        }

        // Advance the static file header to the end of this range to account for empty blocks.
        writer.ensure_at_block(end_block)?;

        Ok(ExecOutput {
            checkpoint: StageCheckpoint::new(end_block)
                .with_entities_stage_checkpoint(stage_checkpoint(provider)?),
            done: range_output.is_final_range,
        })
    }

    /// Unwind the stage.
    fn unwind(
        &mut self,
        provider: &Provider,
        input: UnwindInput,
    ) -> Result<UnwindOutput, StageError> {
        let (_, unwind_to, _) = input.unwind_block_range_with_threshold(self.commit_threshold);

        if self.prune_mode.is_none_or(|mode| !mode.is_full()) {
            // Lookup the next tx id after unwind_to block (first tx to remove)
            let unwind_tx_from = provider
                .block_body_indices(unwind_to)?
                .ok_or(ProviderError::BlockBodyIndicesNotFound(unwind_to))?
                .next_tx_num();

            EitherWriter::new_senders(provider, unwind_to)?
                .prune_senders(unwind_tx_from, unwind_to)?;
        }

        Ok(UnwindOutput {
            checkpoint: StageCheckpoint::new(unwind_to)
                .with_entities_stage_checkpoint(stage_checkpoint(provider)?),
        })
    }
}

/// Expands each block's overlap with this transaction batch in one operation. Keeping the
/// current block in the iterator permits a later batch to resume in the middle of that block.
fn block_numbers_for_range(
    range: Range<TxNumber>,
    blocks: &mut Peekable<impl Iterator<Item = (BlockNumber, StoredBlockBodyIndices)>>,
) -> Vec<BlockNumber> {
    let mut numbers = Vec::with_capacity(range.end.saturating_sub(range.start) as usize);
    let mut tx = range.start;
    while tx < range.end {
        let Some(&(block, indices)) = blocks.peek() else { break };
        if indices.contains_tx(tx) {
            let end = indices.next_tx_num().min(range.end);
            numbers.resize(numbers.len() + (end - tx) as usize, block);
            tx = end;
            if tx < range.end {
                // This block is exhausted. Advance now rather than checking it again for
                // the next transaction; retain it when the batch ends to preserve resume state.
                blocks.next();
            }
        } else {
            // Preserve the old scan on empty or inconsistent indices, including its short
            // result on missing transaction coverage; recovery still rejects that mismatch.
            blocks.next();
        }
    }
    numbers
}

/// Cancels any unstarted or in-flight worker chunks when the scope consumer returns early.
struct CancelOnDrop<'a>(&'a AtomicBool);

impl Drop for CancelOnDrop<'_> {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
    }
}

fn recover_range<Provider, CURSOR>(
    tx_range: Range<TxNumber>,
    block_numbers: Vec<BlockNumber>,
    provider: &Provider,
    writer: &mut EitherWriter<'_, CURSOR, Provider::Primitives>,
) -> Result<(), StageError>
where
    Provider: DBProvider
        + HeaderProvider
        + TransactionsProvider
        + StaticFileProviderFactory<Primitives: NodePrimitives<SignedTx: Value + SignedTransaction>>,
    CURSOR: DbCursorRW<tables::TransactionSenders>,
{
    debug_assert_eq!(
        tx_range.clone().count(),
        block_numbers.len(),
        "Transaction range and block numbers count mismatch"
    );

    if tx_range.is_empty() {
        return Ok(());
    }

    let expected = tx_range.end - tx_range.start;
    let static_file_provider = provider.static_file_provider();

    let mut processed_transactions = 0u64;
    let mut block_numbers = block_numbers.into_iter();
    let mut active_block: Option<BlockNumber> = None;
    let mut pending_senders: Vec<(TxNumber, Address)> = Vec::new();

    let handle_chunk = |chunk: RecoveryChunk,
                        block_numbers: &mut std::vec::IntoIter<BlockNumber>,
                        active_block: &mut Option<BlockNumber>,
                        pending_senders: &mut Vec<(TxNumber, Address)>,
                        processed_transactions: &mut u64,
                        writer: &mut EitherWriter<'_, CURSOR, Provider::Primitives>|
     -> Result<(), StageError> {
        let RecoveryChunk { first_tx, senders, error } = chunk;
        for (sender, tx_id) in senders.into_iter().zip(first_tx..) {
            let new_block_number = block_numbers
                .next()
                .expect("block numbers iterator has the same length as the number of transactions");
            if *active_block != Some(new_block_number) {
                if !pending_senders.is_empty() {
                    writer.append_senders(pending_senders.drain(..))?;
                }
                writer.ensure_at_block(new_block_number)?;
                *active_block = Some(new_block_number);
            }
            pending_senders.push((tx_id, sender));
            *processed_transactions += 1;
        }
        if let Some(error) = error {
            if !pending_senders.is_empty() {
                writer.append_senders(pending_senders.drain(..))?;
            }
            return match *error {
                SenderRecoveryStageError::FailedRecovery(err) => {
                    // get the block number for the bad transaction
                    let block_number = provider
                        .tx_ref()
                        .get::<tables::TransactionBlocks>(err.tx)?
                        .ok_or(ProviderError::BlockNumberForTransactionIndexNotFound)?;

                    // fetch the sealed header so we can use it in the sender recovery
                    // unwind
                    let sealed_header = provider
                        .sealed_header(block_number)?
                        .ok_or_else(|| ProviderError::HeaderNotFound(block_number.into()))?;

                    Err(StageError::Block {
                        block: Box::new(sealed_header.block_with_parent()),
                        error: BlockErrorKind::Validation(
                            ConsensusError::TransactionSignerRecoveryError,
                        ),
                    })
                }
                SenderRecoveryStageError::StageError(err) => Err(err),
                SenderRecoveryStageError::RecoveredSendersMismatch(expectation) => {
                    Err(StageError::Fatal(
                        SenderRecoveryStageError::RecoveredSendersMismatch(expectation).into(),
                    ))
                }
            };
        }
        Ok(())
    };

    if expected <= WORKER_CHUNK_SIZE as u64 {
        // Small range: recover directly on the calling thread without channel/rayon overhead.
        let cancel = AtomicBool::new(false);
        let chunk =
            recover_chunk_from_static_file(&static_file_provider, tx_range.clone(), &cancel);
        handle_chunk(
            chunk,
            &mut block_numbers,
            &mut active_block,
            &mut pending_senders,
            &mut processed_transactions,
            writer,
        )?;
    } else {
        debug!(target: "sync::stages::sender_recovery", ?tx_range, "Dispatching parallel recovery batch");

        let cancel = AtomicBool::new(false);
        // Use rayon::in_place_scope so the MDBX writer/cursor stay on the calling thread while
        // every worker finishes and drops its StaticFileJarProvider guard before recover_range
        // returns on either Ok or early Err. Each worker sends at most one chunk to its dedicated
        // sync_channel(1), so workers never block on send.
        rayon::in_place_scope(|scope| -> Result<(), StageError> {
            // Keep the cancel guard inside the scope closure so it sets `cancel = true` and drops
            // `receivers` before `rayon::in_place_scope` waits for in-flight workers to join.
            let _cancel_guard = CancelOnDrop(&cancel);

            let receivers: Vec<mpsc::Receiver<RecoveryChunk>> = tx_range
                .clone()
                .step_by(WORKER_CHUNK_SIZE)
                .map(|start| {
                    let chunk_range =
                        start..std::cmp::min(start + WORKER_CHUNK_SIZE as u64, tx_range.end);
                    let (tx, rx) = mpsc::sync_channel(1);
                    let sf = &static_file_provider;
                    let cancel = &cancel;
                    scope.spawn(move |_| {
                        if cancel.load(Ordering::Relaxed) {
                            return;
                        }
                        let _ = tx.send(recover_chunk_from_static_file(sf, chunk_range, cancel));
                    });
                    rx
                })
                .collect();

            debug!(target: "sync::stages::sender_recovery", ?tx_range, "Appending recovered senders to the database");

            let in_rayon = rayon::current_thread_index().is_some();
            for channel in receivers {
                let chunk = if in_rayon {
                    // If invoked on a rayon worker thread, yield to help run spawned jobs so a
                    // small/single-thread rayon pool can never deadlock waiting on recv().
                    loop {
                        match channel.try_recv() {
                            Ok(chunk) => break Some(chunk),
                            Err(mpsc::TryRecvError::Disconnected) => break None,
                            Err(mpsc::TryRecvError::Empty) => {
                                if !matches!(rayon::yield_now(), Some(rayon::Yield::Executed)) {
                                    break channel.recv().ok();
                                }
                            }
                        }
                    }
                } else {
                    channel.recv().ok()
                };
                let Some(chunk) = chunk else {
                    break;
                };
                handle_chunk(
                    chunk,
                    &mut block_numbers,
                    &mut active_block,
                    &mut pending_senders,
                    &mut processed_transactions,
                    writer,
                )?;
            }

            Ok(())
        })?;
    }

    if !pending_senders.is_empty() {
        writer.append_senders(pending_senders.drain(..))?;
    }

    debug!(target: "sync::stages::sender_recovery", ?tx_range, "Finished recovering senders batch");

    // Fail safe to ensure that we do not proceed without having recovered all senders.
    if processed_transactions != expected {
        return Err(StageError::Fatal(
            SenderRecoveryStageError::RecoveredSendersMismatch(GotExpected {
                got: processed_transactions,
                expected,
            })
            .into(),
        ));
    }
    Ok(())
}

/// Reads, decodes, and recovers senders for one bounded chunk directly from static files while
/// reusing one [`StaticFileCursor`] per file and one RLP scratch buffer across the chunk.
///
/// Retains the first recovery or read error after any successful prefix, matching sequential
/// semantics when the coordinator consumes chunks in transaction order.
fn recover_chunk_from_static_file<N>(
    static_file_provider: &StaticFileProvider<N>,
    chunk_range: Range<TxNumber>,
    cancel: &AtomicBool,
) -> RecoveryChunk
where
    N: NodePrimitives<SignedTx: Value + SignedTransaction>,
{
    let mut recovered =
        RecoveryChunk { first_tx: chunk_range.start, senders: Vec::new(), error: None };
    if chunk_range.is_empty() || cancel.load(Ordering::Relaxed) {
        return recovered;
    }

    recovered.senders.reserve_exact((chunk_range.end - chunk_range.start) as usize);
    let mut rlp_buf = Vec::with_capacity(128);

    let get_provider = |number: TxNumber| match static_file_provider
        .get_segment_provider(StaticFileSegment::Transactions, number)
    {
        Ok(provider) => Ok(Some(provider)),
        Err(
            ProviderError::MissingStaticFileTx(_, _) | ProviderError::MissingStaticFileBlock(_, _),
        ) => Ok(None),
        Err(err) => Err(err),
    };

    let mut provider = match get_provider(chunk_range.start) {
        Ok(Some(provider)) => provider,
        Ok(None) => return recovered,
        Err(err) => {
            recovered.error = Some(Box::new(SenderRecoveryStageError::StageError(err.into())));
            return recovered;
        }
    };
    let mut cursor = match provider.cursor() {
        Ok(cursor) => cursor,
        Err(err) => {
            recovered.error = Some(Box::new(SenderRecoveryStageError::StageError(err.into())));
            return recovered;
        }
    };

    'outer: for number in chunk_range {
        if cancel.load(Ordering::Relaxed) {
            break;
        }
        let mut retrying = false;
        let tx = loop {
            match cursor.get_one::<TransactionMask<N::SignedTx>>(number.into()) {
                Ok(Some(tx)) => break tx,
                Ok(None) => {
                    if retrying {
                        break 'outer;
                    }
                    // Never hold two jar guards: consecutive files can share a dashmap bucket.
                    drop(cursor);
                    drop(provider);
                    provider = match get_provider(number) {
                        Ok(Some(p)) => p,
                        Ok(None) => break 'outer,
                        Err(err) => {
                            recovered.error =
                                Some(Box::new(SenderRecoveryStageError::StageError(err.into())));
                            break 'outer;
                        }
                    };
                    cursor = match provider.cursor() {
                        Ok(c) => c,
                        Err(err) => {
                            recovered.error =
                                Some(Box::new(SenderRecoveryStageError::StageError(err.into())));
                            break 'outer;
                        }
                    };
                    retrying = true;
                }
                Err(err) => {
                    recovered.error =
                        Some(Box::new(SenderRecoveryStageError::StageError(err.into())));
                    break 'outer;
                }
            }
        };

        match recover_sender(number, tx, &mut rlp_buf) {
            Ok(sender) => recovered.senders.push(sender),
            Err(error) => {
                recovered.error = Some(error);
                break;
            }
        }
    }

    recovered
}

#[inline]
fn recover_sender<T: SignedTransaction>(
    tx_id: TxNumber,
    tx: T,
    rlp_buf: &mut Vec<u8>,
) -> Result<Address, Box<SenderRecoveryStageError>> {
    rlp_buf.clear();
    // We call [Signature::encode_and_recover_unchecked] because transactions run in the pipeline
    // are known to be valid - this means that we do not need to check whether or not the `s`
    // value is greater than `secp256k1n / 2` if past EIP-2. There are transactions
    // pre-homestead which have large `s` values, so using [Signature::recover_signer] here
    // would not be backwards-compatible.
    tx.recover_unchecked_with_buf(rlp_buf).map_err(|_| {
        Box::new(SenderRecoveryStageError::FailedRecovery(FailedSenderRecoveryError { tx: tx_id }))
    })
}

fn stage_checkpoint<Provider>(provider: &Provider) -> Result<EntitiesCheckpoint, StageError>
where
    Provider: StatsReader + StaticFileProviderFactory + PruneCheckpointReader,
{
    let pruned_entries = provider
        .get_prune_checkpoint(PruneSegment::SenderRecovery)?
        .and_then(|checkpoint| checkpoint.tx_number)
        .unwrap_or_default();
    Ok(EntitiesCheckpoint {
        // If `TransactionSenders` table was pruned, we will have a number of entries in it not
        // matching the actual number of processed transactions. To fix that, we add the
        // number of pruned `TransactionSenders` entries.
        processed: provider.count_entries::<tables::TransactionSenders>()? as u64 + pruned_entries,
        // Count only static files entries. If we count the database entries too, we may have
        // duplicates. We're sure that the static files have all entries that database has,
        // because we run the `StaticFileProducer` before starting the pipeline.
        total: provider.static_file_provider().count_entries::<tables::Transactions>()? as u64,
    })
}

#[derive(Error, Debug)]
#[error(transparent)]
enum SenderRecoveryStageError {
    /// A transaction failed sender recovery
    #[error(transparent)]
    FailedRecovery(#[from] FailedSenderRecoveryError),

    /// Number of recovered senders does not match
    #[error("mismatched sender count during recovery: {_0}")]
    RecoveredSendersMismatch(GotExpected<u64>),

    /// A different type of stage error occurred
    #[error(transparent)]
    StageError(#[from] StageError),
}

#[derive(Error, Debug)]
#[error("sender recovery failed for transaction {tx}")]
struct FailedSenderRecoveryError {
    /// The transaction that failed sender recovery
    tx: TxNumber,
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
    use reth_db_api::{cursor::DbCursorRO, models::StorageSettings};
    use reth_ethereum_primitives::{Block, TransactionSigned};
    use reth_primitives_traits::{SealedBlock, SignerRecoverable};
    use reth_provider::{
        providers::StaticFileWriter, BlockBodyIndicesProvider, DatabaseProviderFactory,
        PruneCheckpointWriter, StaticFileProviderFactory, TransactionsProvider,
    };
    use reth_prune_types::{PruneCheckpoint, PruneMode};
    use reth_stages_api::StageUnitCheckpoint;
    use reth_static_file_types::StaticFileSegment;
    use reth_testing_utils::generators::{
        self, random_block, random_block_range, BlockParams, BlockRangeParams,
    };

    stage_test_suite_ext!(SenderRecoveryTestRunner, sender_recovery);

    fn previous_block_numbers(
        range: Range<TxNumber>,
        blocks: &mut Peekable<impl Iterator<Item = (BlockNumber, StoredBlockBodyIndices)>>,
    ) -> Vec<BlockNumber> {
        range.fold(Vec::new(), |mut numbers, tx| {
            while let Some((block, indices)) = blocks.peek() {
                if indices.contains_tx(tx) {
                    numbers.push(*block);
                    return numbers;
                }
                blocks.next();
            }
            numbers
        })
    }

    #[test]
    fn block_number_expansion_matches_per_transaction_scan() {
        let indices = |first_tx_num, tx_count| StoredBlockBodyIndices { first_tx_num, tx_count };
        for blocks in [
            vec![],
            vec![
                (0, indices(0, 0)),
                (1, indices(0, 10)),
                (2, indices(10, 0)),
                (3, indices(10, 100_050)),
                (4, indices(100_060, 5)),
            ],
            // Invalid gaps/overlap must retain the old short result and iterator position.
            vec![(1, indices(0, 3)), (2, indices(5, 10))],
            vec![(1, indices(0, 8)), (2, indices(4, 10))],
        ] {
            let mut previous = blocks.clone().into_iter().peekable();
            let mut optimized = blocks.into_iter().peekable();
            for range in [0..0, 0..5, 5..15, 15..100_000, 100_000..100_065, 100_065..100_070] {
                assert_eq!(
                    block_numbers_for_range(range.clone(), &mut optimized),
                    previous_block_numbers(range, &mut previous),
                );
                assert_eq!(optimized.peek(), previous.peek());
            }
        }
    }

    #[test]
    fn recover_chunk_from_static_file_crosses_files_and_stops_at_first_error() {
        use reth_ethereum_primitives::EthPrimitives;
        use reth_provider::StaticFileProviderBuilder;

        let mut rng = generators::rng();
        let blocks = (0..=150)
            .map(|number| {
                random_block(
                    &mut rng,
                    number,
                    BlockParams { tx_count: Some(2), ..Default::default() },
                )
            })
            .collect::<Vec<_>>();

        let dir = tempfile::tempdir().unwrap();
        let sf: StaticFileProvider<EthPrimitives> =
            StaticFileProviderBuilder::read_write(&dir).with_blocks_per_file(64).build().unwrap();
        let mut expected = Vec::new();
        {
            let mut writer = sf.latest_writer(StaticFileSegment::Transactions).unwrap();
            let mut tx_num = 0u64;
            for block in &blocks {
                writer.increment_block(block.number).unwrap();
                for tx in &block.body().transactions {
                    expected.push(tx.recover_signer().unwrap());
                    writer.append_transaction(tx_num, tx).unwrap();
                    tx_num += 1;
                }
            }
            // Append one more block with a bad signature at tx 302 and a valid tx at 303.
            writer.increment_block(151).unwrap();
            let bad_tx = TransactionSigned::new_unhashed(
                blocks[0].body().transactions[0].clone().into_typed_transaction(),
                alloy_primitives::Signature::new(
                    alloy_primitives::U256::ZERO,
                    alloy_primitives::U256::ZERO,
                    false,
                ),
            );
            writer.append_transaction(tx_num, &bad_tx).unwrap();
            writer.append_transaction(tx_num + 1, &blocks[0].body().transactions[0]).unwrap();
            writer.commit().unwrap();
        }

        let cancel = AtomicBool::new(false);
        // Valid range crossing 3 static files (64 blocks/file -> 128 txs/file).
        let recovered = recover_chunk_from_static_file(&sf, 0..302, &cancel);
        assert_eq!(recovered.first_tx, 0);
        assert_eq!(recovered.senders, expected);
        assert!(recovered.error.is_none());

        // Range containing invalid signature at 302 must preserve prefix 300..302 and stop at 302.
        let with_err = recover_chunk_from_static_file(&sf, 300..304, &cancel);
        assert_eq!(with_err.first_tx, 300);
        assert_eq!(with_err.senders, expected[300..302]);
        assert_matches!(
            with_err.error.as_deref().unwrap(),
            SenderRecoveryStageError::FailedRecovery(FailedSenderRecoveryError { tx: 302 })
        );

        // Range extending past highest tx (303) returns only the existing prefix [303].
        let partial = recover_chunk_from_static_file(&sf, 303..310, &cancel);
        assert_eq!(partial.first_tx, 303);
        assert_eq!(partial.senders, expected[..1]);
        assert!(partial.error.is_none());

        // Empty and cancelled work must return without allocating sender storage or reading.
        for (range, cancelled) in [(304..304, false), (303..304, true)] {
            let chunk = recover_chunk_from_static_file(&sf, range, &AtomicBool::new(cancelled));
            assert_eq!(chunk.senders.capacity(), 0);
            assert!(chunk.error.is_none());
        }

        // Keep the second jar indexed but make its offsets unreadable. This forces a real
        // read error immediately after the last two rows of the first jar.
        let segment = StaticFileSegment::Transactions;
        let offsets = dir
            .path()
            .join(segment.filename(&sf.find_fixed_range(segment, 64)))
            .with_extension("off");
        drop(sf);
        let reader: StaticFileProvider<EthPrimitives> =
            StaticFileProviderBuilder::read_only(&dir).with_blocks_per_file(64).build().unwrap();
        let saved_offsets = offsets.with_extension("saved-off");
        std::fs::rename(&offsets, &saved_offsets).unwrap();
        let unreadable = recover_chunk_from_static_file(&reader, 126..130, &cancel);
        assert_eq!(unreadable.first_tx, 126);
        assert_eq!(unreadable.senders, expected[126..128]);
        assert_matches!(unreadable.error.as_deref(), Some(SenderRecoveryStageError::StageError(_)));

        std::fs::rename(saved_offsets, offsets).unwrap();
        let retried = recover_chunk_from_static_file(&reader, 126..130, &cancel);
        assert_eq!(retried.first_tx, 126);
        assert_eq!(retried.senders, expected[126..130]);
        assert!(retried.error.is_none());
    }

    /// Verify that a bad signature inside a parallel multi-chunk (> WORKER_CHUNK_SIZE) batch
    /// reports the exact bad block validation error and joins all scoped workers cleanly before
    /// returning so static-file guards can be immediately unwound/reused.
    #[tokio::test]
    async fn execute_parallel_chunks_invalid_signature_returns_block_validation_error() {
        let mut rng = generators::rng();
        let mut runner = SenderRecoveryTestRunner::default();
        runner.set_threshold(2_000);
        runner.db.factory.set_storage_settings_cache(StorageSettings::v2());

        // 600 txs across 4 non-empty blocks (> WORKER_CHUNK_SIZE=256 -> spans 3 parallel chunks).
        // Corrupt a signature inside block 2 (chunk 2).
        let mut blocks = (0..=4)
            .map(|number| {
                random_block(
                    &mut rng,
                    number,
                    BlockParams {
                        tx_count: Some(if number == 0 { 0 } else { 150 }),
                        ..Default::default()
                    },
                )
            })
            .collect::<Vec<_>>();
        let bad_block_number = 2u64;
        let bad_block_hash = blocks[bad_block_number as usize].hash();
        let mut bad_body = blocks[bad_block_number as usize].body().clone();
        // Corrupt the last tx of block 2 (tx #299, inside parallel chunk 2: 256..512), which
        // matches the key stored in tables::TransactionBlocks (last_tx_num -> block_number).
        bad_body.transactions[149] = TransactionSigned::new_unhashed(
            bad_body.transactions[149].clone().into_typed_transaction(),
            alloy_primitives::Signature::new(
                alloy_primitives::U256::ZERO,
                alloy_primitives::U256::ZERO,
                false,
            ),
        );
        blocks[bad_block_number as usize] = SealedBlock::from_sealed_parts(
            blocks[bad_block_number as usize].clone_sealed_header(),
            bad_body,
        );

        runner.db.insert_blocks(blocks.iter(), StorageKind::Static).unwrap();
        let input = ExecInput { target: Some(4), checkpoint: Some(StageCheckpoint::new(0)) };
        let err = runner.execute(input).await.unwrap().unwrap_err();
        assert_matches!(
            err,
            StageError::Block {
                block,
                error: BlockErrorKind::Validation(ConsensusError::TransactionSignerRecoveryError)
            } if block.block.number == bad_block_number && block.block.hash == bad_block_hash
        );
    }

    /// Worker chunks cross block boundaries and empty blocks; batched per-block writes must
    /// produce identical senders for both MDBX and static-file sender storage.
    #[tokio::test]
    async fn execute_multiple_worker_chunks_preserves_senders() {
        for settings in [StorageSettings::default(), StorageSettings::v2()] {
            let mut rng = generators::rng();
            let mut runner = SenderRecoveryTestRunner::default();
            runner.set_threshold(2_000);
            runner.db.factory.set_storage_settings_cache(settings);
            let input = ExecInput { target: Some(6), checkpoint: Some(StageCheckpoint::new(0)) };
            // 700 transactions across 6 blocks (including empty blocks 0 and 3) -> spans 3 chunks (256 each).
            let tx_counts = [0u8, 175, 175, 0, 175, 100, 75];
            let blocks = (0..=6)
                .map(|number| {
                    random_block(
                        &mut rng,
                        number,
                        BlockParams {
                            tx_count: Some(tx_counts[number as usize]),
                            ..Default::default()
                        },
                    )
                })
                .collect::<Vec<_>>();
            runner.db.insert_blocks(blocks.iter(), StorageKind::Static).unwrap();
            let result = runner.execute(input).await.unwrap().unwrap();
            assert_eq!(result.checkpoint.block_number, 6);
            assert!(result.done);
            runner.validate_execution(input, Some(result)).unwrap();
            let provider = runner.db.factory.provider().unwrap();
            let mut transaction_id = 0;
            for block in blocks.iter().skip(1) {
                for transaction in &block.body().transactions {
                    assert_eq!(
                        provider.transaction_sender(transaction_id).unwrap(),
                        Some(transaction.recover_signer().unwrap()),
                    );
                    transaction_id += 1;
                }
            }
            assert_eq!(transaction_id, 700);
        }
    }


    /// Execute a block range with a single transaction
    #[tokio::test]
    async fn execute_single_transaction() {
        let (previous_stage, stage_progress) = (500, 100);
        let mut rng = generators::rng();

        // Set up the runner
        let runner = SenderRecoveryTestRunner::default();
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
            Ok(ExecOutput { checkpoint: StageCheckpoint {
                block_number,
                stage_checkpoint: Some(StageUnitCheckpoint::Entities(EntitiesCheckpoint {
                    processed: 1,
                    total: 1
                }))
            }, done: true }) if block_number == previous_stage
        );

        // Validate the stage execution
        assert!(runner.validate_execution(input, result.ok()).is_ok(), "execution validation");
    }

    /// Ensure the static file header advances to trailing empty blocks.
    #[tokio::test]
    async fn execute_advances_static_file_for_trailing_empty_blocks() {
        let (stage_progress, target) = (0, 3);
        let mut rng = generators::rng();

        let runner = SenderRecoveryTestRunner::default();
        runner.db.factory.set_storage_settings_cache(StorageSettings::v2());
        let input = ExecInput {
            target: Some(target),
            checkpoint: Some(StageCheckpoint::new(stage_progress)),
        };

        let non_empty_block_number = stage_progress + 1;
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

        let result = runner.execute(input).await.unwrap();
        assert_matches!(result, Ok(ExecOutput { checkpoint, done: true }) if checkpoint.block_number == target);

        let highest_block = runner
            .db
            .factory
            .static_file_provider()
            .get_highest_static_file_block(StaticFileSegment::TransactionSenders);
        assert_eq!(Some(target), highest_block);
    }

    /// Execute the stage twice with input range that exceeds the commit threshold
    #[tokio::test]
    async fn execute_intermediate_commit() {
        let mut rng = generators::rng();

        let threshold = 10;
        let mut runner = SenderRecoveryTestRunner::default();
        runner.set_threshold(threshold);
        let (stage_progress, previous_stage) = (1000, 1100); // input exceeds threshold

        // Manually seed once with full input range
        let seed = random_block_range(
            &mut rng,
            stage_progress + 1..=previous_stage,
            BlockRangeParams { parent: Some(B256::ZERO), tx_count: 0..4, ..Default::default() },
        ); // set tx count range high enough to hit the threshold
        runner
            .db
            .insert_blocks(seed.iter(), StorageKind::Static)
            .expect("failed to seed execution");

        let total_transactions = runner
            .db
            .factory
            .static_file_provider()
            .count_entries::<tables::Transactions>()
            .unwrap() as u64;

        let first_input = ExecInput {
            target: Some(previous_stage),
            checkpoint: Some(StageCheckpoint::new(stage_progress)),
        };

        // Execute first time
        let result = runner.execute(first_input).await.unwrap();
        let mut tx_count = 0;
        let expected_progress = seed
            .iter()
            .find(|x| {
                tx_count += x.transaction_count();
                tx_count as u64 > threshold
            })
            .map(|x| x.number)
            .unwrap_or(previous_stage);
        assert_matches!(result, Ok(_));
        assert_eq!(
            result.unwrap(),
            ExecOutput {
                checkpoint: StageCheckpoint::new(expected_progress).with_entities_stage_checkpoint(
                    EntitiesCheckpoint {
                        processed: runner.db.count_entries::<tables::TransactionSenders>().unwrap()
                            as u64,
                        total: total_transactions
                    }
                ),
                done: false
            }
        );

        // Execute second time to completion
        runner.set_threshold(u64::MAX);
        let second_input = ExecInput {
            target: Some(previous_stage),
            checkpoint: Some(StageCheckpoint::new(expected_progress)),
        };
        let result = runner.execute(second_input).await.unwrap();
        assert_matches!(result, Ok(_));
        assert_eq!(
            result.as_ref().unwrap(),
            &ExecOutput {
                checkpoint: StageCheckpoint::new(previous_stage).with_entities_stage_checkpoint(
                    EntitiesCheckpoint { processed: total_transactions, total: total_transactions }
                ),
                done: true
            }
        );

        assert!(runner.validate_execution(first_input, result.ok()).is_ok(), "validation failed");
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

        let mut tx_senders = Vec::new();
        let mut tx_number = 0;
        for block in &blocks[..=max_processed_block] {
            for transaction in &block.body().transactions {
                if block.number > max_pruned_block {
                    tx_senders
                        .push((tx_number, transaction.recover_signer().expect("recover signer")));
                }
                tx_number += 1;
            }
        }
        db.insert_transaction_senders(tx_senders).expect("insert tx hash numbers");

        let provider = db.factory.provider_rw().unwrap();
        provider
            .save_prune_checkpoint(
                PruneSegment::SenderRecovery,
                PruneCheckpoint {
                    block_number: Some(max_pruned_block),
                    tx_number: Some(
                        blocks[..=max_pruned_block as usize]
                            .iter()
                            .map(|block| block.transaction_count() as u64)
                            .sum(),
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

    struct SenderRecoveryTestRunner {
        db: TestStageDB,
        threshold: u64,
    }

    impl Default for SenderRecoveryTestRunner {
        fn default() -> Self {
            Self { threshold: 1000, db: TestStageDB::default() }
        }
    }

    impl SenderRecoveryTestRunner {
        fn set_threshold(&mut self, threshold: u64) {
            self.threshold = threshold;
        }

        /// # Panics
        ///
        /// 1. If there are any entries in the [`tables::TransactionSenders`] table above a given
        ///    block number.
        /// 2. If there is no requested block entry in the bodies table, but
        ///    [`tables::TransactionSenders`] is not empty.
        fn ensure_no_senders_by_block(&self, block: BlockNumber) -> Result<(), TestRunnerError> {
            let body_result = self
                .db
                .factory
                .provider_rw()?
                .block_body_indices(block)?
                .ok_or(ProviderError::BlockBodyIndicesNotFound(block));
            match body_result {
                Ok(body) => self.db.ensure_no_entry_above::<tables::TransactionSenders, _>(
                    body.last_tx_num(),
                    |key| key,
                )?,
                Err(_) => {
                    assert!(self.db.table_is_empty::<tables::TransactionSenders>()?);
                }
            };

            Ok(())
        }
    }

    impl StageTestRunner for SenderRecoveryTestRunner {
        type S = SenderRecoveryStage;

        fn db(&self) -> &TestStageDB {
            &self.db
        }

        fn stage(&self) -> Self::S {
            SenderRecoveryStage { commit_threshold: self.threshold, prune_mode: None }
        }
    }

    impl ExecuteStageTestRunner for SenderRecoveryTestRunner {
        type Seed = Vec<SealedBlock<Block>>;

        fn seed_execution(&mut self, input: ExecInput) -> Result<Self::Seed, TestRunnerError> {
            let mut rng = generators::rng();
            let stage_progress = input.checkpoint().block_number;
            let end = input.target();

            let blocks = random_block_range(
                &mut rng,
                stage_progress..=end,
                BlockRangeParams { parent: Some(B256::ZERO), tx_count: 0..2, ..Default::default() },
            );
            self.db.insert_blocks(blocks.iter(), StorageKind::Static)?;
            Ok(blocks)
        }

        fn validate_execution(
            &self,
            input: ExecInput,
            output: Option<ExecOutput>,
        ) -> Result<(), TestRunnerError> {
            match output {
                Some(output) => {
                    let provider = self.db.factory.provider()?;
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
                            let transaction: TransactionSigned = provider
                                .transaction_by_id_unhashed(tx_id)?
                                .expect("no transaction entry");
                            let signer =
                                transaction.recover_signer().expect("failed to recover signer");
                            assert_eq!(Some(signer), provider.transaction_sender(tx_id)?)
                        }
                    }
                }
                None => self.ensure_no_senders_by_block(input.checkpoint().block_number)?,
            };

            Ok(())
        }
    }

    impl UnwindStageTestRunner for SenderRecoveryTestRunner {
        fn validate_unwind(&self, input: UnwindInput) -> Result<(), TestRunnerError> {
            self.ensure_no_senders_by_block(input.unwind_to)
        }
    }
}
