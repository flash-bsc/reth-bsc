use alloy_primitives::{keccak256, map::HashSet, Address, B256};
use itertools::Itertools;
use rayon::prelude::*;
use reth_config::config::{EtlConfig, HashingConfig};
use reth_db_api::{
    cursor::{DbCursorRO, DbCursorRW},
    tables,
    transaction::{DbTx, DbTxMut},
    RawKey, RawTable, RawValue,
};
use reth_etl::Collector;
use reth_primitives_traits::Account;
use reth_provider::{
    AccountExtReader, DBProvider, HashingWriter, StatsReader, StorageSettingsCache,
};
use reth_stages_api::{
    AccountHashingCheckpoint, BlockRangeOutput, EntitiesCheckpoint, ExecInput, ExecOutput, Stage,
    StageCheckpoint, StageError, StageId, UnwindInput, UnwindOutput,
};
use reth_storage_errors::provider::ProviderResult;
use std::{
    fmt::Debug,
    ops::{Range, RangeInclusive},
    sync::mpsc::{self, Receiver},
};
use tracing::*;

/// Maximum number of channels that can exist in memory (~1M accounts in flight).
const MAXIMUM_CHANNELS: usize = 256;

/// Maximum number of accounts to hash per rayon worker job.
const WORKER_CHUNK_SIZE: usize = 4_096;

/// Threshold above which incremental account hashing uses rayon parallelism.
const PARALLEL_HASH_THRESHOLD: usize = 4_096;

/// Account hashing stage hashes plain account.
/// This is preparation before generating intermediate hashes and calculating Merkle tree root.
#[derive(Clone, Debug)]
pub struct AccountHashingStage {
    /// The threshold (in number of blocks) for switching between incremental
    /// hashing and full storage hashing.
    pub clean_threshold: u64,
    /// The maximum number of accounts to process before committing during unwind.
    pub commit_threshold: u64,
    /// The maximum number of changeset entries to process before committing. The stage commits
    /// after either `commit_threshold` blocks or `commit_entries` entries, whichever comes first.
    pub commit_entries: u64,
    /// ETL configuration
    pub etl_config: EtlConfig,
}

impl AccountHashingStage {
    /// Create new instance of [`AccountHashingStage`].
    pub const fn new(config: HashingConfig, etl_config: EtlConfig) -> Self {
        Self {
            clean_threshold: config.clean_threshold,
            commit_threshold: config.commit_threshold,
            commit_entries: config.commit_entries,
            etl_config,
        }
    }
}

#[cfg(any(test, feature = "test-utils"))]
impl AccountHashingStage {
    /// Initializes the `PlainAccountState` table with `num_accounts` having some random state
    /// at the target block, with `txs_range` transactions in each block.
    ///
    /// Proceeds to go to the `BlockTransitionIndex` end, go back `transitions` and change the
    /// account state in the `AccountChangeSets` table.
    pub fn seed<Tx: DbTx + DbTxMut + 'static, N: reth_provider::providers::ProviderNodeTypes>(
        provider: &reth_provider::DatabaseProvider<Tx, N>,
        opts: SeedOpts,
    ) -> Result<Vec<(alloy_primitives::Address, Account)>, StageError>
    where
        N::Primitives: reth_primitives_traits::NodePrimitives<
            Block = reth_ethereum_primitives::Block,
            BlockHeader = reth_primitives_traits::Header,
        >,
    {
        use alloy_primitives::U256;
        use reth_db_api::models::AccountBeforeTx;
        use reth_provider::{BlockWriter, StaticFileProviderFactory, StaticFileWriter};
        use reth_testing_utils::{
            generators,
            generators::{random_block_range, random_eoa_accounts, BlockRangeParams},
        };

        let mut rng = generators::rng();

        let blocks = random_block_range(
            &mut rng,
            opts.blocks.clone(),
            BlockRangeParams { parent: Some(B256::ZERO), tx_count: opts.txs, ..Default::default() },
        );

        for block in blocks {
            provider.insert_block(&block.try_recover().unwrap()).unwrap();
        }
        provider
            .static_file_provider()
            .latest_writer(reth_static_file_types::StaticFileSegment::Headers)
            .unwrap()
            .commit()
            .unwrap();
        let mut accounts = random_eoa_accounts(&mut rng, opts.accounts);
        {
            // Account State generator
            let mut account_cursor =
                provider.tx_ref().cursor_write::<tables::PlainAccountState>()?;
            accounts.sort_by_key(|a| a.0);
            for (addr, acc) in &accounts {
                account_cursor.append(*addr, acc)?;
            }

            let mut acc_changeset_cursor =
                provider.tx_ref().cursor_write::<tables::AccountChangeSets>()?;
            for (t, (addr, acc)) in opts.blocks.zip(&accounts) {
                let Account { nonce, balance, .. } = acc;
                let prev_acc = Account {
                    nonce: nonce - 1,
                    balance: balance - U256::from(1),
                    bytecode_hash: None,
                };
                let acc_before_tx = AccountBeforeTx { address: *addr, info: Some(prev_acc) };
                acc_changeset_cursor.append(t, &acc_before_tx)?;
            }
        }

        Ok(accounts)
    }
}

impl Default for AccountHashingStage {
    fn default() -> Self {
        Self {
            clean_threshold: 5_000_000,
            commit_threshold: 100_000,
            commit_entries: 30_000_000,
            etl_config: EtlConfig::default(),
        }
    }
}

impl<Provider> Stage<Provider> for AccountHashingStage
where
    Provider: DBProvider<Tx: DbTxMut>
        + HashingWriter
        + AccountExtReader
        + StatsReader
        + StorageSettingsCache,
{
    /// Return the id of the stage
    fn id(&self) -> StageId {
        StageId::AccountHashing
    }

    /// Execute the stage.
    ///
    /// When `use_hashed_state` is enabled, this stage is a no-op because the execution stage
    /// writes directly to `HashedAccounts`. Otherwise, it hashes plain state to populate hashed
    /// tables.
    fn execute(&mut self, provider: &Provider, input: ExecInput) -> Result<ExecOutput, StageError> {
        if input.target_reached() {
            return Ok(ExecOutput::done(input.checkpoint()))
        }

        // If using hashed state as canonical, execution already writes to `HashedAccounts`,
        // so this stage becomes a no-op.
        if provider.cached_storage_settings().use_hashed_state() {
            return Ok(ExecOutput::done(input.checkpoint().with_block_number(input.target())));
        }

        // Use the total remaining range to decide clean vs incremental.
        let total_range = input.target() - input.checkpoint().block_number;
        let from_block = input.next_block();

        if total_range > self.clean_threshold || from_block == 1 {
            // if there are more blocks than threshold it is faster to go over Plain state and
            // hash all accounts otherwise take changesets aggregate the sets and apply
            // hashing to HashedAccounts table. Also, if we start from genesis, we need to
            // hash from scratch, as genesis accounts are not in changeset.
            let tx = provider.tx_ref();

            // clear table, load all accounts and hash them
            tx.clear::<tables::HashedAccounts>()?;

            let mut accounts_cursor = tx.cursor_read::<RawTable<tables::PlainAccountState>>()?;
            let mut collector =
                Collector::<B256, RawValue<Account>>::new(
                    self.etl_config.file_size,
                    self.etl_config.dir.clone(),
                );
            let mut channels = Vec::with_capacity(MAXIMUM_CHANNELS);

            // channels used to return batched results of account hashing
            for chunk in &accounts_cursor.walk(None)?.chunks(WORKER_CHUNK_SIZE) {
                let chunk = chunk.collect::<Result<Vec<_>, _>>()?;
                let (tx, rx) = mpsc::sync_channel(1);
                channels.push(rx);
                // Spawn the hashing task onto the global rayon pool
                rayon::spawn(move || {
                    let mut hashed = Vec::with_capacity(chunk.len());
                    for (address, account) in chunk {
                        let address = address.key().unwrap();
                        hashed.push((keccak256(address), account));
                    }
                    let _ = tx.send(hashed);
                });

                // Flush to ETL when channels length reaches MAXIMUM_CHANNELS
                if channels.len() >= MAXIMUM_CHANNELS {
                    collect(&mut channels, &mut collector)?;
                }
            }

            collect(&mut channels, &mut collector)?;

            let mut hashed_account_cursor =
                tx.cursor_write::<RawTable<tables::HashedAccounts>>()?;

            let total_hashes = collector.len();
            let interval = (total_hashes / 10).max(1);
            for (index, item) in collector.iter()?.enumerate() {
                if index > 0 && index.is_multiple_of(interval) {
                    info!(
                        target: "sync::stages::hashing_account",
                        progress = %format!("{:.2}%", (index as f64 / total_hashes as f64) * 100.0),
                        "Inserting hashes"
                    );
                }

                let (key, value) = item?;
                hashed_account_cursor
                    .append(RawKey::<B256>::from_vec(key), &RawValue::<Account>::from_vec(value))?;
            }

            let checkpoint = StageCheckpoint::new(input.target())
                .with_account_hashing_stage_checkpoint(AccountHashingCheckpoint {
                    progress: stage_checkpoint_progress(provider)?,
                    ..Default::default()
                });

            Ok(ExecOutput { checkpoint, done: true })
        } else {
            // Stream changesets entry-by-entry, bounded by both block count
            // (commit_threshold) and entry count (commit_entries), whichever comes first.
            let BlockRangeOutput { block_range, is_final_range } =
                input.next_block_range_with_threshold(self.commit_threshold);
            let (from_block, to_block) = block_range.into_inner();

            let tx = provider.tx_ref();
            let mut changeset_cursor = tx.cursor_read::<tables::AccountChangeSets>()?;
            let mut changed: HashSet<Address> = HashSet::default();
            let mut total_entries = 0u64;
            let mut last_block = from_block;

            for entry in changeset_cursor.walk_range(from_block..=to_block)? {
                let (block_number, account_before) = entry?;

                // Check the entry limit only at block boundaries so we never
                // checkpoint mid-block (which would skip the remaining entries
                // for that block on the next invocation).
                if block_number != last_block && total_entries >= self.commit_entries {
                    break;
                }

                last_block = block_number;
                changed.insert(account_before.address);
                total_entries += 1;
            }

            let mut changed: Vec<_> = changed.into_iter().collect();
            if changed.len() >= PARALLEL_HASH_THRESHOLD {
                changed.par_sort_unstable();
            } else {
                changed.sort_unstable();
            }

            let accounts = provider.basic_accounts(changed)?;
            insert_hashed_accounts(tx, accounts)?;

            let exhausted = total_entries < self.commit_entries;
            let done = exhausted && is_final_range;
            let progress_block = if exhausted { to_block } else { last_block };

            let checkpoint = StageCheckpoint::new(progress_block)
                .with_account_hashing_stage_checkpoint(AccountHashingCheckpoint {
                    progress: stage_checkpoint_progress(provider)?,
                    ..Default::default()
                });

            Ok(ExecOutput { checkpoint, done })
        }
    }

    /// Unwind the stage.
    fn unwind(
        &mut self,
        provider: &Provider,
        input: UnwindInput,
    ) -> Result<UnwindOutput, StageError> {
        // NOTE: this runs in both v1 and v2 mode. In v2 mode, execution writes
        // directly to `HashedAccounts`, but the unwind must still revert those
        // entries here because `MerkleUnwind` runs after this stage (in unwind
        // order) and needs `HashedAccounts` to reflect the target block state
        // before it can verify the state root.
        let (range, unwind_progress, _) =
            input.unwind_block_range_with_threshold(self.commit_threshold);

        provider.unwind_account_hashing_range(range)?;

        let mut stage_checkpoint =
            input.checkpoint.account_hashing_stage_checkpoint().unwrap_or_default();

        stage_checkpoint.progress = stage_checkpoint_progress(provider)?;

        Ok(UnwindOutput {
            checkpoint: StageCheckpoint::new(unwind_progress)
                .with_account_hashing_stage_checkpoint(stage_checkpoint),
        })
    }
}

/// Flushes batched channel hashes to ETL collector.
fn collect(
    channels: &mut Vec<Receiver<Vec<(B256, RawValue<Account>)>>>,
    collector: &mut Collector<B256, RawValue<Account>>,
) -> Result<(), StageError> {
    for channel in channels.drain(..) {
        if let Ok(entries) = channel.recv() {
            for (key, v) in entries {
                collector.insert(key, v)?;
            }
        }
    }
    info!(target: "sync::stages::hashing_account", "Hashed {} entries", collector.len());
    Ok(())
}

/// Hashes deduplicated plain account lookups (in parallel for large batches), sorts by hashed
/// address, and writes updates/deletions into `HashedAccounts`.
fn insert_hashed_accounts<TX: DbTxMut>(
    tx: &TX,
    accounts: Vec<(Address, Option<Account>)>,
) -> Result<(), StageError> {
    if accounts.is_empty() {
        return Ok(())
    }

    let hashed_accounts: Vec<(B256, Option<Account>)> =
        if accounts.len() >= PARALLEL_HASH_THRESHOLD {
            let mut hashed: Vec<_> = accounts
                .into_par_iter()
                .map(|(address, account)| (keccak256(address), account))
                .collect();
            hashed.par_sort_unstable_by_key(|(hashed_address, _)| *hashed_address);
            hashed
        } else {
            let mut hashed: Vec<_> = accounts
                .into_iter()
                .map(|(address, account)| (keccak256(address), account))
                .collect();
            hashed.sort_unstable_by_key(|(hashed_address, _)| *hashed_address);
            hashed
        };

    let mut hashed_accounts_cursor = tx.cursor_write::<tables::HashedAccounts>()?;
    for (hashed_address, account) in hashed_accounts {
        if let Some(account) = account {
            hashed_accounts_cursor.upsert(hashed_address, &account)?;
        } else if hashed_accounts_cursor.seek_exact(hashed_address)?.is_some() {
            hashed_accounts_cursor.delete_current()?;
        }
    }
    Ok(())
}

// TODO: Rewrite this
/// `SeedOpts` provides configuration parameters for calling `AccountHashingStage::seed`
/// in unit tests or benchmarks to generate an initial database state for running the
/// stage.
///
/// In order to check the "full hashing" mode of the stage you want to generate more
/// transitions than `AccountHashingStage.clean_threshold`. This requires:
/// 1. Creating enough blocks so there's enough transactions to generate the required transition
///    keys in the `BlockTransitionIndex` (which depends on the `TxTransitionIndex` internally)
/// 2. Setting `blocks.len() > clean_threshold` so that there's enough diffs to actually take the
///    2nd codepath
#[derive(Clone, Debug)]
pub struct SeedOpts {
    /// The range of blocks to be generated
    pub blocks: RangeInclusive<u64>,
    /// The number of accounts to be generated
    pub accounts: usize,
    /// The range of transactions to be generated per block.
    pub txs: Range<u8>,
}

fn stage_checkpoint_progress(provider: &impl StatsReader) -> ProviderResult<EntitiesCheckpoint> {
    Ok(EntitiesCheckpoint {
        processed: provider.count_entries::<tables::HashedAccounts>()? as u64,
        total: provider.count_entries::<tables::PlainAccountState>()? as u64,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_utils::{
        stage_test_suite_ext, ExecuteStageTestRunner, StageTestRunner, TestRunnerError,
        UnwindStageTestRunner,
    };
    use alloy_primitives::U256;
    use assert_matches::assert_matches;
    use reth_primitives_traits::Account;
    use reth_provider::providers::StaticFileWriter;
    use reth_stages_api::StageUnitCheckpoint;
    use test_utils::*;

    stage_test_suite_ext!(AccountHashingTestRunner, account_hashing);

    #[tokio::test]
    async fn execute_clean_account_hashing() {
        let (previous_stage, stage_progress) = (20, 10);
        // Set up the runner
        let mut runner = AccountHashingTestRunner::default();
        runner.set_clean_threshold(1);

        let input = ExecInput {
            target: Some(previous_stage),
            checkpoint: Some(StageCheckpoint::new(stage_progress)),
        };

        runner.seed_execution(input).expect("failed to seed execution");

        let rx = runner.execute(input);
        let result = rx.await.unwrap();

        assert_matches!(
            result,
            Ok(ExecOutput {
                checkpoint: StageCheckpoint {
                    block_number,
                    stage_checkpoint: Some(StageUnitCheckpoint::Account(AccountHashingCheckpoint {
                        progress: EntitiesCheckpoint {
                            processed,
                            total,
                        },
                        ..
                    })),
                },
                done: true,
            }) if block_number == previous_stage &&
                processed == total &&
                total == runner.db.count_entries::<tables::PlainAccountState>().unwrap() as u64
        );

        // Validate the stage execution
        assert!(runner.validate_execution(input, result.ok()).is_ok(), "execution validation");
    }

    #[test]
    fn incremental_parallel_account_hashing_matches_reference() {
        use reth_provider::DatabaseProviderFactory;
        for count in [0usize, 1, 64, PARALLEL_HASH_THRESHOLD - 1, PARALLEL_HASH_THRESHOLD + 512] {
            let ref_runner = AccountHashingTestRunner::default();
            let opt_runner = AccountHashingTestRunner::default();

            let initial: Vec<(Address, Option<Account>)> = (0..count)
                .map(|i| {
                    let mut addr = [0u8; 20];
                    addr[12..].copy_from_slice(&(i as u64).to_be_bytes());
                    let account = Account {
                        nonce: i as u64,
                        balance: U256::from(i as u64 * 10),
                        bytecode_hash: None,
                    };
                    (Address::from(addr), Some(account))
                })
                .collect();

            // Seed identical initial HashedAccounts in both DBs.
            ref_runner
                .db
                .commit(|tx| {
                    for (addr, acc) in &initial {
                        if let Some(acc) = acc {
                            tx.put::<tables::HashedAccounts>(keccak256(addr), *acc)?;
                        }
                    }
                    Ok(())
                })
                .unwrap();
            opt_runner
                .db
                .commit(|tx| {
                    for (addr, acc) in &initial {
                        if let Some(acc) = acc {
                            tx.put::<tables::HashedAccounts>(keccak256(addr), *acc)?;
                        }
                    }
                    Ok(())
                })
                .unwrap();

            // Mix updates, deletions, non-existent deletions, and new accounts.
            let mut updates: Vec<(Address, Option<Account>)> = Vec::with_capacity(count + 10);
            for i in 0..count {
                let mut addr = [0u8; 20];
                addr[12..].copy_from_slice(&(i as u64).to_be_bytes());
                let acc = match i % 4 {
                    0 => None, // delete existing
                    1 => Some(Account {
                        nonce: i as u64 + 1,
                        balance: U256::from(i as u64 * 10 + 5),
                        bytecode_hash: Some(keccak256(addr)),
                    }),
                    _ => Some(Account {
                        nonce: i as u64,
                        balance: U256::from(i as u64 * 10),
                        bytecode_hash: None,
                    }),
                };
                updates.push((Address::from(addr), acc));
            }
            for extra in 0..5usize {
                let mut addr = [0xffu8; 20];
                addr[12..].copy_from_slice(&(extra as u64).to_be_bytes());
                // Delete non-existent and create brand-new accounts.
                let acc = (extra % 2 == 0).then_some(Account {
                    nonce: 42,
                    balance: U256::from(999),
                    bytecode_hash: None,
                });
                updates.push((Address::from(addr), acc));
            }

            let ref_provider = ref_runner.db.factory.database_provider_rw().unwrap();
            ref_provider.insert_account_for_hashing(updates.clone()).unwrap();
            ref_provider.commit().unwrap();

            let opt_provider = opt_runner.db.factory.database_provider_rw().unwrap();
            insert_hashed_accounts(opt_provider.tx_ref(), updates).unwrap();
            opt_provider.commit().unwrap();

            let dump = |runner: &AccountHashingTestRunner| -> Vec<(B256, Account)> {
                runner
                    .db
                    .query(|tx| {
                        Ok(tx
                            .cursor_read::<tables::HashedAccounts>()?
                            .walk(None)?
                            .collect::<Result<Vec<_>, _>>()?)
                    })
                    .unwrap()
            };
            assert_eq!(dump(&opt_runner), dump(&ref_runner), "mismatch for count={count}");
        }
    }

    #[tokio::test]
    async fn clean_account_hashing_multi_chunk_and_etl_spill() {
        let mut runner = AccountHashingTestRunner::default();
        runner.set_clean_threshold(1);
        runner.etl_config = EtlConfig { file_size: 4096, dir: None };

        let count = WORKER_CHUNK_SIZE + 512;
        let expected: Vec<(B256, Account)> = {
            let mut entries = Vec::with_capacity(count);
            runner
                .db
                .commit(|tx| {
                    let mut cursor = tx.cursor_write::<tables::PlainAccountState>()?;
                    for i in 0..count {
                        let mut addr = [0u8; 20];
                        addr[12..].copy_from_slice(&(i as u64).to_be_bytes());
                        let address = Address::from(addr);
                        let account = Account {
                            nonce: i as u64 + 1,
                            balance: U256::from(i as u64 * 100 + 1),
                            bytecode_hash: (i % 3 == 0).then(|| keccak256(address)),
                        };
                        cursor.append(address, &account)?;
                        entries.push((keccak256(address), account));
                    }
                    Ok(())
                })
                .unwrap();
            entries.sort_unstable_by_key(|(k, _)| *k);
            entries
        };

        let input = ExecInput { target: Some(20), checkpoint: Some(StageCheckpoint::new(10)) };
        let result = runner.execute(input).await.unwrap().unwrap();
        assert!(result.done);

        let actual: Vec<(B256, Account)> = runner
            .db
            .query(|tx| {
                Ok(tx
                    .cursor_read::<tables::HashedAccounts>()?
                    .walk(None)?
                    .collect::<Result<Vec<_>, _>>()?)
            })
            .unwrap();
        assert_eq!(actual, expected);
    }

    mod test_utils {
        use super::*;
        use crate::test_utils::TestStageDB;
        use reth_provider::DatabaseProviderFactory;

        pub(crate) struct AccountHashingTestRunner {
            pub(crate) db: TestStageDB,
            commit_threshold: u64,
            clean_threshold: u64,
            commit_entries: u64,
            pub(crate) etl_config: EtlConfig,
        }

        impl AccountHashingTestRunner {
            pub(crate) fn set_clean_threshold(&mut self, threshold: u64) {
                self.clean_threshold = threshold;
            }

            #[expect(dead_code)]
            pub(crate) fn set_commit_threshold(&mut self, threshold: u64) {
                self.commit_threshold = threshold;
            }

            /// Iterates over `PlainAccount` table and checks that the accounts match the ones
            /// in the `HashedAccounts` table
            pub(crate) fn check_hashed_accounts(&self) -> Result<(), TestRunnerError> {
                self.db.query(|tx| {
                    let mut acc_cursor = tx.cursor_read::<tables::PlainAccountState>()?;
                    let mut hashed_acc_cursor = tx.cursor_read::<tables::HashedAccounts>()?;

                    while let Some((address, account)) = acc_cursor.next()? {
                        let hashed_addr = keccak256(address);
                        if let Some((_, acc)) = hashed_acc_cursor.seek_exact(hashed_addr)? {
                            assert_eq!(acc, account)
                        }
                    }
                    Ok(())
                })?;

                Ok(())
            }

            /// Same as `check_hashed_accounts`, only that checks with the old account state,
            /// namely, the same account with nonce - 1 and balance - 1.
            pub(crate) fn check_old_hashed_accounts(&self) -> Result<(), TestRunnerError> {
                self.db.query(|tx| {
                    let mut acc_cursor = tx.cursor_read::<tables::PlainAccountState>()?;
                    let mut hashed_acc_cursor = tx.cursor_read::<tables::HashedAccounts>()?;

                    while let Some((address, account)) = acc_cursor.next()? {
                        let Account { nonce, balance, .. } = account;
                        let old_acc = Account {
                            nonce: nonce - 1,
                            balance: balance - U256::from(1),
                            bytecode_hash: None,
                        };
                        let hashed_addr = keccak256(address);
                        if let Some((_, acc)) = hashed_acc_cursor.seek_exact(hashed_addr)? {
                            assert_eq!(acc, old_acc)
                        }
                    }
                    Ok(())
                })?;

                Ok(())
            }
        }

        impl Default for AccountHashingTestRunner {
            fn default() -> Self {
                Self {
                    db: TestStageDB::default(),
                    commit_threshold: 1000,
                    clean_threshold: 1000,
                    commit_entries: u64::MAX,
                    etl_config: EtlConfig::default(),
                }
            }
        }

        impl StageTestRunner for AccountHashingTestRunner {
            type S = AccountHashingStage;

            fn db(&self) -> &TestStageDB {
                &self.db
            }

            fn stage(&self) -> Self::S {
                Self::S {
                    commit_threshold: self.commit_threshold,
                    clean_threshold: self.clean_threshold,
                    commit_entries: self.commit_entries,
                    etl_config: self.etl_config.clone(),
                }
            }
        }

        impl ExecuteStageTestRunner for AccountHashingTestRunner {
            type Seed = Vec<(Address, Account)>;

            fn seed_execution(&mut self, input: ExecInput) -> Result<Self::Seed, TestRunnerError> {
                let provider = self.db.factory.database_provider_rw()?;
                let res = Ok(AccountHashingStage::seed(
                    &provider,
                    SeedOpts { blocks: 0..=input.target(), accounts: 10, txs: 0..3 },
                )
                .unwrap());
                provider.commit().expect("failed to commit");
                res
            }

            fn validate_execution(
                &self,
                input: ExecInput,
                output: Option<ExecOutput>,
            ) -> Result<(), TestRunnerError> {
                if let Some(output) = output {
                    let start_block = input.next_block();
                    let end_block = output.checkpoint.block_number;
                    if start_block > end_block {
                        return Ok(())
                    }
                }
                self.check_hashed_accounts()
            }
        }

        impl UnwindStageTestRunner for AccountHashingTestRunner {
            fn validate_unwind(&self, _input: UnwindInput) -> Result<(), TestRunnerError> {
                self.check_old_hashed_accounts()
            }
        }
    }
}
