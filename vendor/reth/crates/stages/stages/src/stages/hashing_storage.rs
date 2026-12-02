use alloy_primitives::{
    b256, keccak256,
    map::{HashMap, HashSet},
    Address, B256, U256,
};
use itertools::Itertools;
use rayon::prelude::*;
use reth_config::config::{EtlConfig, HashingConfig};
use reth_db_api::{
    cursor::{DbCursorRO, DbCursorRW, DbDupCursorRO, DbDupCursorRW},
    models::{BlockNumberAddress, CompactU256},
    table::{Decompress, Encode},
    tables,
    transaction::{DbTx, DbTxMut},
};
use reth_etl::Collector;
use reth_primitives_traits::StorageEntry;
use reth_provider::{DBProvider, HashingWriter, StatsReader, StorageReader};
use reth_stages_api::{
    BlockRangeOutput, EntitiesCheckpoint, ExecInput, ExecOutput, Stage, StageCheckpoint,
    StageError, StageId, StorageHashingCheckpoint, UnwindInput, UnwindOutput,
};
use reth_storage_api::StorageSettingsCache;
use reth_storage_errors::provider::ProviderResult;
use std::{
    fmt::Debug,
    sync::mpsc::{self, Receiver},
};
use tracing::*;

/// Maximum number of channels that can exist in memory (~1M storage slots in flight).
const MAXIMUM_CHANNELS: usize = 256;

/// Maximum number of storage entries to hash per rayon worker job.
const WORKER_CHUNK_SIZE: usize = 4_096;

/// Threshold above which incremental storage hashing uses rayon parallelism.
const PARALLEL_HASH_THRESHOLD: usize = 4_096;

/// Fixed-size 64-byte ETL key (`hashed_address || hashed_slot`) avoiding a heap allocation per
/// storage entry during clean storage hashing.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct HashedStorageKey([u8; 64]);

impl HashedStorageKey {
    #[inline]
    fn new(hashed_address: B256, hashed_slot: B256) -> Self {
        let mut bytes = [0u8; 64];
        bytes[..32].copy_from_slice(hashed_address.as_slice());
        bytes[32..].copy_from_slice(hashed_slot.as_slice());
        Self(bytes)
    }
}

impl Encode for HashedStorageKey {
    type Encoded = [u8; 64];

    #[inline]
    fn encode(self) -> Self::Encoded {
        self.0
    }
}

/// Keccak256 hash of the zero address.
const HASHED_ZERO_ADDRESS: B256 =
    b256!("0x5380c7b7ae81a58eb98d9c78de4a1fd7fd9535fc953ed2be602daaa41767312a");

/// Storage hashing stage hashes plain storage.
/// This is preparation before generating intermediate hashes and calculating Merkle tree root.
#[derive(Debug)]
pub struct StorageHashingStage {
    /// The threshold (in number of blocks) for switching between incremental
    /// hashing and full storage hashing.
    pub clean_threshold: u64,
    /// The maximum number of slots to process before committing during unwind.
    pub commit_threshold: u64,
    /// The maximum number of changeset entries to process before committing. The stage commits
    /// after either `commit_threshold` blocks or `commit_entries` entries, whichever comes first.
    pub commit_entries: u64,
    /// ETL configuration
    pub etl_config: EtlConfig,
}

impl StorageHashingStage {
    /// Create new instance of [`StorageHashingStage`].
    pub const fn new(config: HashingConfig, etl_config: EtlConfig) -> Self {
        Self {
            clean_threshold: config.clean_threshold,
            commit_threshold: config.commit_threshold,
            commit_entries: config.commit_entries,
            etl_config,
        }
    }
}

impl Default for StorageHashingStage {
    fn default() -> Self {
        Self {
            clean_threshold: 5_000_000,
            commit_threshold: 100_000,
            commit_entries: 30_000_000,
            etl_config: EtlConfig::default(),
        }
    }
}

impl<Provider> Stage<Provider> for StorageHashingStage
where
    Provider: DBProvider<Tx: DbTxMut>
        + StorageReader
        + HashingWriter
        + StatsReader
        + StorageSettingsCache,
{
    /// Return the id of the stage
    fn id(&self) -> StageId {
        StageId::StorageHashing
    }

    /// Execute the stage.
    fn execute(&mut self, provider: &Provider, input: ExecInput) -> Result<ExecOutput, StageError> {
        let tx = provider.tx_ref();
        if input.target_reached() {
            return Ok(ExecOutput::done(input.checkpoint()))
        }

        // If use_hashed_state is enabled, execution writes directly to `HashedStorages`,
        // so this stage becomes a no-op.
        if provider.cached_storage_settings().use_hashed_state() {
            return Ok(ExecOutput::done(input.checkpoint().with_block_number(input.target())));
        }

        // Use the total remaining range to decide clean vs incremental.
        let total_range = input.target() - input.checkpoint().block_number;
        let from_block = input.next_block();

        if total_range > self.clean_threshold || from_block == 1 {
            // if there are more blocks than threshold it is faster to go over Plain state and
            // hash all storage otherwise take changesets aggregate the sets and apply
            // hashing to HashedStorages table. Also, if we start from genesis, we need to
            // hash from scratch, as genesis accounts are not in changeset, along with their
            // storages.

            // clear table, load all entries and hash them
            tx.clear::<tables::HashedStorages>()?;

            let mut storage_cursor = tx.cursor_read::<tables::PlainStorageState>()?;
            let mut collector = Collector::<HashedStorageKey, CompactU256>::new(
                self.etl_config.file_size,
                self.etl_config.dir.clone(),
            );
            let mut channels = Vec::with_capacity(MAXIMUM_CHANNELS);

            for chunk in &storage_cursor.walk(None)?.chunks(WORKER_CHUNK_SIZE) {
                let chunk = chunk.collect::<Result<Vec<_>, _>>()?;
                let (tx, rx) = mpsc::sync_channel(1);
                channels.push(rx);
                // Spawn the hashing task onto the global rayon pool
                rayon::spawn(move || {
                    // Cache hashed address since PlainStorageState is sorted by address
                    let (mut last_addr, mut hashed_addr) = (Address::ZERO, HASHED_ZERO_ADDRESS);
                    let mut hashed = Vec::with_capacity(chunk.len());
                    for (address, slot) in chunk {
                        if address != last_addr {
                            last_addr = address;
                            hashed_addr = keccak256(address);
                        }
                        hashed.push((
                            HashedStorageKey::new(hashed_addr, keccak256(slot.key)),
                            CompactU256::from(slot.value),
                        ));
                    }
                    let _ = tx.send(hashed);
                });

                // Flush to ETL when channels length reaches MAXIMUM_CHANNELS
                if channels.len() >= MAXIMUM_CHANNELS {
                    collect(&mut channels, &mut collector)?;
                }
            }

            collect(&mut channels, &mut collector)?;

            let total_hashes = collector.len();
            let interval = (total_hashes / 10).max(1);
            let mut cursor = tx.cursor_dup_write::<tables::HashedStorages>()?;
            for (index, item) in collector.iter()?.enumerate() {
                if index > 0 && index.is_multiple_of(interval) {
                    info!(
                        target: "sync::stages::hashing_storage",
                        progress = %format!("{:.2}%", (index as f64 / total_hashes as f64) * 100.0),
                        "Inserting hashes"
                    );
                }

                let (addr_key, value) = item?;
                cursor.append_dup(
                    B256::from_slice(&addr_key[..32]),
                    StorageEntry {
                        key: B256::from_slice(&addr_key[32..]),
                        value: CompactU256::decompress_owned(value)?.into(),
                    },
                )?;
            }

            let checkpoint = StageCheckpoint::new(input.target())
                .with_storage_hashing_stage_checkpoint(StorageHashingCheckpoint {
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

            let mut changeset_cursor = tx.cursor_read::<tables::StorageChangeSets>()?;
            let mut changed: HashMap<Address, HashSet<B256>> = HashMap::default();
            let mut total_entries = 0u64;
            let mut last_block = from_block;

            for entry in
                changeset_cursor.walk_range(BlockNumberAddress::range(from_block..=to_block))?
            {
                let (BlockNumberAddress((block_number, address)), storage_entry) = entry?;

                // Check the entry limit only at block boundaries so we never
                // checkpoint mid-block (which would skip the remaining entries
                // for that block on the next invocation).
                if block_number != last_block && total_entries >= self.commit_entries {
                    break;
                }

                last_block = block_number;
                changed.entry(address).or_default().insert(storage_entry.key);
                total_entries += 1;
            }

            let changed = sort_changed_storages(changed);
            let storages = provider.plain_state_storages(changed)?;
            insert_hashed_storages(tx, storages)?;

            let exhausted = total_entries < self.commit_entries;
            let done = exhausted && is_final_range;
            let progress_block = if exhausted { to_block } else { last_block };

            let checkpoint = StageCheckpoint::new(progress_block)
                .with_storage_hashing_stage_checkpoint(StorageHashingCheckpoint {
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
        // directly to `HashedStorages`, but the unwind must still revert those
        // entries here because `MerkleUnwind` runs after this stage (in unwind
        // order) and needs `HashedStorages` to reflect the target block state
        // before it can verify the state root.
        let (range, unwind_progress, _) =
            input.unwind_block_range_with_threshold(self.commit_threshold);

        provider.unwind_storage_hashing_range(range)?;

        let mut stage_checkpoint =
            input.checkpoint.storage_hashing_stage_checkpoint().unwrap_or_default();

        stage_checkpoint.progress = stage_checkpoint_progress(provider)?;

        Ok(UnwindOutput {
            checkpoint: StageCheckpoint::new(unwind_progress)
                .with_storage_hashing_stage_checkpoint(stage_checkpoint),
        })
    }
}

/// Flushes batched channel hashes to ETL collector.
fn collect(
    channels: &mut Vec<Receiver<Vec<(HashedStorageKey, CompactU256)>>>,
    collector: &mut Collector<HashedStorageKey, CompactU256>,
) -> Result<(), StageError> {
    for channel in channels.drain(..) {
        if let Ok(entries) = channel.recv() {
            for (key, v) in entries {
                collector.insert(key, v)?;
            }
        }
    }
    info!(target: "sync::stages::hashing_storage", "Hashed {} entries", collector.len());
    Ok(())
}

/// Converts deduplicated changed storage slots into sorted `(Address, Vec<B256>)` order so
/// `PlainStorageState` lookups walk MDBX pages sequentially.
fn sort_changed_storages(changed: HashMap<Address, HashSet<B256>>) -> Vec<(Address, Vec<B256>)> {
    let total_slots: usize = changed.values().map(HashSet::len).sum();
    let mut sorted: Vec<(Address, Vec<B256>)> =
        if total_slots >= PARALLEL_HASH_THRESHOLD && changed.len() > 1 {
            let items: Vec<_> = changed.into_iter().collect();
            items
                .into_par_iter()
                .map(|(address, slots)| {
                    let mut slots: Vec<_> = slots.into_iter().collect();
                    if slots.len() >= PARALLEL_HASH_THRESHOLD {
                        slots.par_sort_unstable();
                    } else {
                        slots.sort_unstable();
                    }
                    (address, slots)
                })
                .collect()
        } else {
            changed
                .into_iter()
                .map(|(address, slots)| {
                    let mut slots: Vec<_> = slots.into_iter().collect();
                    if slots.len() >= PARALLEL_HASH_THRESHOLD {
                        slots.par_sort_unstable();
                    } else {
                        slots.sort_unstable();
                    }
                    (address, slots)
                })
                .collect()
        };
    if sorted.len() >= PARALLEL_HASH_THRESHOLD {
        sorted.par_sort_unstable_by_key(|(address, _)| *address);
    } else {
        sorted.sort_unstable_by_key(|(address, _)| *address);
    }
    sorted
}

fn hash_and_sort_account_storage(
    address: Address,
    entries: Vec<StorageEntry>,
) -> (B256, Vec<(B256, U256)>) {
    let hashed_address = keccak256(address);
    let hashed_entries = if entries.len() >= PARALLEL_HASH_THRESHOLD {
        let mut hashed: Vec<_> =
            entries.into_par_iter().map(|entry| (keccak256(entry.key), entry.value)).collect();
        hashed.par_sort_unstable_by_key(|(key, _)| *key);
        hashed
    } else {
        let mut hashed: Vec<_> =
            entries.into_iter().map(|entry| (keccak256(entry.key), entry.value)).collect();
        hashed.sort_unstable_by_key(|(key, _)| *key);
        hashed
    };
    (hashed_address, hashed_entries)
}

/// Hashes deduplicated plain storage lookups (in parallel for large batches), sorts by
/// `(hashed_address, hashed_slot)`, and writes updates/deletions into `HashedStorages`.
fn insert_hashed_storages<TX: DbTxMut>(
    tx: &TX,
    storages: Vec<(Address, Vec<StorageEntry>)>,
) -> Result<(), StageError> {
    if storages.is_empty() {
        return Ok(())
    }

    let total_slots: usize = storages.iter().map(|(_, entries)| entries.len()).sum();
    let mut hashed_storages: Vec<(B256, Vec<(B256, U256)>)> =
        if total_slots >= PARALLEL_HASH_THRESHOLD && storages.len() > 1 {
            storages
                .into_par_iter()
                .map(|(address, entries)| hash_and_sort_account_storage(address, entries))
                .collect()
        } else {
            storages
                .into_iter()
                .map(|(address, entries)| hash_and_sort_account_storage(address, entries))
                .collect()
        };

    if hashed_storages.len() >= PARALLEL_HASH_THRESHOLD {
        hashed_storages.par_sort_unstable_by_key(|(hashed_address, _)| *hashed_address);
    } else {
        hashed_storages.sort_unstable_by_key(|(hashed_address, _)| *hashed_address);
    }

    let mut hashed_storage_cursor = tx.cursor_dup_write::<tables::HashedStorages>()?;
    for (hashed_address, entries) in hashed_storages {
        for (key, value) in entries {
            let existing = hashed_storage_cursor
                .seek_by_key_subkey(hashed_address, key)?
                .filter(|entry| entry.key == key);

            if value.is_zero() {
                if existing.is_some() {
                    hashed_storage_cursor.delete_current()?;
                }
            } else if existing.is_none_or(|entry| entry.value != value) {
                if existing.is_some() {
                    hashed_storage_cursor.delete_current()?;
                }
                hashed_storage_cursor.upsert(hashed_address, &StorageEntry { key, value })?;
            }
        }
    }
    Ok(())
}

fn stage_checkpoint_progress(provider: &impl StatsReader) -> ProviderResult<EntitiesCheckpoint> {
    Ok(EntitiesCheckpoint {
        processed: provider.count_entries::<tables::HashedStorages>()? as u64,
        total: provider.count_entries::<tables::PlainStorageState>()? as u64,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_utils::{
        stage_test_suite_ext, ExecuteStageTestRunner, StageTestRunner, TestRunnerError,
        TestStageDB, UnwindStageTestRunner,
    };
    use assert_matches::assert_matches;
    use rand::Rng;
    use reth_db_api::{
        models::{BlockNumberAddress, StoredBlockBodyIndices},
    };
    use reth_ethereum_primitives::Block;
    use reth_primitives_traits::SealedBlock;
    use reth_provider::providers::StaticFileWriter;
    use reth_testing_utils::generators::{
        self, random_block_range, random_contract_account_range, BlockRangeParams,
    };

    stage_test_suite_ext!(StorageHashingTestRunner, storage_hashing);

    /// Execute with low clean threshold so as to hash whole storage
    #[tokio::test]
    async fn execute_clean_storage_hashing() {
        let (previous_stage, stage_progress) = (500, 100);

        // Set up the runner
        let mut runner = StorageHashingTestRunner::default();

        // set low clean threshold so we hash the whole storage
        runner.set_clean_threshold(1);

        // set low commit threshold so we force each entry to be a tx.commit and make sure we don't
        // hang on one key. Seed execution inserts more than one storage entry per address.
        runner.set_commit_threshold(1);

        let mut input = ExecInput {
            target: Some(previous_stage),
            checkpoint: Some(StageCheckpoint::new(stage_progress)),
        };

        runner.seed_execution(input).expect("failed to seed execution");

        loop {
            if let Ok(result @ ExecOutput { checkpoint, done }) =
                runner.execute(input).await.unwrap()
            {
                if !done {
                    let previous_checkpoint = input
                        .checkpoint
                        .and_then(|checkpoint| checkpoint.storage_hashing_stage_checkpoint())
                        .unwrap_or_default();
                    assert_matches!(checkpoint.storage_hashing_stage_checkpoint(), Some(StorageHashingCheckpoint {
                        progress: EntitiesCheckpoint {
                            processed,
                            total,
                        },
                        ..
                    }) if processed == previous_checkpoint.progress.processed + 1 &&
                        total == runner.db.count_entries::<tables::PlainStorageState>().unwrap() as u64);

                    // Continue from checkpoint
                    input.checkpoint = Some(checkpoint);
                    continue
                }
                assert_eq!(checkpoint.block_number, previous_stage);
                assert_matches!(checkpoint.storage_hashing_stage_checkpoint(), Some(StorageHashingCheckpoint {
                        progress: EntitiesCheckpoint {
                            processed,
                            total,
                        },
                        ..
                    }) if processed == total &&
                        total == runner.db.count_entries::<tables::PlainStorageState>().unwrap() as u64);

                // Validate the stage execution
                assert!(
                    runner.validate_execution(input, Some(result)).is_ok(),
                    "execution validation"
                );

                break
            }
            panic!("Failed execution");
        }
    }

    #[test]
    fn incremental_parallel_storage_hashing_matches_reference() {
        use reth_provider::DatabaseProviderFactory;

        // Exercise empty, small sequential, multi-account parallel, and single-account parallel.
        let cases = [
            (0usize, 0usize),
            (4, 16),
            (64, 80),                       // 5,120 total slots across many accounts
            (1, PARALLEL_HASH_THRESHOLD + 64), // single large contract storage
        ];

        for (num_accounts, slots_per_account) in cases {
            let ref_runner = StorageHashingTestRunner::default();
            let opt_runner = StorageHashingTestRunner::default();

            let mut initial = Vec::with_capacity(num_accounts);
            let mut updates = Vec::with_capacity(num_accounts);
            for a in 0..num_accounts {
                let mut addr_bytes = [0u8; 20];
                addr_bytes[12..].copy_from_slice(&(a as u64 + 1).to_be_bytes());
                let address = Address::from(addr_bytes);
                let mut init_slots = Vec::new();
                let mut upd_slots = Vec::new();
                for s in 0..slots_per_account {
                    let key = B256::from(U256::from(s as u64 + 1));
                    let init_val = U256::from((a * 1000 + s + 1) as u64);
                    // Leave every 5th slot absent initially to test fresh insert and zero-no-op.
                    if s % 5 != 0 {
                        init_slots.push(StorageEntry { key, value: init_val });
                    }
                    let new_val = match s % 4 {
                        0 => U256::ZERO,              // delete existing or no-op on absent
                        1 => init_val,                // unchanged non-zero (or fresh insert)
                        _ => init_val + U256::from(7), // modified value
                    };
                    upd_slots.push(StorageEntry { key, value: new_val });
                }
                initial.push((address, init_slots));
                updates.push((address, upd_slots));
            }

            // Seed identical initial HashedStorages in both DBs.
            for runner in [&ref_runner, &opt_runner] {
                let provider = runner.db.factory.database_provider_rw().unwrap();
                provider.insert_storage_for_hashing(initial.clone()).unwrap();
                provider.commit().unwrap();
            }

            let ref_provider = ref_runner.db.factory.database_provider_rw().unwrap();
            ref_provider.insert_storage_for_hashing(updates.clone()).unwrap();
            ref_provider.commit().unwrap();

            let opt_provider = opt_runner.db.factory.database_provider_rw().unwrap();
            insert_hashed_storages(opt_provider.tx_ref(), updates).unwrap();
            opt_provider.commit().unwrap();

            let dump = |runner: &StorageHashingTestRunner| -> Vec<(B256, StorageEntry)> {
                runner
                    .db
                    .query(|tx| {
                        Ok(tx
                            .cursor_dup_read::<tables::HashedStorages>()?
                            .walk(None)?
                            .collect::<Result<Vec<_>, _>>()?)
                    })
                    .unwrap()
            };
            assert_eq!(
                dump(&opt_runner),
                dump(&ref_runner),
                "mismatch for accounts={num_accounts} slots={slots_per_account}"
            );
        }
    }

    #[tokio::test]
    async fn clean_storage_hashing_multi_chunk_and_etl_spill() {
        let mut runner = StorageHashingTestRunner::default();
        runner.set_clean_threshold(1);
        runner.etl_config = EtlConfig { file_size: 8192, dir: None };

        let num_accounts = 16usize;
        let slots_per_account = (WORKER_CHUNK_SIZE / num_accounts) + 64; // > WORKER_CHUNK_SIZE
        let mut expected = Vec::with_capacity(num_accounts * slots_per_account);

        runner
            .db
            .commit(|tx| {
                let mut cursor = tx.cursor_dup_write::<tables::PlainStorageState>()?;
                for a in 0..num_accounts {
                    let mut addr_bytes = [0u8; 20];
                    addr_bytes[12..].copy_from_slice(&(a as u64 + 1).to_be_bytes());
                    let address = Address::from(addr_bytes);
                    let hashed_addr = keccak256(address);
                    for s in 0..slots_per_account {
                        let key = B256::from(U256::from(s as u64 + 1));
                        let value = U256::from((a * 10_000 + s + 1) as u64);
                        cursor.append_dup(address, StorageEntry { key, value })?;
                        expected.push((hashed_addr, StorageEntry { key: keccak256(key), value }));
                    }
                }
                Ok(())
            })
            .unwrap();
        expected.sort_unstable_by_key(|(addr, entry)| (*addr, entry.key));

        let input = ExecInput { target: Some(20), checkpoint: Some(StageCheckpoint::new(10)) };
        let result = runner.execute(input).await.unwrap().unwrap();
        assert!(result.done);

        let actual: Vec<(B256, StorageEntry)> = runner
            .db
            .query(|tx| {
                Ok(tx
                    .cursor_dup_read::<tables::HashedStorages>()?
                    .walk(None)?
                    .collect::<Result<Vec<_>, _>>()?)
            })
            .unwrap();
        assert_eq!(actual, expected);
    }

    struct StorageHashingTestRunner {
        db: TestStageDB,
        commit_threshold: u64,
        clean_threshold: u64,
        commit_entries: u64,
        etl_config: EtlConfig,
    }

    impl Default for StorageHashingTestRunner {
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

    impl StageTestRunner for StorageHashingTestRunner {
        type S = StorageHashingStage;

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

    impl ExecuteStageTestRunner for StorageHashingTestRunner {
        type Seed = Vec<SealedBlock<Block>>;

        fn seed_execution(&mut self, input: ExecInput) -> Result<Self::Seed, TestRunnerError> {
            let stage_progress = input.next_block();
            let end = input.target();
            let mut rng = generators::rng();

            let n_accounts = 31;
            let mut accounts = random_contract_account_range(&mut rng, &mut (0..n_accounts));

            let blocks = random_block_range(
                &mut rng,
                stage_progress..=end,
                BlockRangeParams { parent: Some(B256::ZERO), tx_count: 0..3, ..Default::default() },
            );

            self.db.insert_headers(blocks.iter().map(|block| block.sealed_header()))?;
            let mut tx_hash_numbers = Vec::new();

            let iter = blocks.iter();
            let mut next_tx_num = 0;
            let mut first_tx_num = next_tx_num;
            for progress in iter {
                // Insert last progress data
                let block_number = progress.number;
                self.db.commit(|tx| {
                    progress.body().transactions.iter().try_for_each(
                        |transaction| -> Result<(), reth_db::DatabaseError> {
                            tx_hash_numbers.push((*transaction.tx_hash(), next_tx_num));
                            tx.put::<tables::Transactions>(next_tx_num, transaction.clone())?;

                            let (addr, _) = accounts
                                .get_mut((rng.random::<u64>() % n_accounts) as usize)
                                .unwrap();

                            for _ in 0..2 {
                                let new_entry = StorageEntry {
                                    key: keccak256([rng.random::<u8>()]),
                                    value: U256::from(rng.random::<u8>() % 30 + 1),
                                };
                                self.insert_storage_entry(
                                    tx,
                                    (block_number, *addr).into(),
                                    new_entry,
                                    progress.number == stage_progress,
                                )?;
                            }

                            next_tx_num += 1;
                            Ok(())
                        },
                    )?;

                    // Randomize rewards
                    let has_reward: bool = rng.random();
                    if has_reward {
                        self.insert_storage_entry(
                            tx,
                            (block_number, Address::random()).into(),
                            StorageEntry {
                                key: keccak256("mining"),
                                value: U256::from(rng.random::<u32>()),
                            },
                            progress.number == stage_progress,
                        )?;
                    }

                    let body = StoredBlockBodyIndices {
                        first_tx_num,
                        tx_count: progress.transaction_count() as u64,
                    };

                    first_tx_num = next_tx_num;

                    tx.put::<tables::BlockBodyIndices>(progress.number, body)?;
                    Ok(())
                })?;
            }
            self.db.insert_tx_hash_numbers(tx_hash_numbers)?;

            Ok(blocks)
        }

        fn validate_execution(
            &self,
            input: ExecInput,
            output: Option<ExecOutput>,
        ) -> Result<(), TestRunnerError> {
            if let Some(output) = output {
                let start_block = input.checkpoint().block_number + 1;
                let end_block = output.checkpoint.block_number;
                if start_block > end_block {
                    return Ok(())
                }
            }
            self.check_hashed_storage()
        }
    }

    impl UnwindStageTestRunner for StorageHashingTestRunner {
        fn validate_unwind(&self, input: UnwindInput) -> Result<(), TestRunnerError> {
            self.unwind_storage(input)?;
            self.check_hashed_storage()
        }
    }

    impl StorageHashingTestRunner {
        fn set_clean_threshold(&mut self, threshold: u64) {
            self.clean_threshold = threshold;
        }

        fn set_commit_threshold(&mut self, threshold: u64) {
            self.commit_threshold = threshold;
        }

        fn check_hashed_storage(&self) -> Result<(), TestRunnerError> {
            self.db
                .query(|tx| {
                    let mut storage_cursor = tx.cursor_dup_read::<tables::PlainStorageState>()?;
                    let mut hashed_storage_cursor =
                        tx.cursor_dup_read::<tables::HashedStorages>()?;

                    let mut expected = 0;

                    while let Some((address, entry)) = storage_cursor.next()? {
                        let key = keccak256(entry.key);
                        let got =
                            hashed_storage_cursor.seek_by_key_subkey(keccak256(address), key)?;
                        assert_eq!(
                            got,
                            Some(StorageEntry { key, ..entry }),
                            "{expected}: {address:?}"
                        );
                        expected += 1;
                    }
                    let count = tx.cursor_dup_read::<tables::HashedStorages>()?.walk(None)?.count();

                    assert_eq!(count, expected);
                    Ok(())
                })
                .map_err(|e| e.into())
        }

        fn insert_storage_entry<TX: DbTxMut>(
            &self,
            tx: &TX,
            bn_address: BlockNumberAddress,
            entry: StorageEntry,
            hash: bool,
        ) -> Result<(), reth_db::DatabaseError> {
            let mut storage_cursor = tx.cursor_dup_write::<tables::PlainStorageState>()?;
            let prev_entry =
                match storage_cursor.seek_by_key_subkey(bn_address.address(), entry.key)? {
                    Some(e) if e.key == entry.key => {
                        tx.delete::<tables::PlainStorageState>(bn_address.address(), Some(e))
                            .expect("failed to delete entry");
                        e
                    }
                    _ => StorageEntry { key: entry.key, value: U256::from(0) },
                };
            tx.put::<tables::PlainStorageState>(bn_address.address(), entry)?;

            if hash {
                let hashed_address = keccak256(bn_address.address());
                let hashed_entry = StorageEntry { key: keccak256(entry.key), value: entry.value };

                if let Some(e) = tx
                    .cursor_dup_write::<tables::HashedStorages>()?
                    .seek_by_key_subkey(hashed_address, hashed_entry.key)?
                    .filter(|e| e.key == hashed_entry.key)
                {
                    tx.delete::<tables::HashedStorages>(hashed_address, Some(e))
                        .expect("failed to delete entry");
                }

                tx.put::<tables::HashedStorages>(hashed_address, hashed_entry)?;
            }

            tx.put::<tables::StorageChangeSets>(bn_address, prev_entry)?;
            Ok(())
        }

        fn unwind_storage(&self, input: UnwindInput) -> Result<(), TestRunnerError> {
            tracing::debug!("unwinding storage...");
            let target_block = input.unwind_to;
            self.db.commit(|tx| {
                let mut storage_cursor = tx.cursor_dup_write::<tables::PlainStorageState>()?;
                let mut changeset_cursor = tx.cursor_dup_read::<tables::StorageChangeSets>()?;

                let mut rev_changeset_walker = changeset_cursor.walk_back(None)?;

                while let Some((bn_address, entry)) = rev_changeset_walker.next().transpose()? {
                    if bn_address.block_number() < target_block {
                        break
                    }

                    if storage_cursor
                        .seek_by_key_subkey(bn_address.address(), entry.key)?
                        .is_some_and(|e| e.key == entry.key)
                    {
                        storage_cursor.delete_current()?;
                    }

                    if !entry.value.is_zero() {
                        storage_cursor.upsert(bn_address.address(), &entry)?;
                    }
                }
                Ok(())
            })?;
            Ok(())
        }
    }
}
