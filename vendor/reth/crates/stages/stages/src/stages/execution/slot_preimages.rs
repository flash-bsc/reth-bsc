use alloy_primitives::{keccak256, map::HashSet, B256, U256};
use eyre::Context;
use rayon::{
    iter::{IntoParallelIterator, ParallelIterator},
    slice::ParallelSliceMut,
};
use reth_db::tables;
use reth_db_api::{
    cursor::{DbCursorRO, DbDupCursorRO},
    transaction::DbTx,
};
use reth_libmdbx::{
    DatabaseFlags, Environment, EnvironmentFlags, Geometry, Mode, SyncMode, WriteFlags, RO,
};
use reth_provider::{DBProvider, ExecutionOutcome};
use reth_revm::revm::database::states::RevertToSlot;
use reth_stages_api::StageError;
use std::path::Path;
use tracing::trace;

/// Separate MDBX environment for storing `keccak256(slot) → slot` preimage mappings.
///
/// Used only during [`super::ExecutionStage`] for pre-Cancun selfdestruct handling where
/// the original storage slot keys must be recovered from their hashed representation.
///
/// The database is append-only and not unwound — duplicate inserts are silently skipped.
/// After Cancun (where `SELFDESTRUCT` no longer destroys storage) the database can be pruned.
#[derive(Debug)]
struct SlotPreimages {
    env: Environment,
}

impl SlotPreimages {
    /// Opens (or creates) the slot-preimage MDBX environment at the given directory `path`.
    ///
    /// Uses subdir mode (`no_sub_dir = false`), so MDBX creates `mdbx.dat` / `mdbx.lck`
    /// under the directory (e.g. `db/preimage/mdbx.dat`).
    fn open(path: &Path) -> eyre::Result<Self> {
        const GIGABYTE: usize = 1024 * 1024 * 1024;
        const TERABYTE: usize = GIGABYTE * 1024;

        let mut builder = Environment::builder();
        builder.set_max_dbs(1);
        let os_page_size = page_size::get().clamp(4096, 0x10000);
        builder.set_geometry(Geometry {
            size: Some(0..(8 * TERABYTE)),
            growth_step: Some(4 * GIGABYTE as isize),
            shrink_threshold: Some(0),
            page_size: Some(reth_libmdbx::PageSize::Set(os_page_size)),
        });
        builder.write_map();
        builder.set_flags(EnvironmentFlags {
            no_sub_dir: false,
            no_rdahead: true,
            mode: Mode::ReadWrite { sync_mode: SyncMode::Durable },
            ..Default::default()
        });

        let env = builder.open(path).wrap_err_with(|| {
            format!("failed to open slot-preimage MDBX env at {}", path.display())
        })?;

        // Ensure the unnamed default DB exists.
        {
            let tx = env.begin_rw_txn()?;
            let _db = tx.create_db(None, DatabaseFlags::empty())?;
            tx.commit()?;
        }

        trace!(target: "stages::slot_preimages", ?path, "Opened slot-preimage store");

        Ok(Self { env })
    }

    /// Batch-insert `hashed_slot → plain_slot` preimage entries.
    ///
    /// Entries must be pre-sorted by key for optimal insert performance.
    /// Existing keys are skipped after cursor lookup.
    fn insert_preimages(&self, entries: &[(B256, B256)]) -> eyre::Result<()> {
        let tx = self.env.begin_rw_txn()?;
        let db = tx.open_db(None)?;
        let mut cursor = tx.cursor(db.dbi())?;

        for (hashed_slot, plain_slot) in entries {
            if cursor.set_key::<[u8; 32], [u8; 32]>(hashed_slot.as_slice())?.is_some() {
                continue;
            }
            cursor.put(hashed_slot.as_slice(), plain_slot.as_slice(), WriteFlags::empty())?;
        }

        tx.commit()?;

        trace!(target: "stages::slot_preimages", count = entries.len(), "Inserted slot preimages");

        Ok(())
    }

    /// Opens a read-only transaction for batch lookups.
    ///
    /// Reuse the returned [`SlotPreimagesReader`] for multiple `get` calls to avoid
    /// the overhead of opening a new RO transaction per lookup.
    fn reader(&self) -> eyre::Result<SlotPreimagesReader> {
        let tx = self.env.begin_ro_txn()?;
        let dbi = tx.open_db(None)?.dbi();
        Ok(SlotPreimagesReader { tx, dbi })
    }
}

/// Read-only handle for batch slot-preimage lookups within a single MDBX transaction.
struct SlotPreimagesReader {
    tx: reth_libmdbx::Transaction<RO>,
    dbi: reth_libmdbx::ffi::MDBX_dbi,
}

impl SlotPreimagesReader {
    /// Point-lookup of a slot preimage by its keccak256 hash.
    fn get(&self, hashed_slot: &B256) -> eyre::Result<Option<B256>> {
        let result: Option<[u8; 32]> = self.tx.get(self.dbi, hashed_slot.as_ref())?;
        Ok(result.map(B256::from))
    }
}

/// Collects `keccak256(slot) → slot` preimage entries from the bundle state and stores
/// them in the auxiliary preimage database, then rewrites wipe reverts for self-destructed
/// accounts to use plain slot keys instead of relying on the hashed-storage DB walk.
///
/// This eliminates the need for the changeset writer to read from `HashedStorages` during
/// storage wipes, keeping all changeset keys in plain format.
/// Minimum unique slot count to parallelize keccak256 preimage hashing.
const PARALLEL_HASH_THRESHOLD: usize = 512;

/// Minimum entry count to parallelize sorting by hashed slot.
const PARALLEL_SORT_THRESHOLD: usize = 1024;

/// Deduplicates plain storage slot keys before hashing, then computes sorted
/// `(keccak256(plain_slot), plain_slot)` preimage pairs.
fn collect_sorted_preimages<R>(state: &ExecutionOutcome<R>) -> Vec<(B256, B256)> {
    // Deduplicate plain `U256` keys first so repeated hot slots across a batch are hashed once.
    let mut unique_slots = HashSet::new();
    for account in state.bundle.state().values() {
        unique_slots.extend(account.storage.keys().copied());
    }
    for block_reverts in state.bundle.reverts.iter() {
        for (_, revert) in block_reverts {
            unique_slots.extend(revert.storage.keys().copied());
        }
    }

    let slots: Vec<U256> = unique_slots.into_iter().collect();
    let mut preimage_entries: Vec<(B256, B256)> = if slots.len() >= PARALLEL_HASH_THRESHOLD {
        slots
            .into_par_iter()
            .map(|slot_key| {
                let plain = B256::from(slot_key.to_be_bytes());
                (keccak256(plain), plain)
            })
            .collect()
    } else {
        slots
            .into_iter()
            .map(|slot_key| {
                let plain = B256::from(slot_key.to_be_bytes());
                (keccak256(plain), plain)
            })
            .collect()
    };

    // Pre-sort entries by hash key for optimal MDBX insert performance.
    if preimage_entries.len() >= PARALLEL_SORT_THRESHOLD {
        preimage_entries.par_sort_unstable_by_key(|(hash, _)| *hash);
    } else {
        preimage_entries.sort_unstable_by_key(|(hash, _)| *hash);
    }

    preimage_entries
}

pub(super) fn inject_plain_wipe_slots<P: DBProvider, R>(
    slot_preimages_path: &Path,
    provider: &P,
    state: &mut ExecutionOutcome<R>,
) -> Result<(), StageError> {
    // Collect preimage entries from bundle state and reverts.
    // StorageKey in revm is U256, representing a plain EVM slot index.
    let preimage_entries = collect_sorted_preimages(state);

    // Lazily open the preimage store and insert entries.
    let preimages = SlotPreimages::open(slot_preimages_path).map_err(fatal)?;

    if !preimage_entries.is_empty() {
        preimages.insert_preimages(&preimage_entries).map_err(fatal)?;
    }

    // Skip opening reader/DB cursors when no account in this batch wiped storage.
    let has_wipes = state
        .bundle
        .reverts
        .iter()
        .any(|block_reverts| block_reverts.iter().any(|(_, revert)| revert.wipe_storage));
    if !has_wipes {
        return Ok(());
    }

    // Open a single RO transaction and HashedStorages cursor for all wipe lookups in this batch.
    let reader = preimages.reader().map_err(fatal)?;
    let mut cursor = provider.tx_ref().cursor_dup_read::<tables::HashedStorages>()?;

    for block_reverts in state.bundle.reverts.iter_mut() {
        for (address, revert) in block_reverts.iter_mut() {
            if !revert.wipe_storage {
                continue;
            }

            // Walk all hashed storage slots for this account in the DB and look up
            // their plain-key preimages.
            let addr = *address;
            let hashed_address = keccak256(addr);

            if let Some((_, entry)) = cursor.seek_exact(hashed_address)? {
                inject_preimage_entry(&reader, revert, addr, entry.key, entry.value)?;
                while let Some(entry) = cursor.next_dup_val()? {
                    inject_preimage_entry(&reader, revert, addr, entry.key, entry.value)?;
                }
            }
        }
    }

    Ok(())
}

/// Looks up the plain-key preimage for a single hashed storage slot and inserts it
/// into the account revert if not already present.
fn inject_preimage_entry(
    reader: &SlotPreimagesReader,
    revert: &mut reth_revm::revm::database::AccountRevert,
    address: alloy_primitives::Address,
    hashed_slot: B256,
    value: alloy_primitives::U256,
) -> Result<(), StageError> {
    let plain_slot = reader.get(&hashed_slot).map_err(fatal)?.ok_or_else(|| {
        fatal(eyre::eyre!("missing slot preimage for {hashed_slot:?} (addr={address:?})"))
    })?;

    // Convert B256 plain slot to U256 StorageKey for the revert map.
    let plain_key = alloy_primitives::U256::from_be_bytes(plain_slot.0);
    // When a contract is selfdestructed and then re-created at the same address via
    // CREATE2 in the same block, revm treats the new contract as fresh and never reads
    // the slot's original DB value. Slots touched by the new contract are marked as
    // `Destroyed` instead of `Some(previous_value)`. We must overwrite these with the
    // actual DB value here, otherwise `to_previous_value()` resolves them to zero.
    revert
        .storage
        .entry(plain_key)
        .and_modify(|slot| {
            if matches!(slot, RevertToSlot::Destroyed) {
                *slot = RevertToSlot::Some(value);
            }
        })
        .or_insert(RevertToSlot::Some(value));
    Ok(())
}

#[inline]
fn fatal<E>(err: E) -> StageError
where
    E: Into<Box<dyn std::error::Error + Send + Sync>>,
{
    StageError::Fatal(err.into())
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloy_primitives::{map::HashMap, Address};
    use reth_db_api::{cursor::DbCursorRW, transaction::DbTxMut};
    use reth_primitives_traits::StorageEntry;
    use reth_provider::{
        test_utils::create_test_provider_factory, DatabaseProviderFactory,
    };
    use reth_revm::revm::database::{
        states::{reverts::AccountInfoRevert, AccountRevert},
        AccountStatus, BundleState,
    };

    #[test]
    fn collect_sorted_preimages_matches_naive_across_duplicates_and_parallel_threshold() {
        let mut builder = BundleState::builder(0..=1);
        let mut storage_a = HashMap::default();
        let mut storage_b = HashMap::default();
        // Insert > 1024 unique slots (triggers both parallel hash and parallel sort) plus duplicates.
        for slot in 0u64..1_200 {
            storage_a.insert(U256::from(slot), (U256::ZERO, U256::from(1)));
        }
        for slot in 0u64..600 {
            storage_b.insert(U256::from(slot), (U256::from(2), U256::from(3)));
        }
        builder.set_state_storage(Address::repeat_byte(1), storage_a);
        builder.set_state_storage(Address::repeat_byte(2), storage_b);
        builder.set_revert_storage(
            0,
            Address::repeat_byte(1),
            (500u64..1_300).map(|s| (U256::from(s), U256::from(s))).collect(),
        );
        let outcome: ExecutionOutcome<()> =
            ExecutionOutcome::new(builder.build(), Vec::new(), 0, Vec::new());

        let actual = collect_sorted_preimages(&outcome);

        // Naive reference: hash every slot occurrence, dedup by hash, sort.
        let mut seen = HashSet::new();
        let mut expected = Vec::new();
        for account in outcome.bundle.state().values() {
            for &slot_key in account.storage.keys() {
                let plain = B256::from(slot_key.to_be_bytes());
                let hashed = keccak256(plain);
                if seen.insert(hashed) {
                    expected.push((hashed, plain));
                }
            }
        }
        for block_reverts in outcome.bundle.reverts.iter() {
            for (_, revert) in block_reverts {
                for &slot_key in revert.storage.keys() {
                    let plain = B256::from(slot_key.to_be_bytes());
                    let hashed = keccak256(plain);
                    if seen.insert(hashed) {
                        expected.push((hashed, plain));
                    }
                }
            }
        }
        expected.sort_unstable_by_key(|(h, _)| *h);
        assert_eq!(actual, expected);
        assert_eq!(actual.len(), 1_300);
    }

    #[test]
    fn inject_plain_wipe_slots_populates_destroyed_and_untouched_slots() {
        let dir = tempfile::tempdir().unwrap();
        let preimage_path = dir.path().join("preimage");
        let factory = create_test_provider_factory();
        let addr = Address::repeat_byte(0xAB);
        let slot_destroyed = U256::from(1);
        let slot_some = U256::from(2);
        let slot_untouched = U256::from(3);

        // Seed HashedStorages with all 3 pre-existing slots.
        let provider_rw = factory.database_provider_rw().unwrap();
        {
            let mut cursor =
                provider_rw.tx_ref().cursor_dup_write::<tables::HashedStorages>().unwrap();
            for (slot, val) in [(slot_destroyed, 11u64), (slot_some, 22), (slot_untouched, 33)] {
                let hashed_slot = keccak256(B256::from(slot.to_be_bytes()));
                cursor
                    .upsert(
                        keccak256(addr),
                        &StorageEntry { key: hashed_slot, value: U256::from(val) },
                    )
                    .unwrap();
            }
        }

        // First batch without wipes records preimages (simulating earlier block creating slots).
        let mut seed_bundle = BundleState::builder(0..=0)
            .state_storage(
                addr,
                HashMap::from_iter([
                    (slot_destroyed, (U256::ZERO, U256::from(11))),
                    (slot_some, (U256::ZERO, U256::from(22))),
                    (slot_untouched, (U256::ZERO, U256::from(33))),
                ]),
            )
            .build();
        seed_bundle.reverts = reth_revm::revm::database::states::reverts::Reverts::new(vec![vec![]]);
        let mut seed_outcome: ExecutionOutcome<()> =
            ExecutionOutcome::new(seed_bundle, Vec::new(), 0, Vec::new());
        inject_plain_wipe_slots(&preimage_path, &provider_rw, &mut seed_outcome).unwrap();

        // Second batch wipes `addr`: slot_destroyed is marked Destroyed, slot_some has Some(99),
        // slot_untouched is absent from revert storage.
        let mut wipe_storage = HashMap::default();
        wipe_storage.insert(slot_destroyed, RevertToSlot::Destroyed);
        wipe_storage.insert(slot_some, RevertToSlot::Some(U256::from(99)));
        let mut wipe_bundle = BundleState::default();
        wipe_bundle.reverts = reth_revm::revm::database::states::reverts::Reverts::new(vec![vec![(
            addr,
            AccountRevert {
                account: AccountInfoRevert::DoNothing,
                storage: wipe_storage,
                previous_status: AccountStatus::DestroyedChanged,
                wipe_storage: true,
            },
        )]]);
        let mut wipe_outcome: ExecutionOutcome<()> =
            ExecutionOutcome::new(wipe_bundle, Vec::new(), 1, Vec::new());
        inject_plain_wipe_slots(&preimage_path, &provider_rw, &mut wipe_outcome).unwrap();

        let revert = &wipe_outcome.bundle.reverts[0][0].1;
        assert_eq!(revert.storage.get(&slot_destroyed), Some(&RevertToSlot::Some(U256::from(11))));
        assert_eq!(revert.storage.get(&slot_some), Some(&RevertToSlot::Some(U256::from(99))));
        assert_eq!(revert.storage.get(&slot_untouched), Some(&RevertToSlot::Some(U256::from(33))));
    }
}
