use alloy_primitives::{
    map::{B256Map, HashMap, HashSet},
    Address, BlockNumber, B256,
};
use core::ops::RangeInclusive;
use reth_db_api::{
    cursor::DbCursorRO,
    models::{AccountBeforeTx, BlockNumberAddress},
    tables,
    transaction::DbTx,
};
use reth_storage_api::{ChangeSetReader, DBProvider, StorageChangeSetReader};
use reth_storage_errors::provider::ProviderError;
use reth_trie::{
    prefix_set::{
        build_storage_prefix_sets, hash_and_sort_addresses, PrefixSet, PrefixSetMut,
        TriePrefixSets,
    },
    Nibbles,
};

/// Load prefix sets using a provider that implements [`ChangeSetReader`]. This function can read
/// changesets from both static files and database.
pub fn load_prefix_sets_with_provider<Provider>(
    provider: &Provider,
    range: RangeInclusive<BlockNumber>,
) -> Result<TriePrefixSets, ProviderError>
where
    Provider: ChangeSetReader + StorageChangeSetReader + DBProvider,
{
    let tx = provider.tx_ref();

    // Initialize prefix sets.
    let mut account_prefix_set = PrefixSetMut::default();
    let mut destroyed_accounts = HashSet::default();

    // Get account changesets using the provider (handles static files + database)
    let account_changesets = provider.account_changesets_range(*range.start()..*range.end() + 1)?;

    // We still need direct access to HashedAccounts table
    let mut account_hashed_state_cursor = tx.cursor_read::<tables::HashedAccounts>()?;

    // Every changeset is compared with the same final-state snapshot, so repeated
    // changes to one account need only one state lookup. Sort the hashed keys to
    // keep neighbouring MDBX pages together rather than seeking in block order.
    let addresses: HashSet<_> = account_changesets
        .into_iter()
        .map(|(_, AccountBeforeTx { address, .. })| address)
        .collect();
    let hashed_addresses = hash_and_sort_addresses(addresses);
    for hashed_address in hashed_addresses {
        account_prefix_set.insert(Nibbles::unpack(hashed_address));

        if account_hashed_state_cursor.seek_exact(hashed_address)?.is_none() {
            destroyed_accounts.insert(hashed_address);
        }
    }

    // Walk storage changesets using the provider (handles static files + database)
    let storage_changesets = provider.storage_changesets_range(range)?;
    let storage_prefix_sets = frozen_storage_prefix_sets_from_changes(
        storage_changesets
            .into_iter()
            .map(|(BlockNumberAddress((_, address)), entry)| (address, entry.key)),
    );
    for hashed_address in storage_prefix_sets.keys() {
        account_prefix_set.insert(Nibbles::unpack(*hashed_address));
    }

    Ok(TriePrefixSets {
        account_prefix_set: account_prefix_set.freeze(),
        storage_prefix_sets,
        destroyed_accounts,
    })
}

/// Deduplicates plain `(address, slot)` changes, then hashes and freezes per-account storage
/// prefix sets (using rayon parallelism when the slot count is large).
fn frozen_storage_prefix_sets_from_changes(
    changes: impl IntoIterator<Item = (Address, B256)>,
) -> B256Map<PrefixSet> {
    let mut slots_by_address = HashMap::<Address, HashSet<B256>>::default();
    for (address, slot) in changes {
        slots_by_address.entry(address).or_default().insert(slot);
    }
    build_storage_prefix_sets(slots_by_address)
}

/// Prefixes describe modified keys, not every modification. Deduplicating plain keys before
/// hashing avoids repeated Keccak work and temporary nibble allocations for hot storage slots.
#[cfg(test)]
fn storage_prefix_sets_from_changes(
    changes: impl IntoIterator<Item = (Address, B256)>,
) -> HashMap<B256, PrefixSetMut> {
    let mut slots_by_address = HashMap::<Address, HashSet<B256>>::default();
    for (address, slot) in changes {
        slots_by_address.entry(address).or_default().insert(slot);
    }
    slots_by_address
        .into_iter()
        .map(|(address, slots)| {
            let prefixes = PrefixSetMut::from(
                slots.into_iter().map(|slot| Nibbles::unpack(alloy_primitives::keccak256(slot))),
            );
            (alloy_primitives::keccak256(address), prefixes)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloy_primitives::{keccak256, U256};
    use reth_db_api::{models::StorageSettings, transaction::DbTxMut};
    use reth_primitives_traits::{Account, StorageEntry};
    use reth_provider::test_utils::create_test_provider_factory;
    use reth_storage_api::StorageSettingsCache;

    #[test]
    fn prefix_sets_deduplicate_changes_against_final_state() {
        let factory = create_test_provider_factory();
        factory.set_storage_settings_cache(StorageSettings::v1());
        let provider = factory.provider_rw().unwrap();
        let alive = Address::repeat_byte(1);
        let destroyed = Address::repeat_byte(2);
        let recreated = Address::repeat_byte(3);
        let storage_only = Address::repeat_byte(4);
        let outside_range = Address::repeat_byte(5);
        let slot = B256::repeat_byte(1);
        let other_slot = B256::repeat_byte(2);

        // A recreated account's old values may alternate between None and Some.
        // Destruction is determined from the final state, not those old values.
        for address in [alive, recreated] {
            provider
                .tx_ref()
                .put::<tables::HashedAccounts>(keccak256(address), Account::default())
                .unwrap();
        }
        for block in 1..=3 {
            for address in [alive, destroyed, recreated] {
                let info = if address == recreated && block != 2 {
                    None
                } else {
                    Some(Account::default())
                };
                provider
                    .tx_ref()
                    .put::<tables::AccountChangeSets>(block, AccountBeforeTx { address, info })
                    .unwrap();
            }
            provider
                .tx_ref()
                .put::<tables::StorageChangeSets>(
                    BlockNumberAddress((block, storage_only)),
                    StorageEntry { key: slot, value: U256::from(block) },
                )
                .unwrap();
            provider
                .tx_ref()
                .put::<tables::StorageChangeSets>(
                    BlockNumberAddress((block, alive)),
                    StorageEntry { key: other_slot, value: U256::from(block) },
                )
                .unwrap();
        }
        provider
            .tx_ref()
            .put::<tables::AccountChangeSets>(
                4,
                AccountBeforeTx { address: outside_range, info: None },
            )
            .unwrap();
        provider
            .tx_ref()
            .put::<tables::StorageChangeSets>(
                BlockNumberAddress((4, outside_range)),
                StorageEntry { key: slot, value: U256::from(4) },
            )
            .unwrap();

        let result = load_prefix_sets_with_provider(&*provider, 1..=3).unwrap();
        let mut expected_accounts: Vec<_> = [alive, destroyed, recreated, storage_only]
            .map(|address| Nibbles::unpack(keccak256(address)))
            .into();
        expected_accounts.sort_unstable();
        assert_eq!(
            result.account_prefix_set.iter().copied().collect::<Vec<_>>(),
            expected_accounts
        );
        assert_eq!(result.destroyed_accounts, HashSet::from_iter([keccak256(destroyed)]));
        assert_eq!(result.storage_prefix_sets.len(), 2);
        for (address, key) in [(storage_only, slot), (alive, other_slot)] {
            let prefixes = result.storage_prefix_sets.get(&keccak256(address)).unwrap();
            assert_eq!(
                prefixes.iter().copied().collect::<Vec<_>>(),
                vec![Nibbles::unpack(keccak256(key))]
            );
        }
    }

    fn reference_storage_prefixes(
        changes: impl IntoIterator<Item = (Address, B256)>,
    ) -> HashMap<B256, PrefixSetMut> {
        let mut prefixes = HashMap::<B256, PrefixSetMut>::default();
        for (address, slot) in changes {
            prefixes
                .entry(keccak256(address))
                .or_default()
                .insert(Nibbles::unpack(keccak256(slot)));
        }
        prefixes
    }

    fn assert_same_prefixes(
        actual: HashMap<B256, PrefixSetMut>,
        expected: HashMap<B256, PrefixSetMut>,
    ) {
        assert_eq!(actual.len(), expected.len());
        for (address, prefixes) in actual {
            assert_eq!(
                prefixes.freeze().iter().copied().collect::<Vec<_>>(),
                expected[&address].clone().freeze().iter().copied().collect::<Vec<_>>(),
            );
        }
    }

    #[test]
    fn storage_prefixes_deduplicate_before_hashing() {
        assert!(storage_prefix_sets_from_changes([]).is_empty());
        let mut changes = Vec::new();
        // Revisit the same slot both within one account and under different accounts.
        // Zero keys and input order must not change the final prefix sets.
        for round in 0..8 {
            for address in 0u8..32 {
                for slot in 0u64..64 {
                    changes.push((Address::repeat_byte(address), B256::from(U256::from(slot))));
                    if round % 2 == 0 {
                        changes.push((Address::repeat_byte(address), B256::ZERO));
                    }
                }
            }
        }
        changes.reverse();
        let actual = storage_prefix_sets_from_changes(changes.iter().copied());
        assert!(actual.values().all(|prefixes| prefixes.len() == 64));
        assert_same_prefixes(actual, reference_storage_prefixes(changes));
    }

    #[test]
    #[ignore = "microbenchmark; run with --ignored --nocapture"]
    fn benchmark_storage_prefix_deduplication() {
        use std::{hint::black_box, time::Instant};
        for (accounts, slots, repeats) in [(128u64, 256u64, 1), (128, 256, 16), (32768, 1, 1)] {
            let changes: Vec<_> = (0..repeats)
                .flat_map(|_| {
                    (0..accounts).flat_map(move |address| {
                        (0..slots).map(move |slot| {
                            (
                                Address::from_word(B256::from(U256::from(address))),
                                B256::from(U256::from(slot)),
                            )
                        })
                    })
                })
                .collect();
            let start = Instant::now();
            let baseline = reference_storage_prefixes(black_box(changes.iter().copied()));
            // Include freeze: the old path sorts and removes the duplicate nibble vectors here.
            let baseline: HashMap<_, _> = baseline
                .into_iter()
                .map(|(address, prefixes)| (address, prefixes.freeze()))
                .collect();
            let baseline_elapsed = start.elapsed();
            let start = Instant::now();
            let optimized = storage_prefix_sets_from_changes(black_box(changes.iter().copied()));
            let optimized: HashMap<_, _> = optimized
                .into_iter()
                .map(|(address, prefixes)| (address, prefixes.freeze()))
                .collect();
            let optimized_elapsed = start.elapsed();
            assert_eq!(baseline.len(), optimized.len());
            for (address, prefixes) in optimized {
                assert_eq!(
                    prefixes.iter().copied().collect::<Vec<_>>(),
                    baseline[&address].iter().copied().collect::<Vec<_>>()
                );
            }
            println!("storage_prefixes accounts={accounts} slots={slots} repeats={repeats} entries={} baseline={baseline_elapsed:?} optimized={optimized_elapsed:?}", changes.len());
        }
    }

    #[test]
    fn parallel_load_prefix_sets_matches_reference_at_scale() {
        let factory = create_test_provider_factory();
        factory.set_storage_settings_cache(StorageSettings::v1());
        let provider = factory.provider_rw().unwrap();

        let mut expected_accounts = HashSet::<B256>::default();
        let mut expected_destroyed = alloy_primitives::map::B256Set::default();
        let mut storage_changes = Vec::new();

        // 5,000 accounts (crosses parallel account hashing threshold) + 5,120 storage changes
        // across 64 accounts (crosses parallel storage hashing threshold) with duplicates.
        for i in 0u64..5_000 {
            let mut b = [0u8; 20];
            b[12..].copy_from_slice(&i.to_be_bytes());
            let address = Address::from(b);
            let hashed = keccak256(address);
            expected_accounts.insert(hashed);
            if i % 5 == 0 {
                expected_destroyed.insert(hashed);
            } else {
                provider.tx_ref().put::<tables::HashedAccounts>(hashed, Account::default()).unwrap();
            }
            // Write two blocks of changesets to exercise deduplication across blocks.
            let block = (i % 3) + 1;
            provider
                .tx_ref()
                .put::<tables::AccountChangeSets>(
                    block,
                    AccountBeforeTx { address, info: Some(Account::default()) },
                )
                .unwrap();
        }

        for a in 0u64..64 {
            let mut b = [0u8; 20];
            b[12..].copy_from_slice(&(a + 10_000).to_be_bytes());
            let address = Address::from(b);
            expected_accounts.insert(keccak256(address));
            for s in 0u64..80 {
                let slot = B256::from(U256::from(s));
                for block in 1u64..=2 {
                    provider
                        .tx_ref()
                        .put::<tables::StorageChangeSets>(
                            BlockNumberAddress((block, address)),
                            StorageEntry { key: slot, value: U256::from(block) },
                        )
                        .unwrap();
                    storage_changes.push((address, slot));
                }
            }
        }

        let loaded = load_prefix_sets_with_provider(&*provider, 1..=3).unwrap();
        let mut expected_account_nibbles: Vec<_> =
            expected_accounts.into_iter().map(Nibbles::unpack).collect();
        expected_account_nibbles.sort_unstable();
        assert_eq!(
            loaded.account_prefix_set.iter().copied().collect::<Vec<_>>(),
            expected_account_nibbles
        );
        assert_eq!(loaded.destroyed_accounts, expected_destroyed);

        let expected_storage = reference_storage_prefixes(storage_changes);
        assert_eq!(loaded.storage_prefix_sets.len(), expected_storage.len());
        for (addr, prefixes) in expected_storage {
            assert_eq!(
                loaded.storage_prefix_sets[&addr].iter().copied().collect::<Vec<_>>(),
                prefixes.freeze().iter().copied().collect::<Vec<_>>()
            );
        }
    }
}
