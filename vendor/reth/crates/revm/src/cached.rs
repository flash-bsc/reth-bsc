//! Database adapters for payload building.
use alloy_primitives::{
    map::{AddressMap, B256Map, Entry, HashMap, U256Map},
    Address, B256, U256,
};
use core::cell::RefCell;
use revm::{bytecode::Bytecode, state::AccountInfo, Database, DatabaseRef};

/// A container type that caches reads from an underlying [`DatabaseRef`].
///
/// This is intended to be used in conjunction with `revm::db::State`
/// during payload building which repeatedly accesses the same data.
///
/// [`CachedReads::as_db_mut`] transforms this type into a [`Database`] implementation that uses
/// [`CachedReads`] as a caching layer for operations, and records any cache misses.
///
/// # Example
///
/// ```
/// use reth_revm::{cached::CachedReads, DatabaseRef, db::State};
///
/// fn build_payload<DB: DatabaseRef>(db: DB) {
///     let mut cached_reads = CachedReads::default();
///     let db = cached_reads.as_db_mut(db);
///     // this is `Database` and can be used to build a payload, it never commits to `CachedReads` or the underlying database, but all reads from the underlying database are cached in `CachedReads`.
///     // Subsequent payload build attempts can use cached reads and avoid hitting the underlying database.
///     // Note: `cached_reads` must outlive `db` to satisfy lifetime requirements.
///     let state = State::builder().with_database(db).build();
/// }
/// ```
#[derive(Debug, Clone, Default)]
pub struct CachedReads {
    /// Block state account with storage.
    pub accounts: AddressMap<CachedAccount>,
    /// Created contracts.
    pub contracts: B256Map<Bytecode>,
    /// Block hash mapped to the block number.
    pub block_hashes: HashMap<u64, B256>,
}

// === impl CachedReads ===

impl CachedReads {
    /// Gets a [`DatabaseRef`] that will cache reads from the given database.
    pub const fn as_db<DB>(&mut self, db: DB) -> CachedReadsDBRef<'_, DB> {
        self.as_db_mut(db).into_db()
    }

    /// Gets a mutable [`Database`] that will cache reads from the underlying database.
    pub const fn as_db_mut<DB>(&mut self, db: DB) -> CachedReadsDbMut<'_, DB> {
        CachedReadsDbMut { cached: self, db }
    }

    /// Inserts an account info into the cache.
    pub fn insert_account(&mut self, address: Address, info: AccountInfo, storage: U256Map<U256>) {
        self.accounts.insert(address, CachedAccount { info: Some(info), storage });
    }

    /// Extends current cache with entries from another [`CachedReads`] instance.
    ///
    /// Note: It is expected that both instances are based on the exact same state.
    pub fn extend(&mut self, other: Self) {
        self.accounts.extend(other.accounts);
        self.contracts.extend(other.contracts);
        self.block_hashes.extend(other.block_hashes);
    }
}

/// A [Database] that caches reads inside [`CachedReads`].
///
/// The lifetime parameter `'a` is tied to the lifetime of the underlying [`CachedReads`] instance.
/// This ensures that the cache remains valid for the entire duration this wrapper is used.
/// The original [`CachedReads`] must outlive this wrapper to prevent use-after-free.
#[derive(Debug)]
pub struct CachedReadsDbMut<'a, DB> {
    /// The cache of reads.
    pub cached: &'a mut CachedReads,
    /// The underlying database.
    pub db: DB,
}

impl<'a, DB> CachedReadsDbMut<'a, DB> {
    /// Converts this [`Database`] implementation into a [`DatabaseRef`] that will still cache
    /// reads.
    pub const fn into_db(self) -> CachedReadsDBRef<'a, DB> {
        CachedReadsDBRef { inner: RefCell::new(self) }
    }

    /// Returns access to wrapped [`DatabaseRef`].
    pub const fn inner(&self) -> &DB {
        &self.db
    }
}

impl<DB, T> AsRef<T> for CachedReadsDbMut<'_, DB>
where
    DB: AsRef<T>,
{
    fn as_ref(&self) -> &T {
        self.inner().as_ref()
    }
}

impl<DB: DatabaseRef> Database for CachedReadsDbMut<'_, DB> {
    type Error = <DB as DatabaseRef>::Error;

    fn basic(&mut self, address: Address) -> Result<Option<AccountInfo>, Self::Error> {
        let basic = match self.cached.accounts.entry(address) {
            Entry::Occupied(entry) => entry.get().info.clone(),
            Entry::Vacant(entry) => {
                entry.insert(CachedAccount::new(self.db.basic_ref(address)?)).info.clone()
            }
        };
        Ok(basic)
    }

    fn code_by_hash(&mut self, code_hash: B256) -> Result<Bytecode, Self::Error> {
        let code = match self.cached.contracts.entry(code_hash) {
            Entry::Occupied(entry) => entry.get().clone(),
            Entry::Vacant(entry) => entry.insert(self.db.code_by_hash_ref(code_hash)?).clone(),
        };
        Ok(code)
    }

    fn storage(&mut self, address: Address, index: U256) -> Result<U256, Self::Error> {
        match self.cached.accounts.entry(address) {
            Entry::Occupied(mut acc_entry) => {
                let account = acc_entry.get_mut();
                if account.info.is_none() && account.storage.is_empty() {
                    return Ok(U256::ZERO);
                }
                match account.storage.entry(index) {
                    Entry::Occupied(entry) => Ok(*entry.get()),
                    // None is a cached absence, not an unloaded account. Match the vacant
                    // account path without querying or caching every absent storage slot.
                    Entry::Vacant(_) if account.info.is_none() => Ok(U256::ZERO),
                    Entry::Vacant(entry) => Ok(*entry.insert(self.db.storage_ref(address, index)?)),
                }
            }
            Entry::Vacant(acc_entry) => {
                // acc needs to be loaded for us to access slots.
                let info = self.db.basic_ref(address)?;
                let (account, value) = if info.is_some() {
                    let value = self.db.storage_ref(address, index)?;
                    let mut account = CachedAccount::new(info);
                    account.storage.insert(index, value);
                    (account, value)
                } else {
                    (CachedAccount::new(info), U256::ZERO)
                };
                acc_entry.insert(account);
                Ok(value)
            }
        }
    }

    fn block_hash(&mut self, number: u64) -> Result<B256, Self::Error> {
        let hash = match self.cached.block_hashes.entry(number) {
            Entry::Occupied(entry) => *entry.get(),
            Entry::Vacant(entry) => *entry.insert(self.db.block_hash_ref(number)?),
        };
        Ok(hash)
    }
}

/// A [`DatabaseRef`] that caches reads inside [`CachedReads`].
///
/// This is intended to be used as the [`DatabaseRef`] for
/// `revm::db::State` for repeated payload build jobs.
///
/// The lifetime parameter `'a` matches the lifetime of the underlying [`CachedReadsDbMut`],
/// which in turn is tied to the [`CachedReads`] cache. [`RefCell`] is used here to provide
/// interior mutability for the [`DatabaseRef`] trait (which requires `&self`), while the
/// lifetime ensures the cache remains valid throughout the wrapper's usage.
#[derive(Debug)]
pub struct CachedReadsDBRef<'a, DB> {
    /// The inner cache reads db mut.
    pub inner: RefCell<CachedReadsDbMut<'a, DB>>,
}

impl<DB: DatabaseRef> DatabaseRef for CachedReadsDBRef<'_, DB> {
    type Error = <DB as DatabaseRef>::Error;

    fn basic_ref(&self, address: Address) -> Result<Option<AccountInfo>, Self::Error> {
        self.inner.borrow_mut().basic(address)
    }

    fn code_by_hash_ref(&self, code_hash: B256) -> Result<Bytecode, Self::Error> {
        self.inner.borrow_mut().code_by_hash(code_hash)
    }

    fn storage_ref(&self, address: Address, index: U256) -> Result<U256, Self::Error> {
        self.inner.borrow_mut().storage(address, index)
    }

    fn block_hash_ref(&self, number: u64) -> Result<B256, Self::Error> {
        self.inner.borrow_mut().block_hash(number)
    }
}

/// Cached account contains the account state with storage
/// but lacks the account status.
#[derive(Debug, Clone)]
pub struct CachedAccount {
    /// Account state. `None` records a confirmed absent account, not an unloaded value.
    pub info: Option<AccountInfo>,
    /// Account's storage.
    pub storage: U256Map<U256>,
}

impl CachedAccount {
    fn new(info: Option<AccountInfo>) -> Self {
        Self { info, storage: U256Map::default() }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Default)]
    struct CountingDatabase {
        exists: bool,
        basic_calls: core::cell::Cell<usize>,
        storage_calls: core::cell::Cell<usize>,
        fail_basic: core::cell::Cell<bool>,
        fail_storage: core::cell::Cell<bool>,
    }

    impl DatabaseRef for CountingDatabase {
        type Error = reth_storage_errors::provider::ProviderError;

        fn basic_ref(&self, _: Address) -> Result<Option<AccountInfo>, Self::Error> {
            self.basic_calls.set(self.basic_calls.get() + 1);
            if self.fail_basic.get() {
                return Err(Self::Error::UnsupportedProvider);
            }
            Ok(self.exists.then(AccountInfo::default))
        }

        fn storage_ref(&self, _: Address, _: U256) -> Result<U256, Self::Error> {
            self.storage_calls.set(self.storage_calls.get() + 1);
            if self.fail_storage.get() {
                return Err(Self::Error::UnsupportedProvider);
            }
            Ok(if self.exists { U256::from(42) } else { U256::ZERO })
        }

        fn code_by_hash_ref(&self, _: B256) -> Result<Bytecode, Self::Error> {
            unreachable!("test never reads code")
        }

        fn block_hash_ref(&self, _: u64) -> Result<B256, Self::Error> {
            unreachable!("test never reads block hashes")
        }
    }

    #[test]
    fn cached_absent_account_never_reads_new_storage_slots() {
        for read_basic_first in [false, true] {
            let mut cache = CachedReads::default();
            let mut db = cache.as_db_mut(CountingDatabase::default());
            let address = Address::ZERO;
            if read_basic_first {
                assert!(db.basic(address).unwrap().is_none());
            }
            // Both the initial storage request and later distinct slots are known zero.
            for slot in 0..1_000u64 {
                assert_eq!(db.storage(address, U256::from(slot)).unwrap(), U256::ZERO);
            }
            assert_eq!(db.db.basic_calls.get(), 1);
            assert_eq!(db.db.storage_calls.get(), 0);
            assert!(db.cached.accounts[&address].storage.is_empty());
        }
    }

    #[test]
    fn storage_cache_preserves_existing_values_and_retries_failed_reads() {
        let mut cache = CachedReads::default();
        let mut db = cache.as_db_mut(CountingDatabase { exists: true, ..Default::default() });
        let address = Address::ZERO;
        let slot = U256::from(1);
        db.db.fail_basic.set(true);
        assert!(db.storage(address, slot).is_err());
        assert!(db.cached.accounts.is_empty());
        db.db.fail_basic.set(false);
        assert!(db.basic(address).unwrap().is_some());
        db.db.fail_storage.set(true);
        assert!(db.storage(address, slot).is_err());
        assert!(db.cached.accounts[&address].storage.is_empty());
        db.db.fail_storage.set(false);
        assert_eq!(db.storage(address, slot).unwrap(), U256::from(42));
        assert_eq!(db.storage(address, slot).unwrap(), U256::from(42));
        assert_eq!(db.db.basic_calls.get(), 2);
        assert_eq!(db.db.storage_calls.get(), 2);

        // Explicitly supplied storage still wins, even if a caller manually constructs an
        // account with no info. No new absent slots need to be materialized beside it.
        let mut absent = CachedAccount::new(None);
        absent.storage.insert(slot, U256::from(9));
        db.cached.accounts.insert(address, absent);
        assert_eq!(db.storage(address, slot).unwrap(), U256::from(9));
        assert_eq!(db.storage(address, U256::from(2)).unwrap(), U256::ZERO);
        assert_eq!(db.db.storage_calls.get(), 2);
    }

    #[derive(Clone, Default)]
    struct MapDatabase {
        accounts: AddressMap<(AccountInfo, U256Map<U256>)>,
    }

    impl DatabaseRef for MapDatabase {
        type Error = reth_storage_errors::provider::ProviderError;

        fn basic_ref(&self, address: Address) -> Result<Option<AccountInfo>, Self::Error> {
            Ok(self.accounts.get(&address).map(|(info, _)| info.clone()))
        }

        fn storage_ref(&self, address: Address, index: U256) -> Result<U256, Self::Error> {
            Ok(self
                .accounts
                .get(&address)
                .and_then(|(_, storage)| storage.get(&index))
                .copied()
                .unwrap_or(U256::ZERO))
        }

        fn code_by_hash_ref(&self, _: B256) -> Result<Bytecode, Self::Error> {
            Ok(Bytecode::default())
        }

        fn block_hash_ref(&self, _: u64) -> Result<B256, Self::Error> {
            Ok(B256::ZERO)
        }
    }

    #[test]
    fn cached_reads_equivalence_with_recreated_accounts_and_zero_slots() {
        use revm::{
            database::{State, WrapDatabaseRef},
            state::{Account, AccountStatus, EvmStorageSlot},
            DatabaseCommit,
        };

        let existing = Address::repeat_byte(0x11);
        let absent_recreated = Address::repeat_byte(0x22);
        let absent_untouched = Address::repeat_byte(0x33);

        let mut base = MapDatabase::default();
        let mut existing_storage = U256Map::default();
        existing_storage.insert(U256::from(1), U256::from(77));
        existing_storage.insert(U256::from(2), U256::ZERO);
        base.accounts.insert(
            existing,
            (AccountInfo { nonce: 3, balance: U256::from(500), ..Default::default() }, existing_storage),
        );

        let run = |use_cache: bool| {
            let mut cache = CachedReads::default();
            if use_cache {
                let mut state_cached = State::builder()
                    .with_database(cache.as_db_mut(base.clone()))
                    .with_bundle_update()
                    .build();
                // Read absent and existing accounts + multiple slots before mutation.
                assert_eq!(state_cached.basic(absent_untouched).unwrap(), None);
                assert_eq!(state_cached.storage(absent_untouched, U256::from(1)).unwrap(), U256::ZERO);
                assert_eq!(state_cached.storage(absent_untouched, U256::from(2)).unwrap(), U256::ZERO);
                assert_eq!(state_cached.basic(absent_recreated).unwrap(), None);
                assert_eq!(state_cached.storage(absent_recreated, U256::from(5)).unwrap(), U256::ZERO);
                assert_eq!(state_cached.storage(existing, U256::from(1)).unwrap(), U256::from(77));
                assert_eq!(state_cached.storage(existing, U256::from(2)).unwrap(), U256::ZERO);
                assert_eq!(state_cached.storage(existing, U256::from(9)).unwrap(), U256::ZERO);

                // Simulate CREATE -> write slot -> SELFDESTRUCT -> recreate with new slot value.
                let mut created = Account::new_not_existing(0);
                created.info = AccountInfo { nonce: 1, balance: U256::from(10), ..Default::default() };
                created.status = AccountStatus::Created | AccountStatus::Touched;
                created.storage.insert(U256::from(5), EvmStorageSlot::new_changed(U256::ZERO, U256::from(99), 0));
                state_cached.commit(AddressMap::from_iter([(absent_recreated, created)]));
                assert_eq!(state_cached.storage(absent_recreated, U256::from(5)).unwrap(), U256::from(99));

                let mut destroyed = Account::new_not_existing(0);
                destroyed.status = AccountStatus::SelfDestructed | AccountStatus::Touched;
                state_cached.commit(AddressMap::from_iter([(absent_recreated, destroyed)]));

                let mut recreated = Account::new_not_existing(0);
                recreated.info = AccountInfo { nonce: 1, balance: U256::from(25), ..Default::default() };
                recreated.status = AccountStatus::Created | AccountStatus::Touched;
                recreated.storage.insert(U256::from(5), EvmStorageSlot::new_changed(U256::ZERO, U256::from(123), 0));
                state_cached.commit(AddressMap::from_iter([(absent_recreated, recreated)]));

                let final_slot = state_cached.storage(absent_recreated, U256::from(5)).unwrap();
                let final_other = state_cached.storage(absent_recreated, U256::from(6)).unwrap();
                let final_existing = state_cached.storage(existing, U256::from(1)).unwrap();
                state_cached.merge_transitions(revm::database::states::bundle_state::BundleRetention::Reverts);
                let bundle = state_cached.take_bundle();
                return (final_slot, final_other, final_existing, bundle);
            } else {
                let mut state_direct = State::builder()
                    .with_database(WrapDatabaseRef(base.clone()))
                    .with_bundle_update()
                    .build();
                assert_eq!(state_direct.basic(absent_untouched).unwrap(), None);
                assert_eq!(state_direct.storage(absent_untouched, U256::from(1)).unwrap(), U256::ZERO);
                assert_eq!(state_direct.storage(absent_untouched, U256::from(2)).unwrap(), U256::ZERO);
                assert_eq!(state_direct.basic(absent_recreated).unwrap(), None);
                assert_eq!(state_direct.storage(absent_recreated, U256::from(5)).unwrap(), U256::ZERO);
                assert_eq!(state_direct.storage(existing, U256::from(1)).unwrap(), U256::from(77));
                assert_eq!(state_direct.storage(existing, U256::from(2)).unwrap(), U256::ZERO);
                assert_eq!(state_direct.storage(existing, U256::from(9)).unwrap(), U256::ZERO);

                let mut created = Account::new_not_existing(0);
                created.info = AccountInfo { nonce: 1, balance: U256::from(10), ..Default::default() };
                created.status = AccountStatus::Created | AccountStatus::Touched;
                created.storage.insert(U256::from(5), EvmStorageSlot::new_changed(U256::ZERO, U256::from(99), 0));
                state_direct.commit(AddressMap::from_iter([(absent_recreated, created)]));
                assert_eq!(state_direct.storage(absent_recreated, U256::from(5)).unwrap(), U256::from(99));

                let mut destroyed = Account::new_not_existing(0);
                destroyed.status = AccountStatus::SelfDestructed | AccountStatus::Touched;
                state_direct.commit(AddressMap::from_iter([(absent_recreated, destroyed)]));

                let mut recreated = Account::new_not_existing(0);
                recreated.info = AccountInfo { nonce: 1, balance: U256::from(25), ..Default::default() };
                recreated.status = AccountStatus::Created | AccountStatus::Touched;
                recreated.storage.insert(U256::from(5), EvmStorageSlot::new_changed(U256::ZERO, U256::from(123), 0));
                state_direct.commit(AddressMap::from_iter([(absent_recreated, recreated)]));

                let final_slot = state_direct.storage(absent_recreated, U256::from(5)).unwrap();
                let final_other = state_direct.storage(absent_recreated, U256::from(6)).unwrap();
                let final_existing = state_direct.storage(existing, U256::from(1)).unwrap();
                state_direct.merge_transitions(revm::database::states::bundle_state::BundleRetention::Reverts);
                let bundle = state_direct.take_bundle();
                return (final_slot, final_other, final_existing, bundle);
            }
        };

        let direct = run(false);
        let cached = run(true);
        assert_eq!(cached.0, U256::from(123));
        assert_eq!(cached.1, U256::ZERO);
        assert_eq!(cached.2, U256::from(77));
        assert_eq!(cached.0, direct.0);
        assert_eq!(cached.1, direct.1);
        assert_eq!(cached.2, direct.2);
        assert_eq!(cached.3, direct.3);
    }

    #[test]
    fn test_extend_with_two_cached_reads() {
        // Setup test data
        let hash1 = B256::from_slice(&[1u8; 32]);
        let hash2 = B256::from_slice(&[2u8; 32]);
        let address1 = Address::from_slice(&[1u8; 20]);
        let address2 = Address::from_slice(&[2u8; 20]);

        // Create primary cache
        let mut primary = {
            let mut cache = CachedReads::default();
            cache.accounts.insert(address1, CachedAccount::new(Some(AccountInfo::default())));
            cache.contracts.insert(hash1, Bytecode::default());
            cache.block_hashes.insert(1, hash1);
            cache
        };

        // Create additional cache
        let additional = {
            let mut cache = CachedReads::default();
            cache.accounts.insert(address2, CachedAccount::new(Some(AccountInfo::default())));
            cache.contracts.insert(hash2, Bytecode::default());
            cache.block_hashes.insert(2, hash2);
            cache
        };

        // Extending primary with additional cache
        primary.extend(additional);

        // Verify the combined state
        assert!(
            primary.accounts.len() == 2 &&
                primary.contracts.len() == 2 &&
                primary.block_hashes.len() == 2,
            "All maps should contain 2 entries"
        );

        // Verify specific entries
        assert!(
            primary.accounts.contains_key(&address1) &&
                primary.accounts.contains_key(&address2) &&
                primary.contracts.contains_key(&hash1) &&
                primary.contracts.contains_key(&hash2) &&
                primary.block_hashes.get(&1) == Some(&hash1) &&
                primary.block_hashes.get(&2) == Some(&hash2),
            "All expected entries should be present"
        );
    }
}
