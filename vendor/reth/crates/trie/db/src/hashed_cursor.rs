use alloy_primitives::{B256, U256};
use reth_db_api::{
    cursor::{DbCursorRO, DbDupCursorRO},
    tables,
    transaction::DbTx,
    DatabaseError,
};
use reth_primitives_traits::{Account, StorageEntry};
use reth_trie::hashed_cursor::{HashedCursor, HashedCursorFactory, HashedStorageCursor};

/// A struct wrapping database transaction that implements [`HashedCursorFactory`].
#[derive(Debug, Clone)]
pub struct DatabaseHashedCursorFactory<T>(T);

impl<T> DatabaseHashedCursorFactory<T> {
    /// Create new database hashed cursor factory.
    pub const fn new(tx: T) -> Self {
        Self(tx)
    }
}

impl<TX: DbTx> HashedCursorFactory for DatabaseHashedCursorFactory<&TX> {
    type AccountCursor<'a>
        = DatabaseHashedAccountCursor<<TX as DbTx>::Cursor<tables::HashedAccounts>>
    where
        Self: 'a;
    type StorageCursor<'a>
        = DatabaseHashedStorageCursor<<TX as DbTx>::DupCursor<tables::HashedStorages>>
    where
        Self: 'a;

    fn hashed_account_cursor(&self) -> Result<Self::AccountCursor<'_>, DatabaseError> {
        Ok(DatabaseHashedAccountCursor(self.0.cursor_read::<tables::HashedAccounts>()?))
    }

    fn hashed_storage_cursor(
        &self,
        hashed_address: B256,
    ) -> Result<Self::StorageCursor<'_>, DatabaseError> {
        Ok(DatabaseHashedStorageCursor::new(
            self.0.cursor_dup_read::<tables::HashedStorages>()?,
            hashed_address,
        ))
    }
}

/// A struct wrapping database cursor over hashed accounts implementing [`HashedCursor`] for
/// iterating over accounts.
#[derive(Debug)]
pub struct DatabaseHashedAccountCursor<C>(C);

impl<C> DatabaseHashedAccountCursor<C> {
    /// Create new database hashed account cursor.
    pub const fn new(cursor: C) -> Self {
        Self(cursor)
    }
}

impl<C> HashedCursor for DatabaseHashedAccountCursor<C>
where
    C: DbCursorRO<tables::HashedAccounts>,
{
    type Value = Account;

    fn seek(&mut self, key: B256) -> Result<Option<(B256, Self::Value)>, DatabaseError> {
        self.0.seek(key)
    }

    fn next(&mut self) -> Result<Option<(B256, Self::Value)>, DatabaseError> {
        self.0.next()
    }

    fn reset(&mut self) {
        // Database cursors are stateless, no reset needed
    }
}

/// The structure wrapping a database cursor for hashed storage and
/// a target hashed address. Implements [`HashedCursor`] and [`HashedStorageCursor`]
/// for iterating over hashed storage.
#[derive(Debug)]
pub struct DatabaseHashedStorageCursor<C> {
    /// Database hashed storage cursor.
    cursor: C,
    /// Target hashed address of the account that the storage belongs to.
    hashed_address: B256,
    /// First duplicate returned by the emptiness probe, while the cursor is still there.
    first_entry: Option<StorageEntry>,
}

impl<C> DatabaseHashedStorageCursor<C> {
    /// Create new [`DatabaseHashedStorageCursor`].
    pub const fn new(cursor: C, hashed_address: B256) -> Self {
        Self { cursor, hashed_address, first_entry: None }
    }
}

impl<C> HashedCursor for DatabaseHashedStorageCursor<C>
where
    C: DbCursorRO<tables::HashedStorages> + DbDupCursorRO<tables::HashedStorages>,
{
    type Value = U256;

    fn seek(&mut self, subkey: B256) -> Result<Option<(B256, Self::Value)>, DatabaseError> {
        if let Some(entry) = self.first_entry.take().filter(|entry| subkey <= entry.key) {
            return Ok(Some((entry.key, entry.value)))
        }
        Ok(self.cursor.seek_by_key_subkey(self.hashed_address, subkey)?.map(|e| (e.key, e.value)))
    }

    fn next(&mut self) -> Result<Option<(B256, Self::Value)>, DatabaseError> {
        self.first_entry = None;
        Ok(self.cursor.next_dup_val()?.map(|e| (e.key, e.value)))
    }

    fn reset(&mut self) {
        self.first_entry = None;
    }
}

impl<C> HashedStorageCursor for DatabaseHashedStorageCursor<C>
where
    C: DbCursorRO<tables::HashedStorages> + DbDupCursorRO<tables::HashedStorages>,
{
    fn is_storage_empty(&mut self) -> Result<bool, DatabaseError> {
        // An exact primary-key seek positions a dupsort cursor on its first duplicate.
        self.first_entry = None;
        self.first_entry = self.cursor.seek_exact(self.hashed_address)?.map(|(_, entry)| entry);
        Ok(self.first_entry.is_none())
    }

    fn set_hashed_address(&mut self, hashed_address: B256) {
        self.first_entry = None;
        self.hashed_address = hashed_address;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use reth_db::{
        database::Database,
        init_db,
        mdbx::DatabaseArguments,
        test_utils::{tempdir_path, TempDatabase},
        transaction::DbTxMut,
    };

    use reth_trie::{test_utils::state_root_prehashed, StateRoot};

    #[test]
    fn storage_probe_reuses_first_duplicate_on_8k_mdbx() {
        let path = tempdir_path();
        let db = init_db(&path, DatabaseArguments::test().with_page_size(Some(8192))).unwrap();
        let db = TempDatabase::new(db, path);
        let tx = db.tx_mut().unwrap();

        // Exercise empty storage, a single value, inline duplicates, and a duplicate sub-tree.
        let fixture = [(0, 0u64), (1, 1), (2, 3), (3, 512)].map(|(address, len)| {
            let address = B256::with_last_byte(address);
            let account = Account { balance: U256::from(1), ..Default::default() };
            tx.put::<tables::HashedAccounts>(address, account).unwrap();
            let slots = (1..=len)
                .map(|slot| (B256::from(U256::from(slot)), U256::from(slot)))
                .collect::<Vec<_>>();
            for &(key, value) in &slots {
                tx.put::<tables::HashedStorages>(address, StorageEntry { key, value }).unwrap();
            }
            (address, (account, slots))
        });
        tx.commit().unwrap();
        let tx = db.tx().unwrap();
        let factory = DatabaseHashedCursorFactory::new(&tx);
        let root = StateRoot::new(
            crate::DatabaseTrieCursorFactory::<_, crate::PackedKeyAdapter>::new(&tx),
            factory.clone(),
        )
        .root()
        .unwrap();
        assert_eq!(root, state_root_prehashed(fixture));

        let mut cached = factory.hashed_storage_cursor(B256::ZERO).unwrap();
        let mut baseline = tx.cursor_dup_read::<tables::HashedStorages>().unwrap();

        for address in [3, 1, 0, 2, 4, 3] {
            let hashed_address = B256::with_last_byte(address);
            cached.set_hashed_address(hashed_address);
            for start in [0, 1, 2, 1000] {
                let subkey = B256::from(U256::from(start));
                assert_eq!(
                    cached.is_storage_empty().unwrap(),
                    baseline.seek_exact(hashed_address).unwrap().is_none()
                );
                let expected = baseline.seek_by_key_subkey(hashed_address, subkey).unwrap();
                assert_eq!(cached.seek(subkey).unwrap(), expected.map(|e| (e.key, e.value)));
                if expected.is_some() {
                    while let Some(expected) = baseline.next_dup_val().unwrap() {
                        assert_eq!(cached.next().unwrap(), Some((expected.key, expected.value)));
                    }
                    assert_eq!(cached.next().unwrap(), None);
                }
            }
        }
    }
}
