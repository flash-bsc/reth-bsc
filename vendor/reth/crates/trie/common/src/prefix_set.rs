use crate::Nibbles;
use alloc::{sync::Arc, vec::Vec};
use alloy_primitives::{
    keccak256,
    map::{B256Map, B256Set, HashMap, HashSet},
    Address, B256,
};
use core::ops::Range;

#[cfg(feature = "rayon")]
use rayon::prelude::{IntoParallelIterator, ParallelIterator, ParallelSliceMut};

/// Threshold above which prefix-set sorting switches to rayon parallelism.
#[cfg(feature = "rayon")]
const PARALLEL_PREFIX_SORT_THRESHOLD: usize = 32 * 1024;

/// Threshold above which prefix-set Keccak-256 hashing switches to rayon parallelism.
#[cfg(feature = "rayon")]
const PARALLEL_PREFIX_HASH_THRESHOLD: usize = 4_096;

/// Number of sequential steps to probe linearly before falling back to binary search.
const LINEAR_SCAN_LIMIT: usize = 8;

/// Collection of mutable prefix sets.
#[derive(Clone, Default, Debug)]
pub struct TriePrefixSetsMut {
    /// A set of account prefixes that have changed.
    pub account_prefix_set: PrefixSetMut,
    /// A map containing storage changes with the hashed address as key and a set of storage key
    /// prefixes as the value.
    pub storage_prefix_sets: B256Map<PrefixSetMut>,
    /// A set of hashed addresses of destroyed accounts.
    pub destroyed_accounts: B256Set,
}

impl TriePrefixSetsMut {
    /// Returns `true` if all prefix sets are empty.
    pub fn is_empty(&self) -> bool {
        self.account_prefix_set.is_empty() &&
            self.storage_prefix_sets.is_empty() &&
            self.destroyed_accounts.is_empty()
    }

    /// Extends prefix sets with contents of another prefix set.
    pub fn extend(&mut self, other: Self) {
        self.account_prefix_set.extend(other.account_prefix_set);
        for (hashed_address, prefix_set) in other.storage_prefix_sets {
            self.storage_prefix_sets.entry(hashed_address).or_default().extend(prefix_set);
        }
        self.destroyed_accounts.extend(other.destroyed_accounts);
    }

    /// Returns a `TriePrefixSets` with the same elements as these sets.
    ///
    /// If not yet sorted, the elements will be sorted and deduplicated.
    pub fn freeze(self) -> TriePrefixSets {
        let account_prefix_set = self.account_prefix_set.freeze();

        #[cfg(feature = "rayon")]
        if self.storage_prefix_sets.len() > 1 &&
            self.storage_prefix_sets.values().map(PrefixSetMut::len).sum::<usize>() >=
                PARALLEL_PREFIX_SORT_THRESHOLD
        {
            let storage_sets: Vec<_> = self.storage_prefix_sets.into_iter().collect();
            let storage_sets: Vec<_> = storage_sets
                .into_par_iter()
                .map(|(hashed_address, prefix_set)| (hashed_address, prefix_set.freeze()))
                .collect();
            return TriePrefixSets {
                account_prefix_set,
                storage_prefix_sets: storage_sets.into_iter().collect(),
                destroyed_accounts: self.destroyed_accounts,
            };
        }

        TriePrefixSets {
            account_prefix_set,
            storage_prefix_sets: self
                .storage_prefix_sets
                .into_iter()
                .map(|(hashed_address, prefix_set)| (hashed_address, prefix_set.freeze()))
                .collect(),
            destroyed_accounts: self.destroyed_accounts,
        }
    }

    /// Clears the prefix sets and destroyed accounts map.
    pub fn clear(&mut self) {
        self.destroyed_accounts.clear();
        self.storage_prefix_sets.clear();
        self.account_prefix_set.clear();
    }
}

/// Collection of trie prefix sets.
#[derive(Default, Debug, Clone)]
pub struct TriePrefixSets {
    /// A set of account prefixes that have changed.
    pub account_prefix_set: PrefixSet,
    /// A map containing storage changes with the hashed address as key and a set of storage key
    /// prefixes as the value.
    pub storage_prefix_sets: B256Map<PrefixSet>,
    /// A set of hashed addresses of destroyed accounts.
    pub destroyed_accounts: B256Set,
}

/// A container for efficiently storing and checking for the presence of key prefixes.
///
/// This data structure stores a set of `Nibbles` and provides methods to insert
/// new elements and check whether any existing element has a given prefix.
///
/// Internally, this implementation stores keys in an unsorted `Vec<Nibbles>` together with an
/// `all` flag. The `all` flag indicates that every entry should be considered changed and that
/// individual keys can be ignored.
///
/// Sorting and deduplication do not happen during insertion or membership checks on this mutable
/// structure. Instead, keys are sorted and deduplicated when converting into the immutable
/// `PrefixSet` via `freeze()`. The immutable `PrefixSet` provides `contains` and relies on the
/// sorted and unique keys produced by `freeze()`; it does not perform additional sorting or
/// deduplication.
///
/// This guarantees that a `PrefixSet` constructed from a `PrefixSetMut` is always sorted and
/// deduplicated.
/// # Examples
///
/// ```
/// use reth_trie_common::{prefix_set::PrefixSetMut, Nibbles};
///
/// let mut prefix_set_mut = PrefixSetMut::default();
/// prefix_set_mut.insert(Nibbles::from_nibbles_unchecked(&[0xa, 0xb]));
/// prefix_set_mut.insert(Nibbles::from_nibbles_unchecked(&[0xa, 0xb, 0xc]));
/// let mut prefix_set = prefix_set_mut.freeze();
/// assert!(prefix_set.contains(&Nibbles::from_nibbles_unchecked([0xa, 0xb])));
/// assert!(prefix_set.contains(&Nibbles::from_nibbles_unchecked([0xa, 0xb, 0xc])));
/// ```
#[derive(PartialEq, Eq, Clone, Default, Debug)]
pub struct PrefixSetMut {
    /// Flag indicating that any entry should be considered changed.
    /// If set, the keys will be discarded.
    all: bool,
    keys: Vec<Nibbles>,
}

impl<I> From<I> for PrefixSetMut
where
    I: IntoIterator<Item = Nibbles>,
{
    fn from(value: I) -> Self {
        Self { all: false, keys: value.into_iter().collect() }
    }
}

impl PrefixSetMut {
    /// Create [`PrefixSetMut`] with pre-allocated capacity.
    pub fn with_capacity(capacity: usize) -> Self {
        Self { all: false, keys: Vec::with_capacity(capacity) }
    }

    /// Create [`PrefixSetMut`] that considers all key changed.
    pub const fn all() -> Self {
        Self { all: true, keys: Vec::new() }
    }

    /// Inserts the given `nibbles` into the set.
    pub fn insert(&mut self, nibbles: Nibbles) {
        self.keys.push(nibbles);
    }

    /// Extend prefix set with contents of another prefix set.
    pub fn extend(&mut self, other: Self) {
        self.all |= other.all;
        self.keys.extend(other.keys);
    }

    /// Extend prefix set keys with contents of provided iterator.
    pub fn extend_keys<I>(&mut self, keys: I)
    where
        I: IntoIterator<Item = Nibbles>,
    {
        self.keys.extend(keys);
    }

    /// Returns the number of elements in the set.
    pub const fn len(&self) -> usize {
        self.keys.len()
    }

    /// Returns `true` if the set is empty and `all` flag is not set.
    pub const fn is_empty(&self) -> bool {
        !self.all && self.keys.is_empty()
    }

    /// Clears the inner vec for reuse, setting `all` to `false`.
    pub fn clear(&mut self) {
        self.all = false;
        self.keys.clear();
    }

    /// Returns a `PrefixSet` with the same elements as this set.
    ///
    /// If not yet sorted, the elements will be sorted and deduplicated.
    pub fn freeze(mut self) -> PrefixSet {
        if self.all {
            PrefixSet { index: 0, all: true, keys: None }
        } else if self.keys.is_empty() {
            PrefixSet { index: 0, all: false, keys: None }
        } else {
            #[cfg(feature = "rayon")]
            if self.keys.len() >= PARALLEL_PREFIX_SORT_THRESHOLD {
                self.keys.par_sort_unstable();
            } else {
                self.keys.sort_unstable();
            }
            #[cfg(not(feature = "rayon"))]
            self.keys.sort_unstable();

            self.keys.dedup();
            // Shrink after deduplication to release unused capacity.
            self.keys.shrink_to_fit();
            PrefixSet { index: 0, all: false, keys: Some(Arc::new(self.keys)) }
        }
    }
}

/// A sorted prefix set that has an immutable _sorted_ list of unique keys.
///
/// See also [`PrefixSetMut::freeze`].
#[derive(Debug, Default, Clone)]
pub struct PrefixSet {
    /// Flag indicating that any entry should be considered changed.
    all: bool,
    index: usize,
    /// Sorted unique keys. `None` when empty or `all == true` so default/empty prefix sets
    /// allocate no heap memory and require no atomic refcount updates on clone/drop.
    keys: Option<Arc<Vec<Nibbles>>>,
}

impl PrefixSet {
    #[inline]
    fn keys_slice(&self) -> &[Nibbles] {
        self.keys.as_deref().map_or(&[], Vec::as_slice)
    }

    /// Returns `true` if any of the keys in the set has the given prefix
    ///
    /// # Note on Mutability
    ///
    /// This method requires `&mut self` (unlike typical `contains` methods) because it maintains an
    /// internal position tracker (`self.index`) between calls. This enables significant performance
    /// optimization for sequential lookups in sorted order, which is common during trie traversal.
    ///
    /// The `index` field allows subsequent searches to start where previous ones left off,
    /// avoiding repeated full scans of the prefix array when keys are accessed in nearby ranges.
    ///
    /// This optimization was inspired by Silkworm's implementation and significantly improves
    /// incremental state root calculation performance
    /// ([see PR #2417](https://github.com/paradigmxyz/reth/pull/2417)).
    #[inline]
    pub fn contains(&mut self, prefix: &Nibbles) -> bool {
        if self.all {
            return true
        }

        let Some(keys) = self.keys.as_deref() else {
            return false
        };

        // Backtrack if the cursor is ahead of `prefix`, falling back to binary search on large
        // jumps.
        if &keys[self.index] > prefix {
            let mut steps = 0usize;
            while steps < LINEAR_SCAN_LIMIT && self.index > 0 && &keys[self.index] > prefix {
                self.index -= 1;
                steps += 1;
            }
            if self.index > 0 && &keys[self.index] > prefix {
                self.index = keys[..self.index].partition_point(|key| key < prefix);
            }
        }

        // Fast linear probe for sequential traversal; fall back to binary search on large forward
        // jumps and clamp `self.index` when past the tail so subsequent tail queries are O(1).
        let remaining = &keys[self.index..];
        let linear_end = remaining.len().min(LINEAR_SCAN_LIMIT);
        for (idx, key) in remaining[..linear_end].iter().enumerate() {
            if key.starts_with(prefix) {
                self.index += idx;
                return true
            }
            if key > prefix {
                self.index += idx;
                return false
            }
        }

        if linear_end == remaining.len() {
            self.index = keys.len() - 1;
            return false
        }

        let offset = linear_end + remaining[linear_end..].partition_point(|key| key < prefix);
        let pos = self.index + offset;
        if pos < keys.len() {
            self.index = pos;
            keys[pos].starts_with(prefix)
        } else {
            self.index = keys.len() - 1;
            false
        }
    }

    /// Returns `true` if any key in the set falls within the given half-open range
    /// `[start, end)`.
    ///
    /// Like [`Self::contains`], this method maintains the internal index for sequential access
    /// optimization.
    #[inline]
    pub fn contains_range(&mut self, range: Range<&Nibbles>) -> bool {
        if self.all {
            return true
        }

        let Some(keys) = self.keys.as_deref() else {
            return false
        };
        if range.start >= range.end {
            return false
        }

        let current = &keys[self.index];
        if current >= range.start && current < range.end {
            return true
        }

        if current >= range.end {
            let mut steps = 0usize;
            while steps < LINEAR_SCAN_LIMIT && self.index > 0 && &keys[self.index] >= range.end {
                self.index -= 1;
                steps += 1;
            }
            if &keys[self.index] < range.end {
                // `keys[self.index]` is the largest key strictly less than `range.end`.
                return &keys[self.index] >= range.start
            }
            if self.index == 0 {
                return false
            }
            let pos = keys[..self.index].partition_point(|key| key < range.start);
            self.index = pos.min(keys.len() - 1);
            return pos < keys.len() && &keys[pos] < range.end
        }

        // `current < range.start`: probe forward linearly, then binary search.
        let remaining = &keys[self.index..];
        let linear_end = remaining.len().min(LINEAR_SCAN_LIMIT);
        for (idx, key) in remaining[..linear_end].iter().enumerate() {
            if key >= range.start {
                self.index += idx;
                return key < range.end
            }
        }

        if linear_end == remaining.len() {
            self.index = keys.len() - 1;
            return false
        }

        let offset = linear_end + remaining[linear_end..].partition_point(|key| key < range.start);
        let pos = self.index + offset;
        if pos < keys.len() {
            self.index = pos;
            &keys[pos] < range.end
        } else {
            self.index = keys.len() - 1;
            false
        }
    }

    /// Returns an iterator over reference to _all_ nibbles regardless of cursor position.
    pub fn iter(&self) -> core::slice::Iter<'_, Nibbles> {
        self.keys_slice().iter()
    }

    /// Returns true if every entry should be considered changed.
    pub const fn all(&self) -> bool {
        self.all
    }

    /// Returns the number of elements in the set.
    pub fn len(&self) -> usize {
        self.keys_slice().len()
    }

    /// Returns `true` if the set is empty and `all` flag is not set.
    pub fn is_empty(&self) -> bool {
        !self.all && self.keys_slice().is_empty()
    }
}

/// Hashes deduplicated plain addresses with Keccak-256 and returns them sorted in ascending order.
///
/// Uses rayon parallelism when the `rayon` feature is enabled and the input exceeds the threshold.
pub fn hash_and_sort_addresses(addresses: HashSet<Address>) -> Vec<B256> {
    #[cfg(feature = "rayon")]
    if addresses.len() >= PARALLEL_PREFIX_HASH_THRESHOLD {
        let addresses: Vec<_> = addresses.into_iter().collect();
        let mut hashed: Vec<_> = addresses.into_par_iter().map(keccak256).collect();
        if hashed.len() >= PARALLEL_PREFIX_SORT_THRESHOLD {
            hashed.par_sort_unstable();
        } else {
            hashed.sort_unstable();
        }
        return hashed
    }

    let mut hashed: Vec<_> = addresses.into_iter().map(keccak256).collect();
    hashed.sort_unstable();
    hashed
}

/// Hashes deduplicated `(address, slots)` storage changes into frozen [`PrefixSet`]s keyed by
/// `keccak256(address)`.
///
/// Uses rayon parallelism when the `rayon` feature is enabled and the total slot count exceeds the
/// threshold.
pub fn build_storage_prefix_sets(
    slots_by_address: HashMap<Address, HashSet<B256>>,
) -> B256Map<PrefixSet> {
    let build_one = |(address, slots): (Address, HashSet<B256>)| -> (B256, PrefixSet) {
        let hashed_address = keccak256(address);
        #[cfg(feature = "rayon")]
        let prefix_set = if slots.len() >= PARALLEL_PREFIX_HASH_THRESHOLD {
            let slots: Vec<_> = slots.into_iter().collect();
            let nibbles: Vec<_> =
                slots.into_par_iter().map(|slot| Nibbles::unpack(keccak256(slot))).collect();
            PrefixSetMut::from(nibbles).freeze()
        } else {
            PrefixSetMut::from(slots.into_iter().map(|slot| Nibbles::unpack(keccak256(slot))))
                .freeze()
        };
        #[cfg(not(feature = "rayon"))]
        let prefix_set =
            PrefixSetMut::from(slots.into_iter().map(|slot| Nibbles::unpack(keccak256(slot))))
                .freeze();
        (hashed_address, prefix_set)
    };

    #[cfg(feature = "rayon")]
    {
        let total_slots: usize = slots_by_address.values().map(HashSet::len).sum();
        if total_slots >= PARALLEL_PREFIX_HASH_THRESHOLD && slots_by_address.len() > 1 {
            let entries: Vec<_> = slots_by_address.into_iter().collect();
            let built: Vec<_> = entries.into_par_iter().map(build_one).collect();
            return built.into_iter().collect()
        }
    }

    slots_by_address.into_iter().map(build_one).collect()
}

impl<'a> IntoIterator for &'a PrefixSet {
    type Item = &'a Nibbles;
    type IntoIter = core::slice::Iter<'a, Nibbles>;
    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_contains_with_multiple_inserts_and_duplicates() {
        let mut prefix_set_mut = PrefixSetMut::default();
        prefix_set_mut.insert(Nibbles::from_nibbles([1, 2, 3]));
        prefix_set_mut.insert(Nibbles::from_nibbles([1, 2, 4]));
        prefix_set_mut.insert(Nibbles::from_nibbles([4, 5, 6]));
        prefix_set_mut.insert(Nibbles::from_nibbles([1, 2, 3])); // Duplicate

        let mut prefix_set = prefix_set_mut.freeze();
        assert!(prefix_set.contains(&Nibbles::from_nibbles_unchecked([1, 2])));
        assert!(prefix_set.contains(&Nibbles::from_nibbles_unchecked([4, 5])));
        assert!(!prefix_set.contains(&Nibbles::from_nibbles_unchecked([7, 8])));
        assert_eq!(prefix_set.len(), 3); // Length should be 3 (excluding duplicate)
    }

    #[test]
    fn test_freeze_shrinks_capacity() {
        let mut prefix_set_mut = PrefixSetMut::default();
        prefix_set_mut.insert(Nibbles::from_nibbles([1, 2, 3]));
        prefix_set_mut.insert(Nibbles::from_nibbles([1, 2, 4]));
        prefix_set_mut.insert(Nibbles::from_nibbles([4, 5, 6]));
        prefix_set_mut.insert(Nibbles::from_nibbles([1, 2, 3])); // Duplicate

        assert_eq!(prefix_set_mut.keys.len(), 4); // Length is 4 (before deduplication)
        assert_eq!(prefix_set_mut.keys.capacity(), 4); // Capacity is 4 (before deduplication)

        let mut prefix_set = prefix_set_mut.freeze();
        assert!(prefix_set.contains(&Nibbles::from_nibbles_unchecked([1, 2])));
        assert!(prefix_set.contains(&Nibbles::from_nibbles_unchecked([4, 5])));
        assert!(!prefix_set.contains(&Nibbles::from_nibbles_unchecked([7, 8])));
        assert_eq!(prefix_set.keys.as_ref().unwrap().len(), 3); // Length should be 3 (excluding duplicate)
        assert_eq!(prefix_set.keys.as_ref().unwrap().capacity(), 3); // Capacity should be 3 after shrinking
    }

    #[test]
    fn test_freeze_shrinks_existing_capacity() {
        // do the above test but with preallocated capacity
        let mut prefix_set_mut = PrefixSetMut::with_capacity(101);
        prefix_set_mut.insert(Nibbles::from_nibbles([1, 2, 3]));
        prefix_set_mut.insert(Nibbles::from_nibbles([1, 2, 4]));
        prefix_set_mut.insert(Nibbles::from_nibbles([4, 5, 6]));
        prefix_set_mut.insert(Nibbles::from_nibbles([1, 2, 3])); // Duplicate

        assert_eq!(prefix_set_mut.keys.len(), 4); // Length is 4 (before deduplication)
        assert_eq!(prefix_set_mut.keys.capacity(), 101); // Capacity is 101 (before deduplication)

        let mut prefix_set = prefix_set_mut.freeze();
        assert!(prefix_set.contains(&Nibbles::from_nibbles_unchecked([1, 2])));
        assert!(prefix_set.contains(&Nibbles::from_nibbles_unchecked([4, 5])));
        assert!(!prefix_set.contains(&Nibbles::from_nibbles_unchecked([7, 8])));
        assert_eq!(prefix_set.keys.as_ref().unwrap().len(), 3); // Length should be 3 (excluding duplicate)
        assert_eq!(prefix_set.keys.as_ref().unwrap().capacity(), 3); // Capacity should be 3 after shrinking
    }

    #[test]
    fn test_prefix_set_all_extend() {
        let mut prefix_set_mut = PrefixSetMut::default();
        prefix_set_mut.extend(PrefixSetMut::all());
        assert!(prefix_set_mut.all);
    }

    #[test]
    fn empty_and_all_prefix_sets_do_not_allocate_keys() {
        let mut default_set = PrefixSet::default();
        assert!(default_set.keys.is_none());
        assert!(default_set.is_empty());
        assert_eq!(default_set.len(), 0);
        assert!(!default_set.contains(&Nibbles::from_nibbles([0x1])));
        assert!(!default_set.contains_range(
            &Nibbles::from_nibbles([0x0])..&Nibbles::from_nibbles([0xf])
        ));

        let mut empty_frozen = PrefixSetMut::default().freeze();
        assert!(empty_frozen.keys.is_none());
        assert!(!empty_frozen.contains(&Nibbles::default()));

        let mut all_frozen = PrefixSetMut::all().freeze();
        assert!(all_frozen.keys.is_none());
        assert!(all_frozen.contains(&Nibbles::from_nibbles([0xa, 0xb])));
        assert!(all_frozen.contains_range(
            &Nibbles::from_nibbles([0xf])..&Nibbles::from_nibbles([0x0])
        ));
    }

    #[test]
    fn prefix_set_contains_and_range_match_linear_oracle() {
        let mut keys = Vec::new();
        for i in 0u64..1_000 {
            let h = B256::from(alloy_primitives::U256::from(
                (i % 700).wrapping_mul(0x9e37_79b9_7f4a_7c15),
            ));
            keys.push(Nibbles::unpack(h));
        }
        keys.push(Nibbles::from_nibbles([0x0, 0x0, 0x1]));
        keys.push(Nibbles::from_nibbles([0x0, 0x0, 0x2]));
        keys.push(Nibbles::from_nibbles([0xf, 0xf, 0xe]));

        let mut set = PrefixSetMut::from(keys.clone()).freeze();
        let mut oracle_keys = keys;
        oracle_keys.sort_unstable();
        oracle_keys.dedup();

        let mut queries: Vec<Nibbles> = Vec::new();
        queries.push(Nibbles::default());
        queries.push(Nibbles::from_nibbles([0x0, 0x0, 0x0]));
        for k in oracle_keys.iter().step_by(17) {
            queries.push(*k);
            if k.len() >= 4 {
                queries.push(k.slice(..4));
            }
            if k.len() >= 2 {
                queries.push(k.slice(..2));
            }
        }
        for n in 0u8..16 {
            queries.push(Nibbles::from_nibbles([n]));
            queries.push(Nibbles::from_nibbles([n, 0xf]));
            queries.push(Nibbles::from_nibbles([n, 0x0, 0x0]));
        }
        queries.push(Nibbles::from_nibbles([0xf; 64]));

        let oracle_contains = |p: &Nibbles| oracle_keys.iter().any(|k| k.starts_with(p));
        let oracle_range =
            |s: &Nibbles, e: &Nibbles| oracle_keys.iter().any(|k| k >= s && k < e);

        let mut sorted_q = queries.clone();
        sorted_q.sort();
        for q in &sorted_q {
            assert_eq!(set.contains(q), oracle_contains(q), "forward contains mismatch for {q:?}");
        }
        for q in sorted_q.iter().rev() {
            assert_eq!(set.contains(q), oracle_contains(q), "reverse contains mismatch for {q:?}");
        }
        for i in 0..sorted_q.len() {
            let q = if i % 2 == 0 {
                &sorted_q[i / 2]
            } else {
                &sorted_q[sorted_q.len() - 1 - i / 2]
            };
            assert_eq!(set.contains(q), oracle_contains(q), "jump contains mismatch for {q:?}");
        }
        let tail = Nibbles::from_nibbles([0xf; 64]);
        for _ in 0..5 {
            assert_eq!(set.contains(&tail), oracle_contains(&tail));
        }

        let mut range_pairs = Vec::new();
        for i in (0..sorted_q.len()).step_by(3) {
            for j in (0..sorted_q.len()).step_by(7) {
                range_pairs.push((&sorted_q[i], &sorted_q[j]));
            }
        }
        for &(s, e) in &range_pairs {
            assert_eq!(
                set.contains_range(s..e),
                oracle_range(s, e),
                "contains_range mismatch for {s:?}..{e:?}"
            );
        }
        for &(s, e) in range_pairs.iter().rev() {
            assert_eq!(
                set.contains_range(s..e),
                oracle_range(s, e),
                "rev contains_range mismatch for {s:?}..{e:?}"
            );
        }
    }

    #[test]
    fn parallel_prefix_freeze_and_hashing_helpers_match_sequential() {
        let count = 35_000usize;
        let raw_keys: Vec<Nibbles> = (0..count)
            .map(|i| {
                let h = B256::from(alloy_primitives::U256::from(
                    ((i % 33_000) as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15),
                ));
                Nibbles::unpack(h)
            })
            .collect();
        let mut expected = raw_keys.clone();
        expected.sort_unstable();
        expected.dedup();
        let frozen = PrefixSetMut::from(raw_keys).freeze();
        assert_eq!(frozen.iter().copied().collect::<Vec<_>>(), expected);

        let addresses: HashSet<Address> = (0..5_000u64)
            .map(|i| {
                let mut b = [0u8; 20];
                b[12..].copy_from_slice(&i.to_be_bytes());
                Address::from(b)
            })
            .collect();
        let mut expected_addrs: Vec<B256> = addresses.iter().copied().map(keccak256).collect();
        expected_addrs.sort_unstable();
        assert_eq!(hash_and_sort_addresses(addresses), expected_addrs);

        let mut slots_by_addr: HashMap<Address, HashSet<B256>> = HashMap::default();
        for a in 0..32u64 {
            let mut b = [0u8; 20];
            b[12..].copy_from_slice(&a.to_be_bytes());
            let slots: HashSet<B256> =
                (0..200u64).map(|s| B256::from(alloy_primitives::U256::from(s + a * 1000))).collect();
            slots_by_addr.insert(Address::from(b), slots);
        }
        let expected_storage: B256Map<Vec<Nibbles>> = slots_by_addr
            .iter()
            .map(|(&addr, slots)| {
                let mut v: Vec<Nibbles> =
                    slots.iter().map(|s| Nibbles::unpack(keccak256(s))).collect();
                v.sort_unstable();
                v.dedup();
                (keccak256(addr), v)
            })
            .collect();
        let actual_storage = build_storage_prefix_sets(slots_by_addr);
        assert_eq!(actual_storage.len(), expected_storage.len());
        for (addr, exp_vec) in expected_storage {
            assert_eq!(actual_storage[&addr].iter().copied().collect::<Vec<_>>(), exp_vec);
        }
    }
}
