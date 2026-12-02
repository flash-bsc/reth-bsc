//! ETL data collector.
//!
//! This crate is useful for dumping unsorted data into temporary files and iterating on their
//! sorted representation later on.
//!
//! This has multiple uses, such as optimizing database inserts (for Btree based databases) and
//! memory management (as it moves the buffer to disk instead of memory).

#![doc(
    html_logo_url = "https://raw.githubusercontent.com/paradigmxyz/reth/main/assets/reth-docs.png",
    html_favicon_url = "https://avatars0.githubusercontent.com/u/97369466?s=256",
    issue_tracker_base_url = "https://github.com/paradigmxyz/reth/issues/"
)]
#![cfg_attr(not(test), warn(unused_crate_dependencies))]
#![cfg_attr(docsrs, feature(doc_cfg))]

use std::{
    cmp::Reverse,
    collections::{binary_heap::PeekMut, BinaryHeap},
    io::{self, BufReader, BufWriter, Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
};

/// Key len and Value len encode use [`usize::to_be_bytes()`] the length is 8.
const KV_LEN: usize = 8;

/// ETL spill files are written sequentially. Only one writer is active per collector,
/// so this buffer does not grow with the number of files opened during the merge.
const FILE_WRITE_BUFFER_SIZE: usize = 256 * 1024;

/// Enlarge only a bounded number of readers: extra memory stays within 3.5 MiB per collector.
const FILE_READ_BUFFER_SIZE: usize = 64 * 1024;
const DEFAULT_READ_BUFFER_SIZE: usize = 8 * 1024;
const LARGE_READ_BUFFER_RUNS: usize = 64;

/// Bound the extra payload retained while merging existing disk runs. Collectors
/// that never spill retain their existing configured in-memory buffer budget.
const MAX_MERGE_MEMORY_RUN_BYTES: usize = 16 * 1024 * 1024;

use rayon::prelude::*;
use reth_db_api::table::{Compress, Encode, IntoVec};
use tempfile::{NamedTempFile, TempDir};

/// An ETL (extract, transform, load) data collector.
///
/// Data is pushed (extract) to the collector which internally flushes the data in a sorted
/// (transform) manner to files of some specified capacity. the data can later be iterated over
/// (load) in a sorted manner.
///
/// Used mainly to insert data into `MDBX` in a sorted manner. This is important because performance
/// and storage space degrades greatly if the data is inserted unsorted (eg. tables with hashes as
/// keys.) as opposed to append & sorted insert. Some benchmarks can be found [here](https://github.com/paradigmxyz/reth/pull/1130#issuecomment-1418642755).
#[derive(Debug)]
pub struct Collector<K, V>
where
    K: Encode + Ord,
    V: Compress,
{
    /// Parent directory where to create ETL files
    parent_dir: Option<PathBuf>,
    /// Directory for temporary file storage
    dir: Option<TempDir>,
    /// Sorted runs, spilled to disk or retained in memory
    files: Vec<EtlFile>,
    /// Current buffer size in bytes
    buffer_size_bytes: usize,
    /// Maximum buffer capacity in bytes, triggers flush when reached
    buffer_capacity_bytes: usize,
    /// In-memory buffer storing encoded and compressed key-value pairs
    buffer: Vec<(<K as Encode>::Encoded, <V as Compress>::Compressed)>,
    /// Total number of elements in the collector, including all files
    len: usize,
}

impl<K, V> Collector<K, V>
where
    K: Encode + Ord,
    V: Compress,
{
    /// Create a new collector with some capacity.
    ///
    /// Once the capacity (in bytes) is reached, the data is sorted and flushed to disk.
    pub const fn new(buffer_capacity_bytes: usize, parent_dir: Option<PathBuf>) -> Self {
        Self {
            parent_dir,
            dir: None,
            buffer_size_bytes: 0,
            files: Vec::new(),
            buffer_capacity_bytes,
            buffer: Vec::new(),
            len: 0,
        }
    }

    /// Returns number of elements currently in the collector.
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` if there are currently no elements in the collector.
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Clears the collector, removing all data, including the temporary directory.
    pub fn clear(&mut self) {
        self.dir = None;
        // Clear vectors and free the allocated memory
        self.files = Vec::new();
        self.buffer = Vec::new();
        self.buffer_size_bytes = 0;
        self.len = 0;
    }

    /// Insert an entry into the collector.
    pub fn insert(&mut self, key: K, value: V) -> io::Result<()> {
        // Iteration can leave an in-memory run partially consumed. Spill its
        // remainder before accepting another buffer, so payloads do not stack.
        self.spill_memory_run()?;
        let key = key.encode();
        let value = value.compress();
        self.buffer_size_bytes += key.as_ref().len() + value.as_ref().len();
        self.buffer.push((key, value));
        if self.buffer_size_bytes > self.buffer_capacity_bytes {
            self.flush()?;
        }
        self.len += 1;

        Ok(())
    }

    /// Returns a reference to the temporary directory used by the collector. If the directory
    /// doesn't exist, it will be created.
    fn dir(&mut self) -> io::Result<&TempDir> {
        if self.dir.is_none() {
            self.dir = match &self.parent_dir {
                Some(dir) => {
                    if !dir.exists() {
                        std::fs::create_dir_all(dir)?;
                    }
                    Some(TempDir::new_in(dir)?)
                }
                None => Some(TempDir::new()?),
            };
        }
        Ok(self.dir.as_ref().unwrap())
    }

    fn spill_memory_run(&mut self) -> io::Result<()> {
        // Iteration puts the final buffer after all disk runs. Checking only
        // the tail keeps this O(1) regardless of the number of spill files.
        let Some(EtlFile::Memory(entries)) = self.files.last() else { return Ok(()) };
        if entries.len() == 0 {
            self.files.pop();
            return Ok(());
        }
        let path = self.dir()?.path().to_path_buf();
        if let Some(EtlFile::Memory(entries)) = self.files.last() {
            // Serialize the remaining sorted slice without sorting it again or
            // consuming it. If writing fails, all remaining entries survive.
            let file =
                EtlFile::new(path.as_path(), entries.as_slice(), self.read_buffer_capacity())?;
            *self.files.last_mut().expect("memory run exists") = file;
        }
        Ok(())
    }

    fn read_buffer_capacity(&self) -> usize {
        if self.files.len() < LARGE_READ_BUFFER_RUNS {
            FILE_READ_BUFFER_SIZE
        } else {
            DEFAULT_READ_BUFFER_SIZE
        }
    }

    fn flush(&mut self) -> io::Result<()> {
        self.buffer_size_bytes = 0;
        self.buffer.par_sort_unstable_by(|a, b| a.0.cmp(&b.0));
        let path = self.dir().map(|dir| dir.path().to_path_buf());
        let run =
            path.and_then(|path| EtlFile::new(&path, &self.buffer, self.read_buffer_capacity()));
        // Reuse the allocation for the next run, including after a failed spill.
        self.buffer.clear();
        self.files.push(run?);

        Ok(())
    }

    /// Returns an iterator over the collector data.
    ///
    /// The items of the iterator are sorted across all underlying runs. Small
    /// final buffers are iterated directly in memory, also when earlier runs have
    /// spilled. Mixed disk/memory merges retain at most 16 MiB of encoded payload
    /// per collector; collectors that never spill retain their configured budget.
    ///
    /// # Note
    ///
    /// The keys and values have been pre-encoded, meaning they *SHOULD NOT* be encoded or
    /// compressed again.
    pub fn iter(&mut self) -> std::io::Result<EtlIter<'_>> {
        if self.buffer_size_bytes > 0 {
            if self.files.is_empty() || self.buffer_size_bytes <= MAX_MERGE_MEMORY_RUN_BYTES {
                // Avoid a write/read round trip for the final small run. insert()
                // spills its unconsumed remainder before refilling the buffer,
                // so retained payloads cannot accumulate across iterations.
                self.buffer.par_sort_unstable_by(|a, b| a.0.cmp(&b.0));
                let entries = std::mem::take(&mut self.buffer)
                    .into_iter()
                    .map(|(key, value)| (key.into_vec(), value.into()))
                    .collect::<Vec<_>>();
                self.files.push(EtlFile::Memory(entries.into_iter()));
                self.buffer_size_bytes = 0;
            } else {
                self.flush()?;
            }
        }

        let mut heap = BinaryHeap::new();
        for (current_id, file) in self.files.iter_mut().enumerate() {
            if let Some((current_key, current_value)) = file.read_next()? {
                heap.push((Reverse((current_key, current_value)), current_id));
            }
        }

        Ok(EtlIter { heap, files: &mut self.files })
    }
}

/// Type alias for the items stored in the heap of [`EtlIter`].
///
/// Each item in the heap is a tuple containing:
/// - A `Reverse` tuple of a key-value pair (`Vec<u8>, Vec<u8>`), used to maintain the heap in
///   ascending order of keys.
/// - An index (`usize`) representing the source file from which the key-value pair was read.
type HeapItem = (Reverse<(Vec<u8>, Vec<u8>)>, usize);

/// `EtlIter` is an iterator for traversing through sorted key-value pairs in a collection of ETL
/// files. These files are created using the [`Collector`] and contain data where keys are encoded
/// and values are compressed.
///
/// This iterator returns each key-value pair in ascending order based on the key.
/// It is particularly designed to efficiently handle large datasets by employing a binary heap for
/// managing the iteration order.
#[derive(Debug)]
pub struct EtlIter<'a> {
    /// Heap managing the next items to be iterated.
    heap: BinaryHeap<HeapItem>,
    /// Reference to the vector of ETL files being iterated over.
    files: &'a mut Vec<EtlFile>,
}

impl EtlIter<'_> {
    /// Peeks into the next element
    pub fn peek(&self) -> Option<&(Vec<u8>, Vec<u8>)> {
        self.heap.peek().map(|(Reverse(entry), _)| entry)
    }
}

impl Iterator for EtlIter<'_> {
    type Item = std::io::Result<(Vec<u8>, Vec<u8>)>;

    fn next(&mut self) -> Option<Self::Item> {
        // Replacing the root needs only one sift-down. Popping and then pushing
        // reorders the heap twice for every record of a multi-run merge.
        let mut head = self.heap.peek_mut()?;
        let id = head.1;
        match self.files[id].read_next() {
            Ok(Some(next)) => {
                let (Reverse(entry), _) = std::mem::replace(&mut *head, (Reverse(next), id));
                Some(Ok(entry))
            }
            Ok(None) => {
                let (Reverse(entry), _) = PeekMut::pop(head);
                Some(Ok(entry))
            }
            Err(error) => {
                // Preserve the existing error behavior: this run is removed and
                // its prefetched entry is not returned after a failed read.
                PeekMut::pop(head);
                Some(Err(error))
            }
        }
    }
}

/// A sorted ETL run, either spilled to a temporary file or retained in memory.
#[derive(Debug)]
enum EtlFile {
    Disk { file: BufReader<NamedTempFile>, len: usize },
    Memory(std::vec::IntoIter<(Vec<u8>, Vec<u8>)>),
}

impl EtlFile {
    /// Create a new file with the given data (which should be pre-sorted) at the given path.
    ///
    /// The file will be a temporary file.
    pub(crate) fn new<K, V>(
        dir: &Path,
        buffer: &[(K, V)],
        read_capacity: usize,
    ) -> std::io::Result<Self>
    where
        Self: Sized,
        K: AsRef<[u8]>,
        V: AsRef<[u8]>,
    {
        let file = NamedTempFile::new_in(dir)?;
        let mut w = BufWriter::with_capacity(FILE_WRITE_BUFFER_SIZE, file);
        Self::write_entries(&mut w, buffer)?;

        let mut file = BufReader::with_capacity(read_capacity, w.into_inner()?);
        file.seek(SeekFrom::Start(0))?;
        let len = buffer.len();
        Ok(Self::Disk { file, len })
    }

    /// Serialize entries without changing the spill file format.
    fn write_entries<K, V>(writer: &mut impl Write, entries: &[(K, V)]) -> io::Result<()>
    where
        K: AsRef<[u8]>,
        V: AsRef<[u8]>,
    {
        for (key, value) in entries {
            let key = key.as_ref();
            let value = value.as_ref();
            writer.write_all(&key.len().to_be_bytes())?;
            writer.write_all(&value.len().to_be_bytes())?;
            writer.write_all(key)?;
            writer.write_all(value)?;
        }
        Ok(())
    }

    /// Read the next entry in the file.
    ///
    /// Can return error if it reaches EOF before filling the internal buffers.
    pub(crate) fn read_next(&mut self) -> std::io::Result<Option<(Vec<u8>, Vec<u8>)>> {
        let (file, len) = match self {
            Self::Memory(entries) => return Ok(entries.next()),
            Self::Disk { file, len } => (file, len),
        };
        if *len == 0 {
            return Ok(None)
        }

        let entry = Self::read_entry(file)?;
        *len -= 1;
        Ok(Some(entry))
    }

    /// Decode a record using the same reader for headers and payload, including short reads.
    fn read_entry(file: &mut impl Read) -> io::Result<(Vec<u8>, Vec<u8>)> {
        let mut lengths = [0; 2 * KV_LEN];
        file.read_exact(&mut lengths)?;
        let (key_length, value_length) = lengths.split_at(KV_LEN);

        let key_length = usize::from_be_bytes(key_length.try_into().unwrap());
        let value_length = usize::from_be_bytes(value_length.try_into().unwrap());
        let mut key = vec![0; key_length];
        let mut value = vec![0; value_length];

        file.read_exact(&mut key)?;
        file.read_exact(&mut value)?;

        Ok((key, value))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloy_primitives::{TxHash, TxNumber};

    /// The previous merge algorithm is retained only as an equivalence oracle.
    fn next_pop_push(iter: &mut EtlIter<'_>) -> Option<io::Result<(Vec<u8>, Vec<u8>)>> {
        let (Reverse(entry), id) = iter.heap.pop()?;
        match iter.files[id].read_next() {
            Ok(Some(next)) => {
                iter.heap.push((Reverse(next), id));
                Some(Ok(entry))
            }
            Ok(None) => Some(Ok(entry)),
            error => error.transpose(),
        }
    }

    fn merge_fixture(run_count: usize, run_len: usize, disk: bool) -> Collector<TxHash, TxNumber> {
        merge_fixture_with_buffers(run_count, run_len, disk, false)
    }

    fn merge_fixture_with_buffers(
        run_count: usize,
        run_len: usize,
        disk: bool,
        large_buffers: bool,
    ) -> Collector<TxHash, TxNumber> {
        let mut collector = Collector::new(usize::MAX, None);
        for run in 0..run_count {
            let mut entries = (0..run_len)
                .map(|index| {
                    // Duplicate keys, duplicate values, and identical records in
                    // different runs exercise all components of HeapItem ordering.
                    let key = ((index / 3) as u64).to_be_bytes().to_vec();
                    let value = ((index + run) % 5).to_be_bytes().to_vec();
                    (key, value)
                })
                .collect::<Vec<_>>();
            entries.sort_unstable();
            let file = if disk {
                let read_capacity = if large_buffers && run < LARGE_READ_BUFFER_RUNS {
                    FILE_READ_BUFFER_SIZE
                } else {
                    DEFAULT_READ_BUFFER_SIZE
                };
                EtlFile::new(collector.dir().unwrap().path(), &entries, read_capacity).unwrap()
            } else {
                EtlFile::Memory(entries.into_iter())
            };
            collector.files.push(file);
        }
        collector
    }

    #[test]
    fn root_replacement_matches_pop_push_merge() {
        for disk in [false, true] {
            for (runs, len) in [(0, 0), (1, 0), (1, 200), (17, 200)] {
                let mut previous = merge_fixture(runs, len, disk);
                let mut optimized = merge_fixture(runs, len, disk);
                let mut previous = previous.iter().unwrap();
                let mut optimized = optimized.iter().unwrap();
                let mut last = None;
                loop {
                    assert_eq!(previous.peek(), optimized.peek());
                    let expected = next_pop_push(&mut previous).transpose().unwrap();
                    let actual = optimized.next().transpose().unwrap();
                    assert_eq!(actual, expected);
                    let Some(actual) = actual else { break };
                    if let Some(last) = &last {
                        assert!(last <= &actual);
                    }
                    last = Some(actual);
                }
            }
        }
    }

    #[test]
    fn root_replacement_preserves_truncated_run_error() {
        let merge = |optimized| {
            let mut collector = merge_fixture(2, 2, true);
            if let EtlFile::Disk { file, .. } = &mut collector.files[0] {
                // Leave exactly one complete record. The iterator prefetches it,
                // then encounters EOF while trying to advance the same run.
                file.get_mut().as_file_mut().set_len((2 * KV_LEN + 16) as u64).unwrap();
            }
            let mut iter = collector.iter().unwrap();
            let mut result = Vec::new();
            loop {
                let next = if optimized { iter.next() } else { next_pop_push(&mut iter) };
                let Some(next) = next else { break };
                result.push(next.map_err(|error| error.kind()));
            }
            result
        };
        let expected = merge(false);
        assert!(expected.iter().any(|entry| matches!(entry, Err(io::ErrorKind::UnexpectedEof))));
        assert_eq!(merge(true), expected);
    }

    #[test]
    #[ignore = "microbenchmark; run with --ignored --nocapture"]
    fn benchmark_etl_merge_root_replacement() {
        use std::{hint::black_box, time::Instant};
        for disk in [false, true] {
            for runs in [1, 16, 64] {
                let run_len = 10_000;
                let mut previous = merge_fixture(runs, run_len, disk);
                let mut optimized = merge_fixture(runs, run_len, disk);
                let mut previous = previous.iter().unwrap();
                let mut optimized = optimized.iter().unwrap();
                let start = Instant::now();
                let mut previous_count = 0;
                while let Some(entry) = next_pop_push(&mut previous) {
                    black_box(entry.unwrap());
                    previous_count += 1;
                }
                let previous_elapsed = start.elapsed();
                let start = Instant::now();
                let mut optimized_count = 0;
                for entry in &mut optimized {
                    black_box(entry.unwrap());
                    optimized_count += 1;
                }
                let optimized_elapsed = start.elapsed();
                assert_eq!(previous_count, runs * run_len);
                assert_eq!(optimized_count, previous_count);
                println!(
                    "etl_merge disk={disk} runs={runs} entries={previous_count} previous_us={} optimized_us={}",
                    previous_elapsed.as_micros(), optimized_elapsed.as_micros()
                );
            }
        }
    }

    #[test]
    fn small_collector_never_creates_temporary_files() {
        let dir = TempDir::new().unwrap();
        let mut collector =
            Collector::<TxHash, TxNumber>::new(1024 * 1024, Some(dir.path().into()));
        let mut expected = Vec::new();
        for id in (0..100u64).rev() {
            let key = TxHash::with_last_byte(id as u8);
            collector.insert(key, id).unwrap();
            expected.push((key.encode().to_vec(), id.compress()));
        }
        expected.sort_unstable();
        assert_eq!(collector.len(), 100);
        assert!(!collector.is_empty());
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 0);
        assert_eq!(collector.iter().unwrap().collect::<io::Result<Vec<_>>>().unwrap(), expected);
        assert!(collector.dir.is_none());
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 0);
        // len() counts inserted items, as for a disk-backed collector.
        assert_eq!(collector.len(), 100);
        assert!(!collector.is_empty());
        assert!(collector.iter().unwrap().next().is_none());
        collector.clear();
        assert_eq!(collector.len(), 0);
        assert!(collector.is_empty());
        assert!(collector.files.is_empty());
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 0);
    }

    /// Two disk runs followed by an unspilled tail, with duplicate keys in all runs.
    fn mixed_tail_fixture() -> Collector<TxHash, TxNumber> {
        let mut collector = Collector::new(4096, None);
        for run in 0..3 {
            for id in (0..40u64).rev() {
                collector.insert(TxHash::repeat_byte((id % 7) as u8), id + run * 40).unwrap();
            }
            if run < 2 {
                collector.flush().unwrap();
            }
        }
        collector
    }

    fn spill_bytes(collector: &Collector<TxHash, TxNumber>) -> u64 {
        collector
            .files
            .iter()
            .map(|run| match run {
                EtlFile::Disk { file, .. } => file.get_ref().as_file().metadata().unwrap().len(),
                EtlFile::Memory(_) => 0,
            })
            .sum()
    }

    #[test]
    fn mixed_memory_tail_matches_disk_merge_without_an_extra_spill() {
        let mut disk = mixed_tail_fixture();
        let mut mixed = mixed_tail_fixture();
        let before = spill_bytes(&mixed);
        disk.flush().unwrap();
        let expected = disk.iter().unwrap().collect::<io::Result<Vec<_>>>().unwrap();
        let actual = mixed.iter().unwrap().collect::<io::Result<Vec<_>>>().unwrap();
        assert_eq!(actual, expected);
        assert_eq!(actual.len(), 120);
        assert_eq!(mixed.len(), 120);
        assert_eq!(spill_bytes(&mixed), before);
        assert!(spill_bytes(&disk) > before);
        assert_eq!(mixed.files.len(), 3);
        assert!(matches!(mixed.files.last(), Some(EtlFile::Memory(_))));
        assert!(mixed.iter().unwrap().next().is_none());
        mixed.clear();
        assert!(mixed.files.is_empty());
    }

    #[test]
    fn mixed_memory_tail_is_spilled_before_inserting_after_partial_iteration() {
        let resume = |force_disk| {
            let mut collector = mixed_tail_fixture();
            if force_disk {
                collector.flush().unwrap();
            }
            {
                let mut iter = collector.iter().unwrap();
                for _ in 0..5 {
                    iter.next().unwrap().unwrap();
                }
            }
            // Both paths must preserve the same per-run look-ahead/drop semantics.
            for id in 120..170 {
                collector.insert(TxHash::repeat_byte((id % 7) as u8), id).unwrap();
                assert!(collector.files.iter().all(|run| matches!(run, EtlFile::Disk { .. })));
                assert!(collector.buffer_size_bytes <= collector.buffer_capacity_bytes);
            }
            collector.iter().unwrap().collect::<io::Result<Vec<_>>>().unwrap()
        };
        assert_eq!(resume(false), resume(true));
    }

    #[test]
    fn failed_mixed_memory_spill_keeps_the_tail_and_insert_count() {
        let mut collector = mixed_tail_fixture();
        {
            let mut iter = collector.iter().unwrap();
            iter.next().unwrap().unwrap();
        }
        let before = match collector.files.last().unwrap() {
            EtlFile::Memory(entries) => entries.as_slice().to_vec(),
            _ => panic!("tail must remain in memory"),
        };
        let original = collector.dir.as_ref().unwrap().path().to_path_buf();
        let moved_parent = TempDir::new().unwrap();
        let moved = moved_parent.path().join("unavailable");
        std::fs::rename(&original, &moved).unwrap();
        let result = collector.insert(TxHash::repeat_byte(99), 999);
        std::fs::rename(&moved, &original).unwrap();
        assert!(result.is_err());
        let after = match collector.files.last().unwrap() {
            EtlFile::Memory(entries) => entries.as_slice(),
            _ => panic!("failed spill must retain its entries"),
        };
        assert_eq!(after, before);
        assert_eq!(collector.len(), 120);
        assert_eq!(collector.buffer_size_bytes, 0);
    }

    #[test]
    fn mixed_memory_tail_has_a_separate_small_payload_limit() {
        for (key_len, memory) in
            [(MAX_MERGE_MEMORY_RUN_BYTES - 8, true), (MAX_MERGE_MEMORY_RUN_BYTES + 1, false)]
        {
            let mut collector =
                Collector::<Vec<u8>, TxNumber>::new(MAX_MERGE_MEMORY_RUN_BYTES * 2, None);
            collector.insert(vec![0], 1).unwrap();
            collector.flush().unwrap();
            collector.insert(vec![1; key_len], 2).unwrap();
            assert!(collector.buffer_size_bytes < collector.buffer_capacity_bytes);
            let entries = collector.iter().unwrap().collect::<io::Result<Vec<_>>>().unwrap();
            assert_eq!(entries.len(), 2);
            assert_eq!(matches!(collector.files.last(), Some(EtlFile::Memory(_))), memory);
        }
    }

    #[test]
    fn mixed_memory_tail_preserves_disk_read_errors() {
        let merge = |force_disk| {
            let mut collector = mixed_tail_fixture();
            if let EtlFile::Disk { file, .. } = &mut collector.files[0] {
                // A partial length header must still produce UnexpectedEof.
                file.get_mut().as_file_mut().set_len(1).unwrap();
            }
            if force_disk {
                collector.flush().unwrap();
            }
            collector.iter().unwrap_err().kind()
        };
        assert_eq!(merge(false), io::ErrorKind::UnexpectedEof);
        assert_eq!(merge(false), merge(true));
    }

    #[test]
    #[ignore = "real spill-file tail benchmark; run with --ignored --nocapture"]
    fn benchmark_etl_mixed_memory_tail() {
        use std::{hint::black_box, time::Instant};
        for tail_len in [10_000u64, 100_000] {
            let measure = |force_disk| {
                let mut collector = Collector::<TxHash, TxNumber>::new(16 * 1024 * 1024, None);
                for run in 0..3 {
                    let len = if run < 2 { 100_000 } else { tail_len };
                    for id in (0..len).rev() {
                        collector.insert(TxHash::repeat_byte((id % 251) as u8), id).unwrap();
                    }
                    if run < 2 {
                        collector.flush().unwrap();
                    }
                }
                let bytes_before = spill_bytes(&collector);
                let start = Instant::now();
                if force_disk {
                    collector.flush().unwrap();
                }
                let mut count = 0;
                for entry in collector.iter().unwrap() {
                    black_box(entry.unwrap());
                    count += 1;
                }
                let elapsed = start.elapsed();
                assert_eq!(count, 200_000 + tail_len);
                (elapsed, spill_bytes(&collector) - bytes_before)
            };
            let (disk_time, disk_bytes) = measure(true);
            let (mixed_time, mixed_bytes) = measure(false);
            assert_eq!(mixed_bytes, 0);
            assert!(disk_bytes > 0);
            println!(
                "etl_tail entries={tail_len} disk_us={} mixed_us={} extra_spill_bytes_before={disk_bytes} extra_spill_bytes_after={mixed_bytes}",
                disk_time.as_micros(), mixed_time.as_micros()
            );
        }
    }

    #[test]
    fn exhausted_memory_run_is_reused_without_spilling() {
        let dir = TempDir::new().unwrap();
        let mut collector = Collector::<TxHash, TxNumber>::new(128, Some(dir.path().into()));
        for id in 1..=3u64 {
            collector.insert(TxHash::with_last_byte(id as u8), id).unwrap();
            let entries = collector.iter().unwrap().collect::<io::Result<Vec<_>>>().unwrap();
            assert_eq!(
                entries,
                vec![(TxHash::with_last_byte(id as u8).encode().to_vec(), id.compress())]
            );
            assert_eq!(collector.len(), id as usize);
            assert!(collector.dir.is_none());
            assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 0);
        }
    }

    #[test]
    fn inserting_after_partial_memory_iteration_spills_before_refilling() {
        let dir = TempDir::new().unwrap();
        let capacity = 2048;
        let mut collector = Collector::<TxHash, TxNumber>::new(capacity, Some(dir.path().into()));
        for id in (1..=50u64).rev() {
            collector.insert(TxHash::with_last_byte(id as u8), id).unwrap();
        }
        {
            let mut iter = collector.iter().unwrap();
            iter.next().unwrap().unwrap();
        }
        assert!(matches!(collector.files.first(), Some(EtlFile::Memory(_))));
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 0);
        for id in 51..=150u64 {
            collector.insert(TxHash::with_last_byte(id as u8), id).unwrap();
            assert!(collector.files.iter().all(|run| matches!(run, EtlFile::Disk { .. })));
            assert!(collector.buffer_size_bytes <= capacity);
        }
        assert!(std::fs::read_dir(dir.path()).unwrap().count() > 0);
        let actual = collector.iter().unwrap().collect::<io::Result<Vec<_>>>().unwrap();
        assert_eq!(actual.len(), 148); // one returned item and the existing prefetched item
        assert!(actual.windows(2).all(|pair| pair[0].0 <= pair[1].0));
        collector.clear();
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 0);
    }

    #[test]
    fn spilling_memory_remainder_preserves_duplicate_order() {
        let resume = |force_disk| {
            let mut collector = Collector::<TxHash, TxNumber>::new(1024 * 1024, None);
            for id in (0..100u64).rev() {
                collector.insert(TxHash::repeat_byte((id % 7) as u8), id).unwrap();
            }
            if force_disk {
                collector.flush().unwrap();
            }
            {
                let mut iter = collector.iter().unwrap();
                for _ in 0..3 {
                    iter.next().unwrap().unwrap();
                }
            }
            collector.insert(TxHash::repeat_byte(0), 1000).unwrap();
            collector.iter().unwrap().collect::<io::Result<Vec<_>>>().unwrap()
        };
        assert_eq!(resume(false), resume(true));
    }

    #[test]
    fn failed_memory_spill_preserves_remaining_entries() {
        // A regular file cannot be used as the temporary parent directory.
        let invalid_parent = NamedTempFile::new().unwrap();
        let mut collector =
            Collector::<TxHash, TxNumber>::new(1024 * 1024, Some(invalid_parent.path().into()));
        for id in 0..10u64 {
            collector.insert(TxHash::with_last_byte(id as u8), id).unwrap();
        }
        {
            let mut iter = collector.iter().unwrap();
            iter.next().unwrap().unwrap();
        }
        let before = match collector.files.first().unwrap() {
            EtlFile::Memory(entries) => entries.as_slice().to_vec(),
            _ => panic!("small collector must retain a memory run"),
        };
        assert!(collector.insert(TxHash::repeat_byte(100), 100).is_err());
        let after = match collector.files.first().unwrap() {
            EtlFile::Memory(entries) => entries.as_slice(),
            _ => panic!("failed spill must keep the memory run"),
        };
        assert_eq!(after, before);
        assert_eq!(collector.len(), 10);
        assert_eq!(collector.buffer_size_bytes, 0);
    }

    #[test]
    fn memory_run_preserves_single_disk_run_duplicate_order() {
        let collect = |force_disk| {
            let mut collector = Collector::<TxHash, TxNumber>::new(1024 * 1024, None);
            for id in (0..1000u64).rev() {
                collector.insert(TxHash::repeat_byte((id % 7) as u8), id).unwrap();
            }
            if force_disk {
                collector.flush().unwrap();
            }
            collector.iter().unwrap().collect::<io::Result<Vec<_>>>().unwrap()
        };
        assert_eq!(collect(false), collect(true));
    }

    #[test]
    fn memory_run_matches_disk_run_after_partial_iteration_and_insert() {
        fn resume(force_disk: bool) -> Vec<(Vec<u8>, Vec<u8>)> {
            let mut collector = Collector::<TxHash, TxNumber>::new(1024 * 1024, None);
            for id in (1..=10u64).rev() {
                collector.insert(TxHash::with_last_byte(id as u8), id).unwrap();
            }
            if force_disk {
                collector.flush().unwrap();
            }
            {
                let mut iter = collector.iter().unwrap();
                assert_eq!(iter.peek().unwrap().0, TxHash::with_last_byte(1).encode());
                assert_eq!(iter.next().unwrap().unwrap().0, TxHash::with_last_byte(1).encode());
            }
            // Preserve the existing look-ahead/drop behavior of a single disk run.
            collector.insert(TxHash::with_last_byte(0), 100).unwrap();
            collector.insert(TxHash::with_last_byte(11), 101).unwrap();
            assert_eq!(collector.len(), 12);
            let rest = collector.iter().unwrap().collect::<io::Result<Vec<_>>>().unwrap();
            collector.clear();
            assert!(collector.is_empty());
            rest
        }
        let memory = resume(false);
        let disk = resume(true);
        assert_eq!(memory, disk);
        assert_eq!(memory.len(), 10);
    }

    #[test]
    fn spill_roundtrip_crosses_write_and_read_buffer_boundaries() {
        let dir = TempDir::new().unwrap();
        let entries: Vec<_> = [
            0,
            1,
            8191,
            8192,
            8193,
            FILE_READ_BUFFER_SIZE - 1,
            FILE_READ_BUFFER_SIZE,
            FILE_READ_BUFFER_SIZE + 1,
            FILE_WRITE_BUFFER_SIZE - 1,
            FILE_WRITE_BUFFER_SIZE,
            FILE_WRITE_BUFFER_SIZE + 1,
        ]
        .into_iter()
        .enumerate()
        .map(|(index, len)| (index.to_be_bytes().to_vec(), vec![index as u8; len]))
        .collect();
        let mut file = EtlFile::new(dir.path(), &entries, FILE_READ_BUFFER_SIZE).unwrap();
        for expected in entries {
            assert_eq!(file.read_next().unwrap(), Some(expected));
        }
        assert!(file.read_next().unwrap().is_none());
    }

    #[test]
    fn disk_spill_keeps_the_encoded_buffer_allocation_for_the_next_run() {
        let record_size = TxHash::ZERO.encode().len() + 1u64.compress().len();
        let mut collector = Collector::<TxHash, TxNumber>::new(record_size * 31, None);
        for id in 1..=25 {
            collector.insert(TxHash::with_last_byte(id), 1).unwrap();
        }
        let allocation = collector.buffer.as_ptr();
        for id in 26..=32 {
            collector.insert(TxHash::with_last_byte(id), 1).unwrap();
        }
        assert_eq!(collector.files.len(), 1);
        assert!(collector.buffer.is_empty());
        assert_eq!(collector.buffer.as_ptr(), allocation);

        collector.insert(TxHash::with_last_byte(0), 99).unwrap();
        let actual = collector.iter().unwrap().collect::<io::Result<Vec<_>>>().unwrap();
        let expected = std::iter::once((0, 99u64))
            .chain((1..=32).map(|id| (id, 1)))
            .map(|(key, value)| (TxHash::with_last_byte(key).encode().to_vec(), value.compress()))
            .collect::<Vec<_>>();
        assert_eq!(actual, expected);
    }

    #[test]
    fn merge_preserves_duplicate_keys_and_values() {
        let mut collector = Collector::<TxHash, TxNumber>::new(128, None);
        let mut expected = Vec::new();
        for id in (0..1000u64).rev() {
            let key = TxHash::repeat_byte((id % 7) as u8);
            collector.insert(key, id).unwrap();
            expected.push((key.encode().to_vec(), id.compress()));
        }
        assert!(collector.files.len() > 1);
        let actual = collector.iter().unwrap().collect::<io::Result<Vec<_>>>().unwrap();
        assert!(actual.windows(2).all(|pair| pair[0].0 <= pair[1].0));
        let mut actual_multiset = actual;
        actual_multiset.sort_unstable();
        expected.sort_unstable();
        assert_eq!(actual_multiset, expected);
    }

    #[test]
    fn larger_read_buffers_are_bounded_across_many_spills() {
        let mut collector = Collector::<TxHash, TxNumber>::new(0, None);
        for id in 0..LARGE_READ_BUFFER_RUNS + 3 {
            collector.insert(TxHash::with_last_byte(id as u8), id as u64).unwrap();
        }
        let capacities: Vec<_> = collector
            .files
            .iter()
            .map(|run| match run {
                EtlFile::Disk { file, .. } => file.capacity(),
                EtlFile::Memory(_) => panic!("zero capacity must spill"),
            })
            .collect();
        assert!(capacities[..LARGE_READ_BUFFER_RUNS].iter().all(|&n| n == FILE_READ_BUFFER_SIZE));
        assert!(capacities[LARGE_READ_BUFFER_RUNS..]
            .iter()
            .all(|&n| n == DEFAULT_READ_BUFFER_SIZE));
        let extra = capacities.iter().sum::<usize>() - capacities.len() * DEFAULT_READ_BUFFER_SIZE;
        assert_eq!(extra, 3_670_016); // 64 * (64 - 8) KiB
        assert_eq!(
            collector.iter().unwrap().collect::<io::Result<Vec<_>>>().unwrap().len(),
            LARGE_READ_BUFFER_RUNS + 3
        );
    }

    struct CountingReader {
        bytes: io::Cursor<Vec<u8>>,
        calls: usize,
    }

    impl Read for CountingReader {
        fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
            self.calls += 1;
            self.bytes.read(buffer)
        }
    }

    #[test]
    fn sequential_spill_reads_use_fewer_underlying_reads() {
        let entries = vec![(vec![1u8; 32], vec![2u8; 48]); 100_000];
        let mut bytes = Vec::new();
        EtlFile::write_entries(&mut bytes, &entries).unwrap();
        let read_all = |capacity| {
            let mut reader = BufReader::with_capacity(
                capacity,
                CountingReader { bytes: io::Cursor::new(bytes.clone()), calls: 0 },
            );
            for entry in &entries {
                assert_eq!(EtlFile::read_entry(&mut reader).unwrap(), *entry);
            }
            reader.into_inner().calls
        };
        let before = read_all(DEFAULT_READ_BUFFER_SIZE);
        let after = read_all(FILE_READ_BUFFER_SIZE);
        assert!(after * 7 < before, "small sequential records should need far fewer reads");
        println!(
            "spill_read bytes={} read_calls_before={before} read_calls_after={after}",
            bytes.len()
        );
    }

    #[test]
    fn enlarged_reader_preserves_merge_and_truncated_file_errors() {
        let collect = |large| {
            let mut collector = merge_fixture_with_buffers(65, 350, true, large);
            collector.iter().unwrap().collect::<io::Result<Vec<_>>>().unwrap()
        };
        assert_eq!(collect(false), collect(true));
        let errors = |large| {
            let mut collector = merge_fixture_with_buffers(2, 2, true, large);
            if let EtlFile::Disk { file, .. } = &mut collector.files[0] {
                file.get_mut().as_file_mut().set_len((2 * KV_LEN + 16) as u64).unwrap();
            }
            collector
                .iter()
                .unwrap()
                .map(|result| result.map_err(|error| error.kind()))
                .collect::<Vec<_>>()
        };
        let baseline = errors(false);
        assert!(baseline.iter().any(|entry| matches!(entry, Err(io::ErrorKind::UnexpectedEof))));
        assert_eq!(errors(true), baseline);
    }

    #[test]
    #[ignore = "real spill-file merge microbenchmark; run with --ignored --nocapture"]
    fn benchmark_bounded_etl_read_buffers() {
        use std::{hint::black_box, time::Instant};
        for runs in [1, 16, 65] {
            let mut previous = merge_fixture_with_buffers(runs, 20_000, true, false);
            let mut enlarged = merge_fixture_with_buffers(runs, 20_000, true, true);
            let measure = |collector: &mut Collector<TxHash, TxNumber>| {
                let start = Instant::now();
                let mut count = 0;
                for entry in collector.iter().unwrap() {
                    black_box(entry.unwrap());
                    count += 1;
                }
                assert_eq!(count, runs * 20_000);
                start.elapsed()
            };
            let before = measure(&mut previous);
            let after = measure(&mut enlarged);
            println!(
                "etl_read_buffers runs={runs} entries={} previous={before:?} enlarged={after:?}",
                runs * 20_000
            );
        }
    }

    #[derive(Debug, Default)]
    struct CountingWriter {
        bytes: Vec<u8>,
        calls: usize,
    }

    impl Write for CountingWriter {
        fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
            self.calls += 1;
            self.bytes.extend_from_slice(bytes);
            Ok(bytes.len())
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    #[test]
    fn sequential_spill_uses_fewer_underlying_writes() {
        let entries = vec![(vec![1u8; 32], vec![2u8; 48]); 100_000];
        let serialize = |capacity| {
            let mut writer = BufWriter::with_capacity(capacity, CountingWriter::default());
            EtlFile::write_entries(&mut writer, &entries).unwrap();
            writer.into_inner().unwrap()
        };
        let before = serialize(8192);
        let after = serialize(FILE_WRITE_BUFFER_SIZE);
        assert_eq!(before.bytes, after.bytes, "spill encoding must remain byte-identical");
        assert!(after.calls * 16 < before.calls);
        println!(
            "spill_bytes={} buffer_before=8192 writes_before={} buffer_after={} writes_after={}",
            before.bytes.len(),
            before.calls,
            FILE_WRITE_BUFFER_SIZE,
            after.calls
        );
    }

    #[test]
    fn etl_hashes() {
        let mut entries: Vec<_> =
            (0..10_000).map(|id| (TxHash::random(), id as TxNumber)).collect();

        let mut collector = Collector::new(1024, None);
        assert!(collector.dir.is_none());

        for (k, v) in entries.clone() {
            collector.insert(k, v).unwrap();
        }
        entries.sort_unstable_by_key(|entry| entry.0);

        for (id, entry) in collector.iter().unwrap().enumerate() {
            let expected = entries[id];
            assert_eq!(
                entry.unwrap(),
                (expected.0.encode().to_vec(), expected.1.compress().clone())
            );
        }

        let temp_dir_path = collector.dir.as_ref().unwrap().path().to_path_buf();

        collector.clear();
        assert!(collector.dir.is_none());
        assert!(collector.files.is_empty());
        assert_eq!(collector.buffer_size_bytes, 0);
        assert!(collector.buffer.is_empty());
        assert_eq!(collector.len, 0);
        assert!(collector.is_empty());
        assert!(!temp_dir_path.exists());
    }

    #[test]
    fn empty_collector_iter_and_peek_create_no_files() {
        let dir = TempDir::new().unwrap();
        let mut collector = Collector::<TxHash, TxNumber>::new(1024, Some(dir.path().into()));
        assert!(collector.is_empty());
        assert_eq!(collector.len(), 0);
        {
            let mut iter = collector.iter().unwrap();
            assert!(iter.peek().is_none());
            assert!(iter.next().is_none());
        }
        assert!(collector.dir.is_none());
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 0);
    }

    #[test]
    fn exact_capacity_boundary_stays_in_memory_and_next_byte_spills() {
        let dir = TempDir::new().unwrap();
        // Encoded key is 32 bytes; compressed TxNumber(1) is 1 byte => 33 bytes total.
        let key1 = TxHash::with_last_byte(2);
        let key2 = TxHash::with_last_byte(1);
        let one_entry_bytes = key1.encode().len() + 1u64.compress().len();

        let mut at_limit =
            Collector::<TxHash, TxNumber>::new(one_entry_bytes, Some(dir.path().into()));
        at_limit.insert(key1, 1).unwrap();
        assert!(at_limit.files.is_empty());
        assert_eq!(at_limit.buffer_size_bytes, one_entry_bytes);
        let entries = at_limit.iter().unwrap().collect::<io::Result<Vec<_>>>().unwrap();
        assert_eq!(entries, vec![(key1.encode().to_vec(), 1u64.compress())]);
        assert!(at_limit.dir.is_none());
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 0);

        let mut over_limit =
            Collector::<TxHash, TxNumber>::new(one_entry_bytes, Some(dir.path().into()));
        over_limit.insert(key1, 1).unwrap();
        over_limit.insert(key2, 2).unwrap();
        // Second insert exceeds capacity and triggers an immediate spill.
        assert_eq!(over_limit.files.len(), 1);
        assert!(matches!(over_limit.files[0], EtlFile::Disk { .. }));
        let entries = over_limit.iter().unwrap().collect::<io::Result<Vec<_>>>().unwrap();
        assert_eq!(
            entries,
            vec![
                (key2.encode().to_vec(), 2u64.compress()),
                (key1.encode().to_vec(), 1u64.compress()),
            ]
        );
    }

    #[test]
    fn clear_and_reuse_collector_after_multi_file_spill() {
        let dir = TempDir::new().unwrap();
        let mut collector = Collector::<TxHash, TxNumber>::new(256, Some(dir.path().into()));
        for id in (0..200u64).rev() {
            collector.insert(TxHash::repeat_byte((id % 13) as u8), id).unwrap();
        }
        assert!(collector.files.len() > 2);
        let first_pass = collector.iter().unwrap().collect::<io::Result<Vec<_>>>().unwrap();
        assert_eq!(first_pass.len(), 200);
        assert!(first_pass.windows(2).all(|w| w[0].0 <= w[1].0));

        collector.clear();
        assert!(collector.is_empty());
        assert!(collector.dir.is_none());
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 0);

        // Reuse the cleared collector with a small in-memory batch.
        collector.insert(TxHash::with_last_byte(9), 9).unwrap();
        collector.insert(TxHash::with_last_byte(3), 3).unwrap();
        let second_pass = collector.iter().unwrap().collect::<io::Result<Vec<_>>>().unwrap();
        assert_eq!(
            second_pass,
            vec![
                (TxHash::with_last_byte(3).encode().to_vec(), 3u64.compress()),
                (TxHash::with_last_byte(9).encode().to_vec(), 9u64.compress()),
            ]
        );
        assert!(collector.dir.is_none());
    }
}
