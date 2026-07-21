//! A `FileVec` is a vector that is backed by a memory-mapped file. Other than that it tries to mimic a vector as closely as possible.
//! # OS differences
//! One big difference to an in-memory vector is that a memory mapping always needs a capacity, i.e., a size of the mapped memory region.
//!
//! On Unix-like systems, this size can (and often should) be much larger than the file size.
//! It is not implemented to change the capacity, once a mapping is established. Thus, the capacity has to be chosen large enough for future needs.
//!
//! On Windows systems, the mapping capacity must be equal to the file size. On these systems, the FileVec will thus reestablish the mapping every time the file size changes.
//! It still enforces a hard maximum capacity, for equivalence with the unix implementation.
//! # Safety
//! Using memory mapped files is unsafe for the primary reason, that changing the file wile the mapping is active is UB. Therefore, most constructors are marked as unsafe.
//! Nevertheless, the usage is safe if the files backing the `FileVec` are not tampered with.
//!
//! In the case of opening existing `FileVec`'s from disk, it is UB if the contents are not valid.
//! Therefore, it is usually not safe to use elements that store references or pointers, as these do not remain valid across program launches.

use memmap2::MmapMut;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::{
    cmp::Ordering,
    collections::BinaryHeap,
    fs::{File, OpenOptions},
    marker::PhantomData,
    ops::{Deref, DerefMut, Index, IndexMut, Range, RangeInclusive},
    path::{Path, PathBuf},
    slice,
    sync::RwLock,
    thread::{self, JoinHandle},
};
use tempfile::tempfile;

/// OS dependent implementations
#[cfg_attr(windows, path = "file_vec/windows.rs")]
#[cfg_attr(not(windows), path = "file_vec/linux.rs")]
mod os;

/// A vector backed by a memory mapped file
#[derive(Debug, Serialize, Deserialize)]
#[serde(from = "ShadowFileVec<T>")]
pub struct FileVec<T> {
    /// Memory Mapped File that backs the FileVec.
    #[serde(skip)]
    mmap: Option<MmapMut>,
    /// On Unix-like targets, the capacity of the mapping, on Windows targets, the maximum mapping size, in elements of type `T`. The FileVec can never grow beyond this capacity.
    capacity: usize,
    /// The current length of the underlying file in elements of type `T`. On Windows targets, equal to the size of the mapping.
    #[serde(skip)]
    len_of_file: usize,
    /// The number of elements in the FileVec.
    len: usize,
    /// The File backing the FileVec.
    #[serde(skip)]
    file: File,
    /// Path to the underlying file.
    path: Option<PathBuf>,
    /// Mark that we have values of type `T`. The elements are never dropped, as the file may outlive the FileVec.
    /// Storing types that need to be dropped is most likely an error.
    #[serde(skip)]
    _phantom: PhantomData<T>,
}

impl<T> FileVec<T> {
    /// If the file is too small, it is incremented by this amount of elements of type `T`.
    const INCREMENT: usize = 1024 * 1024;

    /// Creates a new `FileVec` for at most `capacity` elements of type `T`.
    /// If the file already exists, it is truncated. On Windows targets, the file will be made at least one size of `T` long. Use `open` to open a `FileVec` without truncating.
    /// # Safety
    /// It is UB, if the created file is changed while the `FileVec` is alive.
    /// # Panics
    /// Panics if file IO or memory mapping fails.
    pub unsafe fn new_named(path: &Path, capacity: usize) -> FileVec<T> {
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .truncate(true)
            .create(true)
            .open(path)
            .unwrap();

        unsafe { Self::from_file(file, capacity, 0, Some(path)) }
    }

    /// Creates a new anonymous `FileVec` for at most `capacity` elements of type `T`. The underlying file is created in the tmp-directory specified by
    /// `std::env::temp_dir()`. The file is deleted immediately and will be removed by the operating system when all file handles are gone.
    /// It is UB behaviour to change the temporary file's content while the `FileVec` is in use.
    /// However messing with anonymous temporary file is on the same level as messing with the internal program state using a debugger. Therefore, this function is not marked unsafe.
    /// # Panics
    /// Panics if file IO or memory mapping fails.
    pub fn new(capacity: usize) -> FileVec<T> {
        let file = tempfile().unwrap();

        unsafe { Self::from_file(file, capacity, 0, None) }
    }

    /// Creates a new `FileVec` from a given path that must resolve to a writable file, assuming that the file contains `len` elements of type `T`.
    /// If `len` is `None`, the length is calculated from the length of the file and the whole file must consist of valid entries of type `T`.
    /// If the file does not exist, it is created. The difference to `new_named` is, that `new_named` truncates existing files.
    /// On Windows targets, the file will be made at least one size of `T` long.
    /// # Safety
    /// It is UB, if the created file is changed while the `FileVec` is alive. It is UB if the file does not contain at least `len` elements of type `T`.
    /// # Panics
    /// Panics if file IO or memory mapping fails.
    pub unsafe fn open(path: &Path, capacity: usize, len: Option<usize>) -> FileVec<T> {
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .open(path)
            .unwrap_or_else(|e| panic!("Could not open file {path:?}: {e}"));

        let len = len.unwrap_or(file.metadata().unwrap().len() as usize / std::mem::size_of::<T>());

        unsafe { Self::from_file(file, capacity, len, Some(path)) }
    }

    /// Opens an existing file for reading, mapping exactly its current contents.
    ///
    /// Unlike [`open`](Self::open), the capacity is set to the file's element count rather than a
    /// caller-supplied maximum, so the memory mapping only reserves as much virtual address space
    /// as the file actually needs (plus [`from_file`](Self::from_file)'s small growth slack). This
    /// is the right constructor for read-only input files that never grow — reserving a large
    /// speculative capacity for them would waste address space for no benefit.
    /// # Safety
    /// It is UB if the file is changed while the `FileVec` is alive. The `FileVec` must not be
    /// grown beyond the file's current length.
    /// # Panics
    /// Panics if file IO or memory mapping fails.
    pub unsafe fn open_readonly(path: &Path) -> FileVec<T> {
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .open(path)
            .unwrap_or_else(|e| panic!("Could not open file {path:?}: {e}"));

        let len = file.metadata().unwrap().len() as usize / std::mem::size_of::<T>();

        unsafe { Self::from_file(file, len, len, Some(path)) }
    }

    /// Opens an existing `FileVec` or creates a new `FileVec` if the path does not exist.
    /// If the file already exists, the length of the `FileVec` is calculated from the length of the file and the whole file must consist of valid entries of type `T`.
    /// If the file does not exist, it is created. The difference to `new_named` is, that `new_named` truncates existing files.
    /// On Windows targets, the file will be made at least one size of `T` long.
    /// # Safety
    /// It is UB, if the created file is changed while the `FileVec` is alive. It is UB if a previously existing file is not entirely filled with elements of type `T`.
    /// # Panics
    /// Panics if file IO or memory mapping fails.
    pub unsafe fn open_or_create(path: &Path, capacity: usize) -> FileVec<T> {
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(path)
            .unwrap();

        let len = file.metadata().unwrap().len() as usize / std::mem::size_of::<T>();

        unsafe { Self::from_file(file, capacity, len, Some(path)) }
    }

    /// Sets the length of the `FileVec`. This grows the underlying file if necessary.
    /// # Safety
    /// It is usually ok to shorten a `FileVec` with this method, as type `T` should not require a drop anyway.
    /// It is ok to grow a `FileVec` if one of the following is true:
    /// - All new elements are written to, before they are first read, or
    /// - The all zero bitvector is a valid representation for type `T` *(not applicable on Windows targets)*
    /// # Panics
    /// Panics if `len` is larger than the `capacity`.
    pub unsafe fn set_len(&mut self, len: usize) {
        // make sure that there is enough room
        if len > self.len_of_file {
            self.reserve(len - self.len_of_file);
        }
        self.len = len;
    }

    /// Shrinks the file to the actual length of the vector.
    /// # Panics
    /// Panics if file IO fails.
    pub fn shrink_to_fit(&mut self) {
        self.resize_file(self.len);
    }

    /// Adds `value` to the end of `FileVec`
    /// # Panics
    /// Panics if the `FileVec` is already filled to `capacity`.
    pub fn push(&mut self, value: T) {
        if self.len_of_file == self.len {
            self.resize_file(self.len_of_file + Self::INCREMENT);
        }

        unsafe {
            *(self.mmap.as_mut().unwrap().as_mut_ptr() as *mut T).add(self.len) = value;
        }

        self.len += 1;
    }

    /// Removes value at specified `index` and left-shifts all higher indices.
    /// # Panics
    /// Panics if `index` is out of bounds.
    pub fn remove(&mut self, index: usize) -> T {
        let len = self.len;
        if index >= len {
            panic!("removal index (is {index}) should be < len (is {len})");
        }

        unsafe {
            // pointer to first element
            let ptr = self.mmap.as_mut().unwrap().as_mut_ptr() as *mut T;

            // take value at index without dropping
            let removed = std::ptr::read(ptr.add(index));

            // shift remaining elements left by one
            std::ptr::copy(ptr.add(index + 1), ptr.add(index), len - index - 1);

            // update length
            self.len -= 1;

            removed
        }
    }

    /// Removes value at specified `index` and swaps with the last entry.
    /// # Panics
    /// Panics if `index` is out of bounds.
    pub fn swap_remove(&mut self, index: usize) -> T {
        let len = self.len;
        if index >= len {
            panic!("swap removal index (is {index}) should be < len (is {len})");
        }

        unsafe {
            let ptr = self.mmap.as_mut().unwrap().as_mut_ptr() as *mut T;

            let removed = std::ptr::read(ptr.add(index));

            if index != self.len - 1 {
                let last = std::ptr::read(ptr.add(self.len - 1));
                std::ptr::write(ptr.add(index), last);
            }

            self.len -= 1;

            removed
        }
    }

    /// Inserts all elements from the given iterator.
    /// `FileVec` cannot implement `FromIter`, as we need to initialize the memory mapping.
    /// # Panics
    /// Panics if File IO fails or if the resulting total length is larger than the `capacity`.
    pub fn insert_from_iterator<I: IntoIterator<Item = T>>(&mut self, iter: I) {
        let iter = iter.into_iter();
        if let (_, Some(count)) = iter.size_hint() {
            self.reserve_exact(count);
        }

        for elem in iter {
            self.push(elem);
        }
    }

    /// Makes sure that `count` many elements can be added without needing to enlarge the file, without increasing the file size to more than exactly necessary.
    /// # Panics
    /// Panics if file IO fails or if the resulting total length is larger than the `capacity`.
    pub fn reserve_exact(&mut self, count: usize) {
        if self.len_of_file < self.len + count {
            self.resize_file(self.len + count);
        }
    }

    /// Makes sure that `count` many elements can be added without needing to enlarge the file.
    /// # Panics
    /// Panics if file IO fails or if the resulting total length is larger than the `capacity`.
    pub fn reserve(&mut self, count: usize) {
        if self.len_of_file < self.len + count {
            let missing = (self.len + count) - self.len_of_file;
            let additional = (missing / Self::INCREMENT + 1) * Self::INCREMENT;

            let new_len = self.len + additional;
            if new_len > self.capacity {
                // if we can't fit the entire multiples of INCREMENT, fill up to capacity, but at least as much as requested
                self.resize_file(new_len.max(self.capacity));
            } else {
                self.resize_file(new_len);
            }
        }
    }

    /// Swaps the contents of `self` with `other`. This only works if the `FileVec`s are either both named or both anonymous.
    /// If both `FileVec`s are named, the corresponding files are swapped as well.
    /// # Panics
    /// Panics if the `FileVec`s are of different kinds (one named, one anonymous) or if file IO fails.
    pub fn swap(&mut self, other: &mut FileVec<T>) {
        if self.path.is_some() ^ other.path.is_some() {
            panic!("It is not possible to swap the contents of an anonymous and a named FileVec.");
        }
        if let (Some(path1), Some(path2)) = (&self.path, &other.path) {
            println!("Swapping {path1:?} and {path2:?}.");
            let mut path_tmp = path2.clone();
            path_tmp.set_extension("tmp");
            std::fs::rename(path1, &path_tmp).unwrap();
            std::fs::rename(path2, path1).unwrap();
            std::fs::rename(&path_tmp, path2).unwrap();
        }
        std::mem::swap(self, other);
        // Filenames should not be swapped. So swap back.
        std::mem::swap(&mut self.path, &mut other.path)
    }

    /// Converts to a `ParallelFileVec`. `ParallelFileVec` can only be used on Unix-like targets.
    pub fn into_parallel_file_vec(self) -> ParallelFileVec<T> {
        ParallelFileVec {
            inner: RwLock::new(self),
        }
    }

    /// Deletes the FileVec. This also removes the file backing the FileVec.
    /// # Panics
    /// Panics if file IO fails.
    pub fn delete(self) {
        let FileVec {
            mmap, file, path, ..
        } = self;
        std::mem::drop(mmap);
        std::mem::drop(file);
        if let Some(path) = path {
            std::fs::remove_file(path).unwrap();
        }
    }

    /// Returns the number of elements in this `FileVec`.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` if the `FileVec` is empty, otherwise `false`
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Returns the maximal capacity of the mapping in this `FileVec` in elements of type `T`.
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Returns the number of elements the underlying file can currently hold.
    pub fn len_of_file(&self) -> usize {
        self.len_of_file
    }

    /// Returns the path of the underlying file if available.
    pub fn get_path(&self) -> Option<&Path> {
        self.path.as_deref()
    }
}

impl<T: Ord + Copy> FileVec<T> {
    /// Sorts the `FileVec`. This function will create a temporary file for sorting.
    /// # Panics
    /// Panics if file IO or memory mapping fails.
    pub fn sort(&mut self) {
        let chunk_size = 16 * 1024 * 1024 * 1024 / std::mem::size_of::<T>();
        self.chunks_mut(chunk_size)
            .for_each(|chunk| chunk.sort_unstable());

        self.merge_chunks(chunk_size);
    }

    /// Implements a multi-way merge used by the `sort`.
    /// # Panics
    /// Panics if file IO or memory mapping fails.
    fn merge_chunks(&mut self, chunk_size: usize) {
        let mut target = unsafe {
            FileVec::new_named(
                &self.path.as_ref().unwrap().with_extension("sort"),
                self.capacity,
            )
        };
        target.reserve_exact(self.len);
        let mut heap: BinaryHeap<_> = self.chunks(chunk_size).map(MyChunk).collect();

        while let Some(next) = heap.pop() {
            let (first, remainder) = next.0.split_first().unwrap();
            target.push(*first);
            if !remainder.is_empty() {
                heap.push(MyChunk(remainder));
            }
        }

        self.swap(&mut target);
        target.delete();
    }
}

/// A wrapper for a slice used by `FileVec::merge_chunks`
struct MyChunk<'a, T>(&'a [T]);

impl<T: Ord> Eq for MyChunk<'_, T> {}

impl<T: Ord> PartialEq for MyChunk<'_, T> {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl<T: Ord> PartialOrd for MyChunk<'_, T> {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl<T: Ord> Ord for MyChunk<'_, T> {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        other.0.first().cmp(&self.0.first())
    }
}

impl<T: Ord + Copy + Send + Sync + 'static> FileVec<T> {
    /// Sorts the `FileVec` in parallel. This function will create a temporary file for sorting.
    /// # Panics
    /// Panics if file IO or memory mapping fails.
    pub fn parallel_sort(&mut self) {
        let chunk_size = 1024 * 1024 * 1024 / std::mem::size_of::<T>();
        self.chunks_mut(chunk_size)
            .for_each(|chunk| chunk.par_sort_unstable());

        self.merge_chunks(chunk_size);
    }
}

impl<T> Clone for FileVec<T>
where
    T: Clone,
{
    fn clone(&self) -> Self {
        let mut filevec = FileVec::new(self.capacity);
        filevec.extend_from_slice(self.as_ref());

        filevec
    }
}

impl<T> FileVec<T>
where
    T: Clone,
{
    /// Adds the elements from the given slice to the end of the `FileVec`.
    /// # Panics
    /// Panics if file IO fails or if the resulting total length is larger than the `capacity`.
    pub fn extend_from_slice(&mut self, other: &[T]) {
        self.reserve(other.len());
        let slice = unsafe {
            std::slice::from_raw_parts_mut(
                (self.mmap.as_mut().unwrap().as_mut_ptr() as *mut T).add(self.len),
                other.len(),
            )
        };
        slice.clone_from_slice(other);
        self.len += other.len();
    }

    /// Creates a new `FileVec` from a given path and a slice. The slice is copied into the file.
    /// The resulting `FileVec` has the capacity of exactly the length of the slice.
    /// # Safety
    /// It is UB if the constructed file is modified while the returned `FileVec` exists.
    /// # Panics
    /// Panics if file IO or memory mapping fails.
    pub unsafe fn from_slice(path: &Path, slice: &[T]) -> FileVec<T> {
        let file = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(true)
            .open(path)
            .unwrap();

        let mut file_vec = unsafe { Self::from_file(file, slice.len(), 0, Some(path)) };

        file_vec.reserve(slice.len());

        file_vec.extend_from_slice(slice);

        file_vec
    }
}

impl<T> AsRef<[T]> for FileVec<T> {
    fn as_ref(&self) -> &[T] {
        unsafe {
            std::slice::from_raw_parts(self.mmap.as_ref().unwrap().as_ptr() as *const T, self.len)
        }
    }
}

impl<T> AsMut<[T]> for FileVec<T> {
    fn as_mut(&mut self) -> &mut [T] {
        unsafe {
            std::slice::from_raw_parts_mut(self.mmap.as_ref().unwrap().as_ptr() as *mut T, self.len)
        }
    }
}

impl<T> Deref for FileVec<T> {
    type Target = [T];

    fn deref(&self) -> &Self::Target {
        self.as_ref()
    }
}

impl<T> DerefMut for FileVec<T> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.as_mut()
    }
}

impl<T> Index<usize> for FileVec<T> {
    type Output = T;

    fn index(&self, index: usize) -> &Self::Output {
        if index >= self.len {
            panic!("Attempt to access element after end of FileVec");
        }
        unsafe {
            (self.mmap.as_ref().unwrap().as_ptr() as *const T)
                .add(index)
                .as_ref()
                .unwrap()
        }
    }
}

impl<T> Index<Range<usize>> for FileVec<T> {
    type Output = [T];

    fn index(&self, index: Range<usize>) -> &Self::Output {
        if index.end > self.len {
            panic!("Attempt to access element after end of FileVec");
        }

        let ptr = unsafe { (self.mmap.as_ref().unwrap().as_ptr() as *const T).add(index.start) };

        unsafe { slice::from_raw_parts(ptr, index.len()) }
    }
}

impl<T> IndexMut<Range<usize>> for FileVec<T> {
    fn index_mut(&mut self, index: Range<usize>) -> &mut Self::Output {
        if index.end > self.len {
            panic!("Attempt to access element after end of FileVec");
        }

        let ptr = unsafe { (self.mmap.as_mut().unwrap().as_mut_ptr() as *mut T).add(index.start) };

        unsafe { slice::from_raw_parts_mut(ptr, index.len()) }
    }
}

impl<T> Index<RangeInclusive<usize>> for FileVec<T> {
    type Output = [T];

    fn index(&self, index: RangeInclusive<usize>) -> &Self::Output {
        if *index.end() >= self.len {
            panic!("Attempt to access element after end of FileVec");
        }

        let ptr = unsafe { (self.mmap.as_ref().unwrap().as_ptr() as *const T).add(*index.start()) };

        unsafe { slice::from_raw_parts(ptr, index.end() - index.start() + 1) }
    }
}

impl<const K: usize, T> From<FileVec<T>> for FileVec<[T; K]> {
    fn from(value: FileVec<T>) -> Self {
        if !value.len().is_multiple_of(K) {
            panic!(
                "Trying to convert a FileVec<T> to FileVec<[T;K]>, but length is not divisible by K."
            );
        }

        FileVec {
            mmap: value.mmap,
            capacity: value.capacity,
            len_of_file: value.len_of_file,
            len: value.len / K,
            file: value.file,
            path: value.path,
            _phantom: PhantomData,
        }
    }
}

impl<const K: usize, T> From<FileVec<[T; K]>> for FileVec<T> {
    fn from(value: FileVec<[T; K]>) -> Self {
        FileVec {
            mmap: value.mmap,
            capacity: value.capacity,
            len_of_file: value.len_of_file,
            len: value.len * K,
            file: value.file,
            path: value.path,
            _phantom: PhantomData,
        }
    }
}

/// The SortedBuilder wraps a FileVec. Whenever a chunk of data (1 GiB) is filled,
/// a thread is spawned to sort the chunk. At the end merge should be called to
/// merge all chunks to a sorted FileVec.
pub struct SortedBuilder<T> {
    /// Underlying filevec.
    filevec: FileVec<T>,
    /// `Joinhandle` for the background sorting thread.
    handle: Option<JoinHandle<()>>,
}

impl<T> SortedBuilder<T>
where
    T: Sync + Send + Ord + Clone + Copy + 'static,
{
    /// Pushes a new value.
    /// # Panics
    /// Panics if the `FileVec` is already filled to `capacity` or if the sorting thread panics.
    pub fn push(&mut self, value: T) {
        self.filevec.push(value);
        let len = self.filevec.len();
        let chunk_size = 16 * 1024 * 1024 * 1024 / std::mem::size_of::<T>();
        if len.is_multiple_of(chunk_size) {
            if let Some(handle) = self.handle.take() {
                handle.join().unwrap();
            }
            let start = len - chunk_size;
            let ptr = self.filevec[start..len].as_mut_ptr();
            let slice = unsafe { slice::from_raw_parts_mut::<'static, _>(ptr, len - start) };
            self.handle = Some(thread::spawn(|| slice.par_sort_unstable()));
        }
    }

    /// Does a merge for pre-sorted streaks.
    /// # Panics
    /// Panics if the sorting thread panics.
    pub fn merge(mut self) -> JoinHandle<FileVec<T>> {
        if let Some(handle) = self.handle.take() {
            handle.join().unwrap();
        }
        thread::spawn(|| {
            let chunk_size = 16 * 1024 * 1024 * 1024 / std::mem::size_of::<T>();
            let len = self.filevec.len();
            // sort last chunk
            if !len.is_multiple_of(chunk_size) {
                let start = (len / chunk_size) * chunk_size;
                self.filevec[start..len].par_sort_unstable();
            }

            self.filevec.merge_chunks(chunk_size);
            self.filevec
        })
    }
}

/// This structure allows to fill a `FileVec` concurrently, by the means of buffers.
///
/// Only usable on Unix-like targets.
pub struct ParallelFileVec<T> {
    /// Underlying FileVec.
    inner: RwLock<FileVec<T>>,
}

impl<T> ParallelFileVec<T> {
    /// Creates a new `ParallelFileVec` for at most `capacity` elements of `T`.
    /// See [`FileVec::new_named`] for safety and panics.
    #[allow(clippy::missing_safety_doc)]
    pub unsafe fn new_named(path: &Path, capacity: usize) -> ParallelFileVec<T> {
        unsafe {
            ParallelFileVec {
                inner: RwLock::new(FileVec::new_named(path, capacity)),
            }
        }
    }

    /// Open a `ParallelFileVec` for at most `capacity` elements of `T`.
    /// See [`FileVec::open`] for safety and panics.
    #[allow(clippy::missing_safety_doc)]
    pub unsafe fn open(path: &Path, capacity: usize) -> ParallelFileVec<T> {
        unsafe {
            ParallelFileVec {
                inner: RwLock::new(FileVec::open(path, capacity, None)),
            }
        }
    }

    /// Creates a new `ParallelFileVec` for at most `capacity` elements of `T`.
    /// See [`FileVec::new`] for safety and panics.
    pub fn new(capacity: usize) -> ParallelFileVec<T> {
        ParallelFileVec {
            inner: RwLock::new(FileVec::new(capacity)),
        }
    }

    /// Constructs a new writer.
    ///
    /// The Writer can only be written to on Unix-like targets.
    pub fn get_writer(&self) -> Writer<'_, T> {
        Writer {
            parent: self,
            buffer: std::ptr::null_mut(),
            len: 0,
            offset: 0,
        }
    }

    /// Return the underlying `FileVec`.
    /// # Panics
    /// Panics if the lock is poisoned.
    pub fn into_inner(self) -> FileVec<T> {
        self.inner.into_inner().unwrap()
    }
}

/// This Writer has a pointer to a subslice of a `FileVec`. This is used to fill a `FileVec` concurrently from multiple threads.
/// Whenever the subslice is completely filled, a new one is requested from the `FileVec`.
/// # Panics
/// On Windows targets, his would not work because of the remapping at file growth, and thus will always panic.
#[cfg_attr(windows, allow(dead_code))]
pub struct Writer<'a, T> {
    /// parent
    parent: &'a ParallelFileVec<T>,
    /// pointer to the buffer
    buffer: *mut T,
    /// remaining space in buffer
    len: usize,
    /// offset into the parent
    offset: usize,
}

// SAFETY: The buffer is unique
unsafe impl<T> Sync for Writer<'_, T> {}
unsafe impl<T> Send for Writer<'_, T> {}

/// This struct is a helper to deserialize a FileVec. It should not be constructed explicitly.
#[derive(Deserialize)]
struct ShadowFileVec<T> {
    /// capacity of the `FileVec`.
    capacity: usize,
    /// len of the `FileVec`.
    len: usize,
    /// path of the `FileVec`. The conversion to `FileVec` will panic if this is None or if the path does not exist.
    path: Option<PathBuf>,
    /// phantom
    #[serde(skip)]
    phantom: PhantomData<T>,
}

impl<T> From<ShadowFileVec<T>> for FileVec<T> {
    fn from(value: ShadowFileVec<T>) -> Self {
        let Some(path) = value.path else {
            panic!("Trying to deserialize a FileVec without a path");
        };

        unsafe { FileVec::open(&path, value.capacity, Some(value.len)) }
    }
}
