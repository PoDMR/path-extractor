use memmap2::MmapOptions;
use std::{fs::File, marker::PhantomData, path::Path};

use super::{FileVec, SortedBuilder, Writer};

impl<T> FileVec<T> {
    /// Creates a new `FileVec` from a given file handle assuming that the file contains `len` elements of type `T`.
    ///
    /// On Windows targets, the file will be made at least one size of `T` long.
    /// # Safety
    /// It is UB, if the created file is changed while the `FileVec` is alive. It is UB if the file does not contain at least `len` elements of type `T`.
    /// # Panics
    /// Panics if File IO or memory mapping fails.
    pub(super) unsafe fn from_file(
        file: File,
        capacity: usize,
        len: usize,
        path: Option<&Path>,
    ) -> FileVec<T> {
        // ensure that there is enough space, even if we enlarge in Self::INCREMENT steps.
        let capacity = capacity + Self::INCREMENT + 1;

        // file and mapping must not be size 0
        let size = len.max(1) * std::mem::size_of::<T>();
        file.set_len(size as u64).unwrap();

        let mmap = unsafe { Some(MmapOptions::new().len(size).map_mut(&file).unwrap()) };

        FileVec {
            mmap,
            capacity,
            len_of_file: len.max(1),
            len,
            file,
            path: path.map(|p| p.to_owned()),
            _phantom: PhantomData,
        }
    }

    /// Resizes the file to be able to hold exactly `len` elements of type `T`, both growing or truncating.
    ///
    /// On Windows targets, this will reestablish the memory mapping.
    /// If growing, the new contents are undefined.
    /// # Panics
    /// Panics if `len` is greater than the `capacity`
    pub(super) fn resize_file(&mut self, len: usize) {
        if self.capacity < len {
            panic!("Trying to enlarge FileVec beyond capacity.");
        }

        if len != self.len_of_file {
            std::mem::drop(std::mem::take(&mut self.mmap));
            let size = len * std::mem::size_of::<T>();
            self.file.set_len(size as u64).unwrap();
            self.mmap = unsafe { Some(MmapOptions::new().len(size).map_mut(&self.file).unwrap()) };
            self.len_of_file = len;
        }
    }

    /// Returns a builder that creates a sorted filevec.
    ///
    /// On Windows targets, the underlying file will be immediately resized to be able to hold `capacity` elements,
    /// because the remapping required for growing would invalidate the sorting thread's pointers.
    /// # Safety
    /// It is UB, if the created file is changed while the `FileVec` is alive.
    /// # Panics
    /// Panics if file IO or memory mapping fails.
    pub unsafe fn new_sorted(path: &Path, capacity: usize) -> SortedBuilder<T> {
        let mut filevec = unsafe { FileVec::new_named(path, capacity) };
        filevec.reserve_exact(capacity);
        SortedBuilder {
            filevec,
            handle: None,
        }
    }
}

impl<T> Writer<'_, T> {
    /// Inserts a new value.
    ///
    /// Not usable on Windows targets, because the mapping may be reestablished at any time, invalidating the `Writer`'s buffer.
    /// # Panics
    /// Panics if file IO fails or if the resulting total length is larger than the `capacity`.
    ///
    /// Always panics on Windows targets.
    pub fn insert(&mut self, _value: T) -> usize {
        unimplemented!("Parallel write for FileVec is only available on unix-like targets");
    }
}

impl Writer<'_, u8> {
    /// Inserts a string. This adds a terminating zero-byte.
    ///
    /// Not usable on Windows targets, because the mapping may be reestablished at any time, invalidating the `Writer`'s buffer.
    /// # Panics
    /// Panics if file IO fails or if the resulting total length is larger than the `capacity`.
    ///
    /// Always panics on Windows targets.
    pub fn insert_str(&mut self, _text: &str) -> usize {
        unimplemented!("Parallel write for FileVec is only available on unix-like targets");
    }
}
