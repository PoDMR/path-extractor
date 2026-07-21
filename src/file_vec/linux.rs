use super::{FileVec, ParallelFileVec, SortedBuilder, Writer};
use crate::constants::FILEVEC_BUFFER_LEN;
use memmap2::MmapOptions;
use std::{fs::File, marker::PhantomData, path::Path, slice};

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

        let mmap = unsafe {
            Some(
                MmapOptions::new()
                    .len(capacity * std::mem::size_of::<T>())
                    .map_mut(&file)
                    .unwrap(),
            )
        };

        FileVec {
            mmap,
            capacity,
            len_of_file: file.metadata().unwrap().len() as usize / std::mem::size_of::<T>(),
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
            self.file
                .set_len((len * std::mem::size_of::<T>()) as u64)
                .unwrap();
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
        unsafe {
            SortedBuilder {
                filevec: FileVec::new_named(path, capacity),
                handle: None,
            }
        }
    }
}

impl<T> ParallelFileVec<T> {
    /// Reserves place for `buffer_len` instances of `T` and returns a pointer, the number of places, and the offset of pointer to the beginning of the vector.
    ///
    /// Not available on Windows targets, because the mapping may be reestablished at any time, invalidating the pointer.
    /// # Panics
    /// Panics if file IO fails or the resulting total length is larger than the `capacity`.
    fn get_next_mut_range(&self) -> (*mut T, usize, usize) {
        let mut inner = self.inner.write().unwrap();

        inner.reserve(FILEVEC_BUFFER_LEN);

        let offset = inner.len;
        inner.len += FILEVEC_BUFFER_LEN;

        (
            unsafe { (inner.mmap.as_mut().unwrap().as_mut_ptr() as *mut T).add(offset) },
            FILEVEC_BUFFER_LEN,
            offset,
        )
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
    pub fn insert(&mut self, value: T) -> usize {
        if self.len == 0 {
            (self.buffer, self.len, self.offset) = self.parent.get_next_mut_range()
        }

        let index = self.offset;

        unsafe {
            *self.buffer.as_mut().unwrap() = value;
            self.buffer = self.buffer.add(1);
        }

        self.len -= 1;
        self.offset += 1;

        index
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
    pub fn insert_str(&mut self, text: &str) -> usize {
        if self.len <= text.len() {
            (self.buffer, self.len, self.offset) = self.parent.get_next_mut_range()
        }

        if self.len <= text.len() {
            todo!("Handle strings larger than buffer size");
        }

        let index = self.offset;

        unsafe {
            let slice = slice::from_raw_parts_mut(self.buffer, text.len());
            slice.copy_from_slice(text.as_bytes());
            *self.buffer.add(text.len()).as_mut().unwrap() = 0;
            self.buffer = self.buffer.add(text.len() + 1);
        }

        self.len -= text.len() + 1;
        self.offset += text.len() + 1;

        index
    }
}
