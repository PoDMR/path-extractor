//! [`IndexedRelation<N>`] — a columnar relation with an O(1) hash index over
//! its first column.
//!
//! # Layout
//!
//! An [`IndexedRelation<N>`] splits a logical `(key, c1, …, cN)` relation into
//! three parts:
//!
//! * **`keys`** ([`IndexColumn`]) — the unique key values together with their
//!   start offsets into `data`.  This is the only part serialized to disk in
//!   addition to `data`.
//! * **`data`** ([`SimpleRelation<N>`]) — the remaining `N` columns, stored
//!   contiguously per key in ascending key order.
//! * **`index`** — an in-memory [`HashMap`] rebuilt from
//!   `keys` on load, mapping each key [`Node`] to the half-open row range
//!   `(start, end)` in `data`.
//!
//! # Lookup
//!
//! [`record_batch`](IndexedRelation::record_batch) accepts a slice of key
//! values.  The first key dispatches via `index` to a row range; each
//! subsequent key narrows that range by binary-searching the corresponding
//! data column.  This lets callers filter on up to `N + 1` columns with a
//! single hash lookup followed by at most `N` binary searches.
//!
//! # Construction
//!
//! [`create_sorted_relation`](IndexedRelation::create_sorted_relation) sorts a
//! raw [`FileVec`] of `M`-tuples by a chosen key column, groups equal keys,
//! and writes the resulting [`IndexColumn`] and per-column [`FileVec`] files to
//! disk before returning an [`IndexedRelation`].

use crate::constants::{COLUMN_STORAGE_CAPACITY, IndexType};
use crate::error::PathExtractorError;
use crate::file_vec::FileVec;
use crate::storage::columns::{Column, ColumnTypeNode, IndexColumn};
use crate::storage::node::Node;
use crate::storage::simple_relation::SimpleRelation;
use ahash::HashMap;
use arrow::array::{RecordBatch, RecordBatchOptions};
use arrow::datatypes::Schema;
use itertools::Itertools;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::path::Path;
use std::sync::Arc;

/// A [`SimpleRelation`] paired with a lookup index over its first column.
///
/// The first column of the original relation is not stored inside the
/// [`SimpleRelation`]; instead, each of its unique values is a key in
/// `index`, mapping to the half-open row range `(start, end)` within
/// `data` that corresponds to that key.
#[derive(Serialize, Deserialize)]
#[serde(from = "IndexedRelationShadow<N>")]
pub struct IndexedRelation<const N: usize> {
    /// The unique key values and their offsets into `data`.
    /// Used to (re-)build `index` and serialized to disk.
    pub keys: IndexColumn,
    /// The relation data, holding all columns except the first (key) column.
    pub data: Arc<SimpleRelation<N>>,
    /// Maps each first-column value to its half-open row range in `data`.
    /// Derived from `keys`; not serialized.
    #[serde(skip_serializing)]
    pub index: Arc<HashMap<Node, (usize, usize)>>,
}

/// Serde shadow struct for [`IndexedRelation`]: holds only the fields that are
/// persisted on disk. `index` is rebuilt via [`From`] after deserialization.
#[derive(Deserialize)]
struct IndexedRelationShadow<const N: usize> {
    /// Serialized key column; mirrors [`IndexedRelation::keys`].
    keys: IndexColumn,
    /// Serialized data columns; mirrors [`IndexedRelation::data`].
    data: Arc<SimpleRelation<N>>,
}

impl<const N: usize> From<IndexedRelationShadow<N>> for IndexedRelation<N> {
    fn from(shadow: IndexedRelationShadow<N>) -> Self {
        IndexedRelation::new(shadow.keys, shadow.data)
    }
}

impl<const N: usize> IndexedRelation<N> {
    /// Sorts `data` by `[arr[key_idx], arr[data_indices[0]], ...]`, groups by `arr[key_idx]`,
    /// and builds an [`IndexedRelation<N>`] with `N` data columns.
    ///
    /// `M` is the total tuple width of the raw input; `N = M - 1` (all columns are used,
    /// just reordered so that `key_idx` becomes the lookup key).
    pub fn create_sorted_relation<const M: usize>(
        data: &mut FileVec<[Node; M]>,
        key_idx: usize,
        data_indices: [usize; N],
        path: &Path,
        name: &str,
    ) -> Self {
        data.par_sort_unstable_by_key(|arr| {
            let mut key = [Node { id: 0 }; M];
            key[0] = arr[key_idx];
            for (i, &di) in data_indices.iter().enumerate() {
                key[i + 1] = arr[di];
            }
            key
        });

        let mut key_col = unsafe {
            FileVec::<Node>::new_named(&path.join(format!("{name}.0")), COLUMN_STORAGE_CAPACITY)
        };
        let mut data_cols: [FileVec<Node>; N] = std::array::from_fn(|i| unsafe {
            FileVec::<Node>::new_named(
                &path.join(format!("{name}.{}", i + 1)),
                COLUMN_STORAGE_CAPACITY,
            )
        });
        let mut indices = unsafe {
            FileVec::<IndexType>::new_named(
                &path.join(format!("{name}.IDX")),
                COLUMN_STORAGE_CAPACITY,
            )
        };

        data.iter()
            .copied()
            .chunk_by(|arr| arr[key_idx])
            .into_iter()
            .filter(|(x0, _)| !x0.id.eq(&0))
            .for_each(|(x0, chunk)| {
                key_col.push(x0);
                indices.push(data_cols[0].len().try_into().unwrap());
                chunk.into_iter().for_each(|arr| {
                    for (i, &di) in data_indices.iter().enumerate() {
                        data_cols[i].push(arr[di]);
                    }
                });
            });
        // Terminating sentinel: `build_index` treats consecutive index entries as
        // (start, end) windows, so K keys need K+1 offsets. Without this final
        // total-length entry the highest-sorted key would be dropped from the index.
        indices.push(data_cols[0].len().try_into().unwrap());

        let index_col: IndexColumn = (key_col, indices).into();
        let columns: [Column<ColumnTypeNode>; N] = data_cols.map(|c| c.into());
        Self::new(index_col, Arc::new(SimpleRelation { columns }))
    }

    /// Creates a new [`IndexedRelation`], building the in-memory hash index from `keys`.
    pub fn new(keys: IndexColumn, data: Arc<SimpleRelation<N>>) -> Self {
        let index = Arc::new(Self::build_index(&keys));
        Self { keys, data, index }
    }

    /// Creates an empty relation whose column files are named after `name`, ready to be
    /// filled group by group with [`append_group`](Self::append_group).
    ///
    /// The file layout matches [`create_sorted_relation`](Self::create_sorted_relation):
    /// `{name}.0` holds the keys, `{name}.1 ..= {name}.N` the data columns, `{name}.IDX`
    /// the group offsets. `.IDX` starts with the single terminating sentinel `0`, so that
    /// [`build_index`](Self::build_index)'s `windows(2)` over `K + 1` offsets yields the
    /// `K = 0` groups of an empty relation.
    ///
    /// # Panics
    /// Panics if file IO or memory mapping fails.
    pub fn create_empty(path: &Path, name: &str) -> Self {
        let key_col = unsafe {
            FileVec::<Node>::new_named(&path.join(format!("{name}.0")), COLUMN_STORAGE_CAPACITY)
        };
        let data_cols: [FileVec<Node>; N] = std::array::from_fn(|i| unsafe {
            FileVec::<Node>::new_named(
                &path.join(format!("{name}.{}", i + 1)),
                COLUMN_STORAGE_CAPACITY,
            )
        });
        let mut indices = unsafe {
            FileVec::<IndexType>::new_named(
                &path.join(format!("{name}.IDX")),
                COLUMN_STORAGE_CAPACITY,
            )
        };
        indices.push(0);

        let index_col: IndexColumn = (key_col, indices).into();
        let columns: [Column<ColumnTypeNode>; N] = data_cols.map(|c| c.into());
        Self::new(index_col, Arc::new(SimpleRelation { columns }))
    }

    /// Appends a new key group: `rows` become the data rows of `key`, placed at the physical
    /// end of the data columns.
    ///
    /// This is sound because no read path depends on the data columns being *globally* sorted
    /// by key — [`record_batch`](Self::record_batch), [`simple_query`](Self::simple_query) and
    /// the `indexed_*` accessors on
    /// [`RelationStore`](crate::storage::relation_store::RelationStore) all resolve `key`
    /// through the hash index first and only ever binary-search *within* the resulting range.
    /// A group may therefore live anywhere, as long as it is contiguous and internally sorted.
    ///
    /// Appending is two pushes on the [`IndexColumn`]: the terminating sentinel written by
    /// [`create_empty`](Self::create_empty) / [`create_sorted_relation`](Self::create_sorted_relation)
    /// already holds the offset the new group starts at, so pushing `key` and the new total
    /// turns it into that group's start and supplies its end.
    ///
    /// # Caller obligations
    /// `rows` must be sorted lexicographically, otherwise the binary searches performed by
    /// every lookup within this group are invalid.
    ///
    /// # Errors
    /// Returns an error if `key` is the null node, if `key` already has a group (each key owns
    /// exactly one contiguous range), or if the data columns are shared and cannot be mutated.
    pub fn append_group(
        &mut self,
        key: Node,
        rows: impl IntoIterator<Item = [Node; N]>,
    ) -> Result<(), PathExtractorError> {
        if key.id == 0 {
            return Err(PathExtractorError::InternalError(
                "cannot append a group for the null key".into(),
            ));
        }
        if self.index.contains_key(&key) {
            return Err(PathExtractorError::InternalError(format!(
                "key {key:?} already has a group in this relation"
            )));
        }

        let data = Arc::get_mut(&mut self.data).ok_or_else(|| {
            PathExtractorError::InternalError(
                "cannot append to an IndexedRelation whose data is shared".into(),
            )
        })?;

        for row in rows {
            for (column, value) in data.columns.iter_mut().zip(row) {
                column.values.push(value);
            }
        }

        let end: IndexType = data.columns[0].len().try_into().unwrap();
        self.keys.nodes.values.push(key);
        self.keys.indices.values.push(end);
        self.index = Arc::new(Self::build_index(&self.keys));

        Ok(())
    }

    /// Constructs the `node → (start, end)` hash map from the stored [`IndexColumn`].
    ///
    /// Consecutive index entries are treated as a sliding window: entry `i` gives
    /// the start offset and entry `i+1` gives the exclusive end offset for key `i`.
    fn build_index(keys: &IndexColumn) -> HashMap<Node, (usize, usize)> {
        keys.nodes
            .into_iter()
            .zip(keys.indices.values.windows(2))
            .map(|(n, i)| (n, (i[0] as usize, i[1] as usize)))
            .collect()
    }

    /// Executes a simple query where all columns are keyd apart from the last one in order.
    /// The result is returned as a slice of that last column.
    ///
    /// The relation logically has `N + 1` columns: the index key plus the `N`
    /// data columns. `keys` binds the index key and the first `N - 1` data
    /// columns (i.e. every column except the last), so its length must equal
    /// `N`. An error is returned otherwise.
    ///
    /// The lookup proceeds in two steps:
    ///
    /// 1. `keys[0]` is looked up in `self.index` to obtain the initial
    ///    half-open row range.  If the key is absent the result is an empty
    ///    slice.
    /// 2. Each subsequent element of `keys` narrows the range by binary-searching
    ///    the matching column of `self.data` in order.
    pub fn simple_query(&self, keys: &[Node]) -> Result<&[Node], PathExtractorError> {
        if keys.len() != N {
            return Err(PathExtractorError::InternalError(
                "called simple_query with wrong length keys".into(),
            ));
        }
        let (mut start, mut end) = self.index.get(&keys[0]).copied().unwrap_or((0, 0));

        for (&node, column) in keys[1..].iter().zip(self.data.columns.iter()) {
            (start, end) = column.binary_search(start, end, node);
        }

        Ok(&self
            .data
            .columns
            .last()
            .ok_or_else(|| {
                PathExtractorError::InternalError(
                    "called simple_query on index relation without data columns".into(),
                )
            })?
            .values[start..end])
    }

    /// Returns a [`RecordBatch`] for the rows that match `keys`.
    ///
    /// The lookup proceeds in two steps:
    ///
    /// 1. `keys[0]` is looked up in `self.index` to obtain the initial
    ///    half-open row range.  If the key is absent the result is an empty
    ///    batch.
    /// 2. Each subsequent element of `keys` narrows the range by binary-searching
    ///    the matching column of `self.data` in order.
    ///
    /// The columns included in the batch are determined by `column_indices`,
    /// which are indices into `self.data` (i.e. they refer to the non-key
    /// columns of the original relation; the first column is not part of
    /// `self.data` and must not appear in `column_indices`).
    ///
    /// # Panics
    /// Panics if `keys` is empty.
    pub fn record_batch(
        &self,
        schema: Arc<Schema>,
        keys: &[Node],
        column_indices: &[usize],
    ) -> Result<RecordBatch, PathExtractorError> {
        let (mut start, mut end) = self.index.get(&keys[0]).copied().unwrap_or((0, 0));

        for (&node, column) in keys[1..].iter().zip(self.data.columns.iter()) {
            (start, end) = column.binary_search(start, end, node);
        }

        if column_indices.is_empty() {
            Ok(RecordBatch::try_new_with_options(
                schema,
                vec![],
                &RecordBatchOptions::new().with_row_count(Some(end - start)),
            )?)
        } else {
            Arc::clone(&self.data).to_record_batch_with_schema(schema, column_indices, start, end)
        }
    }
}
