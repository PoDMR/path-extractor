//! A relation whose column count is fixed at compile time.
//!
//! Unlike [`crate::storage::relation::Relation`], which accepts heterogeneous column types
//! determined at runtime, [`SimpleRelation`] encodes the number of columns in the type and
//! requires all columns to store [`crate::storage::node::Node`] values.  The fixed size
//! allows the compiler to allocate the column array inline and eliminates bounds-checked
//! dynamic dispatch on the hot path.

use crate::error::PathExtractorError;
use crate::storage::columns::{Column, ColumnTypeNode};
use crate::storage::node::{Node, NodeType, from_wikidata_id};
use arrow::array::{Array, RecordBatch, UInt64Array};
use arrow::buffer::{Buffer, ScalarBuffer};
use arrow::datatypes::{DataType, Field, Schema};
use serde::{Deserialize, Serialize};
use serde_big_array::BigArray;
use std::mem::size_of_val;
use std::ptr::NonNull;
use std::sync::Arc;

/// One output column of a projected [`SimpleRelation`] scan.
///
/// [`Self::EdgeId`] synthesizes a column from the row index rather than reading a
/// stored column — used for the `edges` relation, whose row index *is* the edge id
/// (`from_wikidata_id(row, AnonymousEdge)`), since it stores no edge-id column.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum ProjectedColumn {
    /// A stored data column, by index.
    Data(usize),
    /// The synthesized edge id of the row: `from_wikidata_id(abs_row, AnonymousEdge)`.
    EdgeId,
}

/// A relation whose `N` columns all store [`crate::storage::node::Node`] values.
///
/// The column count `N` is a const generic parameter, so different arities are
/// distinct types and the backing array is stored inline without heap indirection.
#[derive(Serialize, Deserialize)]
pub struct SimpleRelation<const N: usize> {
    /// The `N` node-valued columns that make up this relation.
    #[serde(with = "BigArray")]
    pub columns: [Column<ColumnTypeNode>; N],
}

impl<const N: usize> SimpleRelation<N> {
    /// Returns an Arrow [`RecordBatch`] covering the row range `start..end`.
    ///
    /// Each column is exposed as a [`UInt64Array`] using zero-copy buffer sharing: the
    /// returned batch holds an [`Arc`] clone of `self`, so the underlying memory-mapped
    /// files remain valid for the lifetime of the batch without any data copying.
    ///
    /// The [`Schema`] is built from `column_names`, with every field typed as
    /// [`DataType::UInt64`] (matching the [`crate::storage::node::Node`] representation).
    ///
    /// # Parameters
    /// - `self` – shared ownership of the relation; cloned once per column into the batch.
    /// - `start` / `end` – half-open row range within each column.
    /// - `column_names` – names for the `N` fields in the produced schema.
    ///
    /// # Errors
    /// Returns [`PathExtractorError`] if Arrow rejects the constructed batch.
    pub fn to_record_batch(
        self: Arc<Self>,
        start: usize,
        end: usize,
        column_names: [&str; N],
    ) -> Result<RecordBatch, PathExtractorError> {
        let schema = Arc::new(Schema::new(
            column_names
                .map(|name| Field::new(name, DataType::UInt64, false))
                .into_iter()
                .collect::<Vec<_>>(),
        ));
        let mut arrays: Vec<Arc<dyn Array>> = Vec::with_capacity(N);
        for i in 0..N {
            let column = &self.columns[i].values[start..end];
            // Safety: `column` is a slice into the FileVec owned by this Arc. The clone
            // passed as `owner` keeps the backing memory alive for the lifetime of the Buffer.
            let buffer = unsafe {
                Buffer::from_custom_allocation(
                    NonNull::new_unchecked(column.as_ptr() as *mut u8),
                    size_of_val(column),
                    self.clone(),
                )
            };
            let scalar_buffer = ScalarBuffer::<u64>::new(buffer, 0, column.len());
            arrays.push(Arc::new(UInt64Array::new(scalar_buffer, None)));
        }
        Ok(RecordBatch::try_new(schema, arrays)?)
    }

    /// Returns an Arrow [`RecordBatch`] for a subset of columns over the row range `start..end`.
    ///
    /// Like [`to_record_batch`](Self::to_record_batch), each selected column is exposed as a
    /// zero-copy [`UInt64Array`] backed by an [`Arc`] clone of `self`. The caller supplies the
    /// schema and chooses which relation columns appear in the batch via `column_indices`.
    ///
    /// `column_indices[i]` is the index into `self.columns` that maps to the `i`-th field of
    /// `schema`. The length of `column_indices` must equal the number of fields in `schema`.
    ///
    /// # Errors
    /// Returns [`PathExtractorError`] if Arrow rejects the constructed batch.
    pub fn to_record_batch_with_schema(
        self: Arc<Self>,
        schema: Arc<Schema>,
        column_indices: &[usize],
        start: usize,
        end: usize,
    ) -> Result<RecordBatch, PathExtractorError> {
        let mut arrays: Vec<Arc<dyn Array>> = Vec::with_capacity(column_indices.len());
        for &i in column_indices {
            let column = &self.columns[i].values[start..end];
            // Safety: `column` is a slice into the FileVec owned by this Arc. The clone
            // passed as `owner` keeps the backing memory alive for the lifetime of the Buffer.
            let buffer = unsafe {
                Buffer::from_custom_allocation(
                    NonNull::new_unchecked(column.as_ptr() as *mut u8),
                    size_of_val(column),
                    self.clone(),
                )
            };
            let scalar_buffer = ScalarBuffer::<u64>::new(buffer, 0, column.len());
            arrays.push(Arc::new(UInt64Array::new(scalar_buffer, None)));
        }
        Ok(RecordBatch::try_new(schema, arrays)?)
    }

    /// Like [`to_record_batch_with_schema`](Self::to_record_batch_with_schema) but the
    /// projection may include synthesized columns ([`ProjectedColumn::EdgeId`]).
    ///
    /// [`ProjectedColumn::Data`] columns are exposed zero-copy over `start..end`;
    /// [`ProjectedColumn::EdgeId`] columns are materialised as
    /// `from_wikidata_id(start + k, AnonymousEdge)` for each row `k` — the row's
    /// absolute index, which for the `edges` relation equals its edge id.
    ///
    /// # Errors
    /// Returns [`PathExtractorError`] if Arrow rejects the constructed batch.
    pub fn to_record_batch_projected(
        self: Arc<Self>,
        schema: Arc<Schema>,
        projection: &[ProjectedColumn],
        start: usize,
        end: usize,
    ) -> Result<RecordBatch, PathExtractorError> {
        let mut arrays: Vec<Arc<dyn Array>> = Vec::with_capacity(projection.len());
        for col in projection {
            match col {
                ProjectedColumn::Data(i) => {
                    let column = &self.columns[*i].values[start..end];
                    // Safety: `column` is a slice into the FileVec owned by this Arc. The clone
                    // passed as `owner` keeps the backing memory alive for the Buffer's lifetime.
                    let buffer = unsafe {
                        Buffer::from_custom_allocation(
                            NonNull::new_unchecked(column.as_ptr() as *mut u8),
                            size_of_val(column),
                            self.clone(),
                        )
                    };
                    let scalar_buffer = ScalarBuffer::<u64>::new(buffer, 0, column.len());
                    arrays.push(Arc::new(UInt64Array::new(scalar_buffer, None)));
                }
                ProjectedColumn::EdgeId => {
                    let ids: Vec<u64> = (start..end)
                        .map(|row| from_wikidata_id(row as u64, NodeType::AnonymousEdge).id)
                        .collect();
                    arrays.push(Arc::new(UInt64Array::from(ids)));
                }
            }
        }
        Ok(RecordBatch::try_new(schema, arrays)?)
    }

    /// Returns a single column as a zero-copy [`Arc<dyn Array>`].
    ///
    /// Equivalent to extracting one column from
    /// [`to_record_batch_with_schema`](Self::to_record_batch_with_schema):
    /// the returned array borrows the backing memory of `self` without copying.
    /// The `Arc` clone of `self` passed as the custom-allocation owner keeps the
    /// memory-mapped data alive for the lifetime of the returned array.
    pub fn column_array(self: Arc<Self>, col_idx: usize) -> Arc<dyn Array> {
        let n = self.columns[col_idx].values.len();
        let column = &self.columns[col_idx].values[0..n];
        // Safety: `column` is a slice into the FileVec owned by this Arc.
        let buffer = unsafe {
            Buffer::from_custom_allocation(
                NonNull::new_unchecked(column.as_ptr() as *mut u8),
                size_of_val(column),
                self.clone(),
            )
        };
        let scalar_buffer = ScalarBuffer::<u64>::new(buffer, 0, n);
        Arc::new(UInt64Array::new(scalar_buffer, None))
    }

    /// Returns the half-open row range `(start, end)` matching a composite key.
    ///
    /// Performs up to `K` successive binary searches, one per key element. Each
    /// search narrows the row range by locating the equal-value run of the next
    /// column within the range produced by the previous step — equivalent to a
    /// lookup on a lexicographically sorted compound index.
    ///
    /// `start` and `end` must be a half-open range within the relation that corresponds to a lexicographically sorted range of the first `K` columns.
    ///
    /// `K` must be ≤ `N`; only the first `K` columns are consulted.
    ///
    /// # Returns
    /// The half-open range `(start, end)` of rows whose first `K` columns match
    /// `key`. Returns an empty range (where `start == end`) when no rows match.
    pub fn binary_search<const K: usize>(
        self: Arc<Self>,
        mut start: usize,
        mut end: usize,
        key: [Node; K],
    ) -> (usize, usize) {
        for (node, column) in key.into_iter().zip(self.columns.iter()) {
            (start, end) = column.binary_search(start, end, node);
        }
        (start, end)
    }

    /// Returns the number of rows in the relation.
    ///
    /// All columns have the same length; this reads the length of `columns[0]`.
    /// Panics if `N == 0` (a zero-column relation has no column to read from).
    #[inline]
    pub fn len(&self) -> usize {
        self.columns[0].len()
    }

    /// Checks whether the collection is empty.
    ///
    /// All columns have the same length; this reads the length of `columns[0]`.
    /// Panics if `N == 0` (a zero-column relation has no column to read from).
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}
