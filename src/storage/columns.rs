//! Contains definitions for columns that are used by database engines.

use crate::constants::IndexType;
use crate::file_vec::FileVec;
use crate::storage::node::Node;
use arrow::array::{Array, UInt64Array};
use serde::{Deserialize, Serialize};
use std::iter::Copied;
use std::sync::Arc;

/// Marker trait for column element types.
///
/// Implementors declare the concrete `ValueType` stored in a [`Column`].
pub trait ColumnType: Copy + Send + Sync + 'static {
    /// The primitive type stored in each cell of the column.
    type ValueType: Copy + Send + Sync + 'static;
}

/// Column element type for [`Node`] values.
#[derive(Debug, Copy, Clone, Serialize, Deserialize)]
pub struct ColumnTypeNode;
impl ColumnType for ColumnTypeNode {
    type ValueType = Node;
}

/// Column element type for raw `u64` values (used for index offsets).
#[derive(Debug, Copy, Clone)]
pub struct ColumnTypeU64;
impl ColumnType for ColumnTypeU64 {
    type ValueType = u64;
}

/// A column of the edge relation
#[derive(Debug, Serialize, Deserialize)]
pub struct Column<CT: ColumnType> {
    /// The values of the column
    pub(crate) values: FileVec<CT::ValueType>,
}

impl Column<ColumnTypeNode> {
    /// Binary search for a `Node`
    pub fn binary_search(&self, start: usize, end: usize, key: Node) -> (usize, usize) {
        let start_idx = self.values[start..end].partition_point(|x| x.id < key.id) + start;
        let end_idx = self.values[start..end].partition_point(|x| x.id <= key.id) + start;
        (start_idx, end_idx)
    }

    /// Returns the number of elements in the column.
    #[inline]
    pub fn len(&self) -> usize {
        self.values.len()
    }

    /// Returns `true` if the column is empty.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl<CT: ColumnType> From<FileVec<CT::ValueType>> for Column<CT> {
    fn from(value: FileVec<CT::ValueType>) -> Self {
        Column { values: value }
    }
}

impl<'a, CT: ColumnType> IntoIterator for &'a Column<CT> {
    type Item = CT::ValueType;
    type IntoIter = Copied<core::slice::Iter<'a, CT::ValueType>>;

    fn into_iter(self) -> Self::IntoIter {
        self.values.iter().copied()
    }
}

/// An [IndexColumn] stores a list of nodes together with indices into another column
#[derive(Debug, Serialize, Deserialize)]
pub struct IndexColumn {
    /// The values of the column
    pub(crate) nodes: Column<ColumnTypeNode>,
    /// Indices into the next column
    pub(crate) indices: Column<ColumnTypeU64>,
}

impl From<(FileVec<Node>, FileVec<IndexType>)> for IndexColumn {
    fn from((nodes, indices): (FileVec<Node>, FileVec<IndexType>)) -> Self {
        IndexColumn {
            nodes: nodes.into(),
            indices: indices.into(),
        }
    }
}

/// Creates an empty ArrowArray
pub fn empty_arrow_array() -> Arc<dyn Array> {
    Arc::new(UInt64Array::new_null(0))
}
