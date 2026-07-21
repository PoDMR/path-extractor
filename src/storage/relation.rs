//! A relation is a collection of named typed columns.

use crate::error::PathExtractorError;
use crate::storage::columns::{Column, ColumnType};
use std::any::Any;

/// Type-erased wrapper around a [`Column`] that allows heterogeneous columns to be
/// stored in a single `Vec`.
trait AnyColumn: Send + Sync {
    /// Returns a reference to the underlying value as `&dyn Any` for downcasting.
    fn as_any(&self) -> &dyn Any;
}

impl<CT: ColumnType> AnyColumn for Column<CT> {
    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// A relation is a collection of named columns of potentially different types.
pub struct Relation {
    /// Ordered list of column names; the i-th name corresponds to `columns[i]`.
    column_names: Vec<String>,
    /// Type-erased column storage; downcast back to `Column<CT>` via [`Self::get_column`].
    columns: Vec<Box<dyn AnyColumn>>,
}

impl Default for Relation {
    fn default() -> Self {
        Self::new()
    }
}

impl Relation {
    /// Creates an empty relation with no columns.
    pub fn new() -> Self {
        Relation {
            column_names: Vec::new(),
            columns: Vec::new(),
        }
    }

    /// Appends a typed column with the given name.
    pub fn add_column<CT: ColumnType>(&mut self, name: impl Into<String>, column: Column<CT>) {
        self.column_names.push(name.into());
        self.columns.push(Box::new(column));
    }

    /// Returns a reference to the column with the given name, checked against the type `CT`.
    /// Returns an error if no column with that name exists or if the column has a different type.
    pub fn get_column<CT: ColumnType>(&self, name: &str) -> Result<&Column<CT>, PathExtractorError> {
        let idx = self
            .column_names
            .iter()
            .position(|n| n == name)
            .ok_or_else(|| PathExtractorError::InternalError(format!("column '{name}' not found")))?;
        self.columns[idx]
            .as_any()
            .downcast_ref::<Column<CT>>()
            .ok_or_else(|| {
                PathExtractorError::InternalError(format!("column '{name}' has unexpected type"))
            })
    }
}
