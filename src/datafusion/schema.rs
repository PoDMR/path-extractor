//! Qualified [`DFSchema`] builders used by the GQL translator.
//!
//! Every column produced by the storage layer is a [`Node`](crate::storage::node::Node),
//! whose wire type is `UInt64`.  [`create_df_schema`] builds a schema of such columns
//! from a list of variable names; [`create_df_schema_typed`] takes an explicit
//! [`DataType`] per field for the cases that need it.

use arrow::datatypes::{DataType, Field, Fields, Schema};
use datafusion_common::{DFSchema, DFSchemaRef, TableReference};
use std::sync::Arc;
use std::sync::atomic::{self, AtomicUsize};

/// Monotonic counter used to give every generated [`DFSchema`] a unique table
/// qualifier, since DataFusion rejects ambiguous unqualified field names.
static TP_COUNT: AtomicUsize = AtomicUsize::new(0);

/// Builds a qualified [`DFSchema`] from an iterator of field names.
///
/// Each field gets type `UInt64` (the [`Node`](crate::storage::node::Node) wire
/// type).  The table reference is `{table_prefix}{N}` where `N` is drawn from
/// [`TP_COUNT`], ensuring every schema has a unique qualifier.
pub fn create_df_schema(
    fields: impl IntoIterator<Item = impl Into<String>>,
    table_prefix: &str,
) -> DFSchemaRef {
    schema_from_fields(
        fields
            .into_iter()
            .map(|field| Field::new(field.into(), DataType::UInt64, false)),
        table_prefix,
    )
}

/// Like [`create_df_schema`], but each field carries an explicit [`DataType`].
///
/// Used by the GQL `PathScan` node, whose interior list-variable columns are
/// `List(UInt64)` rather than the scalar `UInt64` used for every other field.
/// Fields are nullable so that a variable left unbound on the chosen path can
/// surface as `NULL`.
pub fn create_df_schema_typed(
    fields: impl IntoIterator<Item = (String, DataType)>,
    table_prefix: &str,
) -> DFSchemaRef {
    schema_from_fields(
        fields
            .into_iter()
            .map(|(name, ty)| Field::new(name, ty, true)),
        table_prefix,
    )
}

/// A fresh, unique table qualifier (`{table_prefix}{N}`), drawn from the same
/// counter as [`create_df_schema`]. Also used to *re*qualify a derived plan —
/// e.g. a `UNION`, whose DataFusion-derived schema strips all qualifiers —
/// so that unqualified/qualified name clashes cannot arise downstream.
pub fn unique_table_ref(table_prefix: &str) -> TableReference {
    TableReference::bare(format!(
        "{table_prefix}{}",
        TP_COUNT.fetch_add(1, atomic::Ordering::Relaxed)
    ))
}

/// Wraps `fields` in a qualified [`DFSchema`] with a unique table reference.
fn schema_from_fields(
    fields: impl IntoIterator<Item = Field>,
    table_prefix: &str,
) -> DFSchemaRef {
    let arrow_schema = Schema::new(Fields::from_iter(fields));
    Arc::new(
        DFSchema::try_from_qualified_schema(unique_table_ref(table_prefix), &arrow_schema).unwrap(),
    )
}
