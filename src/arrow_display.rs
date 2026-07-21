//! Rendering of Arrow cells as human-readable strings.
//!
//! Shared by the TUI table formatter ([`crate::tui::ResultFormatter`]) and the
//! query-results JSON writer ([`crate::wikidata::json_result`]), so both render
//! a given value identically.

use crate::storage::node::{Node, NodeConverter};
use arrow::array::{Array, AsArray};
use arrow::datatypes::DataType;
use arrow::util::display::array_value_to_string;

/// Decode a raw node/edge id and format it with its [`DataValue`] `Debug`
/// representation (`wd:Q42`, `edge#5`, `"some string"`, …).
///
/// [`DataValue`]: crate::storage::data_types::DataValue
pub fn node_str<C: NodeConverter>(converter: &C, id: u64) -> String {
    format!("{:?}", converter.node_to_datavalue(Node { id }))
}

/// Format the cell at `row` of `array` as a display string.
///
/// `UInt64` cells hold [`Node`] ids and are decoded via `converter`; list cells
/// render as `[a, b, c]`, recursing into their elements so that nested lists and
/// non-node element types (produced by GQL list comprehensions) format correctly.
/// Everything else falls back to Arrow's own display formatting. A null cell —
/// at any nesting depth — renders as `NULL`.
pub fn cell_str<C: NodeConverter>(converter: &C, array: &dyn Array, row: usize) -> String {
    if array.is_null(row) {
        return "NULL".to_string();
    }
    match array.data_type() {
        DataType::UInt64 => node_str(
            converter,
            array
                .as_primitive::<arrow::datatypes::UInt64Type>()
                .value(row),
        ),
        DataType::List(_) => list_str(converter, &array.as_list::<i32>().value(row)),
        DataType::LargeList(_) => list_str(converter, &array.as_list::<i64>().value(row)),
        DataType::FixedSizeList(_, _) => {
            list_str(converter, &array.as_fixed_size_list().value(row))
        }
        _ => array_value_to_string(array, row).unwrap_or_else(|_| "?".to_string()),
    }
}

/// Render every element of one list cell's values array as `[a, b, c]`.
fn list_str<C: NodeConverter>(converter: &C, values: &dyn Array) -> String {
    let items: Vec<String> = (0..values.len())
        .map(|i| cell_str(converter, values, i))
        .collect();
    format!("[{}]", items.join(", "))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::node::HexNodeConverter;
    use arrow::array::{ArrayRef, Float64Array, ListArray, StringArray, UInt64Array};
    use arrow::datatypes::{Field, UInt64Type};
    use std::sync::Arc;

    /// `HexNodeConverter` renders any node as `DataValue::String("0x…")`, whose
    /// `Debug` form is the quoted hex id.
    fn hex(id: u64) -> String {
        format!("\"{id:#018x}\"")
    }

    fn render(array: ArrayRef, row: usize) -> String {
        cell_str(&HexNodeConverter::default(), array.as_ref(), row)
    }

    #[test]
    fn uint64_decodes_as_node() {
        let array: ArrayRef = Arc::new(UInt64Array::from(vec![Some(7), None]));
        assert_eq!(render(Arc::clone(&array), 0), hex(7));
        assert_eq!(render(array, 1), "NULL");
    }

    #[test]
    fn list_of_nodes_renders_bracketed() {
        let array: ArrayRef = Arc::new(ListArray::from_iter_primitive::<UInt64Type, _, _>(vec![
            Some(vec![Some(1), Some(2)]),
            // an empty list is distinct from a null list: a path variable that
            // matched zero times is empty, not unbound
            Some(vec![]),
            None,
        ]));
        assert_eq!(
            render(Arc::clone(&array), 0),
            format!("[{}, {}]", hex(1), hex(2))
        );
        assert_eq!(render(Arc::clone(&array), 1), "[]");
        assert_eq!(render(array, 2), "NULL");
    }

    #[test]
    fn null_element_inside_a_list_renders_as_null() {
        let array: ArrayRef = Arc::new(ListArray::from_iter_primitive::<UInt64Type, _, _>(vec![
            Some(vec![Some(1), None]),
        ]));
        assert_eq!(render(array, 0), format!("[{}, NULL]", hex(1)));
    }

    #[test]
    fn non_node_element_types_use_arrow_display() {
        // A comprehension body may evaluate to a string or a float rather than
        // a node id.
        let strings: ArrayRef = Arc::new(ListArray::new(
            Arc::new(Field::new("item", DataType::Utf8, true)),
            arrow::buffer::OffsetBuffer::new(vec![0, 2].into()),
            Arc::new(StringArray::from(vec!["a", "b"])),
            None,
        ));
        assert_eq!(render(strings, 0), "[a, b]");

        let floats: ArrayRef = Arc::new(ListArray::new(
            Arc::new(Field::new("item", DataType::Float64, true)),
            arrow::buffer::OffsetBuffer::new(vec![0, 2].into()),
            Arc::new(Float64Array::from(vec![1.5, 2.0])),
            None,
        ));
        assert_eq!(render(floats, 0), "[1.5, 2.0]");
    }

    #[test]
    fn nested_lists_recurse() {
        let inner = ListArray::from_iter_primitive::<UInt64Type, _, _>(vec![
            Some(vec![Some(1)]),
            Some(vec![Some(2), Some(3)]),
        ]);
        let outer: ArrayRef = Arc::new(ListArray::new(
            Arc::new(Field::new("item", inner.data_type().clone(), true)),
            arrow::buffer::OffsetBuffer::new(vec![0, 2].into()),
            Arc::new(inner),
            None,
        ));
        assert_eq!(
            render(outer, 0),
            format!("[[{}], [{}, {}]]", hex(1), hex(2), hex(3))
        );
    }
}
