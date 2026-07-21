//! Module to convert a relation to a json string.

use crate::arrow_display::cell_str;
use crate::error::PathExtractorError;
use crate::storage::data_types::DataValue;
use crate::storage::node::{Node, NodeConverter};
use arrow::array::{Array, ArrayRef, AsArray, OffsetSizeTrait, UInt64Array};
use arrow::datatypes::DataType;
use arrow::util::display::array_value_to_string;
use datafusion::execution::SendableRecordBatchStream;
use futures::StreamExt;
use serde::Serialize;

/// Datatype IRI for integer literals.
const XSD_INTEGER: &str = "http://www.w3.org/2001/XMLSchema#integer";
/// Datatype IRI for decimal/floating-point literals.
const XSD_DECIMAL: &str = "http://www.w3.org/2001/XMLSchema#decimal";
/// Datatype IRI for boolean literals.
const XSD_BOOLEAN: &str = "http://www.w3.org/2001/XMLSchema#boolean";
/// Datatype IRI for date literals.
const XSD_DATE: &str = "http://www.w3.org/2001/XMLSchema#date";
/// Datatype IRI for date-time literals.
const XSD_DATE_TIME: &str = "http://www.w3.org/2001/XMLSchema#dateTime";
/// Datatype IRI for time-of-day literals.
const XSD_TIME: &str = "http://www.w3.org/2001/XMLSchema#time";

/// top-level struct to serialize into the W3C Query Results JSON format used by
/// the Wikidata Query Service
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct QueryJson {
    /// Header
    head: QueryHead,
    /// Data
    #[serde(skip_serializing_if = "Option::is_none")]
    results: Option<QueryResults>, // SELECT query
    /// Boolean result of an ask query
    #[serde(skip_serializing_if = "Option::is_none")]
    boolean: Option<String>, // ASK query
}

/// Header for JSON data
#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct QueryHead {
    /// variables in the SELECT statement
    vars: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    /// unused; for future compatibility
    link: Option<Vec<String>>,
}

/// Wraps a row in such a way that serde produces correct json
#[derive(Serialize)]
struct QueryResults {
    /// row
    bindings: Vec<QueryRow>,
}

/// Represents a row
#[derive(Serialize)]
#[serde(transparent)]
struct QueryRow {
    /// The actual row
    #[serde(with = "tuple_vec_map")]
    row: Vec<(String, JsonObject)>,
}

/// This represents a single RDF result value
#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct JsonObject {
    /// "uri", "literal" or "bnode"
    #[serde(rename = "type")]
    type_member: String,
    /// data value
    value: String,
    /// language tag
    #[serde(rename = "xml:lang", skip_serializing_if = "Option::is_none")]
    lang_tag: Option<String>,
    /// data type given as IRI
    #[serde(skip_serializing_if = "Option::is_none")]
    datatype: Option<String>,
}

/// This function converts internally stored datavalues into the output json format used by the Wikidata Query Service.
/// Returns "JsonObject" structs from data_types.rs
fn datavalue_to_json_object(input: DataValue) -> JsonObject {
    JsonObject {
        type_member: input.get_rdf_type().into(),
        value: input.get_rdf_value(),
        lang_tag: input.get_lang(),
        datatype: input.get_datatype(),
    }
}

/// converts a relation to a QueryJson struct
/// needs a relation and a node converter to decode node IDs
pub async fn relation_to_json<C: NodeConverter>(
    mut relation: SendableRecordBatchStream,
    converter: &C,
) -> Result<QueryJson, PathExtractorError> {
    let head = QueryHead {
        vars: relation
            .schema()
            .fields
            .iter()
            .map(|a| a.name().clone())
            .collect(),
        link: None,
    };

    let mut results = Vec::new();

    while let Some(batch) = relation.next().await.transpose()? {
        let columns = batch
            .columns()
            .iter()
            .map(|c| convert_column(converter, c))
            .collect::<Vec<_>>();

        let num_rows = columns[0].len();

        let mut column_iters = columns
            .into_iter()
            .map(|c| c.into_iter())
            .collect::<Vec<_>>();

        for _ in 0..num_rows {
            results.push(QueryRow {
                row: column_iters
                    .iter_mut()
                    .zip(&head.vars)
                    .filter_map(|(val, var)| val.next().unwrap().map(|val| (var.clone(), val)))
                    .collect(),
            })
        }
    }

    Ok(QueryJson {
        head,
        results: Some(QueryResults { bindings: results }),
        boolean: None,
    })
}

/// Builds a `"literal"` [`JsonObject`] with an optional datatype IRI and no language tag.
fn literal(value: String, datatype: Option<&str>) -> JsonObject {
    JsonObject {
        type_member: "literal".to_string(),
        value,
        lang_tag: None,
        datatype: datatype.map(str::to_string),
    }
}

/// Converts a column of scalar values into typed RDF literals, using Arrow's display
/// formatting for the lexical form and `datatype` for the xsd type. Null cells map to
/// `None` (an unbound binding).
fn typed_literals(col: &ArrayRef, datatype: &str) -> Vec<Option<JsonObject>> {
    (0..col.len())
        .map(|i| {
            if col.is_null(i) {
                None
            } else {
                Some(literal(
                    array_value_to_string(col, i).unwrap_or_default(),
                    Some(datatype),
                ))
            }
        })
        .collect()
}

/// Converts a string column (`Utf8`/`LargeUtf8`) into plain RDF literals (no datatype).
fn string_literals<O: OffsetSizeTrait>(col: &ArrayRef) -> Vec<Option<JsonObject>> {
    col.as_string::<O>()
        .iter()
        .map(|s| s.map(|s| literal(s.to_string(), None)))
        .collect()
}

/// Converts a list column into plain RDF literals rendered as `[a, b, c]`.
///
/// The JSON result format has no list representation, so lists are lowered to strings
/// via [`cell_str`]. Note the asymmetry this introduces: a node in a scalar column
/// serialises as a `uri` binding holding its full IRI, while the same node inside a
/// list appears in the compact `wd:Q42` debug form. A null cell maps to `None` (an
/// unbound binding); an empty list — a path variable that matched zero times — is a
/// bound `"[]"`.
fn list_literals<C: NodeConverter>(converter: &C, col: &ArrayRef) -> Vec<Option<JsonObject>> {
    (0..col.len())
        .map(|i| (!col.is_null(i)).then(|| literal(cell_str(converter, col.as_ref(), i), None)))
        .collect()
}

/// Converts an Arrow array column into a vector of optional JSON binding objects.
///
/// Each element is `None` for null entries and `Some(JsonObject)` otherwise. `UInt64`
/// columns hold node ids and are decoded via `converter`; list columns are lowered to
/// a bracketed string literal via [`cell_str`]; every other supported column maps to an
/// xsd-typed (or plain) RDF literal. Arrow types without a meaningful RDF representation
/// are `unimplemented!()`, since the evaluator does not produce them.
fn convert_column<C: NodeConverter>(converter: &C, col: &ArrayRef) -> Vec<Option<JsonObject>> {
    match col.data_type() {
        DataType::Boolean => typed_literals(col, XSD_BOOLEAN),
        DataType::Int8
        | DataType::Int16
        | DataType::Int32
        | DataType::Int64
        | DataType::UInt8
        | DataType::UInt16
        | DataType::UInt32 => typed_literals(col, XSD_INTEGER),
        DataType::UInt64 => col
            .as_any()
            .downcast_ref::<UInt64Array>()
            .unwrap()
            .iter()
            .map(|n| {
                n.map(|n| datavalue_to_json_object(converter.node_to_datavalue(Node { id: n })))
            })
            .collect(),
        DataType::Float16
        | DataType::Float32
        | DataType::Float64
        | DataType::Decimal32(_, _)
        | DataType::Decimal64(_, _)
        | DataType::Decimal128(_, _)
        | DataType::Decimal256(_, _) => typed_literals(col, XSD_DECIMAL),
        DataType::Date32 | DataType::Date64 => typed_literals(col, XSD_DATE),
        DataType::Timestamp(_, _) => typed_literals(col, XSD_DATE_TIME),
        DataType::Time32(_) | DataType::Time64(_) => typed_literals(col, XSD_TIME),
        DataType::Utf8 => string_literals::<i32>(col),
        DataType::LargeUtf8 => string_literals::<i64>(col),
        DataType::Utf8View => col
            .as_string_view()
            .iter()
            .map(|s| s.map(|s| literal(s.to_string(), None)))
            .collect(),
        DataType::List(_) | DataType::LargeList(_) | DataType::FixedSizeList(_, _) => {
            list_literals(converter, col)
        }
        // An all-null column binds nothing; every cell is an unbound variable.
        DataType::Null => (0..col.len()).map(|_| None).collect(),
        DataType::Duration(_)
        | DataType::Interval(_)
        | DataType::Binary
        | DataType::FixedSizeBinary(_)
        | DataType::LargeBinary
        | DataType::BinaryView
        | DataType::ListView(_)
        | DataType::LargeListView(_)
        | DataType::Struct(_)
        | DataType::Union(_, _)
        | DataType::Dictionary(_, _)
        | DataType::Map(_, _)
        | DataType::RunEndEncoded(_, _) => {
            unimplemented!("no RDF mapping for Arrow type {}", col.data_type())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::node::HexNodeConverter;
    use arrow::array::{
        BooleanArray, Date32Array, Float64Array, Int64Array, StringArray,
    };
    use std::sync::Arc;

    fn convert(col: ArrayRef) -> Vec<Option<JsonObject>> {
        convert_column(&HexNodeConverter::default(), &col)
    }

    #[test]
    fn int64_maps_to_xsd_integer_and_null() {
        let out = convert(Arc::new(Int64Array::from(vec![Some(5), None])));
        let first = out[0].as_ref().unwrap();
        assert_eq!(first.type_member, "literal");
        assert_eq!(first.value, "5");
        assert_eq!(first.datatype.as_deref(), Some(XSD_INTEGER));
        assert!(out[1].is_none(), "null cell must be an unbound binding");
    }

    #[test]
    fn float64_maps_to_xsd_decimal() {
        let out = convert(Arc::new(Float64Array::from(vec![3.5])));
        let obj = out[0].as_ref().unwrap();
        assert_eq!(obj.value, "3.5");
        assert_eq!(obj.datatype.as_deref(), Some(XSD_DECIMAL));
    }

    #[test]
    fn boolean_maps_to_xsd_boolean() {
        let out = convert(Arc::new(BooleanArray::from(vec![true, false])));
        assert_eq!(out[0].as_ref().unwrap().value, "true");
        assert_eq!(out[1].as_ref().unwrap().value, "false");
        assert_eq!(out[0].as_ref().unwrap().datatype.as_deref(), Some(XSD_BOOLEAN));
    }

    #[test]
    fn date32_maps_to_xsd_date() {
        // Date32 counts days since the unix epoch; 0 is 1970-01-01.
        let out = convert(Arc::new(Date32Array::from(vec![0])));
        let obj = out[0].as_ref().unwrap();
        assert_eq!(obj.value, "1970-01-01");
        assert_eq!(obj.datatype.as_deref(), Some(XSD_DATE));
    }

    #[test]
    fn list_maps_to_a_plain_bracketed_literal() {
        use arrow::array::ListArray;
        use arrow::datatypes::UInt64Type;

        let out = convert(Arc::new(
            ListArray::from_iter_primitive::<UInt64Type, _, _>(vec![
                Some(vec![Some(1), Some(2)]),
                // a path variable that matched zero times is an empty list…
                Some(vec![]),
                // …whereas a null list is an unbound binding
                None,
            ]),
        ));

        let obj = out[0].as_ref().unwrap();
        assert_eq!(obj.type_member, "literal");
        assert_eq!(
            obj.value,
            "[\"0x0000000000000001\", \"0x0000000000000002\"]"
        );
        assert!(obj.datatype.is_none(), "a lowered list carries no datatype");

        assert_eq!(out[1].as_ref().unwrap().value, "[]");
        assert!(out[2].is_none(), "null list must be an unbound binding");
    }

    #[test]
    fn null_column_binds_nothing() {
        use arrow::array::NullArray;

        let out = convert(Arc::new(NullArray::new(2)));
        assert_eq!(out.len(), 2);
        assert!(out.iter().all(Option::is_none));
    }

    #[test]
    fn utf8_maps_to_plain_literal() {
        let out = convert(Arc::new(StringArray::from(vec!["hi"])));
        let obj = out[0].as_ref().unwrap();
        assert_eq!(obj.value, "hi");
        assert_eq!(obj.type_member, "literal");
        assert!(obj.datatype.is_none(), "plain string literal has no datatype");
    }
}
