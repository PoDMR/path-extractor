//! A DataFusion [`ScalarUDFImpl`] that re-encodes a computed column back into the
//! engine's `UInt64` [`Node`]-id representation.
//!
//! Relational plans carry every value as a `Node` id (`UInt64`). To compute with the
//! underlying values (arithmetic, comparisons, string functions) the engine extracts
//! the native value, lets DataFusion evaluate the expression, and then casts the result
//! back to a `Node` id with [`DataToNode`]. The UDF accepts *any* single input type and
//! dispatches on the runtime [`DataType`] (and [`ScalarValue`]) to the matching
//! [`DataValue`] before encoding through the supplied [`NodeConverter`].

use crate::storage::data_types::DataValue;
use crate::storage::node::{Node, NodeConverter};
use arrow::array::{Array, AsArray, UInt64Array};
use arrow::datatypes::{
    DataType, Field, FieldRef, Float32Type, Float64Type, Int16Type, Int32Type, Int64Type,
    Int8Type, UInt16Type, UInt32Type, UInt8Type,
};
use datafusion::logical_expr::{ColumnarValue, Signature};
use datafusion_common::{DataFusionError, ScalarValue};
use datafusion_expr::{ReturnFieldArgs, ScalarFunctionArgs, ScalarUDFImpl, Volatility};
use ordered_float::OrderedFloat;
use std::any::Any;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

/// Scalar UDF that converts an arbitrary input value into an internal [`Node`] id.
///
/// Generic over the [`NodeConverter`] `C` so the per-value `datavalue_to_node` call is
/// statically dispatched (no vtable in the conversion loop) and inlinable. String inputs
/// are interned through the converter's string storage, so a string-capable converter
/// (e.g. `OverlayStringStorage`) must be supplied if string inputs are expected.
pub struct DataToNode<C: NodeConverter + Send + Sync + 'static> {
    /// DataFusion type signature: exactly one argument of any type.
    signature: Signature,
    /// Converter used to encode each [`DataValue`] into a [`Node`].
    converter: Arc<C>,
}

impl<C: NodeConverter + Send + Sync + 'static> DataToNode<C> {
    /// Creates a new [`DataToNode`] UDF encoding through `converter`.
    pub fn new(converter: Arc<C>) -> Self {
        DataToNode {
            signature: Signature::any(1, Volatility::Immutable),
            converter,
        }
    }
}

// `ScalarUDFImpl` requires `DynEq`/`DynHash`/`Debug`, whose sealed blanket impls demand
// real `Eq`/`Hash`/`Debug`. The converter is not comparable, so these are keyed on the
// signature alone; the `type_id` mixed in by `DynHash`/`DynEq` already distinguishes
// different converter types `C`.
impl<C: NodeConverter + Send + Sync + 'static> PartialEq for DataToNode<C> {
    fn eq(&self, other: &Self) -> bool {
        self.signature == other.signature
    }
}

impl<C: NodeConverter + Send + Sync + 'static> Eq for DataToNode<C> {}

impl<C: NodeConverter + Send + Sync + 'static> Hash for DataToNode<C> {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.signature.hash(state);
    }
}

impl<C: NodeConverter + Send + Sync + 'static> std::fmt::Debug for DataToNode<C> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DataToNode")
            .field("signature", &self.signature)
            .finish()
    }
}

impl<C: NodeConverter + Send + Sync + 'static> ScalarUDFImpl for DataToNode<C> {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn name(&self) -> &str {
        "DataToNode"
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn return_type(&self, _arg_types: &[DataType]) -> datafusion_common::Result<DataType> {
        Ok(DataType::UInt64)
    }

    fn return_field_from_args(&self, _args: ReturnFieldArgs) -> Result<FieldRef, DataFusionError> {
        Ok(Arc::new(Field::new("ignored", DataType::UInt64, true)))
    }

    fn invoke_with_args(
        &self,
        args: ScalarFunctionArgs,
    ) -> datafusion_common::Result<ColumnarValue> {
        let ScalarFunctionArgs { mut args, .. } = args;
        let arg = args.pop().ok_or(DataFusionError::Plan(
            "Node cast expr has no child.".to_string(),
        ))?;

        // Encode a single `DataValue` into its `Node` id.
        let to_id = |dv: &DataValue| self.converter.datavalue_to_node(dv).id;

        match arg {
            ColumnarValue::Array(array) => self.convert_array(array, &to_id),
            ColumnarValue::Scalar(scalar) => self.convert_scalar(scalar, &to_id),
        }
    }
}

impl<C: NodeConverter + Send + Sync + 'static> DataToNode<C> {
    /// Converts an array of arbitrary type into a `UInt64` array of node ids. `UInt64`
    /// inputs are already node ids and pass through unchanged. Nulls are preserved.
    fn convert_array(
        &self,
        array: arrow::array::ArrayRef,
        to_id: &impl Fn(&DataValue) -> u64,
    ) -> datafusion_common::Result<ColumnarValue> {
        let out: UInt64Array = match array.data_type() {
            // Already node ids — return unchanged.
            DataType::UInt64 => return Ok(ColumnarValue::Array(array)),
            DataType::Float64 => array
                .as_primitive::<Float64Type>()
                .unary(|v| to_id(&DataValue::NumberFloat(OrderedFloat::from(v as f32)))),
            DataType::Float32 => array
                .as_primitive::<Float32Type>()
                .unary(|v| to_id(&DataValue::NumberFloat(OrderedFloat::from(v)))),
            DataType::Int64 => array
                .as_primitive::<Int64Type>()
                .unary(|v| to_id(&DataValue::NumberInt(v as i32))),
            DataType::Int32 => array
                .as_primitive::<Int32Type>()
                .unary(|v| to_id(&DataValue::NumberInt(v))),
            DataType::Int16 => array
                .as_primitive::<Int16Type>()
                .unary(|v| to_id(&DataValue::NumberInt(v as i32))),
            DataType::Int8 => array
                .as_primitive::<Int8Type>()
                .unary(|v| to_id(&DataValue::NumberInt(v as i32))),
            DataType::UInt32 => array
                .as_primitive::<UInt32Type>()
                .unary(|v| to_id(&DataValue::NumberInt(v as i32))),
            DataType::UInt16 => array
                .as_primitive::<UInt16Type>()
                .unary(|v| to_id(&DataValue::NumberInt(v as i32))),
            DataType::UInt8 => array
                .as_primitive::<UInt8Type>()
                .unary(|v| to_id(&DataValue::NumberInt(v as i32))),
            DataType::Boolean => array
                .as_boolean()
                .iter()
                .map(|opt| opt.map(|b| to_id(&DataValue::Boolean(b))))
                .collect(),
            DataType::Utf8 => array
                .as_string::<i32>()
                .iter()
                .map(|opt| opt.map(|s| to_id(&DataValue::String(s.to_owned()))))
                .collect(),
            DataType::LargeUtf8 => array
                .as_string::<i64>()
                .iter()
                .map(|opt| opt.map(|s| to_id(&DataValue::String(s.to_owned()))))
                .collect(),
            DataType::Null => {
                std::iter::repeat_n(Node::NULL.id, array.len()).collect()
            }
            other => {
                return Err(DataFusionError::NotImplemented(format!(
                    "DataToNode does not support input type {other}"
                )));
            }
        };
        Ok(ColumnarValue::Array(Arc::new(out)))
    }

    /// Converts a single scalar of arbitrary type into a `UInt64` node-id scalar.
    /// `UInt64` inputs pass through unchanged; null scalars map to [`Node::NULL`].
    fn convert_scalar(
        &self,
        scalar: ScalarValue,
        to_id: &impl Fn(&DataValue) -> u64,
    ) -> datafusion_common::Result<ColumnarValue> {
        // Already a node id — return unchanged.
        if let ScalarValue::UInt64(_) = scalar {
            return Ok(ColumnarValue::Scalar(scalar));
        }

        let datavalue = match scalar {
            ScalarValue::Float64(v) => v.map(|v| DataValue::NumberFloat(OrderedFloat::from(v as f32))),
            ScalarValue::Float32(v) => v.map(|v| DataValue::NumberFloat(OrderedFloat::from(v))),
            ScalarValue::Int64(v) => v.map(|v| DataValue::NumberInt(v as i32)),
            ScalarValue::Int32(v) => v.map(DataValue::NumberInt),
            ScalarValue::Int16(v) => v.map(|v| DataValue::NumberInt(v as i32)),
            ScalarValue::Int8(v) => v.map(|v| DataValue::NumberInt(v as i32)),
            ScalarValue::UInt32(v) => v.map(|v| DataValue::NumberInt(v as i32)),
            ScalarValue::UInt16(v) => v.map(|v| DataValue::NumberInt(v as i32)),
            ScalarValue::UInt8(v) => v.map(|v| DataValue::NumberInt(v as i32)),
            ScalarValue::Boolean(v) => v.map(DataValue::Boolean),
            ScalarValue::Utf8(v) | ScalarValue::LargeUtf8(v) => v.map(DataValue::String),
            ScalarValue::Null => None,
            other => {
                return Err(DataFusionError::NotImplemented(format!(
                    "DataToNode does not support input type {}",
                    other.data_type()
                )));
            }
        };

        let id = datavalue.map_or(Node::NULL.id, |dv| to_id(&dv));
        Ok(ColumnarValue::Scalar(ScalarValue::UInt64(Some(id))))
    }
}

#[cfg(test)]
mod test {
    use super::*;
    use crate::ext_string::{OverlayStringStorage, RamStorage};
    use arrow::array::{
        BooleanArray, Float64Array, Int64Array, StringArray, UInt64Array as U64Arr,
    };
    use arrow::datatypes::UInt64Type;
    use datafusion_common::config::ConfigOptions;

    fn udf() -> DataToNode<OverlayStringStorage<RamStorage>> {
        let storage =
            OverlayStringStorage::new(Arc::new(RamStorage::new()), Arc::new(RamStorage::new()));
        DataToNode::new(Arc::new(storage))
    }

    fn make_args(value: ColumnarValue) -> ScalarFunctionArgs {
        ScalarFunctionArgs {
            args: vec![value],
            arg_fields: vec![],
            number_rows: 1,
            return_field: Arc::new(Field::new("out", DataType::UInt64, true)),
            config_options: Arc::new(ConfigOptions::default()),
        }
    }

    /// Invokes the UDF on a single-element array and returns the resulting node id.
    fn invoke_array(
        udf: &DataToNode<OverlayStringStorage<RamStorage>>,
        array: arrow::array::ArrayRef,
    ) -> u64 {
        let result = udf.invoke_with_args(make_args(ColumnarValue::Array(array))).unwrap();
        let array = result.into_array(1).unwrap();
        array.as_primitive::<UInt64Type>().value(0)
    }

    #[test]
    fn float_roundtrips() {
        let udf = udf();
        let id = invoke_array(&udf, Arc::new(Float64Array::from(vec![1.5_f64])));
        assert_eq!(
            udf.converter.node_to_datavalue(Node { id }),
            DataValue::NumberFloat(OrderedFloat::from(1.5_f32))
        );
    }

    #[test]
    fn int_roundtrips() {
        let udf = udf();
        let id = invoke_array(&udf, Arc::new(Int64Array::from(vec![42_i64])));
        assert_eq!(
            udf.converter.node_to_datavalue(Node { id }),
            DataValue::NumberInt(42)
        );
    }

    #[test]
    fn bool_roundtrips() {
        let udf = udf();
        let id = invoke_array(&udf, Arc::new(BooleanArray::from(vec![true])));
        assert_eq!(
            udf.converter.node_to_datavalue(Node { id }),
            DataValue::Boolean(true)
        );
    }

    #[test]
    fn string_roundtrips_via_interning() {
        let udf = udf();
        let id = invoke_array(
            &udf,
            Arc::new(StringArray::from(vec!["a long string that is stored externally"])),
        );
        assert_eq!(
            udf.converter.node_to_datavalue(Node { id }),
            DataValue::String("a long string that is stored externally".to_string())
        );
    }

    #[test]
    fn scalar_float_roundtrips() {
        let udf = udf();
        let args = make_args(ColumnarValue::Scalar(ScalarValue::Float64(Some(2.5))));
        let ColumnarValue::Scalar(ScalarValue::UInt64(Some(id))) =
            udf.invoke_with_args(args).unwrap()
        else {
            panic!("expected a UInt64 scalar");
        };
        assert_eq!(
            udf.converter.node_to_datavalue(Node { id }),
            DataValue::NumberFloat(OrderedFloat::from(2.5_f32))
        );
    }

    #[test]
    fn uint64_passes_through() {
        let udf = udf();
        let id = invoke_array(&udf, Arc::new(U64Arr::from(vec![0xDEAD_BEEF_u64])));
        assert_eq!(id, 0xDEAD_BEEF);
    }

    #[test]
    fn unsupported_type_errors() {
        let udf = udf();
        let args = make_args(ColumnarValue::Scalar(ScalarValue::Date32(Some(0))));
        assert!(matches!(
            udf.invoke_with_args(args),
            Err(DataFusionError::NotImplemented(_))
        ));
    }
}
