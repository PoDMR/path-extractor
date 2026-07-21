//! This module contains user defined functions to extract data values from nodes

use crate::storage::node::Node;
use arrow::array::{AsArray, PrimitiveArray};
use arrow::datatypes::{DataType, Field, FieldRef, Float64Type, UInt64Type};
use datafusion::logical_expr::{ColumnarValue, Signature};
use datafusion_common::{DataFusionError, ScalarValue};
use datafusion_expr::{
    ReturnFieldArgs, ScalarFunctionArgs, ScalarUDFImpl, TypeSignature, Volatility,
};
use std::any::Any;
use std::hash::Hash;
use std::sync::Arc;

/// Scalar UDF that converts an internal node ID to a floating-point number.
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct NodeToNumber {
    /// DataFusion type signature: exactly one `UInt64` argument.
    signature: Signature,
}

impl Default for NodeToNumber {
    fn default() -> Self {
        Self::new()
    }
}

impl NodeToNumber {
    /// Creates a new [`NodeToNumber`] UDF.
    pub fn new() -> Self {
        NodeToNumber {
            signature: Signature::new(
                TypeSignature::Exact(vec![DataType::UInt64]),
                Volatility::Immutable,
            ),
        }
    }
}

impl ScalarUDFImpl for NodeToNumber {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn name(&self) -> &str {
        "NodeToNumber"
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn return_type(&self, _arg_types: &[DataType]) -> datafusion_common::Result<DataType> {
        Ok(DataType::Float64)
    }

    fn return_field_from_args(
        &self,
        _args: ReturnFieldArgs,
    ) -> datafusion_common::Result<FieldRef> {
        Ok(Arc::new(Field::new("ignored", DataType::Float64, true)))
    }

    fn invoke_with_args(
        &self,
        args: ScalarFunctionArgs,
    ) -> datafusion_common::Result<ColumnarValue> {
        let ScalarFunctionArgs { mut args, .. } = args;
        let arg = args.pop().ok_or(DataFusionError::Plan(
            "Node cast expr has no child.".to_string(),
        ))?;

        match arg {
            ColumnarValue::Array(array) => {
                let array: PrimitiveArray<Float64Type> = array
                    .as_primitive::<UInt64Type>()
                    .unary_opt(|id| f64::try_from(Node { id }).ok());

                Ok(ColumnarValue::Array(Arc::new(array)))
            }
            ColumnarValue::Scalar(ScalarValue::UInt64(Some(id))) => Ok(ColumnarValue::Scalar(
                ScalarValue::Float64(Node { id }.try_into().ok()),
            )),
            _ => Err(DataFusionError::Internal(
                "Invalid argument to node cast".to_string(),
            )),
        }
    }
}
