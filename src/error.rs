//! This module contains the error type that is used through path-extractor.

use arrow::error::ArrowError;
use datafusion::parquet::errors::ParquetError;
use datafusion_common::DataFusionError;
use std::{error::Error, fmt::Display};

/// Main error type. This encodes all errors that can happen during the
/// execution of a query.
#[derive(Debug)]
pub enum PathExtractorError {
    /// Syntax Error during parsing
    ParseError(String),
    /// Error during the optimization of a ParseTree
    OptimizerError(String),
    /// The query is malformed in some way, that the parser does not recognize.
    BadQuery(String),
    /// Some error occurred during processing.
    InternalError(String),
    /// Some functionality is not yet implemented.
    NotImplemented(String),
    /// Error from the Leapfrog Algorithm
    LeapfrogError(String),
    /// Error form Parquet
    ParquetError(ParquetError),
    /// Error from DataFusion
    DataFusionError(DataFusionError),
    /// Error from Arrow
    ArrowError(ArrowError),
    /// Error from PMR
    PMRError(String),
}

impl From<PathExtractorError> for DataFusionError {
    fn from(value: PathExtractorError) -> Self {
        match value {
            PathExtractorError::ParseError(s)
            | PathExtractorError::BadQuery(s)
            | PathExtractorError::InternalError(s)
            | PathExtractorError::OptimizerError(s)
            | PathExtractorError::LeapfrogError(s)
            | PathExtractorError::PMRError(s) => DataFusionError::External(s.into()),
            PathExtractorError::NotImplemented(s) => DataFusionError::NotImplemented(s),
            PathExtractorError::ParquetError(e) => e.into(),
            PathExtractorError::DataFusionError(e) => e,
            PathExtractorError::ArrowError(e) => e.into(),
        }
    }
}

impl Error for PathExtractorError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        None
    }

    fn description(&self) -> &str {
        "description() is deprecated; use Display"
    }

    fn cause(&self) -> Option<&dyn Error> {
        self.source()
    }
}

impl From<ParquetError> for PathExtractorError {
    fn from(value: ParquetError) -> Self {
        PathExtractorError::ParquetError(value)
    }
}

impl From<DataFusionError> for PathExtractorError {
    fn from(value: DataFusionError) -> Self {
        PathExtractorError::DataFusionError(value)
    }
}

impl From<ArrowError> for PathExtractorError {
    fn from(value: ArrowError) -> Self {
        PathExtractorError::ArrowError(value)
    }
}

impl Display for PathExtractorError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            PathExtractorError::ParseError(s) => write!(f, "Parse error: {s}"),
            PathExtractorError::OptimizerError(s) => write!(f, "Optimizer error: {s}"),
            PathExtractorError::BadQuery(s) => write!(f, "Bad query: {s}"),
            PathExtractorError::InternalError(s) => write!(f, "Internal error: {s}"),
            PathExtractorError::NotImplemented(s) => write!(f, "Not implemented: {s}"),
            PathExtractorError::LeapfrogError(s) => write!(f, "Leapfrog error: {s}"),
            PathExtractorError::PMRError(s) => write!(f, "PMR error: {s}"),
            PathExtractorError::ParquetError(e) => write!(f, "Parquet error: {e}"),
            PathExtractorError::DataFusionError(e) => write!(f, "DataFusion error: {e}"),
            PathExtractorError::ArrowError(e) => write!(f, "Arrow error: {e}"),
        }
    }
}
