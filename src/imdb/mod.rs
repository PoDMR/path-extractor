//! Import of the [IMDB non-commercial datasets](https://developer.imdb.com/non-commercial-datasets/)
//! as a Path-Extractor property graph.
//!
//! The datasets are distributed as seven gzipped, tab-separated files. This
//! module ingests the **uncompressed** `.tsv` files (gunzip them first) into the
//! existing [`PropertyGraph`](crate::storage::property_graph::PropertyGraph)
//! storage so they can be queried with the GQL stack. The column-to-graph
//! mapping is documented on [`tsv_import::import_imdb_property_graph`].

pub mod tsv_import;

pub use tsv_import::import_imdb_property_graph;
