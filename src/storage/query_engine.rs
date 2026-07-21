//! Unified query-engine infrastructure shared by the query stacks.
//!
//! [`QueryBackend`] is the trait that connects a storage-specific parse + plan
//! pipeline to the generic [`Engine<B>`].  [`DebugOptions`] controls which
//! intermediate representations are printed during execution.
//!
//! # Implementing a new backend
//!
//! 1. Implement [`NodeConverter`] for the storage type.
//! 2. Implement [`QueryBackend`] — supply [`parse_and_plan`](QueryBackend::parse_and_plan), the three
//!    static helpers, and ensure the type is `Send + Sync + 'static`.
//! 3. Obtain an [`Engine<B>`] via `engine: Engine<B> = storage.into()`.

use crate::error::PathExtractorError;
use crate::ext_string::RamStorage;
use crate::storage::data_types::DataValue;
use crate::storage::node::NodeConverter;
use crate::wikidata::json_result::{QueryJson, relation_to_json};
use arrow::record_batch::RecordBatch;
use async_trait::async_trait;
use datafusion::execution::{SendableRecordBatchStream, SessionState};
use datafusion::physical_expr::Partitioning;
use datafusion_expr::LogicalPlan;
use datafusion_physical_plan::repartition::RepartitionExec;
use datafusion_physical_plan::{ExecutionPlanProperties, displayable};
use std::path::{Path, PathBuf};
use std::sync::Arc;

// ─────────────────────────────────────────────────────────────────────────────
// DebugOptions
// ─────────────────────────────────────────────────────────────────────────────

/// Controls which intermediate representations are printed during query execution.
#[derive(Debug, Default, Clone)]
pub struct DebugOptions {
    /// Print the parsed query AST (e.g. the GQL AST).
    pub ast: bool,
    /// Print the DataFusion logical plan.
    pub logical_plan: bool,
    /// Print the DataFusion physical plan.
    pub physical_plan: bool,
    /// Print the static safety-analysis report (rel only).
    pub safety: bool,
    /// If set, every UFA constructed during query translation is written
    /// as a Graphviz DOT file into this directory. GQL only for now.
    pub ufa_dir: Option<PathBuf>,
}

// ─────────────────────────────────────────────────────────────────────────────
// QueryBackend trait
// ─────────────────────────────────────────────────────────────────────────────

/// A query-language backend that can be plugged into [`Engine`].
///
/// Implementors supply the language-specific parse + translate pipeline via
/// [`parse_and_plan`](QueryBackend::parse_and_plan) and wire up a DataFusion session via
/// [`create_session_state`](QueryBackend::create_session_state).  The generic [`Engine<B>`] handles the shared
/// physical-planning and execution steps.
#[async_trait]
pub trait QueryBackend: NodeConverter + Send + Sync + 'static {
    /// Parse `query`, optionally print the AST, and translate to a DataFusion
    /// [`LogicalPlan`].
    ///
    /// `backend` is provided as `&Arc<Self>` so that callers (translators,
    /// planners) that need shared ownership can clone the `Arc` cheaply.
    ///
    /// `temp` is the per-query temporary string store. String literals that are
    /// not present in the persistent store (e.g. query constants) are interned
    /// into it via an
    /// [`OverlayStringStorage`](crate::ext_string::OverlayStringStorage) so they can be
    /// represented as nodes; it is dropped once the query's results are rendered.
    async fn parse_and_plan(
        backend: &Arc<Self>,
        temp: &Arc<RamStorage>,
        query: &str,
        debug: &DebugOptions,
    ) -> Result<LogicalPlan, PathExtractorError>
    where
        Self: Sized;

    /// Human-readable name of the query language (e.g. `"GQL"`).
    fn language_name() -> &'static str
    where
        Self: Sized;

    /// Base name of the TUI history file (e.g. `".path_extractor_history"`).
    fn history_file_name() -> &'static str
    where
        Self: Sized;

    /// Build a DataFusion [`SessionState`] pre-wired with this backend's query
    /// planner.
    fn create_session_state(backend: Arc<Self>) -> SessionState
    where
        Self: Sized;

    /// Build the per-query [`NodeConverter`] used to decode result node ids,
    /// layering the per-query temporary string store `temp` (returned by
    /// [`Engine::execute_debug`]) over this backend's persistent string store.
    ///
    /// Implementations return an
    /// [`OverlayStringStorage`](crate::ext_string::OverlayStringStorage) over the
    /// backend's persistent store (or, for the in-memory rel engine, over a fresh
    /// empty store).
    fn render_converter(
        backend: Arc<Self>,
        temp: Arc<RamStorage>,
    ) -> Arc<impl NodeConverter + Send + Sync>
    where
        Self: Sized;

    /// Write a query result as a new on-disk database at `path`, returning the
    /// number of records written (triples for RDF, edges for a property graph).
    ///
    /// An RDF triple backend reads triples
    /// from the result, located by column name (not position):
    /// - `predicate = None`: `batches` must bind `?s ?p ?o` (three `UInt64`
    ///   node columns).
    /// - `predicate = Some(p)`: `batches` must bind `?s ?o` (two `UInt64`
    ///   node columns); every triple uses `p` as its predicate. A convenience
    ///   for extracting a single predicate's edges without a `BIND` in the
    ///   query. RDF ignores `include_properties`.
    ///
    /// The [`PropertyGraph`](crate::storage::property_graph::PropertyGraph)
    /// backend instead collects every node/edge id appearing in the result and
    /// writes the induced subgraph (edges with their endpoints and labels, plus
    /// each touched node's labels). When `include_properties` is set, node and
    /// edge properties are written as well. The property graph ignores
    /// `predicate` (always `None`).
    ///
    /// Result node ids are decoded through this backend's overlay converter
    /// (see [`render_converter`](Self::render_converter), layering `temp`) and
    /// re-interned into the fresh database, so the new database is fully
    /// self-contained and does not share string-storage offsets with the source.
    ///
    /// The default implementation errors; the RDF and property-graph backends
    /// override it.
    fn save_query_as_database(
        backend: Arc<Self>,
        temp: Arc<RamStorage>,
        batches: &[RecordBatch],
        predicate: Option<DataValue>,
        include_properties: bool,
        path: &Path,
    ) -> Result<usize, PathExtractorError>
    where
        Self: Sized,
    {
        let _ = (backend, temp, batches, predicate, include_properties, path);
        Err(PathExtractorError::NotImplemented(
            "saving query results as a database is not supported for this backend".to_string(),
        ))
    }

    /// Produce a static-analysis report for `query`, if the language supports
    /// one.
    ///
    /// Returns `None` for languages without an analysis (e.g. GQL); the rel
    /// backend overrides this to run the CoreRel safety analysis. Kept separate
    /// from [`parse_and_plan`](Self::parse_and_plan) so it also works in modes
    /// where rel execution is not yet implemented.
    fn analysis_report(&self, _query: &str) -> Option<Result<String, PathExtractorError>> {
        None
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Generic Engine
// ─────────────────────────────────────────────────────────────────────────────

/// A query engine backed by a [`QueryBackend`] `B`.
///
/// The GQL engine (`Engine<PropertyGraph>`) is an instance of this type.
/// Construct one via the `From<B>` impl:
///
/// ```ignore
/// let engine: Engine<PropertyGraph> = property_graph.into();
/// ```
pub struct Engine<B: QueryBackend> {
    /// The storage backend (also acts as a [`NodeConverter`]).
    pub(crate) backend: Arc<B>,
    /// DataFusion session state wired with `B`'s query planner.
    pub(crate) session_state: SessionState,
}

impl<B: QueryBackend> Engine<B> {
    /// Return a shared reference to the underlying backend.
    ///
    /// Primarily used to construct a [`ResultFormatter`](crate::tui::ResultFormatter)
    /// that decodes node IDs.
    pub fn backend(&self) -> Arc<B> {
        Arc::clone(&self.backend)
    }

    /// Execute `query` with all debug output disabled.
    ///
    /// Returns the result stream together with the per-query temporary string
    /// store (see [`execute_debug`](Self::execute_debug)).
    pub async fn execute(
        &self,
        query: &str,
    ) -> Result<(SendableRecordBatchStream, Arc<RamStorage>), PathExtractorError> {
        self.execute_debug(query, &DebugOptions::default()).await
    }

    /// Execute `query`, printing intermediate representations controlled by
    /// `debug`.
    ///
    /// Returns the result stream together with the per-query temporary string
    /// store. The store holds any string literals that were interned during
    /// planning (e.g. `VALUES` constants absent from the database); callers must
    /// keep it alive while decoding result node ids — build an
    /// [`OverlayStringStorage`](crate::ext_string::OverlayStringStorage) over it — and drop it afterwards to free the memory.
    pub async fn execute_debug(
        &self,
        query: &str,
        debug: &DebugOptions,
    ) -> Result<(SendableRecordBatchStream, Arc<RamStorage>), PathExtractorError> {
        let temp = Arc::new(RamStorage::new());
        let logical_plan = B::parse_and_plan(&self.backend, &temp, query, debug).await?;

        if debug.logical_plan {
            println!("\n=== Logical Plan ===\n{}", logical_plan.display_indent());
        }

        let mut physical_plan = self
            .session_state
            .create_physical_plan(&logical_plan)
            .await?;

        let &(Partitioning::RoundRobinBatch(n)
        | Partitioning::Hash(_, n)
        | Partitioning::UnknownPartitioning(n)) = physical_plan.output_partitioning();

        if n > 1 {
            physical_plan = Arc::new(RepartitionExec::try_new(
                physical_plan,
                Partitioning::RoundRobinBatch(1),
            )?)
        }

        if debug.physical_plan {
            println!(
                "\n=== Physical Plan ===\n{:#}",
                displayable(&*physical_plan).indent(true)
            );
        }

        Ok((physical_plan.execute(0, self.session_state.task_ctx())?, temp))
    }

    /// Execute `query` and convert the results to the query results JSON format.
    ///
    /// Works for any backend because every `UInt64` column is decoded via the
    /// backend's [`NodeConverter`] implementation before serialisation.
    pub async fn query_to_json(
        &self,
        query: &str,
        debug: &DebugOptions,
    ) -> Result<QueryJson, PathExtractorError> {
        let (stream, temp) = self.execute_debug(query, debug).await?;
        // Decode through the per-query converter so temp-interned literals (e.g.
        // VALUES constants absent from the database) render as their original
        // strings.
        let converter = B::render_converter(Arc::clone(&self.backend), temp);
        relation_to_json(stream, converter.as_ref()).await
    }
}

impl<B: QueryBackend> From<B> for Engine<B> {
    fn from(backend: B) -> Self {
        let backend = Arc::new(backend);
        let session_state = B::create_session_state(Arc::clone(&backend));
        Engine {
            backend,
            session_state,
        }
    }
}
