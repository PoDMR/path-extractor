//! GQL query backend — [`QueryBackend`] impl for [`PropertyGraph`].
//!
//! Re-exports the generic [`Engine`] and [`DebugOptions`] from
//! [`query_engine`](super::query_engine), and provides the `PgEngine` type
//! alias for backwards-compatibility.

pub use crate::storage::query_engine::{DebugOptions, Engine};

use crate::datafusion::query_planner::PathExtractorQueryPlanner;
use crate::error::PathExtractorError;
use crate::ext_string::{OverlayStringStorage, RamStorage};
use crate::gql::parser::parse_query;
use crate::gql::translator::translate_gql_query;
use crate::storage::builder::PropertyGraphBuilder;
use crate::storage::data_types::DataValue;
use crate::storage::node::{DataStore, Node, NodeConverter, NodeType};
use crate::storage::property_graph::PropertyGraph;
use crate::storage::property_graph::builder::{Builder, ParallelPropertyGraphBuilder};
use crate::storage::query_engine::QueryBackend;
use arrow::array::{Array, ListArray, UInt64Array};
use arrow::record_batch::RecordBatch;
use async_trait::async_trait;
use datafusion::execution::{SessionState, SessionStateBuilder};
use datafusion_expr::LogicalPlan;
use std::collections::HashSet;
use std::path::Path;
use std::sync::Arc;

/// A GQL query engine backed by a [`PropertyGraph`].
pub type PgEngine = Engine<PropertyGraph>;

#[async_trait]
impl QueryBackend for PropertyGraph {
    async fn parse_and_plan(
        backend: &Arc<Self>,
        // The current GQL subset has no literal->node materialisation site (labels
        // and property-value matches are probes, where a miss correctly yields the
        // unbound node), so nothing is interned here. The parameter keeps the
        // backend API uniform and lets the result formatter decode through an
        // overlay like the other engines.
        _temp: &Arc<RamStorage>,
        query: &str,
        debug: &DebugOptions,
    ) -> Result<LogicalPlan, PathExtractorError>
    where
        Self: Sized,
    {
        let ast = parse_query(query).map_err(|e| PathExtractorError::ParseError(e.to_string()))?;

        if debug.ast {
            println!("\n=== AST ===\n{ast:#?}");
        }

        translate_gql_query(backend, ast, debug)
    }

    fn language_name() -> &'static str
    where
        Self: Sized,
    {
        "GQL"
    }

    fn history_file_name() -> &'static str
    where
        Self: Sized,
    {
        ".path_extractor_gql_history"
    }

    fn create_session_state(_backend: Arc<Self>) -> SessionState
    where
        Self: Sized,
    {
        SessionStateBuilder::new_with_default_features()
            .with_query_planner(Arc::new(PathExtractorQueryPlanner::new()))
            .build()
    }

    fn render_converter(
        backend: Arc<Self>,
        temp: Arc<RamStorage>,
    ) -> Arc<impl NodeConverter + Send + Sync>
    where
        Self: Sized,
    {
        Arc::new(OverlayStringStorage::new(
            backend.string_storage_arc(),
            temp,
        ))
    }

    /// Write the part of the property graph touched by a query result as a new,
    /// self-contained property-graph database at `path`, returning the number of
    /// edges written.
    ///
    /// Every `UInt64` (and `List(UInt64)`) value in the result is collected and
    /// classified by [`NodeType`]: [`AnonymousEdge`](NodeType::AnonymousEdge)
    /// ids are edges, everything else is a candidate node. The **induced
    /// subgraph** is exported:
    /// - each collected edge → its `(source, label, target)` tuple, and its
    ///   endpoints are added to the node set;
    /// - each collected/endpoint node → its labels.
    ///
    /// When `include_properties` is set, node and edge properties are exported
    /// too. `predicate` is unused (it only applies to the RDF backend).
    ///
    /// Scalar property values that are not real graph nodes (e.g. a returned
    /// `n.name`) simply carry no labels/properties and contribute nothing.
    /// Result columns are scanned indiscriminately, so this is harmless.
    ///
    /// Note: quantified path patterns return only their endpoints, so the
    /// intermediate nodes/edges of a matched path are not in the result and are
    /// not captured here.
    ///
    /// Ids are decoded through the overlay converter (layering `temp`) and
    /// re-interned into the new graph's string storage, so the result does not
    /// share string-storage offsets with the source.
    fn save_query_as_database(
        backend: Arc<Self>,
        temp: Arc<RamStorage>,
        batches: &[RecordBatch],
        _predicate: Option<DataValue>,
        include_properties: bool,
        path: &Path,
    ) -> Result<usize, PathExtractorError>
    where
        Self: Sized,
    {
        // Refuse to clobber an existing database / fixture. Done before
        // `ParallelPropertyGraphBuilder::new`, which creates and pre-allocates files.
        if path.exists()
            && std::fs::read_dir(path)
                .map_err(|e| PathExtractorError::InternalError(format!("cannot read {path:?}: {e}")))?
                .next()
                .is_some()
        {
            return Err(PathExtractorError::BadQuery(format!(
                "target directory {path:?} is not empty; refusing to overwrite"
            )));
        }

        // Collect every node and edge id appearing anywhere in the result.
        let mut node_ids: HashSet<Node> = HashSet::new();
        let mut edge_ids: HashSet<Node> = HashSet::new();
        for batch in batches {
            for column in batch.columns() {
                collect_ids(column.as_ref(), &mut node_ids, &mut edge_ids);
            }
        }

        // Decode ids through the overlay converter so any temp-interned literals
        // resolve, then re-intern into the new database via the builder.
        let converter = Self::render_converter(Arc::clone(&backend), temp);

        let par_builder = ParallelPropertyGraphBuilder::new(path);
        let mut builder = par_builder.get_storage_builder();

        // ── Edges ───────────────────────────────────────────────────────────
        // Each result edge id maps (via its row) to a (source, label, target)
        // tuple. `insert_edge` assigns a fresh edge id, so edge properties must
        // be attached to that new id, not the source id.
        let edges = backend.edges();
        let n_edges = edges.len();
        let mut edges_written = 0usize;
        for &edge in &edge_ids {
            let row = PropertyGraph::edge_row(edge);
            if row >= n_edges {
                continue; // not an edge of this graph
            }
            let src = edges.columns[0].values[row];
            let lbl = edges.columns[1].values[row];
            let tgt = edges.columns[2].values[row];
            // Endpoints are part of the induced subgraph.
            node_ids.insert(src);
            node_ids.insert(tgt);

            let (Some(nsrc), Some(nlbl), Some(ntgt)) = (
                reintern(&mut builder, converter.as_ref(), src),
                reintern(&mut builder, converter.as_ref(), lbl),
                reintern(&mut builder, converter.as_ref(), tgt),
            ) else {
                eprintln!("Skipping edge with undecodable endpoint/label");
                continue;
            };
            let new_edge = builder.insert_edge(nsrc, nlbl, ntgt);
            edges_written += 1;

            if include_properties {
                for (key, value) in props_of(backend.edge_properties(), edge) {
                    if let (Some(nk), Some(nv)) = (
                        reintern(&mut builder, converter.as_ref(), key),
                        reintern(&mut builder, converter.as_ref(), value),
                    ) {
                        builder.insert_edge_property(new_edge, nk, nv);
                    }
                }
            }
        }

        // ── Nodes ───────────────────────────────────────────────────────────
        for &node in &node_ids {
            let labels = props_one(backend.node_labels(), node);
            let properties = if include_properties {
                props_of(backend.node_properties(), node)
            } else {
                Vec::new()
            };
            if labels.is_empty() && properties.is_empty() {
                // Nothing to record for this id (e.g. a scalar property value or
                // an isolated, label-less node). Don't intern it needlessly.
                continue;
            }
            let Some(nnode) = reintern(&mut builder, converter.as_ref(), node) else {
                continue;
            };
            for label in labels {
                if let Some(nlabel) = reintern(&mut builder, converter.as_ref(), label) {
                    builder.insert_node_label(nnode, nlabel);
                }
            }
            for (key, value) in properties {
                if let (Some(nk), Some(nv)) = (
                    reintern(&mut builder, converter.as_ref(), key),
                    reintern(&mut builder, converter.as_ref(), value),
                ) {
                    builder.insert_node_property(nnode, nk, nv);
                }
            }
        }

        // `builder` borrows `par_builder`; NLL ends that borrow here (it is unused
        // below), so `finalize` can consume the parent builder.
        let graph = par_builder.finalize();

        let file = std::fs::File::create(path.join("metadata.json")).map_err(|e| {
            PathExtractorError::InternalError(format!("cannot create metadata.json: {e}"))
        })?;
        serde_json::to_writer(std::io::BufWriter::new(file), &graph).map_err(|e| {
            PathExtractorError::InternalError(format!("cannot write metadata.json: {e}"))
        })?;

        Ok(edges_written)
    }
}

/// Recursively collect `UInt64` ids from an Arrow array, classifying each by
/// [`NodeType`] into edge ids ([`AnonymousEdge`](NodeType::AnonymousEdge)) and
/// node ids (everything else). `List(UInt64)` columns are flattened.
fn collect_ids(array: &dyn Array, nodes: &mut HashSet<Node>, edges: &mut HashSet<Node>) {
    if let Some(u) = array.as_any().downcast_ref::<UInt64Array>() {
        for i in 0..u.len() {
            if u.is_null(i) {
                continue;
            }
            let id = u.value(i);
            if id == 0 {
                continue; // sentinel / unbound
            }
            let node = Node { id };
            if node.node_type() == NodeType::AnonymousEdge {
                edges.insert(node);
            } else {
                nodes.insert(node);
            }
        }
    } else if let Some(list) = array.as_any().downcast_ref::<ListArray>() {
        collect_ids(list.values().as_ref(), nodes, edges);
    }
    // Other column types carry no node/edge ids and are ignored.
}

/// Decode `node` through `converter` and re-intern it into `builder`'s string
/// storage, returning the id in the new graph. Returns `None` if the id does
/// not decode to a value.
fn reintern<C: NodeConverter>(
    builder: &mut Builder<'_>,
    converter: &C,
    node: Node,
) -> Option<Node> {
    match converter.node_to_datavalue(node) {
        DataValue::Error(_) => None,
        value => Some(builder.store_data(value)),
    }
}

/// Return the `(key, value)` pairs of a `[key, key, value]`-shaped relation
/// (`node_properties` / `edge_properties`) for `key_node`, found by binary
/// search on the sorted first column.
fn props_of(
    relation: &Arc<crate::storage::simple_relation::SimpleRelation<3>>,
    key_node: Node,
) -> Vec<(Node, Node)> {
    let len = relation.len();
    let (start, end) = Arc::clone(relation).binary_search(0, len, [key_node]);
    (start..end)
        .map(|r| (relation.columns[1].values[r], relation.columns[2].values[r]))
        .collect()
}

/// Return the second-column values of a 2-column relation (`node_labels`) for
/// `key_node`, found by binary search on the sorted first column.
fn props_one(
    relation: &Arc<crate::storage::simple_relation::SimpleRelation<2>>,
    key_node: Node,
) -> Vec<Node> {
    let len = relation.len();
    let (start, end) = Arc::clone(relation).binary_search(0, len, [key_node]);
    (start..end)
        .map(|r| relation.columns[1].values[r])
        .collect()
}

#[cfg(test)]
mod save_tests {
    use super::*;
    use crate::storage::builder::PropertyGraphBuilder;
    use crate::storage::data_types::DataValue::{
        NumberInt, String as DvString, WikidataidP, WikidataidQ,
    };
    use crate::storage::node::{NodeConverter, from_wikidata_id};
    use arrow::array::{ArrayRef, UInt64Array};
    use arrow::datatypes::{DataType, Field, Schema};
    use std::path::Path;
    use std::sync::{LazyLock, Mutex};

    /// A node id (the property-graph value of `dv`) within `pg`'s id space.
    fn node_of(pg: &PropertyGraph, dv: DataValue) -> Node {
        pg.datavalue_to_node(&dv)
    }

    fn uint64_col(ids: Vec<u64>) -> ArrayRef {
        Arc::new(UInt64Array::from(ids))
    }

    /// Build a tiny source graph: two `Q100`-labelled nodes `Q1`/`Q2` each with a
    /// long external-string `P10` property, joined by a `Q1 -P5-> Q2` edge that
    /// carries an integer `P20` property. Returns the in-memory graph.
    fn build_source(path: &Path) -> PropertyGraph {
        let par = ParallelPropertyGraphBuilder::new(path);
        {
            let mut b = par.get_storage_builder();
            let q1 = b.store_data(WikidataidQ(1));
            let q2 = b.store_data(WikidataidQ(2));
            let person = b.store_data(WikidataidQ(100));
            let p_name = b.store_data(WikidataidP(10));
            let alice = b.store_data(DvString("alice-a-fairly-long-external-string".to_string()));
            let bob = b.store_data(DvString(
                "bob-another-long-external-string-value".to_string(),
            ));
            let p_rel = b.store_data(WikidataidP(5));
            let p_since = b.store_data(WikidataidP(20));
            let year = b.store_data(NumberInt(1999));

            b.insert_node_label(q1, person);
            b.insert_node_label(q2, person);
            b.insert_node_property(q1, p_name, alice);
            b.insert_node_property(q2, p_name, bob);
            let e = b.insert_edge(q1, p_rel, q2);
            b.insert_edge_property(e, p_since, year);
        }
        par.finalize()
    }

    /// The source graph, built once and shared. Every save test only *reads* the source
    /// (it writes a fresh target database elsewhere), so a single shared instance is
    /// safe. The `TempDir` is held so the on-disk string storage outlives the graph.
    type SharedSource = (tempfile::TempDir, Arc<PropertyGraph>);
    static SOURCE: LazyLock<Mutex<Option<SharedSource>>> = LazyLock::new(|| Mutex::new(None));

    fn source_fixture() -> Arc<PropertyGraph> {
        let mut slot = SOURCE.lock().unwrap();
        if slot.is_none() {
            let dir = tempfile::tempdir().unwrap();
            let graph = build_source(dir.path());
            *slot = Some((dir, Arc::new(graph)));
        }
        slot.as_ref().unwrap().1.clone()
    }

    /// Result of `MATCH (a)-[e]->(b) RETURN a, e, b` plus a scalar `b.name`
    /// column — the single edge is row 0, so its id is deterministic. The scalar
    /// column exercises the "non-node value is harmlessly ignored" path.
    fn match_result(source: &PropertyGraph) -> RecordBatch {
        let q1 = node_of(source, WikidataidQ(1));
        let q2 = node_of(source, WikidataidQ(2));
        let edge = from_wikidata_id(0, NodeType::AnonymousEdge);
        let bob = node_of(
            source,
            DvString("bob-another-long-external-string-value".to_string()),
        );
        let schema = Arc::new(Schema::new(vec![
            Field::new("a", DataType::UInt64, false),
            Field::new("e", DataType::UInt64, false),
            Field::new("b", DataType::UInt64, false),
            Field::new("b__name", DataType::UInt64, false),
        ]));
        RecordBatch::try_new(
            schema,
            vec![
                uint64_col(vec![q1.id]),
                uint64_col(vec![edge.id]),
                uint64_col(vec![q2.id]),
                uint64_col(vec![bob.id]),
            ],
        )
        .unwrap()
    }

    #[test]
    fn save_property_graph_round_trip_with_properties() {
        let source = source_fixture();
        let batch = match_result(&source);

        let dst_dir = tempfile::tempdir().unwrap();
        let dst = dst_dir.path().join("sub");
        let n = PropertyGraph::save_query_as_database(
            source.clone(),
            Arc::new(RamStorage::new()),
            &[batch],
            None,
            true,
            &dst,
        )
        .expect("save");
        assert_eq!(n, 1, "one edge should be written");

        let loaded = PropertyGraph::load_database(&dst);
        let q1 = node_of(&loaded, WikidataidQ(1));
        let q2 = node_of(&loaded, WikidataidQ(2));
        let person = node_of(&loaded, WikidataidQ(100));
        let p_name = node_of(&loaded, WikidataidP(10));
        let p_rel = node_of(&loaded, WikidataidP(5));
        let p_since = node_of(&loaded, WikidataidP(20));

        // Edge: row 0 must be (q1, p_rel, q2).
        assert_eq!(loaded.edges().len(), 1);
        assert_eq!(loaded.edges().columns[0].values[0], q1);
        assert_eq!(loaded.edges().columns[1].values[0], p_rel);
        assert_eq!(loaded.edges().columns[2].values[0], q2);

        // Both endpoints keep their label.
        assert_eq!(props_one(loaded.node_labels(), q1), vec![person]);
        assert_eq!(props_one(loaded.node_labels(), q2), vec![person]);

        // Node properties survive, including external strings (re-interned).
        let q1_props = props_of(loaded.node_properties(), q1);
        assert_eq!(q1_props.len(), 1);
        assert_eq!(q1_props[0].0, p_name);
        assert_eq!(
            loaded.node_to_datavalue(q1_props[0].1),
            DvString("alice-a-fairly-long-external-string".to_string())
        );

        // Edge property survives, attached to the new edge id.
        let edge = from_wikidata_id(0, NodeType::AnonymousEdge);
        let edge_props = props_of(loaded.edge_properties(), edge);
        assert_eq!(
            edge_props,
            vec![(p_since, node_of(&loaded, NumberInt(1999)))]
        );
    }

    #[test]
    fn save_property_graph_round_trip_without_properties() {
        let source = source_fixture();
        let batch = match_result(&source);

        let dst_dir = tempfile::tempdir().unwrap();
        let dst = dst_dir.path().join("sub");
        let n = PropertyGraph::save_query_as_database(
            source.clone(),
            Arc::new(RamStorage::new()),
            &[batch],
            None,
            false,
            &dst,
        )
        .expect("save");
        assert_eq!(n, 1);

        let loaded = PropertyGraph::load_database(&dst);
        let q1 = node_of(&loaded, WikidataidQ(1));
        let person = node_of(&loaded, WikidataidQ(100));

        // Edge and labels are present; all properties are omitted.
        assert_eq!(loaded.edges().len(), 1);
        assert_eq!(props_one(loaded.node_labels(), q1), vec![person]);
        assert!(loaded.node_properties().is_empty());
        assert!(loaded.edge_properties().is_empty());
    }

    #[test]
    fn save_refuses_non_empty_target() {
        let source = source_fixture();
        let batch = match_result(&source);

        // Point at a directory that already contains a file.
        let dst_dir = tempfile::tempdir().unwrap();
        std::fs::write(dst_dir.path().join("existing"), b"x").unwrap();

        let result = PropertyGraph::save_query_as_database(
            source,
            Arc::new(RamStorage::new()),
            &[batch],
            None,
            true,
            dst_dir.path(),
        );
        assert!(result.is_err(), "must refuse a non-empty target dir");
    }
}
