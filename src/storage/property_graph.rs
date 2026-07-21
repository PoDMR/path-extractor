//! [`PropertyGraph`] — the on-disk property graph storage layer.
//!
//! A [`PropertyGraph`] stores nodes, edges, labels, and properties as a
//! collection of sorted columnar relations.  There are two kinds of relation:
//!
//! * [`SimpleRelation`] — a plain sorted column store, looked up by binary
//!   search.  Used for adjacency lists (edges by source/target) and property
//!   lists (node/edge properties by node/edge ID), whose key spaces can be very
//!   large.
//! * [`IndexedRelation`] — a [`SimpleRelation`] augmented with a hash index
//!   over its first column, giving O(1) dispatch.  Used for relations whose key
//!   spaces are small and fixed (labels, property keys).
//!
//! # Edge IDs
//!
//! Edges do not have explicit IDs in the source data.  During construction,
//! each edge is assigned an [`AnonymousEdge`](crate::storage::node::NodeType::AnonymousEdge)
//! node whose lower 56 bits equal its 0-based row index in [`PropertyGraph::edges`].
//! [`PropertyGraph::edge_row`] recovers that index from any edge ID.
//!
//! # Persistence
//!
//! A [`PropertyGraph`] is serialized as `metadata.json` (via [`serde_json`])
//! plus a set of memory-mapped column files in the same directory.
//! [`PropertyGraph::load_database`] deserializes it; the
//! `create-property-graph` CLI subcommand (via [`builder::ParallelPropertyGraphBuilder`])
//! creates it.

use crate::constants::COLUMN_STORAGE_CAPACITY;
use crate::error::PathExtractorError;
use crate::ext_string::{ExtStringStorage, StringStorage};
use crate::file_vec::FileVec;
use crate::pmr::GraphDB;
use crate::storage::data_types::DataValue;
use crate::storage::indexed_relation::IndexedRelation;
use crate::storage::node::{DataStore, Node, NodeConverter, NodeType, from_wikidata_id};
use crate::storage::property_graph::builder::sort_into_simple_relation;
use crate::storage::relation_graph_db::RelationGraphDb;
use crate::storage::relation_store::RelationStore;
use crate::storage::simple_relation::SimpleRelation;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::fs::OpenOptions;
use std::io::BufReader;
use std::path::Path;
use std::sync::Arc;

pub mod builder;

/// A property graph backed by sorted relations.
///
/// Relations that are looked up by a small set of keys (label, property key)
/// use [`IndexedRelation`] which keeps an in-memory [`HashMap`] for O(1)
/// dispatch.  Relations looked up by node or edge ID — whose key sets can be
/// enormous — use plain [`SimpleRelation`] with binary search so that only
/// the memory-mapped column files consume RAM.
///
/// Edges are stored in a flat [`SimpleRelation`] whose row index is the edge ID
/// (obtainable via [`edge_row`](PropertyGraph::edge_row)).  `edges_by_label` additionally stores
/// `(src, dst)` so that label-filtered scans can be served without touching
/// `edges`.
///
/// [`HashMap`]: ahash::HashMap
#[derive(Serialize, Deserialize)]
pub struct PropertyGraph(Arc<RelationStore>);

/// Names of the relations a [`PropertyGraph`] holds in its [`RelationStore`].
/// They double as the on-disk column-file basenames (see [`builder`]).
pub(crate) mod rel_names {
    /// `[source, label, target]` in row order; row `i` has edge ID `from_wikidata_id(i, AnonymousEdge)`.
    pub const EDGES: &str = "edges";
    /// `[source, edge_id]` sorted by source — binary-searched for outgoing edges.
    pub const EDGES_BY_SOURCE: &str = "edges_by_source";
    /// `[target, edge_id]` sorted by target — binary-searched for incoming edges.
    pub const EDGES_BY_TARGET: &str = "edges_by_target";
    /// `(label → [src, edge_id, dst])` sorted by `[label, src]`.
    pub const EDGES_BY_LABEL: &str = "edges_by_label";
    /// `(label → [dst, edge_id, src])` sorted by `[label, dst]`.
    pub const EDGES_BY_LABEL_DST: &str = "edges_by_label_dst";
    /// `[node, label]` sorted by node — binary-searched for labels of a node.
    pub const NODE_LABELS: &str = "node_labels";
    /// `(label → node)` — all nodes carrying a given label.
    pub const NODE_LABELS_BY_LABEL: &str = "node_labels_by_label";
    /// `[node, key, value]` sorted by node — binary-searched for properties of a node.
    pub const NODE_PROPERTIES: &str = "node_properties";
    /// `(key → [value, node])` — nodes with a given property key, sorted by value
    /// so a property value can be binary-searched.
    pub const NODE_PROPERTIES_BY_KEY: &str = "node_properties_by_key";
    /// `[edge, key, value]` sorted by edge — binary-searched for properties of an edge.
    pub const EDGE_PROPERTIES: &str = "edge_properties";
    /// `(key → [value, edge])` — edges with a given property key, sorted by value
    /// so a property value can be binary-searched.
    pub const EDGE_PROPERTIES_BY_KEY: &str = "edge_properties_by_key";
}

impl PropertyGraph {
    /// Assembles a [`PropertyGraph`] from a [`RelationStore`] holding the
    /// expected relations. Used by [`builder`] after all relations are built.
    pub fn from_store(store: RelationStore) -> Self {
        PropertyGraph(Arc::new(store))
    }

    /// The underlying [`RelationStore`], shared so operators can hold it directly.
    pub fn store(&self) -> &Arc<RelationStore> {
        &self.0
    }

    /// A [`GraphDB`] view of this store for the path engine
    /// (`UFA::from_gql_path` / `PMR::build_pmr`), interpreting `edges_by_label` /
    /// `edges_by_label_dst` as the forward / reverse edge indexes, with edge ids,
    /// identity self-loops (`edges_by_source`), and `node_labels`.
    pub fn graph_view(&self) -> RelationGraphDb {
        RelationGraphDb::property_graph(Arc::clone(&self.0))
    }

    /// `[source, label, target]` in row order; row `i` has edge ID
    /// `from_wikidata_id(i, AnonymousEdge)`.
    pub fn edges(&self) -> &Arc<SimpleRelation<3>> {
        self.0.simple::<3>(rel_names::EDGES)
    }
    /// `[source, edge_id]` sorted by source — binary-searched for outgoing edges.
    pub fn edges_by_source(&self) -> &Arc<SimpleRelation<2>> {
        self.0.simple::<2>(rel_names::EDGES_BY_SOURCE)
    }
    /// `[target, edge_id]` sorted by target — binary-searched for incoming edges.
    pub fn edges_by_target(&self) -> &Arc<SimpleRelation<2>> {
        self.0.simple::<2>(rel_names::EDGES_BY_TARGET)
    }
    /// `(label → [src, edge_id, dst])` sorted by `[label, src]` — label-filtered
    /// edge scan; binary-searchable on src within a label group.
    pub fn edges_by_label(&self) -> &IndexedRelation<3> {
        self.0.indexed::<3>(rel_names::EDGES_BY_LABEL)
    }
    /// `(label → [dst, edge_id, src])` sorted by `[label, dst]` — label-filtered
    /// edge scan; binary-searchable on dst within a label group.
    pub fn edges_by_label_dst(&self) -> &IndexedRelation<3> {
        self.0.indexed::<3>(rel_names::EDGES_BY_LABEL_DST)
    }
    /// `[node, label]` sorted by node — binary-searched for labels of a node.
    pub fn node_labels(&self) -> &Arc<SimpleRelation<2>> {
        self.0.simple::<2>(rel_names::NODE_LABELS)
    }
    /// `(label → node)` — all nodes carrying a given label.
    pub fn node_labels_by_label(&self) -> &IndexedRelation<1> {
        self.0.indexed::<1>(rel_names::NODE_LABELS_BY_LABEL)
    }
    /// `[node, key, value]` sorted by node — binary-searched for properties of a node.
    pub fn node_properties(&self) -> &Arc<SimpleRelation<3>> {
        self.0.simple::<3>(rel_names::NODE_PROPERTIES)
    }
    /// `(key → [value, node])` — nodes with a given property key, sorted by value.
    pub fn node_properties_by_key(&self) -> &IndexedRelation<2> {
        self.0.indexed::<2>(rel_names::NODE_PROPERTIES_BY_KEY)
    }
    /// `[edge, key, value]` sorted by edge — binary-searched for properties of an edge.
    pub fn edge_properties(&self) -> &Arc<SimpleRelation<3>> {
        self.0.simple::<3>(rel_names::EDGE_PROPERTIES)
    }
    /// `(key → [value, edge])` — edges with a given property key, sorted by value.
    pub fn edge_properties_by_key(&self) -> &IndexedRelation<2> {
        self.0.indexed::<2>(rel_names::EDGE_PROPERTIES_BY_KEY)
    }

    /// Whether `node` is part of the graph's active domain: it has an incident
    /// edge (either direction), a label, or a property. Four binary-search
    /// probes over the node-sorted relations — O(log n), usable at plan time.
    pub fn node_exists(&self, node: Node) -> bool {
        [
            rel_names::EDGES_BY_SOURCE,
            rel_names::EDGES_BY_TARGET,
            rel_names::NODE_LABELS,
            rel_names::NODE_PROPERTIES,
        ]
        .iter()
        .any(|rel| !self.0.simple_probe(rel, 0, node, 0).is_empty())
    }

    /// Convert an edge-ID node to its 0-based row index in [`Self::edges`].
    ///
    /// Edge IDs are `AnonymousEdge` nodes whose lower 56 bits hold the row
    /// index directly (assigned as `from_wikidata_id(row, AnonymousEdge)` during
    /// finalize).
    #[inline]
    pub fn edge_row(edge_id: crate::storage::node::Node) -> usize {
        (edge_id.id & crate::storage::node::Node::VALUE_MASK) as usize
    }

    /// Deserialize a [`PropertyGraph`] from `<path>/metadata.json`.
    ///
    /// The file must have been written by the `create-property-graph` subcommand.
    pub fn load_database(path: &std::path::Path) -> PropertyGraph {
        let file = OpenOptions::new()
            .read(true)
            .open(path.join("metadata.json"))
            .unwrap();
        let reader = BufReader::new(file);
        serde_json::from_reader(reader).unwrap()
    }

    /// Attaches reachability-based labels to an existing property graph.
    ///
    /// Each `(label, target)` pair labels every node `n` that reaches the
    /// `target` node along a path whose first edge is `P31` (`instance of`) and
    /// whose following, possibly zero, edges are `P279` (`subclass of`) — i.e.
    /// `n -P31-> u` for some `u` in the reflexive backward `P279*`-closure of
    /// `target`. `label` / `target` are parsed like GQL labels (`Q{n}` / `P{n}`
    /// resolve to Wikidata ids, everything else is a plain string label); brand
    /// new long string labels are interned into the shared string storage.
    ///
    /// Only [`node_labels`](Self::node_labels) (rebuilt) and
    /// [`node_labels_by_label`](Self::node_labels_by_label) (one appended group
    /// per label) are modified. The column files are written under `path`; the
    /// caller is responsible for rewriting `metadata.json` afterwards.
    ///
    /// # Errors
    /// Errors if a label already has a group in `node_labels_by_label` (re-labelling
    /// an existing label is not supported), if the relation store is shared and so
    /// cannot be mutated, or if a `label`/`target` fails to parse.
    pub fn add_reachability_labels(
        &mut self,
        pairs: &[(String, String)],
        path: &Path,
    ) -> Result<(), PathExtractorError> {
        let p31 = from_wikidata_id(31, NodeType::WikidataidP);
        let p279 = from_wikidata_id(279, NodeType::WikidataidP);

        // Phase A + B: compute the node set for each label, and resolve/inter label
        // names to nodes, while only `&self` is needed. `graph_view` clones the store
        // `Arc`, so this must finish (and `graph` be dropped) before `Arc::get_mut`.
        let mut any_new_string = false;
        let mut label_groups: HashMap<Node, HashSet<Node>> = HashMap::new();
        {
            let graph = self.graph_view();
            for (label_name, target_name) in pairs {
                let target = self.datavalue_to_node(&DataValue::from_gql_label(target_name)?);
                let label = self.resolve_or_intern_label(label_name, &mut any_new_string)?;

                // Reflexive backward P279* closure of the target.
                let mut sup: HashSet<Node> = HashSet::from([target]);
                let mut stack = vec![target];
                while let Some(u) = stack.pop() {
                    for &s in graph.subject_by_predicate_object(p279, u) {
                        if sup.insert(s) {
                            stack.push(s);
                        }
                    }
                }

                // One backward P31 hop: every node that is an instance of some class in `sup`.
                let group = label_groups.entry(label).or_default();
                for u in &sup {
                    group.extend(graph.subject_by_predicate_object(p31, *u).iter().copied());
                }
            }
        }

        // Read the existing (node, label) rows before taking a mutable borrow of the
        // store; merge in the new pairs and build the rebuilt `node_labels` relation.
        let new_node_labels = {
            let old = self.0.simple::<2>(rel_names::NODE_LABELS);
            let mut merged: Vec<[Node; 2]> = old.columns[0]
                .values
                .iter()
                .copied()
                .zip(old.columns[1].values.iter().copied())
                .map(|(node, label)| [node, label])
                .collect();
            for (&label, nodes) in &label_groups {
                merged.extend(nodes.iter().map(|&node| [node, label]));
            }
            merged.sort_unstable_by_key(|row| [row[0].id, row[1].id]);
            merged.dedup();

            let mut raw = FileVec::<[Node; 2]>::new(COLUMN_STORAGE_CAPACITY);
            for row in &merged {
                raw.push(*row);
            }
            let name = Self::fresh_relation_basename(path, "node_labels");
            sort_into_simple_relation(&mut raw, path, &name)
        };

        // Phase C: mutate the store.
        let store = Arc::get_mut(&mut self.0).ok_or_else(|| {
            PathExtractorError::InternalError(
                "cannot add node labels to a property graph whose store is in use".into(),
            )
        })?;

        for (&label, nodes) in &label_groups {
            if store
                .indexed::<1>(rel_names::NODE_LABELS_BY_LABEL)
                .index
                .contains_key(&label)
            {
                return Err(PathExtractorError::BadQuery(format!(
                    "label {label:?} already exists in the property graph; \
                     re-labelling an existing label is not supported"
                )));
            }
            let mut rows: Vec<[Node; 1]> = nodes.iter().map(|&node| [node]).collect();
            rows.sort_unstable_by_key(|row| row[0].id);
            store
                .indexed_mut::<1>(rel_names::NODE_LABELS_BY_LABEL)
                .append_group(label, rows)?;
        }

        store.insert_simple(rel_names::NODE_LABELS, new_node_labels);

        // Phase D: fold any newly-interned long strings into the string index so
        // later queries can resolve them.
        if any_new_string {
            self.0.string_storage().finalize();
        }

        Ok(())
    }

    /// Attaches edge-derived properties to an existing property graph.
    ///
    /// Each `(name, predicate)` pair gives every node `n` a property named `name`
    /// for each outgoing edge `n -predicate-> v`, taking the edge's target `v` as
    /// the property value. A node with several such edges gets several values (one
    /// [`node_properties`](Self::node_properties) row per edge). `name` is always
    /// taken as a plain string property key (interned if new); `predicate` is
    /// parsed like a GQL label, so `P{n}` resolves to a Wikidata property id.
    ///
    /// Only [`node_properties`](Self::node_properties) (rebuilt) and
    /// [`node_properties_by_key`](Self::node_properties_by_key) (one appended group
    /// per key) are modified. The column files are written under `path`; the caller
    /// is responsible for rewriting `metadata.json` afterwards.
    ///
    /// # Errors
    /// Errors if a property key already has a group in `node_properties_by_key`
    /// (extending an existing property key is not supported), if the relation store
    /// is shared and so cannot be mutated, or if a `predicate` fails to parse.
    pub fn add_edge_derived_properties(
        &mut self,
        pairs: &[(String, String)],
        path: &Path,
    ) -> Result<(), PathExtractorError> {
        // Phase A + B: collect the (node, value) pairs for each property key and
        // resolve/intern the key names, while only `&self` is needed. `graph_view`
        // clones the store `Arc`, so this must finish (and `graph` be dropped)
        // before `Arc::get_mut`.
        let mut any_new_string = false;
        let mut key_groups: HashMap<Node, HashSet<[Node; 2]>> = HashMap::new();
        {
            let graph = self.graph_view();
            for (name, predicate_name) in pairs {
                let predicate =
                    self.datavalue_to_node(&DataValue::from_gql_label(predicate_name)?);
                let key = self.intern_string_node(name, &mut any_new_string);

                // Every outgoing edge `node -predicate-> value`; the target is the value.
                let (subjects, objects) = graph.subject_object_by_predicate(predicate);
                let group = key_groups.entry(key).or_default();
                for (node, value) in subjects.iter().copied().zip(objects.iter().copied()) {
                    group.insert([node, value]);
                }
            }
        }

        // Read the existing (node, key, value) rows before taking a mutable borrow
        // of the store; merge in the new rows and build the rebuilt `node_properties`.
        let new_node_properties = {
            let old = self.0.simple::<3>(rel_names::NODE_PROPERTIES);
            let mut merged: Vec<[Node; 3]> = old.columns[0]
                .values
                .iter()
                .copied()
                .zip(old.columns[1].values.iter().copied())
                .zip(old.columns[2].values.iter().copied())
                .map(|((node, key), value)| [node, key, value])
                .collect();
            for (&key, rows) in &key_groups {
                merged.extend(rows.iter().map(|&[node, value]| [node, key, value]));
            }
            merged.sort_unstable_by_key(|row| [row[0].id, row[1].id, row[2].id]);
            merged.dedup();

            let mut raw = FileVec::<[Node; 3]>::new(COLUMN_STORAGE_CAPACITY);
            for row in &merged {
                raw.push(*row);
            }
            let name = Self::fresh_relation_basename(path, "node_properties");
            sort_into_simple_relation(&mut raw, path, &name)
        };

        // Phase C: mutate the store.
        let store = Arc::get_mut(&mut self.0).ok_or_else(|| {
            PathExtractorError::InternalError(
                "cannot add node properties to a property graph whose store is in use".into(),
            )
        })?;

        for (&key, rows) in &key_groups {
            // A predicate with no outgoing edges contributes no property; skip it
            // so `append_group` is never called with an empty group.
            if rows.is_empty() {
                continue;
            }
            if store
                .indexed::<2>(rel_names::NODE_PROPERTIES_BY_KEY)
                .index
                .contains_key(&key)
            {
                return Err(PathExtractorError::BadQuery(format!(
                    "property key {key:?} already exists in the property graph; \
                     extending an existing property key is not supported"
                )));
            }
            // `node_properties_by_key` data columns are [value, node], sorted by [value, node].
            let mut index_rows: Vec<[Node; 2]> =
                rows.iter().map(|&[node, value]| [value, node]).collect();
            index_rows.sort_unstable_by_key(|row| [row[0].id, row[1].id]);
            store
                .indexed_mut::<2>(rel_names::NODE_PROPERTIES_BY_KEY)
                .append_group(key, index_rows)?;
        }

        store.insert_simple(rel_names::NODE_PROPERTIES, new_node_properties);

        // Phase D: fold any newly-interned long strings into the string index so
        // later queries can resolve them.
        if any_new_string {
            self.0.string_storage().finalize();
        }

        Ok(())
    }

    /// Resolves a label name to its [`Node`], interning a brand new long string
    /// label into the shared string storage (setting `*any_new_string`).
    ///
    /// `P{n}` / `Q{n}` names resolve to Wikidata ids and are never interned. Plain
    /// string labels are interned manually because
    /// [`NodeConverter::datavalue_to_node`] only *looks up* strings and yields
    /// [`Node::NULL`] for an unknown one.
    fn resolve_or_intern_label(
        &self,
        name: &str,
        any_new_string: &mut bool,
    ) -> Result<Node, PathExtractorError> {
        match DataValue::from_gql_label(name)? {
            DataValue::String(s) => Ok(self.intern_string_node(&s, any_new_string)),
            other => Ok(self.datavalue_to_node(&other)),
        }
    }

    /// Resolves a plain string to its interned [`NodeType::String`] [`Node`],
    /// interning a brand new string into the shared string storage (and setting
    /// `*any_new_string`). Interning is required because
    /// [`NodeConverter::datavalue_to_node`] only *looks up* strings and yields
    /// [`Node::NULL`] for an unknown one.
    fn intern_string_node(&self, s: &str, any_new_string: &mut bool) -> Node {
        let storage = self.0.string_storage();
        let sid = match storage.get_id(s) {
            Some(id) => id,
            None => {
                *any_new_string = true;
                storage.insert_string(s)
            }
        };
        let mut bytes = sid.to_be_bytes();
        bytes[0] = NodeType::String as u8;
        Node {
            id: u64::from_be_bytes(bytes),
        }
    }

    /// Smallest-suffixed basename `<prefix>_<k>` whose `.0` column file does not
    /// yet exist under `path`. Used to write a rebuilt relation to fresh files
    /// instead of overwriting the ones still mmapped by the relation it replaces.
    fn fresh_relation_basename(path: &Path, prefix: &str) -> String {
        (0..)
            .map(|k| format!("{prefix}_{k}"))
            .find(|name| !path.join(format!("{name}.0")).exists())
            .expect("an unused relation basename must exist")
    }
}

impl DataStore for PropertyGraph {
    fn get_string_storage(&self) -> &impl StringStorage {
        self.0.string_storage().as_ref()
    }
}

impl NodeConverter for PropertyGraph {
    fn get_string_storage(&self) -> &impl StringStorage {
        self.0.string_storage().as_ref()
    }
}

impl PropertyGraph {
    /// The persistent string store, shared so a per-query overlay can layer a
    /// temporary store over it (see
    /// [`OverlayStringStorage`](crate::ext_string::OverlayStringStorage)).
    pub fn string_storage_arc(&self) -> Arc<ExtStringStorage> {
        Arc::clone(self.0.string_storage())
    }
}

// The `GraphDB` implementation for the property graph now lives in the shared
// `RelationGraphDb` (see `graph_view` above), parameterised by
// `GraphSchema::property_graph`. It reads `edges_by_label` / `edges_by_label_dst`
// for real edge labels, materialises identity self-loops (a node id used as a
// predicate) via `edges_by_source`, and matches node labels against
// `node_labels`.

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gql::ast::{
        EdgePattern, ElementPattern, ElementPatternFiller, FullEdgePattern, NodePattern, PathFactor,
        PathPatternExpression, PathPrimary,
    };
    use crate::pmr::{GraphDB, GraphNodeSet, PMR, UFA};
    use crate::storage::node::Node;
    use crate::storage::property_graph::builder::ParallelPropertyGraphBuilder;
    use crate::wikidata::json_import::{ParserConfig, import_property_graph_parallel};
    use std::collections::HashSet;
    use std::path::Path;
    use std::sync::{Arc, LazyLock, Mutex};

    /// A bare node pattern `()` — a wildcard single node (zero-edge path).
    fn single_node() -> PathPatternExpression {
        PathPatternExpression::Factor(PathFactor::Primary(PathPrimary::Element(
            ElementPattern::Node(NodePattern {
                filler: ElementPatternFiller { variable: None, label: None, predicate: None },
            }),
        )))
    }

    /// A label-less forward edge pattern `-[]->`, which translates to a wildcard transition.
    fn labelless_right_edge() -> PathPatternExpression {
        PathPatternExpression::Factor(PathFactor::Primary(PathPrimary::Element(
            ElementPattern::Edge(EdgePattern::Full(FullEdgePattern::PointingRight(
                ElementPatternFiller { variable: None, label: None, predicate: None },
            ))),
        )))
    }

    type SharedGraph = (tempfile::TempDir, Arc<PropertyGraph>);

    /// Property graph built once from the test fixture and shared across all
    /// tests in this module. Building the full fixture independently in each
    /// test runs the process out of memory under parallel `cargo test`; sharing
    /// the built graph keeps memory bounded (mirrors `TEST_PG` in the GQL
    /// translator tests). The `tempfile::TempDir` is held alongside the graph so
    /// the on-disk files survive for the graph's lifetime.
    static TEST_GRAPH: LazyLock<Mutex<Option<SharedGraph>>> = LazyLock::new(|| Mutex::new(None));

    fn build_test_graph() -> Arc<PropertyGraph> {
        let mut slot = TEST_GRAPH.lock().unwrap();
        if slot.is_none() {
            let dir = tempfile::tempdir().unwrap();
            let builder = ParallelPropertyGraphBuilder::new(dir.path());
            let path = Path::new(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/tests/data/operator-test-data.json"
            ));
            let graph = Arc::new(import_property_graph_parallel(
                path,
                builder,
                ParserConfig::WdsWithQualifiers,
                &["en".to_owned()],
                false,
            ));
            *slot = Some((dir, graph));
        }
        slot.as_ref().unwrap().1.clone()
    }

    #[test]
    fn node_matches_label_handles_wildcard_identity_and_labels() {
        let g = build_test_graph();
        let gdb = g.graph_view();
        let some_node = g.edges().columns[0].values[0]; // a real source node

        // Wildcard node pattern matches any node.
        assert!(gdb.node_matches_label(some_node, crate::pmr::wildcard_label()));
        // Identity: a node matches itself.
        assert!(gdb.node_matches_label(some_node, some_node));
        // A node carries its own labels (when the fixture has any).
        if let Some(&label) = g.node_labels().columns[1].values.first() {
            let labelled_node = g.node_labels().columns[0].values[0];
            assert!(gdb.node_matches_label(labelled_node, label));
        }
        // A node does not match an unrelated, absent label.
        assert!(!gdb.node_matches_label(some_node, crate::storage::node::Node::NULL));
    }

    #[test]
    fn graphdb_impl_real_edges_and_identity_self_loops() {
        let g = build_test_graph();
        let gdb = g.graph_view();
        assert!(!g.edges().is_empty(), "test fixture should have at least one edge");

        // Pick a real edge from row 0.
        let src = g.edges().columns[0].values[0];
        let label = g.edges().columns[1].values[0];
        let dst = g.edges().columns[2].values[0];

        // Real-edge forward lookup.
        let dsts = gdb.object_by_subject_predicate(src, label);
        assert!(dsts.contains(&dst), "object_by_subject_predicate must yield dst");

        // Real-edge reverse lookup.
        let srcs = gdb.subject_by_predicate_object(label, dst);
        assert!(srcs.contains(&src), "subject_by_predicate_object must yield src");

        // subject_object_by_predicate parallelism + subject sort (the PMR's
        // chunk_by(|(s, _)| s) pattern requires subjects to be sorted within
        // each predicate range).
        let (subs, objs) = gdb.subject_object_by_predicate(label);
        assert_eq!(subs.len(), objs.len());
        assert!(
            subs.windows(2).all(|w| w[0].id <= w[1].id),
            "subjects must be sorted within a predicate range"
        );
        assert!(
            subs.iter().zip(objs.iter()).any(|(s, o)| *s == src && *o == dst),
            "(src, dst) must appear among (subjects, objects)"
        );

        // Identity self-loop on src: src is a Wikidata node, so it appears
        // in edges_by_source and the self-loop (src, src, src) must show up.
        let self_dst = gdb.object_by_subject_predicate(src, src);
        assert_eq!(self_dst, &[src], "identity self-loop must return [src]");
        let self_src = gdb.subject_by_predicate_object(src, src);
        assert_eq!(self_src, &[src]);
        let (self_subs, self_objs) = gdb.subject_object_by_predicate(src);
        assert_eq!(self_subs, &[src]);
        assert_eq!(self_objs, &[src]);

        // Self-loop miss: subject != predicate must yield empty.
        let other = dst; // a different node id
        if other != src {
            assert_eq!(gdb.object_by_subject_predicate(other, src), &[] as &[Node]);
            assert_eq!(gdb.subject_by_predicate_object(src, other), &[] as &[Node]);
        }

        // Unknown predicate that's neither a real label nor a known node id.
        // Use NULL — it is reserved and won't be an edge label or a Q-id.
        let unknown = Node::NULL;
        let (a, b) = gdb.subject_object_by_predicate(unknown);
        assert!(a.is_empty() && b.is_empty());
        assert!(gdb.object_by_subject_predicate(src, unknown).is_empty());
        assert!(gdb.subject_by_predicate_object(unknown, dst).is_empty());

        // Reverse-predicate delegation: forward and reverse must agree on the
        // opposite-direction lookup.
        let rev = label.reverse();
        assert_eq!(
            gdb.object_by_subject_predicate(dst, rev),
            gdb.subject_by_predicate_object(label, dst),
        );
        assert_eq!(
            gdb.subject_by_predicate_object(rev, src),
            gdb.object_by_subject_predicate(src, label),
        );

        // subject_object_by_predicate on a reversed predicate returns the
        // forward (subject, object) pairs with endpoints swapped.
        let (rev_subs, rev_objs) = gdb.subject_object_by_predicate(rev);
        assert_eq!(rev_subs, objs, "reversed subjects must equal forward objects");
        assert_eq!(rev_objs, subs, "reversed objects must equal forward subjects");
    }

    #[test]
    fn object_edge_by_subject_predicate_returns_edge_ids() {
        let g = build_test_graph();
        let gdb = g.graph_view();
        assert!(!g.edges().is_empty(), "test fixture should have at least one edge");

        let src = g.edges().columns[0].values[0];
        let label = g.edges().columns[1].values[0];
        let dst = g.edges().columns[2].values[0];

        // Each returned edge id must round-trip through `edge_row` to an `edges`
        // row `(source, label, target)`. `expected` maps a returned object to
        // the `(source, target)` its edge row should have.
        let assert_edges_match =
            |objects: &[Node], edges: &[Node], expected: &dyn Fn(Node) -> (Node, Node)| {
                assert_eq!(objects.len(), edges.len(), "slices must be parallel");
                for (obj, &edge) in objects.iter().zip(edges.iter()) {
                    let row = PropertyGraph::edge_row(edge);
                    let (exp_src, exp_dst) = expected(*obj);
                    assert_eq!(g.edges().columns[0].values[row], exp_src, "edge source");
                    assert_eq!(g.edges().columns[1].values[row], label, "edge label");
                    assert_eq!(g.edges().columns[2].values[row], exp_dst, "edge target");
                }
            };

        // Forward: objects half must equal the existing API; each edge row is
        // `(src, label, obj)`.
        let (objects, edges) = gdb.object_edge_by_subject_predicate(src, label);
        assert_eq!(objects, gdb.object_by_subject_predicate(src, label));
        assert!(objects.contains(&dst));
        assert_edges_match(objects, edges, &|obj| (src, obj));

        // Reverse: objects half is the source endpoints; each edge row is
        // `(obj, label, dst)`.
        let rev = label.reverse();
        let (rev_objects, rev_edges) = gdb.object_edge_by_subject_predicate(dst, rev);
        assert_eq!(rev_objects, gdb.object_by_subject_predicate(dst, rev));
        assert!(rev_objects.contains(&src));
        assert_edges_match(rev_objects, rev_edges, &|obj| (obj, dst));

        // Identity self-loop: node stands in for both object and edge.
        assert_eq!(gdb.object_edge_by_subject_predicate(src, src), (&[src][..], &[src][..]));

        // Unknown predicate yields two empty slices.
        let (a, b) = gdb.object_edge_by_subject_predicate(src, Node::NULL);
        assert!(a.is_empty() && b.is_empty());
    }

    #[test]
    fn edge_labels_returns_distinct_forward_labels() {
        let g = build_test_graph();
        let got: HashSet<Node> = g.graph_view().edge_labels().into_iter().collect();
        let expected: HashSet<Node> = g.edges().columns[1].values.iter().copied().collect();
        assert!(!expected.is_empty(), "test fixture should have at least one edge label");
        assert_eq!(got, expected, "edge_labels must be the distinct forward labels");
    }

    /// All (source, target) edge endpoint pairs in the fixture, deduplicated.
    fn all_edge_pairs(g: &PropertyGraph) -> HashSet<(Node, Node)> {
        g.edges().columns[0]
            .values
            .iter()
            .copied()
            .zip(g.edges().columns[2].values.iter().copied())
            .collect()
    }

    #[test]
    fn wildcard_edge_pmr_matches_all_edges() {
        // `-[]->` is a wildcard transition; evaluating it over all nodes must yield every
        // edge of the graph regardless of label. Exercises the wildcard expansion in the
        // initial-node phase of `build_pmr` (subject_object_by_predicate).
        let g = build_test_graph();
        let gdb = g.graph_view();
        let ufa = UFA::from_gql_path(&labelless_right_edge(), &gdb).unwrap();
        let pmr = PMR::build_pmr(&gdb, &ufa, &GraphNodeSet::All, &GraphNodeSet::All, &[]);

        let (subs, objs) = pmr.compute_res_tuples();
        let got: HashSet<(Node, Node)> =
            subs.iter().copied().zip(objs.iter().copied()).collect();

        let expected = all_edge_pairs(&g);
        assert!(!expected.is_empty(), "fixture should have edges");
        assert_eq!(got, expected, "wildcard edge must match all edges");
    }

    #[test]
    fn zero_edge_path_allowed_for_restricted_start_yields_self_pair() {
        // `()` is a zero-edge path (a single node, source == target). It is rejected only in
        // combination with an unrestricted (`All`) start set; with a restricted (`Some`) start set
        // it is allowed, and the BFS yields the self-pair `(n, n)` for each matching start node.
        let g = build_test_graph();
        let gdb = g.graph_view();
        let ufa = UFA::from_gql_path(&single_node(), &gdb).unwrap();
        assert!(ufa.accepts_zero_edge_path(), "`()` must be detected as a zero-edge path");

        let n = g.edges().columns[0].values[0]; // a real node
        let pmr = PMR::build_pmr(
            &gdb,
            &ufa,
            &GraphNodeSet::Some(HashSet::from([n])),
            &GraphNodeSet::All,
            &[],
        );
        let (subs, objs) = pmr.compute_res_tuples();
        let got: HashSet<(Node, Node)> =
            subs.iter().copied().zip(objs.iter().copied()).collect();
        assert!(
            got.contains(&(n, n)),
            "zero-edge path with a restricted start must yield the self-pair (n, n)"
        );
    }

    #[test]
    fn wildcard_edge_pmr_bfs_branch_with_restricted_sources() {
        // A restricted initial node set routes `build_pmr` through its BFS phase, so the
        // single wildcard edge is evaluated via `object_by_subject_predicate` (the BFS
        // call site) rather than `subject_object_by_predicate`. With every source node in
        // the initial set the result must still be all edges.
        let g = build_test_graph();
        let gdb = g.graph_view();
        let sources: HashSet<Node> = g.edges().columns[0].values.iter().copied().collect();

        let ufa = UFA::from_gql_path(&labelless_right_edge(), &gdb).unwrap();
        let pmr = PMR::build_pmr(
            &gdb,
            &ufa,
            &GraphNodeSet::Some(sources),
            &GraphNodeSet::All,
            &[],
        );

        let (subs, objs) = pmr.compute_res_tuples();
        let got: HashSet<(Node, Node)> =
            subs.iter().copied().zip(objs.iter().copied()).collect();

        let expected = all_edge_pairs(&g);
        assert!(!expected.is_empty(), "fixture should have edges");
        assert_eq!(got, expected, "wildcard edge (BFS branch) must match all edges");
    }

    /// Builds a tiny property graph with a `P31`/`P279*` structure:
    /// `Q100 -P31-> Q50 -P279-> Q5`, `Q101 -P31-> Q5`, and `Q300 -P31-> Q200`.
    fn build_synthetic_graph() -> (tempfile::TempDir, PropertyGraph) {
        use crate::storage::builder::PropertyGraphBuilder;
        let dir = tempfile::tempdir().unwrap();
        let builder = ParallelPropertyGraphBuilder::new(dir.path());
        let p31 = from_wikidata_id(31, crate::storage::node::NodeType::WikidataidP);
        let p279 = from_wikidata_id(279, crate::storage::node::NodeType::WikidataidP);
        let q = |n: u64| from_wikidata_id(n, crate::storage::node::NodeType::WikidataidQ);
        {
            let mut b = builder.get_storage_builder();
            b.insert_edge(q(100), p31, q(50));
            b.insert_edge(q(50), p279, q(5));
            b.insert_edge(q(101), p31, q(5));
            b.insert_edge(q(300), p31, q(200));
        }
        (dir, builder.finalize())
    }

    #[test]
    fn add_reachability_labels_labels_instances_and_survives_reload() {
        use crate::storage::data_types::DataValue;
        use crate::storage::node::{NodeConverter, NodeType, from_wikidata_id};

        let (dir, mut pg) = build_synthetic_graph();
        let q = |n: u64| from_wikidata_id(n, NodeType::WikidataidQ);
        let pairs = vec![
            ("human".to_string(), "Q5".to_string()),
            // 10-byte label → spills into external string storage, exercising the
            // interning + string-storage re-finalize path.
            ("settlement".to_string(), "Q200".to_string()),
        ];
        pg.add_reachability_labels(&pairs, dir.path()).unwrap();

        let human = pg.datavalue_to_node(&DataValue::String("human".into()));
        let settlement = pg.datavalue_to_node(&DataValue::String("settlement".into()));
        assert_ne!(settlement, Node::NULL, "long label must be interned");

        let group = |g: &PropertyGraph, label: Node| -> HashSet<Node> {
            g.store()
                .indexed_group(rel_names::NODE_LABELS_BY_LABEL, label, 0)
                .unwrap()
                .iter()
                .copied()
                .collect()
        };

        // `human` labels the direct instance (Q101) and the instance-of-a-subclass (Q100).
        assert_eq!(group(&pg, human), HashSet::from([q(100), q(101)]));
        // `settlement` labels only the direct instance of Q200.
        assert_eq!(group(&pg, settlement), HashSet::from([q(300)]));

        // node_labels was rebuilt: every labelled node maps to its label there too.
        assert!(
            pg.store()
                .simple_probe(rel_names::NODE_LABELS, 0, q(100), 1)
                .contains(&human)
        );
        assert!(
            pg.store()
                .simple_probe(rel_names::NODE_LABELS, 0, q(300), 1)
                .contains(&settlement)
        );

        // Persist and reload: the newly interned long label must resolve to the
        // same node, proving the string index was re-finalized on disk.
        let file = std::fs::File::create(dir.path().join("metadata.json")).unwrap();
        serde_json::to_writer(std::io::BufWriter::new(file), &pg).unwrap();
        drop(pg);

        let pg2 = PropertyGraph::load_database(dir.path());
        let settlement2 = pg2.datavalue_to_node(&DataValue::String("settlement".into()));
        assert_eq!(settlement2, settlement, "reloaded long label resolves identically");
        assert_eq!(group(&pg2, settlement2), HashSet::from([q(300)]));
        assert_eq!(
            group(&pg2, pg2.datavalue_to_node(&DataValue::String("human".into()))),
            HashSet::from([q(100), q(101)]),
        );
    }

    #[test]
    fn add_reachability_labels_rejects_existing_label() {
        let (dir, mut pg) = build_synthetic_graph();
        let pairs = vec![("human".to_string(), "Q5".to_string())];
        pg.add_reachability_labels(&pairs, dir.path()).unwrap();
        // Re-adding the same label must error rather than corrupt the group.
        let err = pg.add_reachability_labels(&pairs, dir.path()).unwrap_err();
        assert!(format!("{err}").contains("already exists"));
    }

    /// Builds a tiny property graph exercising a multi-valued predicate:
    /// `Q100 -P106-> Q50`, `Q100 -P106-> Q51`, `Q101 -P106-> Q52`, and
    /// `Q300 -P31-> Q200` (Q300 has no `P106` edge).
    fn build_edge_property_graph() -> (tempfile::TempDir, PropertyGraph) {
        use crate::storage::builder::PropertyGraphBuilder;
        let dir = tempfile::tempdir().unwrap();
        let builder = ParallelPropertyGraphBuilder::new(dir.path());
        let p106 = from_wikidata_id(106, crate::storage::node::NodeType::WikidataidP);
        let p31 = from_wikidata_id(31, crate::storage::node::NodeType::WikidataidP);
        let q = |n: u64| from_wikidata_id(n, crate::storage::node::NodeType::WikidataidQ);
        {
            let mut b = builder.get_storage_builder();
            b.insert_edge(q(100), p106, q(50));
            b.insert_edge(q(100), p106, q(51));
            b.insert_edge(q(101), p106, q(52));
            b.insert_edge(q(300), p31, q(200));
        }
        (dir, builder.finalize())
    }

    #[test]
    fn add_edge_derived_properties_materializes_targets_and_survives_reload() {
        use crate::storage::data_types::DataValue;
        use crate::storage::node::{NodeConverter, NodeType, from_wikidata_id};

        let (dir, mut pg) = build_edge_property_graph();
        let q = |n: u64| from_wikidata_id(n, NodeType::WikidataidQ);
        // 10-byte name → spills into external string storage, exercising the
        // interning + string-storage re-finalize path.
        let pairs = vec![("occupation".to_string(), "P106".to_string())];
        pg.add_edge_derived_properties(&pairs, dir.path()).unwrap();

        let occupation = pg.datavalue_to_node(&DataValue::String("occupation".into()));
        assert_ne!(occupation, Node::NULL, "long property name must be interned");

        // node_properties_by_key group: (node, value) pairs for the key. Its data
        // columns are [value, node], so read col 0 as value and col 1 as node.
        let key_pairs = |g: &PropertyGraph, key: Node| -> HashSet<(Node, Node)> {
            let (values, nodes) = g
                .store()
                .indexed_group_pair(rel_names::NODE_PROPERTIES_BY_KEY, key, 0, 1)
                .unwrap();
            nodes.iter().copied().zip(values.iter().copied()).collect()
        };
        // Every outgoing P106 edge becomes a (node, target) property row.
        assert_eq!(
            key_pairs(&pg, occupation),
            HashSet::from([(q(100), q(50)), (q(100), q(51)), (q(101), q(52))]),
        );

        // node_properties was rebuilt: the multi-valued node carries both values.
        let values_of = |g: &PropertyGraph, node: Node| -> HashSet<Node> {
            g.store()
                .simple_probe(rel_names::NODE_PROPERTIES, 0, node, 2)
                .iter()
                .copied()
                .collect()
        };
        assert_eq!(values_of(&pg, q(100)), HashSet::from([q(50), q(51)]));
        assert_eq!(values_of(&pg, q(101)), HashSet::from([q(52)]));
        // Q300 has no P106 edge, so it gets no property.
        assert!(values_of(&pg, q(300)).is_empty());

        // Persist and reload: the newly interned long name must resolve to the
        // same node, proving the string index was re-finalized on disk.
        let file = std::fs::File::create(dir.path().join("metadata.json")).unwrap();
        serde_json::to_writer(std::io::BufWriter::new(file), &pg).unwrap();
        drop(pg);

        let pg2 = PropertyGraph::load_database(dir.path());
        let occupation2 = pg2.datavalue_to_node(&DataValue::String("occupation".into()));
        assert_eq!(occupation2, occupation, "reloaded name resolves identically");
        assert_eq!(
            key_pairs(&pg2, occupation2),
            HashSet::from([(q(100), q(50)), (q(100), q(51)), (q(101), q(52))]),
        );
    }

    #[test]
    fn add_edge_derived_properties_rejects_existing_key() {
        let (dir, mut pg) = build_edge_property_graph();
        let pairs = vec![("occupation".to_string(), "P106".to_string())];
        pg.add_edge_derived_properties(&pairs, dir.path()).unwrap();
        // Re-adding the same property key must error rather than corrupt the group.
        let err = pg.add_edge_derived_properties(&pairs, dir.path()).unwrap_err();
        assert!(format!("{err}").contains("already exists"));
    }
}
