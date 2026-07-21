//! [`RelationGraphDb`] — a single [`GraphDB`] implementation over a
//! [`RelationStore`], shared by the RDF and property-graph (GQL) stacks.
//!
//! Both backends encode a graph as sorted, hash-indexed edge relations; every
//! `GraphDB` method is the same algorithm — hash `index.get(predicate)` →
//! `binary_search` within the group → return borrowed column slices. The two
//! stacks differ only in (a) which relation, (b) which column holds which
//! endpoint, and (c) three capability gates: edge ids, identity self-loops, and
//! node-label lookup. Those differences are captured in a small static
//! [`GraphSchema`] descriptor, so one impl serves both. The property-graph
//! layout conceptually **subsumes** RDF: RDF is "2-column edge relations with no
//! edge-id column, no self-loops, and no node labels".
//!
//! Terminology follows the trait's RDF convention `subject -predicate-> object`;
//! for a property graph `subject`/`object` are the source/target node ids and
//! `predicate` is the edge label. Column roles in [`EdgeIndex`] are expressed in
//! these global (forward) terms, so the forward and reverse indexes are
//! structurally identical — the forward index is searched by `subject_col`, the
//! reverse index by `object_col`.

use crate::constants::{PATH_RELATION_POS, PATH_RELATION_PSO};
use crate::ext_string::StringStorage;
use crate::pmr::{GraphDB, GraphNode, is_wildcard};
use crate::storage::data_types::DataValue;
use crate::storage::node::{Node, NodeConverter};
use crate::storage::relation_store::RelationStore;
use std::sync::Arc;

/// Column roles of one edge index, in global (forward) terms: `subject` is the
/// edge source, `object` the edge target, regardless of which index this is.
#[derive(Clone, Debug)]
struct EdgeIndex {
    /// Relation name in the store.
    relation: &'static str,
    /// Data column holding the source (subject) node id.
    subject_col: usize,
    /// Data column holding the target (object) node id.
    object_col: usize,
    /// Data column holding the edge id, or `None` if the backend has no edge ids.
    edge_col: Option<usize>,
}

/// Descriptor for a node-label relation (`[.., node, .., label, ..]`), sorted by
/// the node column so a node's labels can be binary-searched.
#[derive(Clone, Debug)]
struct NodeLabelIndex {
    /// Relation name in the store.
    relation: &'static str,
    /// Sorted column holding the node id.
    node_col: usize,
    /// Column holding the label carried by that node.
    label_col: usize,
}

/// Static description of how a [`RelationStore`]'s relations encode a graph.
#[derive(Clone, Debug)]
pub struct GraphSchema {
    /// Subject-sorted forward index, keyed by predicate/label.
    forward: EdgeIndex,
    /// Object-sorted reverse index, keyed by predicate/label.
    reverse: EdgeIndex,
    /// Relation to materialise identity self-loops from (source-sorted), or
    /// `None` when the backend has no identity-self-loop predicates (RDF).
    self_loop_source: Option<&'static str>,
    /// Node-label relation, or `None` when the backend has no node labels (RDF).
    node_labels: Option<NodeLabelIndex>,
    /// Label-keyed node relation (`[label, node]`, hash-indexed by label) for
    /// enumerating all nodes carrying a label, or `None` for RDF. The node id is
    /// data column 0 of the group.
    nodes_by_label: Option<&'static str>,
    /// Whether edges carry stable ids (`object_edge_by_subject_predicate`).
    has_edge_ids: bool,
}

impl GraphSchema {
    /// Descriptor for the RDF triple store: 2-column `edges_PSO` (`[subject,
    /// object]`) / `edges_POS` (`[object, subject]`), no edge ids, self-loops, or
    /// node labels.
    pub fn rdf() -> Self {
        GraphSchema {
            forward: EdgeIndex {
                relation: PATH_RELATION_PSO,
                subject_col: 0,
                object_col: 1,
                edge_col: None,
            },
            reverse: EdgeIndex {
                relation: PATH_RELATION_POS,
                subject_col: 1,
                object_col: 0,
                edge_col: None,
            },
            self_loop_source: None,
            node_labels: None,
            nodes_by_label: None,
            has_edge_ids: false,
        }
    }

    /// Descriptor for the property graph: 3-column `edges_by_label` (`[src,
    /// edge_id, dst]`) / `edges_by_label_dst` (`[dst, edge_id, src]`), with edge
    /// ids, identity self-loops via `edges_by_source`, and `node_labels`.
    pub fn property_graph() -> Self {
        use crate::storage::property_graph::rel_names;
        GraphSchema {
            forward: EdgeIndex {
                relation: rel_names::EDGES_BY_LABEL,
                subject_col: 0,
                object_col: 2,
                edge_col: Some(1),
            },
            reverse: EdgeIndex {
                relation: rel_names::EDGES_BY_LABEL_DST,
                subject_col: 2,
                object_col: 0,
                edge_col: Some(1),
            },
            self_loop_source: Some(rel_names::EDGES_BY_SOURCE),
            node_labels: Some(NodeLabelIndex {
                relation: rel_names::NODE_LABELS,
                node_col: 0,
                label_col: 1,
            }),
            nodes_by_label: Some(rel_names::NODE_LABELS_BY_LABEL),
            has_edge_ids: true,
        }
    }
}

/// A [`GraphDB`] view over an [`Arc<RelationStore>`], parameterised by a
/// [`GraphSchema`]. Both `Storage::graph_view` and `PropertyGraph::graph_view`
/// hand one out; the path engine (`UFA::from_rpq`, `PMR::build_pmr`) runs over it
/// unchanged for either stack.
#[derive(Clone)]
pub struct RelationGraphDb {
    /// The underlying relation store the graph is read from.
    store: Arc<RelationStore>,
    /// Static description of how `store`'s relations encode the graph.
    schema: GraphSchema,
}

impl RelationGraphDb {
    /// Wraps `store` with the given `schema`.
    pub fn new(store: Arc<RelationStore>, schema: GraphSchema) -> Self {
        Self { store, schema }
    }

    /// A view interpreting `store` as an RDF triple store.
    pub fn rdf(store: Arc<RelationStore>) -> Self {
        Self::new(store, GraphSchema::rdf())
    }

    /// A view interpreting `store` as a property graph.
    pub fn property_graph(store: Arc<RelationStore>) -> Self {
        Self::new(store, GraphSchema::property_graph())
    }

    /// One-element slice `[node]` for the identity self-loop at `node`, if this
    /// backend has self-loops and `node` appears as an edge source; else `None`.
    fn self_loop(&self, node: Node) -> Option<&[Node]> {
        let source = self.schema.self_loop_source?;
        // `edges_by_source` is `[source, edge_id]`, sorted by the source column.
        self.store.simple_singleton(source, 0, node)
    }
}

impl NodeConverter for RelationGraphDb {
    fn get_string_storage(&self) -> &impl StringStorage {
        self.store.string_storage().as_ref()
    }
}

impl GraphDB for RelationGraphDb {
    fn subject_object_by_predicate(&self, predicate: GraphNode) -> (&[GraphNode], &[GraphNode]) {
        if predicate.is_reverse() {
            // A reversed edge `s -p̄-> o` is the forward edge `o -p-> s`, so the
            // (subject, object) pairs are the forward pairs with the endpoints
            // swapped. Self-loops are symmetric, so the swap is a no-op there.
            let (subjects, objects) = self.subject_object_by_predicate(predicate.reverse());
            return (objects, subjects);
        }
        let f = &self.schema.forward;
        if let Some(pair) =
            self.store
                .indexed_group_pair(f.relation, predicate, f.subject_col, f.object_col)
        {
            pair
        } else if let Some(slice) = self.self_loop(predicate) {
            (slice, slice)
        } else {
            (&[], &[])
        }
    }

    fn object_by_subject_predicate(
        &self,
        subject: GraphNode,
        predicate: GraphNode,
    ) -> &[GraphNode] {
        if predicate.is_reverse() {
            return self.subject_by_predicate_object(predicate.reverse(), subject);
        }
        let f = &self.schema.forward;
        if let Some(objects) =
            self.store
                .indexed_probe(f.relation, predicate, f.subject_col, subject, f.object_col)
        {
            objects
        } else if subject == predicate {
            self.self_loop(predicate).unwrap_or(&[])
        } else {
            &[]
        }
    }

    fn object_edge_by_subject_predicate(
        &self,
        subject: GraphNode,
        predicate: GraphNode,
    ) -> (&[GraphNode], &[GraphNode]) {
        // Forward: search the forward index by subject, return (object, edge).
        // Reverse: search the reverse index by object (dst) for `subject`,
        // return (subject-side sources, edge). The two are symmetric.
        let (idx, key, search_col, result_col) = if predicate.is_reverse() {
            let r = &self.schema.reverse;
            (r, predicate.reverse(), r.object_col, r.subject_col)
        } else {
            let f = &self.schema.forward;
            (f, predicate, f.subject_col, f.object_col)
        };
        let edge_col = idx
            .edge_col
            .expect("object_edge_by_subject_predicate requires a backend with edge ids");
        if let Some(pair) = self.store.indexed_probe_pair(
            idx.relation,
            key,
            search_col,
            subject,
            result_col,
            edge_col,
        ) {
            pair
        } else if subject == key {
            match self.self_loop(key) {
                Some(slice) => (slice, slice),
                None => (&[], &[]),
            }
        } else {
            (&[], &[])
        }
    }

    fn subject_by_predicate_object(&self, predicate: GraphNode, object: GraphNode) -> &[GraphNode] {
        if predicate.is_reverse() {
            return self.object_by_subject_predicate(object, predicate.reverse());
        }
        let r = &self.schema.reverse;
        if let Some(subjects) =
            self.store
                .indexed_probe(r.relation, predicate, r.object_col, object, r.subject_col)
        {
            subjects
        } else if object == predicate {
            self.self_loop(predicate).unwrap_or(&[])
        } else {
            &[]
        }
    }

    fn node_matches_label(&self, node: GraphNode, label: GraphNode) -> bool {
        if is_wildcard(label) {
            return true; // wildcard node pattern matches any node
        }
        if node == label {
            return true; // identity label (the node itself)
        }
        match &self.schema.node_labels {
            Some(nl) => self
                .store
                .simple_probe(nl.relation, nl.node_col, node, nl.label_col)
                .contains(&label),
            None => false, // RDF has no node labels
        }
    }

    fn edge_labels(&self) -> Vec<GraphNode> {
        self.store.indexed_keys(self.schema.forward.relation)
    }

    fn nodes_with_label(&self, label: GraphNode) -> Vec<GraphNode> {
        match self.schema.nodes_by_label {
            // `node_labels_by_label` is `[label, node]`, hash-indexed by label; the
            // node id is data column 0 of the matched group.
            Some(relation) => self
                .store
                .indexed_group(relation, label, 0)
                .map(<[GraphNode]>::to_vec)
                .unwrap_or_default(),
            None => Vec::new(),
        }
    }

    fn data_value_to_graph_node(&self, data_value: &DataValue) -> GraphNode {
        self.datavalue_to_node(data_value)
    }

    fn has_edge_ids(&self) -> bool {
        self.schema.has_edge_ids
    }
}
