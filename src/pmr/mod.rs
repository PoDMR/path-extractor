#![allow(dead_code)]
//! Path Multiset Representations (PMRs) and the building blocks needed to construct them.
//!
//! The central data structure is [`PMR`], a compact graph over `(UFA-state, graph-node)`
//! pairs that represents all paths in a graph database matching a regular path query (RPQ);
//! the result `(source, target)` endpoint pairs are read off it.  Construction proceeds in
//! two stages:
//!
//! 1. The path pattern is compiled into a [`UFA`] (Unambiguous Finite Automaton) by
//!    [`UFA::from_gql_path`].
//! 2. The UFA is combined with the graph database via [`PMR::build_pmr`], which performs a
//!    breadth-first traversal, materializing only the nodes and edges that can actually be
//!    reached.

use std::collections::HashSet;

use crate::storage::{data_types::DataValue, node::Node};

mod constraint;
#[allow(clippy::module_inception)]
mod pmr;
mod ufa;
mod variables;
mod wildcard;

pub use pmr::PMR;
#[allow(unused_imports)]
pub use pmr::{PathMode, PathTuple};
#[allow(unused_imports)]
pub(crate) use pmr::{PathEnumerator, WalkEnum};
pub use ufa::UFA;
pub(crate) use ufa::maybe_dump_ufa;
#[allow(unused_imports)]
pub(crate) use ufa::{
    ConstraintSpec, EdgeDir, ElementWhere, TransitionKind, UfaLinearPath, UfaShape, UfaStep,
};
#[allow(unused_imports)]
pub(crate) use ufa::{
    collect_gql_edge_variables, collect_gql_path_variables, register_collected_variables,
};
#[allow(unused_imports)]
pub(crate) use variables::{VarKind, VariableRegistry};
#[allow(unused_imports)]
pub(crate) use constraint::{
    MaterializedConstraint, SortedAdjacency, constraint_id, constraint_sentinel, is_constraint,
};
#[allow(unused_imports)]
pub(crate) use wildcard::{is_wildcard, wildcard_label};

/// A node in the underlying graph database, represented as a [`Node`] ID.
pub type GraphNode = Node;

/// A state identifier used inside a [`UFA`]. `u32` leaves ample headroom for the intermediate
/// states created by the wildcard wrap, the phase-product alternation merge, and determinisation.
type UFANodeID = u32;

/// Abstraction over a graph database required by the PMR construction.
///
/// Terminology (the method names use the RDF triple convention `subject -predicate-> object`):
/// for a property graph, `subject`/`object` are the **source / target node ids** of an edge and
/// `predicate` is the **edge label**. Returned `GraphNode`s are graph **ids** (node ids, or edge
/// ids where noted), never labels.
pub trait GraphDB {
    /// All edges with the given **edge label** `predicate`, as parallel `(source-node-ids,
    /// target-node-ids)` slices — entry `i` of each forms one edge. Used to seed the PMR over the
    /// whole node universe.
    // TODO: What was the type of the return value supposed to be? A slice or index range?
    fn subject_object_by_predicate(&self, predicate: GraphNode) -> (&[GraphNode], &[GraphNode]);

    /// The **target node ids** reachable from source node `subject` via **edge label** `predicate`.
    fn object_by_subject_predicate(&self, subject: GraphNode, predicate: GraphNode)
    -> &[GraphNode];

    /// Like [`object_by_subject_predicate`](Self::object_by_subject_predicate), but also returns the
    /// **edge id** traversed to reach each target. Returns parallel `(target-node-ids, edge-ids)`
    /// slices; entry `i` of each forms one match. Direction is taken from `predicate` (the
    /// implementation checks [`GraphNode::is_reverse`] and uses the reverse index).
    ///
    /// Only the property-graph backend tracks edge ids; the RDF backend has no edges and panics.
    fn object_edge_by_subject_predicate(
        &self,
        subject: GraphNode,
        predicate: GraphNode,
    ) -> (&[GraphNode], &[GraphNode]);

    /// The **source node ids** from which target node `object` is reachable via **edge label**
    /// `predicate`.
    fn subject_by_predicate_object(&self, predicate: GraphNode, object: GraphNode) -> &[GraphNode];

    /// Whether the graph node `node` matches the **node pattern** `label`, i.e. whether a
    /// node-kind UFA transition labelled `label` may stay at `node`.
    ///
    /// Matches when `label` is the wildcard ([`is_wildcard`] — any node),
    /// when `node` carries `label` as one of its node labels, or for identity labels when
    /// `node == label`. Returns no edge id (a node match stays at the same graph node, whose id is
    /// `node`).
    fn node_matches_label(&self, node: GraphNode, label: GraphNode) -> bool;

    /// Returns all distinct **forward** edge labels (predicates) present in the graph.
    ///
    /// Used by PMR construction to expand a wildcard transition (`is_wildcard`) into the
    /// union over every label. Order is unspecified. Excludes identity self-loops, so a
    /// wildcard matches only real edges.
    fn edge_labels(&self) -> Vec<GraphNode>;

    /// All graph nodes carrying the node **label** `label`.
    ///
    /// Used to seed a PMR build from a label-restricted endpoint (e.g. `(a:Person)`).
    /// The default returns empty, for backends without node labels (RDF).
    fn nodes_with_label(&self, _label: GraphNode) -> Vec<GraphNode> {
        Vec::new()
    }

    /// Converts a [`DataValue`] (e.g. a Wikidata IRI) into its internal [`GraphNode`] ID.
    fn data_value_to_graph_node(&self, data_value: &DataValue) -> GraphNode;

    /// Whether this backend can identify individual graph edges by an **edge id** via
    /// [`object_edge_by_subject_predicate`](Self::object_edge_by_subject_predicate).
    ///
    /// A property graph does (returns `true`); the RDF backend has no edge ids (triple
    /// semantics) and returns the default `false`. [`PMR::build_pmr`](crate::pmr::PMR::build_pmr)
    /// uses this to decide whether to record real edge ids in the PMR edge payloads or a
    /// harmless placeholder — the latter is never materialised for RDF.
    fn has_edge_ids(&self) -> bool {
        false
    }
}

/// A set of graph nodes that is either a specific finite subset or the entire node universe.
pub enum GraphNodeSet {
    /// A finite, explicitly enumerated set of graph nodes.
    Some(HashSet<GraphNode>),
    /// Represents all graph nodes; membership tests always return `true`.
    All,
}

impl GraphNodeSet {
    /// Returns `true` if `graph_node` is a member of this set.
    pub(crate) fn contains(&self, graph_node: &GraphNode) -> bool {
        match self {
            GraphNodeSet::Some(set) => set.contains(graph_node),
            GraphNodeSet::All => true,
        }
    }
}
