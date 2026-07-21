//! Property-constraint sentinels and their materialized adjacencies.
//!
//! A path element carrying an inline property spec (`-[x {amount: 500}]->`,
//! `(n {amount: 500})`) is compiled into the UFA over a **constraint sentinel**
//! label instead of its real graph label. The sentinel is an opaque
//! [`GraphNode`] whose low bytes hold a `constraint_id` — an index into the
//! automaton's constraint registry (see [`crate::pmr::UFA::constraints`]).
//!
//! The constraint is realized as a DataFusion logical plan computing exactly the
//! edges/nodes matching *label ∧ property*. In the acyclic case that plan is
//! spliced into the join tree; in the cyclic (PMR) case it is pre-evaluated into
//! a [`MaterializedConstraint`] that [`build_pmr`](crate::pmr::PMR::build_pmr)
//! consults by `constraint_id`.

use crate::storage::node::Node;

use super::GraphNode;

/// Type byte for a constraint sentinel. `0x7E` is an unassigned
/// [`NodeType`](crate::storage::node::NodeType) discriminant (the wildcard uses
/// `0x7F`), so a sentinel never collides with a real node/edge id. The low
/// 7 bytes carry the `constraint_id`.
const CONSTRAINT_TAG: u64 = 0x7E00_0000_0000_0000;
/// Mask selecting the high type byte.
const TAG_MASK: u64 = 0xFF00_0000_0000_0000;
/// Mask selecting the `constraint_id` bits.
const ID_MASK: u64 = 0x00FF_FFFF_FFFF_FFFF;

/// Returns the sentinel label encoding constraint `id`.
///
/// Constraint sentinels have no direction bit — direction is captured in the
/// constraint spec (forward vs reverse ⇒ distinct ids), so a sentinel is never
/// passed through `reverse_all_labels`.
pub(crate) fn constraint_sentinel(id: u32) -> GraphNode {
    Node {
        id: CONSTRAINT_TAG | (id as u64 & ID_MASK),
    }
}

/// Returns `true` if `node` is a constraint sentinel.
pub(crate) fn is_constraint(node: GraphNode) -> bool {
    node.id & TAG_MASK == CONSTRAINT_TAG
}

/// Extracts the `constraint_id` from a sentinel produced by
/// [`constraint_sentinel`]. Only meaningful when [`is_constraint`] is `true`.
pub(crate) fn constraint_id(node: GraphNode) -> u32 {
    (node.id & ID_MASK) as u32
}

/// The precomputed qualifying edges/nodes of one constraint, indexed by
/// `constraint_id` in the slice passed to
/// [`build_pmr`](crate::pmr::PMR::build_pmr).
#[derive(Debug, Clone)]
pub enum MaterializedConstraint {
    /// Qualifying edges as a traversal-source-keyed sorted adjacency.
    Edge(SortedAdjacency),
    /// Qualifying node ids, sorted for binary-search membership.
    Node(Vec<GraphNode>),
}

impl MaterializedConstraint {
    /// Builds a [`MaterializedConstraint::Node`] from qualifying node ids.
    pub fn nodes(mut ids: Vec<GraphNode>) -> Self {
        ids.sort_unstable_by_key(|n| n.id);
        ids.dedup();
        MaterializedConstraint::Node(ids)
    }

    /// Whether the node constraint admits `node` (binary-search membership).
    /// Panics if this is an edge constraint.
    pub fn contains_node(&self, node: GraphNode) -> bool {
        match self {
            MaterializedConstraint::Node(ids) => ids.binary_search_by_key(&node.id, |n| n.id).is_ok(),
            MaterializedConstraint::Edge(_) => {
                panic!("contains_node called on an edge constraint")
            }
        }
    }

    /// The edge adjacency. Panics if this is a node constraint.
    pub fn adjacency(&self) -> &SortedAdjacency {
        match self {
            MaterializedConstraint::Edge(adj) => adj,
            MaterializedConstraint::Node(_) => panic!("adjacency called on a node constraint"),
        }
    }
}

/// Sorted `(from, edge_id, to)` triples for a constrained edge, keyed by `from`
/// — the *traversal-source* in the transition's direction. A reverse edge's plan
/// already swapped source/destination when projecting, so the PMR always looks
/// up by the current node with no direction test and only one ordering.
#[derive(Debug, Clone, Default)]
pub struct SortedAdjacency {
    /// `(from, edge_id, to)`, sorted ascending by `from.id`.
    rows: Vec<(GraphNode, GraphNode, GraphNode)>,
}

impl SortedAdjacency {
    /// Sorts `(from, edge_id, to)` rows by `from` into a lookup structure.
    pub fn from_rows(mut rows: Vec<(GraphNode, GraphNode, GraphNode)>) -> Self {
        rows.sort_unstable_by_key(|(from, _, _)| from.id);
        SortedAdjacency { rows }
    }

    /// Iterates the `(to, edge_id)` neighbours whose `from == node` — the
    /// contiguous run found by binary search. Faithful to parallel edges: all
    /// qualifying rows for `node` are returned.
    pub fn neighbors_of(
        &self,
        node: GraphNode,
    ) -> impl Iterator<Item = (GraphNode, GraphNode)> + '_ {
        let lo = self.rows.partition_point(|(from, _, _)| from.id < node.id);
        self.rows[lo..]
            .iter()
            .take_while(move |(from, _, _)| from.id == node.id)
            .map(|(_, edge_id, to)| (*to, *edge_id))
    }

    /// The distinct `from` keys, in sorted order — used to seed a PMR build over
    /// the whole node universe when the first transition is constrained.
    pub fn distinct_sources(&self) -> impl Iterator<Item = GraphNode> + '_ {
        self.rows
            .iter()
            .map(|(from, _, _)| *from)
            .scan(None, |prev, from| {
                let emit = *prev != Some(from.id);
                *prev = Some(from.id);
                Some((emit, from))
            })
            .filter_map(|(emit, from)| emit.then_some(from))
    }
}
