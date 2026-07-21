//! Wildcard edge labels for label-less GQL elements.
//!
//! A label-less node or edge (`-[e]->`, `(a)`) matches *any* edge/node. In the UFA it still needs a
//! concrete transition symbol to carry its `var_set`, so it is built over a dedicated **wildcard
//! label** — an opaque [`GraphNode`] that the PMR later expands into the matching graph edges (that
//! resolution is package E/F / colleague work and not done here).
//!
//! **Provisional bit pattern.** The final wildcard encoding will come from the storage engine.
//! Until then we use a sentinel whose type byte (`0x7F`) is an *unassigned*
//! [`NodeType`](crate::storage::node::NodeType) discriminant, so it can never collide with a real
//! node or edge id. Everything funnels through [`wildcard_label`]/[`is_wildcard`] so swapping in the
//! final pattern is a one-line change here.

use crate::storage::node::Node;

use super::GraphNode;

/// Provisional sentinel id for the wildcard label. The high byte `0x7F` is an unassigned
/// `NodeType`, guaranteeing it never matches a real node/edge id. **Replace with the final
/// wildcard pattern once the storage engine defines it.**
const WILDCARD_ID: u64 = 0x7F00_0000_0000_0000;

/// Returns the (forward) wildcard label used for label-less elements.
///
/// Provisional — see the module docs. Direction is handled like any other label via
/// [`GraphNode::reverse`], which toggles the high reverse bit.
pub(crate) fn wildcard_label() -> GraphNode {
    Node { id: WILDCARD_ID }
}

/// Returns `true` if `node` is the wildcard label in either direction (forward or reversed).
///
/// Provisional — see the module docs. Will be superseded by the storage engine's own
/// `is_wildcard` once the final pattern is known.
pub(crate) fn is_wildcard(node: GraphNode) -> bool {
    node == wildcard_label() || node == wildcard_label().reverse()
}
