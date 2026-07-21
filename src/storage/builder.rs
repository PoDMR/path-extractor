//! This module contains the builder trait used to construct a database.

use crate::storage::node::{DataStore, Node};

/// A [PropertyGraphBuilder] constructs a property graph storage engine.
///
/// The four insert methods correspond directly to the four relations of the
/// property graph model: edges (with label), node labels, node properties,
/// and edge properties.
pub trait PropertyGraphBuilder: DataStore {
    /// The type of the constructed property graph engine.
    type MyStorageEngine;

    /// Creates a directed, labeled edge from `source` to `target` and returns
    /// a new node that identifies the edge itself.
    fn insert_edge(&mut self, source: Node, label: Node, target: Node) -> Node;

    /// Assigns `label` to `node`.
    fn insert_node_label(&mut self, node: Node, label: Node);

    /// Assigns the property `(key, value)` to `node`.
    fn insert_node_property(&mut self, node: Node, key: Node, value: Node);

    /// Assigns the property `(key, value)` to `edge`.
    fn insert_edge_property(&mut self, edge: Node, key: Node, value: Node);

    /// Finalizes construction and returns the storage engine.
    fn finalize(self) -> Self::MyStorageEngine;
}
