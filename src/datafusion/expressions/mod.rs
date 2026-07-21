//! DataFusion scalar expressions specific to the engine, such as casting computed
//! values back into the `Node`-id representation used throughout the relational stack.
pub mod data_to_node;
pub mod node_cast;
