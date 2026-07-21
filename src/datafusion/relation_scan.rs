//! [`RelationScan`] — a single, storage-agnostic logical scan node.
//!
//! The GQL translator lowers its single-relation scans (labeled edge lookups,
//! node-label lookups, property lookups) to this one
//! [`UserDefinedLogicalNodeCore`]. It carries an `Arc<RelationStore>` plus a
//! fully-resolved access description ([`RelationAccess`]) — relation name, key
//! `Node`s, and column projection — so the physical planner
//! ([`RelationScanPlanner`](crate::datafusion::query_planner)) can lower it to an
//! [`IndexedScanExec`](crate::datafusion::operator_relation) /
//! [`SimpleScanExec`](crate::datafusion::operator_relation) without any reference
//! to `Storage` / `PropertyGraph`. This shared node was the seed of the now-landed
//! path-operator merge (the two path nodes are unified as
//! [`PathPlanNode`](crate::datafusion::path_plan_node::PathPlanNode)).

use crate::storage::node::Node;
use crate::storage::relation_store::RelationStore;
use crate::storage::simple_relation::ProjectedColumn;
use core::fmt;
use core::fmt::Formatter;
use datafusion_common::DFSchemaRef;
use datafusion_expr::{Expr, LogicalPlan, UserDefinedLogicalNodeCore};
use std::hash::{Hash, Hasher};
use std::sync::Arc;

/// A reference to a [`RelationStore`] embedded in a logical plan node.
///
/// [`RelationStore`] is not `PartialEq`/`Eq`/`Hash`, but the surrounding node
/// needs those traits for plan deduplication. Equality and hashing are defined
/// by **pointer identity** of the inner `Arc` (a query uses exactly one store,
/// so this is the natural identity), mirroring
/// [`DriverRef`](crate::datafusion::path_plan_node::DriverRef).
#[derive(Clone)]
pub struct RelStoreRef(pub Arc<RelationStore>);

impl fmt::Debug for RelStoreRef {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        write!(f, "RelStoreRef")
    }
}

impl PartialEq for RelStoreRef {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

impl Eq for RelStoreRef {}

impl Hash for RelStoreRef {
    fn hash<H: Hasher>(&self, state: &mut H) {
        (Arc::as_ptr(&self.0) as *const () as usize).hash(state);
    }
}

/// How a [`RelationScan`] reads its relation.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum RelationAccess {
    /// Probe an [`IndexedRelation`](crate::storage::indexed_relation::IndexedRelation):
    /// `keys[0]` dispatches via the hash index, `keys[1..]` narrow the range by
    /// binary search; `projection` selects data columns to emit. Indexed relations
    /// always store the edge id, so no synthesis is needed here.
    Indexed {
        /// Lookup key values, in index order (hash key first).
        keys: Vec<Node>,
        /// Data-column indices to emit, in output order.
        projection: Vec<usize>,
    },
    /// Full-range scan of a [`SimpleRelation`](crate::storage::simple_relation::SimpleRelation),
    /// emitting `projection` columns (stored or synthesized). Callers that need
    /// distinct rows wrap the node in a [`LogicalPlan::Distinct`].
    Simple {
        /// Columns to emit, in output order.
        projection: Vec<ProjectedColumn>,
    },
    /// Gather the edges incident to a single node id, in O(degree): binary-search
    /// the anchor relation ([`RelationScan::relation`], `edges_by_source` or
    /// `edges_by_target`, layout `[key, edge_id]`) for `key`, then dereference each
    /// `edge_id` into `edges_relation` (`edges`, layout `[source, label, target]`).
    /// Emits a fixed 3-column batch `(graph_source, edge_id, graph_target)`; the
    /// translator applies direction/endpoint selection via a `Projection`.
    IncidentEdges {
        /// Name of the `edges` relation to dereference edge ids into.
        edges_relation: String,
        /// The anchor node id to look up in [`RelationScan::relation`].
        key: Node,
    },
}

/// A logical plan node that scans one relation of a [`RelationStore`].
#[derive(Clone, PartialEq, Eq, Hash)]
pub struct RelationScan {
    /// Output schema: one column per emitted relation column.
    schema: DFSchemaRef,
    /// The store this scan reads from.
    store: RelStoreRef,
    /// Name of the relation within the store.
    relation: String,
    /// How the relation is accessed (indexed probe vs. simple scan).
    access: RelationAccess,
}

impl RelationScan {
    /// Builds a leaf `RelationScan` node.
    pub fn new(
        store: Arc<RelationStore>,
        relation: impl Into<String>,
        access: RelationAccess,
        schema: DFSchemaRef,
    ) -> Self {
        Self {
            schema,
            store: RelStoreRef(store),
            relation: relation.into(),
            access,
        }
    }

    /// The store this scan reads from.
    pub fn store(&self) -> &Arc<RelationStore> {
        &self.store.0
    }

    /// The relation name within the store.
    pub fn relation(&self) -> &str {
        &self.relation
    }

    /// The access description (indexed probe vs. simple scan).
    pub fn access(&self) -> &RelationAccess {
        &self.access
    }

    /// The output schema. Inherent accessor to avoid the ambiguity between
    /// [`UserDefinedLogicalNodeCore::schema`] and the blanket
    /// [`UserDefinedLogicalNode::schema`](datafusion_expr::UserDefinedLogicalNode) at call sites.
    pub fn schema_ref(&self) -> &DFSchemaRef {
        &self.schema
    }
}

impl fmt::Debug for RelationScan {
    /// Formats using [`UserDefinedLogicalNodeCore::fmt_for_explain`] so debug
    /// output matches the EXPLAIN representation.
    fn fmt(&self, f: &mut Formatter) -> fmt::Result {
        UserDefinedLogicalNodeCore::fmt_for_explain(self, f)
    }
}

impl UserDefinedLogicalNodeCore for RelationScan {
    fn name(&self) -> &str {
        "RelationScan"
    }

    /// A `RelationScan` is always a leaf.
    fn inputs(&self) -> Vec<&LogicalPlan> {
        vec![]
    }

    fn schema(&self) -> &DFSchemaRef {
        &self.schema
    }

    /// A `RelationScan` carries no rewritable expressions.
    fn expressions(&self) -> Vec<Expr> {
        vec![]
    }

    fn fmt_for_explain(&self, f: &mut Formatter) -> fmt::Result {
        match &self.access {
            RelationAccess::Indexed { keys, projection } => write!(
                f,
                "RelationScan(indexed {}, keys={:?}, proj={:?})",
                self.relation, keys, projection
            ),
            RelationAccess::Simple { projection } => {
                write!(f, "RelationScan(simple {}, proj={:?})", self.relation, projection)
            }
            RelationAccess::IncidentEdges { edges_relation, key } => write!(
                f,
                "RelationScan(incident {}[{:?}] -> {})",
                self.relation, key, edges_relation
            ),
        }
    }

    fn with_exprs_and_inputs(
        &self,
        _exprs: Vec<Expr>,
        _inputs: Vec<LogicalPlan>,
    ) -> datafusion_common::Result<Self> {
        // Leaf node with no rewritable expressions or inputs.
        Ok(self.clone())
    }
}

impl PartialOrd for RelationScan {
    /// Not used for plan ordering; the optimizer orders joins by cardinality.
    fn partial_cmp(&self, _other: &Self) -> Option<std::cmp::Ordering> {
        None
    }
}

impl From<RelationScan> for LogicalPlan {
    /// Wraps the node in a [`LogicalPlan::Extension`].
    fn from(node: RelationScan) -> Self {
        LogicalPlan::Extension(datafusion_expr::Extension {
            node: Arc::new(node),
        })
    }
}
