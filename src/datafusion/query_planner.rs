//! The query planner for the GQL execution stack.
//!
//! [`PathExtractorQueryPlanner`] is the single [`QueryPlanner`] implementation. It
//! registers two [`ExtensionPlanner`]s for the logical extension nodes:
//!
//! * [`PathPlanner`] — lowers the [`PathPlanNode`] (GQL quantified `MATCH`) to
//!   [`PathExec`], reading the store indirectly through the node's embedded
//!   [`PathDriver`](crate::datafusion::operator_path::PathDriver).
//! * [`RelationScanPlanner`] — lowers
//!   [`RelationScan`] nodes emitted
//!   by the translator, using the store each node carries. Property lookups and
//!   two-hop cover scans both arrive here.

use crate::datafusion::operator_path::PathExec;
use crate::datafusion::path_plan_node::PathPlanNode;
use async_trait::async_trait;
use datafusion::execution::SessionState;
use datafusion::execution::context::QueryPlanner;
use datafusion::physical_planner::{DefaultPhysicalPlanner, ExtensionPlanner, PhysicalPlanner};
use datafusion_expr::{LogicalPlan, UserDefinedLogicalNode};
use datafusion_physical_plan::ExecutionPlan;
use std::sync::Arc;

use crate::datafusion::operator_relation::{EdgeLookupExec, IndexedScanExec, SimpleScanExec};
use crate::datafusion::relation_scan::{RelationAccess, RelationScan};

/// QueryPlanner for GQL queries.
///
/// Storage-free: the path engine obtains its store through the [`PathDriver`]
/// captured at translation time, and [`RelationScan`] nodes carry their own store.
/// The planner only registers the two extension planners.
///
/// [`PathDriver`]: crate::datafusion::operator_path::PathDriver
#[derive(Debug, Default)]
pub struct PathExtractorQueryPlanner;

impl PathExtractorQueryPlanner {
    /// Creates a new [`PathExtractorQueryPlanner`].
    pub fn new() -> Self {
        Self
    }
}

#[async_trait]
impl QueryPlanner for PathExtractorQueryPlanner {
    /// Given a `LogicalPlan`, create an `ExecutionPlan` suitable for execution.
    async fn create_physical_plan(
        &self,
        logical_plan: &LogicalPlan,
        session_state: &SessionState,
    ) -> datafusion_common::Result<Arc<dyn ExecutionPlan>> {
        DefaultPhysicalPlanner::with_extension_planners(vec![
            Arc::new(PathPlanner) as Arc<dyn ExtensionPlanner + Send + Sync>,
            Arc::new(RelationScanPlanner),
        ])
        .create_physical_plan(logical_plan, session_state)
        .await
    }
}

/// [`ExtensionPlanner`] that lowers the [`PathPlanNode`] logical node to the
/// [`PathExec`] physical operator.
///
/// Storage-free: it reads the [`PathDriver`](crate::datafusion::operator_path::PathDriver)
/// (graph view + compiled UFA) and projection config directly off the node, and
/// attaches the already-planned `physical_inputs` (GQL property-constraint plans)
/// as children.
pub struct PathPlanner;

#[async_trait]
impl ExtensionPlanner for PathPlanner {
    async fn plan_extension(
        &self,
        _planner: &dyn PhysicalPlanner,
        node: &dyn UserDefinedLogicalNode,
        _logical_inputs: &[&LogicalPlan],
        physical_inputs: &[Arc<dyn ExecutionPlan>],
        _session_state: &SessionState,
    ) -> datafusion_common::Result<Option<Arc<dyn ExecutionPlan>>> {
        let Some(path_node) = node.as_any().downcast_ref::<PathPlanNode>() else {
            return Ok(None);
        };
        let schema = Arc::new(path_node.schema.as_arrow().clone());
        Ok(Some(Arc::new(PathExec::new(
            path_node.driver.0.clone(),
            path_node.output,
            path_node.mode,
            schema,
            path_node.src_const,
            path_node.dst_const,
            path_node.extra_vars.clone(),
            path_node.reg.0.clone(),
            physical_inputs.to_vec(),
        ))))
    }
}

/// [`ExtensionPlanner`] that lowers [`RelationScan`] nodes to the generic
/// [`IndexedScanExec`] / [`SimpleScanExec`] / [`EdgeLookupExec`] physical operators.
///
/// It reads the [`RelationStore`](crate::storage::relation_store::RelationStore)
/// from the node itself, so it holds no storage.
struct RelationScanPlanner;

#[async_trait]
impl ExtensionPlanner for RelationScanPlanner {
    async fn plan_extension(
        &self,
        _planner: &dyn PhysicalPlanner,
        node: &dyn UserDefinedLogicalNode,
        _logical_inputs: &[&LogicalPlan],
        _physical_inputs: &[Arc<dyn ExecutionPlan>],
        _session_state: &SessionState,
    ) -> datafusion_common::Result<Option<Arc<dyn ExecutionPlan>>> {
        let Some(scan) = node.as_any().downcast_ref::<RelationScan>() else {
            return Ok(None);
        };
        let schema = Arc::new(scan.schema_ref().as_arrow().clone());
        let store = scan.store().clone();
        let relation = scan.relation().to_string();
        let exec: Arc<dyn ExecutionPlan> = match scan.access() {
            RelationAccess::Indexed { keys, projection } => Arc::new(IndexedScanExec::new(
                store,
                relation,
                keys.clone(),
                projection.clone(),
                schema,
            )),
            RelationAccess::Simple { projection } => Arc::new(SimpleScanExec::new(
                store,
                relation,
                projection.clone(),
                schema,
            )),
            RelationAccess::IncidentEdges {
                edges_relation,
                key,
            } => Arc::new(EdgeLookupExec::new(
                store,
                relation,
                edges_relation.clone(),
                *key,
                schema,
            )),
        };
        Ok(Some(exec))
    }
}
