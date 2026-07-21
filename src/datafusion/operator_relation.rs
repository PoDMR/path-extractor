//! Storage-agnostic physical scan operators over a [`RelationStore`].
//!
//! These two leaf operators replace the family of stack-specific scans
//! (triple-pattern, labeled edge, node-label, property scans) with generic
//! access driven entirely by data carried in the logical plan:
//!
//! - [`IndexedScanExec`] probes a named [`IndexedRelation`](crate::storage::indexed_relation::IndexedRelation)
//!   with a key vector and a column projection.
//! - [`SimpleScanExec`] projects columns of a named [`SimpleRelation`](crate::storage::simple_relation::SimpleRelation)
//!   over its full row range.
//!
//! Both hold only an `Arc<RelationStore>` and resolve nothing at execution time —
//! all `Node` values (keys) and relation names are decided by the translator at
//! plan time. This is what lets a single `RelationScan` logical node lower to
//! these operators under the GQL planner.

use crate::storage::node::Node;
use crate::storage::relation_store::RelationStore;
use crate::storage::simple_relation::ProjectedColumn;
use arrow::datatypes::SchemaRef;
use arrow::record_batch::RecordBatch;
use async_trait::async_trait;
use datafusion::{
    error::Result,
    execution::context::TaskContext,
    physical_expr::{EquivalenceProperties, PhysicalSortExpr, expressions::Column as DFColumn},
    physical_plan::{
        DisplayAs, DisplayFormatType, ExecutionPlan, Partitioning, PlanProperties,
        RecordBatchStream, SendableRecordBatchStream,
    },
};
use datafusion_common::DataFusionError;
use datafusion_physical_plan::execution_plan::{Boundedness, EmissionType, SchedulingType};
use futures::Stream;
use std::any::Any;
use std::fmt;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};

/// Builds the standard single-partition, bounded, final-emission plan properties
/// used by both scan operators (no claimed ordering — conservative and correct
/// for any relation/projection).
fn scan_properties(schema: SchemaRef) -> PlanProperties {
    properties_with_equivalences(EquivalenceProperties::new(schema))
}

/// Wraps `eq_properties` in the partitioning / emission / boundedness shared by every
/// leaf scan.
fn properties_with_equivalences(eq_properties: EquivalenceProperties) -> PlanProperties {
    PlanProperties::new(
        eq_properties,
        Partitioning::UnknownPartitioning(1),
        EmissionType::Final,
        Boundedness::Bounded,
    )
    .with_scheduling_type(SchedulingType::Cooperative)
}

/// Plan properties claiming the emitted columns are lexicographically sorted, ascending.
fn sorted_scan_properties(schema: SchemaRef, columns: usize) -> PlanProperties {
    let ordering: Vec<PhysicalSortExpr> = (0..columns)
        .map(|i| PhysicalSortExpr::new_default(Arc::new(DFColumn::new(schema.field(i).name(), i))))
        .collect();
    properties_with_equivalences(EquivalenceProperties::new_with_orderings(
        schema,
        [ordering],
    ))
}

/// Plan properties for an [`IndexedScanExec`], advertising the relation's sortedness
/// whenever the projection preserves it.
///
/// Within one key group an [`IndexedRelation`](crate::storage::indexed_relation::IndexedRelation)'s
/// data columns are sorted lexicographically. `keys[0]` selects the group and each further
/// key pins one leading data column to a constant, so the rows that survive are still sorted
/// by the *remaining* columns, in order. Emitting those columns from where the keys stop —
/// i.e. `projection == [keys.len()-1, keys.len(), …]` — therefore yields output sorted
/// lexicographically by the emitted columns.
///
/// Any other projection (reordered, or skipping a column) breaks the prefix property, so no
/// ordering is claimed. This is what lets DataFusion merge-join two two-hop cover scans, or
/// two triple-pattern scans, without an intervening sort.
fn indexed_scan_properties(
    schema: SchemaRef,
    keys: &[Node],
    projection: &[usize],
) -> PlanProperties {
    let pinned = keys.len() - 1;
    let is_sorted_prefix = !projection.is_empty()
        && projection
            .iter()
            .copied()
            .eq(pinned..pinned + projection.len());

    if !is_sorted_prefix {
        return scan_properties(schema);
    }
    sorted_scan_properties(schema, projection.len())
}

/// Plan properties for a [`SimpleScanExec`], advertising the relation's sortedness whenever
/// the projection preserves it.
///
/// Every [`SimpleRelation`](crate::storage::simple_relation::SimpleRelation) in a store is
/// laid out sorted lexicographically by all of its columns — an invariant the store already
/// relies on (see
/// [`RelationStore::insert_simple`](crate::storage::relation_store::RelationStore::insert_simple)).
/// A full scan therefore emits rows in that order, and the emitted columns are lex-sorted
/// when they are:
///
/// * `Data(0), Data(1), …` — a prefix of the sort key, in order; or
/// * such a prefix followed by [`ProjectedColumn::EdgeId`], which is the row index and so
///   strictly increases. That breaks every remaining tie, which is why any further columns
///   after it may be claimed too (they are never reached when comparing two rows).
///
/// Skipping or reordering a stored column loses the property, and nothing is claimed. This
/// lets a full `edges` scan feed a merge join, and a `node_labels` scan feed a streaming
/// `Distinct`, without an intervening sort.
fn simple_scan_properties(schema: SchemaRef, projection: &[ProjectedColumn]) -> PlanProperties {
    // Leading columns that are `Data(0), Data(1), …` — the sort-key prefix.
    let prefix = projection
        .iter()
        .zip(0..)
        .take_while(|(column, i)| matches!(column, ProjectedColumn::Data(d) if d == i))
        .count();

    let is_sorted = !projection.is_empty()
        && (prefix == projection.len()
            || matches!(projection[prefix], ProjectedColumn::EdgeId));

    if !is_sorted {
        return scan_properties(schema);
    }
    sorted_scan_properties(schema, projection.len())
}

/// A stream that yields a single pre-computed [`RecordBatch`] once.
struct SingleBatchStream {
    /// Schema of the emitted batch.
    schema: SchemaRef,
    /// The batch (or error) to yield; taken on the first poll.
    batch: Option<Result<RecordBatch>>,
}

impl RecordBatchStream for SingleBatchStream {
    fn schema(&self) -> SchemaRef {
        self.schema.clone()
    }
}

impl Stream for SingleBatchStream {
    type Item = Result<RecordBatch>;

    fn poll_next(mut self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        Poll::Ready(self.batch.take())
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// IndexedScanExec
// ─────────────────────────────────────────────────────────────────────────────

/// Physical operator that probes a named [`IndexedRelation`](crate::storage::indexed_relation::IndexedRelation).
#[derive(Debug)]
pub(crate) struct IndexedScanExec {
    /// Cached plan properties.
    cache: PlanProperties,
    /// The relation store the scan reads from.
    store: Arc<RelationStore>,
    /// Name of the indexed relation to probe.
    relation: String,
    /// Lookup key: `keys[0]` dispatches via the hash index, `keys[1..]` narrow the
    /// range by binary search on successive data columns.
    keys: Vec<Node>,
    /// Indices (into the relation's data columns) to emit, in output order.
    projection: Vec<usize>,
    /// Output schema.
    schema: SchemaRef,
}

impl IndexedScanExec {
    /// Creates a new [`IndexedScanExec`].
    pub(crate) fn new(
        store: Arc<RelationStore>,
        relation: String,
        keys: Vec<Node>,
        projection: Vec<usize>,
        schema: SchemaRef,
    ) -> Self {
        Self {
            cache: indexed_scan_properties(schema.clone(), &keys, &projection),
            store,
            relation,
            keys,
            projection,
            schema,
        }
    }
}

impl DisplayAs for IndexedScanExec {
    fn fmt_as(&self, t: DisplayFormatType, f: &mut fmt::Formatter) -> fmt::Result {
        match t {
            DisplayFormatType::Default | DisplayFormatType::Verbose => write!(
                f,
                "IndexedScanExec({}, keys={:?}, proj={:?})",
                self.relation, self.keys, self.projection
            ),
            DisplayFormatType::TreeRender => write!(f, "IndexedScan: {}", self.relation),
        }
    }
}

#[async_trait]
impl ExecutionPlan for IndexedScanExec {
    fn name(&self) -> &str {
        "IndexedScanExec"
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn properties(&self) -> &PlanProperties {
        &self.cache
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![]
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        if children.is_empty() {
            Ok(self)
        } else {
            Err(DataFusionError::Plan(
                "IndexedScanExec must not have children!".into(),
            ))
        }
    }

    fn execute(
        &self,
        _partition: usize,
        _context: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        let batch = self
            .store
            .indexed_record_batch(&self.relation, self.schema.clone(), &self.keys, &self.projection)
            .map_err(DataFusionError::from);
        Ok(Box::pin(SingleBatchStream {
            schema: self.schema.clone(),
            batch: Some(batch),
        }))
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// SimpleScanExec
// ─────────────────────────────────────────────────────────────────────────────

/// Physical operator that projects columns of a named
/// [`SimpleRelation`](crate::storage::simple_relation::SimpleRelation) over its
/// full row range.
#[derive(Debug)]
pub(crate) struct SimpleScanExec {
    /// Cached plan properties.
    cache: PlanProperties,
    /// The relation store the scan reads from.
    store: Arc<RelationStore>,
    /// Name of the simple relation to scan.
    relation: String,
    /// Columns to emit, in output order (stored or synthesized).
    projection: Vec<ProjectedColumn>,
    /// Output schema.
    schema: SchemaRef,
}

impl SimpleScanExec {
    /// Creates a new [`SimpleScanExec`].
    pub(crate) fn new(
        store: Arc<RelationStore>,
        relation: String,
        projection: Vec<ProjectedColumn>,
        schema: SchemaRef,
    ) -> Self {
        Self {
            cache: simple_scan_properties(schema.clone(), &projection),
            store,
            relation,
            projection,
            schema,
        }
    }
}

impl DisplayAs for SimpleScanExec {
    fn fmt_as(&self, t: DisplayFormatType, f: &mut fmt::Formatter) -> fmt::Result {
        match t {
            DisplayFormatType::Default | DisplayFormatType::Verbose => {
                write!(f, "SimpleScanExec({}, proj={:?})", self.relation, self.projection)
            }
            DisplayFormatType::TreeRender => write!(f, "SimpleScan: {}", self.relation),
        }
    }
}

#[async_trait]
impl ExecutionPlan for SimpleScanExec {
    fn name(&self) -> &str {
        "SimpleScanExec"
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn properties(&self) -> &PlanProperties {
        &self.cache
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![]
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        if children.is_empty() {
            Ok(self)
        } else {
            Err(DataFusionError::Plan(
                "SimpleScanExec must not have children!".into(),
            ))
        }
    }

    fn execute(
        &self,
        _partition: usize,
        _context: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        let end = self.store.simple_len(&self.relation);
        let batch = self
            .store
            .simple_record_batch(&self.relation, self.schema.clone(), &self.projection, 0, end)
            .map_err(DataFusionError::from);
        Ok(Box::pin(SingleBatchStream {
            schema: self.schema.clone(),
            batch: Some(batch),
        }))
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// EdgeLookupExec
// ─────────────────────────────────────────────────────────────────────────────

/// Physical operator that gathers the edges incident to a single node id, in
/// O(degree): it binary-searches the anchor relation (`edges_by_source` /
/// `edges_by_target`, `[key, edge_id]`) for `key`, then dereferences each edge id
/// into the `edges` relation (`[source, label, target]`). It always emits a fixed
/// 3-column `(graph_source, edge_id, graph_target)` batch; the translator selects
/// direction and output columns with a surrounding projection.
#[derive(Debug)]
pub(crate) struct EdgeLookupExec {
    /// Cached plan properties.
    cache: PlanProperties,
    /// The relation store the scan reads from.
    store: Arc<RelationStore>,
    /// Anchor relation to probe by key (`edges_by_source` or `edges_by_target`).
    anchor_relation: String,
    /// The `edges` relation edge ids are dereferenced into.
    edges_relation: String,
    /// The anchor node id to look up.
    key: Node,
    /// Output schema: three `UInt64` columns `(graph_source, edge_id, graph_target)`.
    schema: SchemaRef,
}

impl EdgeLookupExec {
    /// Creates a new [`EdgeLookupExec`].
    pub(crate) fn new(
        store: Arc<RelationStore>,
        anchor_relation: String,
        edges_relation: String,
        key: Node,
        schema: SchemaRef,
    ) -> Self {
        Self {
            cache: scan_properties(schema.clone()),
            store,
            anchor_relation,
            edges_relation,
            key,
            schema,
        }
    }
}

impl DisplayAs for EdgeLookupExec {
    fn fmt_as(&self, t: DisplayFormatType, f: &mut fmt::Formatter) -> fmt::Result {
        match t {
            DisplayFormatType::Default | DisplayFormatType::Verbose => write!(
                f,
                "EdgeLookupExec({}[{:?}] -> {})",
                self.anchor_relation, self.key, self.edges_relation
            ),
            DisplayFormatType::TreeRender => write!(f, "EdgeLookup: {}", self.anchor_relation),
        }
    }
}

#[async_trait]
impl ExecutionPlan for EdgeLookupExec {
    fn name(&self) -> &str {
        "EdgeLookupExec"
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn properties(&self) -> &PlanProperties {
        &self.cache
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![]
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        if children.is_empty() {
            Ok(self)
        } else {
            Err(DataFusionError::Plan(
                "EdgeLookupExec must not have children!".into(),
            ))
        }
    }

    fn execute(
        &self,
        _partition: usize,
        _context: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        let batch = self
            .store
            .incident_edges(
                &self.anchor_relation,
                &self.edges_relation,
                self.key,
                self.schema.clone(),
            )
            .map_err(DataFusionError::from);
        Ok(Box::pin(SingleBatchStream {
            schema: self.schema.clone(),
            batch: Some(batch),
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::builder::PropertyGraphBuilder;
    use crate::storage::node::DataStore;
    use crate::storage::data_types::DataValue;
    use crate::storage::property_graph::builder::ParallelPropertyGraphBuilder;
    use crate::storage::property_graph::rel_names;
    use arrow::array::UInt64Array;
    use arrow::datatypes::{DataType, Field, Schema};
    use datafusion::prelude::SessionContext;
    use futures::StreamExt;

    /// A small property graph whose relations exercise every arity a `SimpleScanExec`
    /// projection can see. Edges are inserted in an order that is *not* the sorted one, so
    /// a relation that failed to sort itself would be caught below.
    fn test_store() -> (tempfile::TempDir, Arc<RelationStore>) {
        let dir = tempfile::tempdir().unwrap();
        let par = ParallelPropertyGraphBuilder::new(dir.path());
        let mut builder = par.get_storage_builder();

        let q = |b: &mut crate::storage::property_graph::builder::Builder<'_>, id: u64| {
            b.store_data(DataValue::WikidataidQ(id))
        };
        let p = |b: &mut crate::storage::property_graph::builder::Builder<'_>, id: u64| {
            b.store_data(DataValue::WikidataidP(id))
        };

        for (s, l, t) in [(7u64, 3u64, 2u64), (1, 9, 8), (7, 1, 5), (1, 9, 3), (4, 2, 6)] {
            let (s, l, t) = (q(&mut builder, s), p(&mut builder, l), q(&mut builder, t));
            let edge = builder.insert_edge(s, l, t);
            let key = p(&mut builder, 100);
            builder.insert_edge_property(edge, key, s);
        }
        for (n, l) in [(7u64, 5u64), (1, 2), (1, 1), (4, 9)] {
            let (n, l) = (q(&mut builder, n), q(&mut builder, l));
            builder.insert_node_label(n, l);
            let key = p(&mut builder, 200);
            builder.insert_node_property(n, key, l);
        }
        drop(builder);

        let pg = par.finalize();
        (dir, pg.store().clone())
    }

    /// Executes `exec` and returns its single batch as rows of `u64` node ids.
    fn rows(exec: SimpleScanExec) -> Vec<Vec<u64>> {
        let ctx = SessionContext::new();
        let rt = tokio::runtime::Builder::new_current_thread().build().unwrap();
        rt.block_on(async {
            let mut stream = exec.execute(0, ctx.task_ctx()).unwrap();
            let mut out = Vec::new();
            while let Some(batch) = stream.next().await {
                let batch = batch.unwrap();
                let columns: Vec<&UInt64Array> = (0..batch.num_columns())
                    .map(|c| batch.column(c).as_any().downcast_ref().unwrap())
                    .collect();
                for i in 0..batch.num_rows() {
                    out.push(columns.iter().map(|c| c.value(i)).collect());
                }
            }
            out
        })
    }

    fn scan(store: &Arc<RelationStore>, relation: &str, projection: Vec<ProjectedColumn>) -> SimpleScanExec {
        let schema = Arc::new(Schema::new(
            (0..projection.len())
                .map(|i| Field::new(format!("c{i}"), DataType::UInt64, false))
                .collect::<Vec<_>>(),
        ));
        SimpleScanExec::new(store.clone(), relation.to_string(), projection, schema)
    }

    /// Every projection we claim an ordering for must actually emit lexicographically
    /// non-decreasing rows. A false claim is worse than no claim: DataFusion would drop a
    /// required sort and silently return wrong results.
    #[test]
    fn claimed_orderings_hold_on_real_data() {
        use ProjectedColumn::{Data, EdgeId};
        let (_dir, store) = test_store();

        let cases: Vec<(&str, Vec<ProjectedColumn>)> = vec![
            // A prefix of the sort key.
            (rel_names::NODE_LABELS, vec![Data(0)]),
            (rel_names::NODE_LABELS, vec![Data(0), Data(1)]),
            (rel_names::EDGES, vec![Data(0)]),
            (rel_names::EDGES, vec![Data(0), Data(1)]),
            (rel_names::EDGES, vec![Data(0), Data(1), Data(2)]),
            (rel_names::NODE_PROPERTIES, vec![Data(0), Data(1), Data(2)]),
            (rel_names::EDGE_PROPERTIES, vec![Data(0), Data(1)]),
            // The row index, which strictly increases and so breaks every tie.
            (rel_names::EDGES, vec![EdgeId]),
            (rel_names::EDGES, vec![Data(0), EdgeId]),
            // What `full_edges_scan` emits: `Data(1)` is skipped, but `EdgeId` precedes it.
            (rel_names::EDGES, vec![Data(0), EdgeId, Data(2)]),
        ];

        for (relation, projection) in cases {
            let exec = scan(&store, relation, projection.clone());
            assert!(
                exec.properties().output_ordering().is_some(),
                "expected an ordering for {relation} {projection:?}"
            );
            let emitted = rows(exec);
            assert!(!emitted.is_empty(), "{relation} is empty");
            assert!(
                emitted.windows(2).all(|w| w[0] <= w[1]),
                "{relation} {projection:?} claims an ordering it does not have: {emitted:?}"
            );
        }
    }

    /// Projections that skip or reorder a stored column before reaching `EdgeId` lose the
    /// property, and must claim nothing.
    ///
    /// Each one is also shown to genuinely emit unsorted rows on the fixture, so the rule is
    /// necessary and not merely sufficient — a laxer rule would be caught here.
    #[test]
    fn broken_projections_claim_no_ordering() {
        use ProjectedColumn::{Data, EdgeId};
        let (_dir, store) = test_store();

        for projection in [
            vec![Data(1)],                  // not a prefix
            vec![Data(0), Data(2)],         // skips column 1
            vec![Data(1), Data(0)],         // reordered
            vec![Data(0), Data(2), EdgeId], // EdgeId arrives too late to break the tie
        ] {
            let exec = scan(&store, rel_names::EDGES, projection.clone());
            assert!(
                exec.properties().output_ordering().is_none(),
                "unexpected ordering claimed for {projection:?}"
            );
            let emitted = rows(scan(&store, rel_names::EDGES, projection.clone()));
            assert!(
                !emitted.windows(2).all(|w| w[0] <= w[1]),
                "{projection:?} happens to be sorted on this fixture, so the negative test \
                 proves nothing; pick edges that break it"
            );
        }

        // An empty projection emits no columns and so has no ordering to claim.
        let exec = scan(&store, rel_names::EDGES, vec![]);
        assert!(exec.properties().output_ordering().is_none());
    }
}
