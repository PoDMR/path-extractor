//! The PMR-backed path operator for the GQL stack.
//!
//! A path query — a GQL quantified `MATCH` pattern — compiles to a single [`UFA`]
//! and is evaluated by building a Path Multiset Representation ([`PMR`]) over a
//! [`RelationGraphDb`]:
//!
//! * [`PathDriver`] owns the graph view + compiled UFA and builds the PMR **once**,
//!   caching it behind an `Arc`, so several plan nodes sharing one driver build the
//!   PMR at most once.
//! * [`PathOutput`] selects which relation the operator materialises from the PMR:
//!   the initial (source) nodes, the accepting (target) nodes, or the `(src, dst[,
//!   interior vars…])` pairs packed per [`PathMode`].
//! * [`PathExec`] is the [`ExecutionPlan`]: it materialises any GQL property
//!   constraints, anchors the PMR build via `src_const`/`dst_const`, and projects
//!   per `output`.

use crate::datafusion::path_plan_node::PathVar;
use crate::pmr::{
    ConstraintSpec, GraphDB, GraphNodeSet, MaterializedConstraint, PMR, PathEnumerator, PathMode,
    PathTuple, SortedAdjacency, TransitionKind, UFA, VariableRegistry, WalkEnum, constraint_id,
    is_constraint, is_wildcard,
};
use crate::storage::node::{Node, NodeType};
use crate::storage::relation_graph_db::RelationGraphDb;
use arrow::array::{Array, ArrayRef, ListBuilder, UInt64Array, UInt64Builder};
use arrow::buffer::Buffer;
use arrow::datatypes::SchemaRef;
use arrow::record_batch::RecordBatch;
use async_trait::async_trait;
use core::fmt::Formatter;
use datafusion::{
    error::Result,
    execution::context::TaskContext,
    physical_expr::EquivalenceProperties,
    physical_plan::{
        DisplayAs, DisplayFormatType, ExecutionPlan, Partitioning, PlanProperties,
        RecordBatchStream, SendableRecordBatchStream,
    },
};
use datafusion_common::DataFusionError;
use datafusion_physical_plan::execution_plan::{Boundedness, EmissionType, SchedulingType};
use futures::Stream;
use std::any::Any;
use std::collections::HashSet;
use std::fmt::{self, Debug};
use std::pin::Pin;
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll};

// ─────────────────────────────────────────────────────────────────────────────
// PathOutput
// ─────────────────────────────────────────────────────────────────────────────

/// Selects which relation [`PathExec`] materialises from the built [`PMR`].
///
/// [`Initial`](Self::Initial)/[`Targets`](Self::Targets) each produce a single
/// node column (the semi-join phases); [`Pairs`](Self::Pairs) produces the
/// `(src, dst[, interior vars…])` result packed per [`PathMode`] (every GQL
/// path `MATCH`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PathOutput {
    /// One column of the PMR's initial (source) graph nodes.
    Initial,
    /// One column of the PMR's accepting (target) graph nodes.
    Targets,
    /// The `(src, dst[, interior vars…])` result tuples, packed per [`PathMode`].
    Pairs,
}

// ─────────────────────────────────────────────────────────────────────────────
// PathDriver
// ─────────────────────────────────────────────────────────────────────────────

/// Owns the graph view and compiled [`UFA`], and builds the [`PMR`] lazily,
/// caching it behind an `Arc` so node-set projections can borrow it and the path
/// enumerators (which take `Arc<PMR>`) can clone it.
///
/// **Cache invariant:** a driver is built once.  Every invocation of [`pmr`](Self::pmr)
/// on a given driver passes the *same* `(initial, accepting, constraints)`: a GQL
/// path `MATCH` driver is invoked once with its `dst_const` accepting anchor, its
/// materialised constraints, and an initial set derived from the source
/// restriction (`src_const`, or the finite seed from [`derive_initial_set`]).
///
/// So the cached PMR is always consistent; subsequent calls ignore their arguments
/// and return the cached PMR.
#[derive(Clone)]
pub struct PathDriver {
    /// Graph view used to look up edges during PMR construction.
    graph: RelationGraphDb,
    /// The compiled path automaton.
    ufa: Arc<UFA>,
    /// The PMR, built on first use of [`pmr`](Self::pmr) and cached thereafter.
    pmr: Option<Arc<PMR>>,
}

impl Debug for PathDriver {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        write!(f, "PathDriver({} states)", self.ufa.num_states())
    }
}

impl PathDriver {
    /// GQL: build a driver over `graph` from an already-compiled `ufa`.
    pub fn new(graph: RelationGraphDb, ufa: Arc<UFA>) -> Self {
        PathDriver {
            graph,
            ufa,
            pmr: None,
        }
    }

    /// Borrow the compiled [`UFA`] (used by the translators to dump the automaton).
    pub fn ufa(&self) -> &UFA {
        &self.ufa
    }

    /// Clone the compiled [`UFA`] `Arc` (used by [`PathExec::execute`] to read
    /// constraints and derive the initial node set without holding the driver lock).
    pub fn ufa_arc(&self) -> Arc<UFA> {
        Arc::clone(&self.ufa)
    }

    /// Clone the graph view (a cheap `Arc` clone) so [`PathExec::execute`] can
    /// enumerate label-restricted seed nodes without holding the driver lock.
    pub fn graph_clone(&self) -> RelationGraphDb {
        self.graph.clone()
    }

    /// Return the PMR, building it on the first call and caching it (see the
    /// cache invariant on [`PathDriver`]).
    pub fn pmr(
        &mut self,
        initial: &GraphNodeSet,
        accepting: &GraphNodeSet,
        constraints: &[MaterializedConstraint],
    ) -> Arc<PMR> {
        if self.pmr.is_none() {
            self.pmr = Some(Arc::new(PMR::build_pmr(
                &self.graph,
                &self.ufa,
                initial,
                accepting,
                constraints,
            )));
        }
        Arc::clone(self.pmr.as_ref().unwrap())
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// PathExec
// ─────────────────────────────────────────────────────────────────────────────

/// Physical operator that evaluates a path query via a shared [`PathDriver`].
pub struct PathExec {
    /// Cached plan properties.
    cache: PlanProperties,
    /// Output schema.
    schema: SchemaRef,
    /// Shared driver: builds/caches the PMR across plan nodes.
    driver: Arc<Mutex<PathDriver>>,
    /// Which relation to materialise from the PMR.
    output: PathOutput,
    /// Path-selection mode driving `Pairs` enumeration.
    mode: PathMode,
    /// Constant source anchor: restricts the PMR initial set to `{src_const}`.
    src_const: Option<Node>,
    /// Constant target anchor: restricts the PMR accepting set to `{dst_const}`.
    dst_const: Option<Node>,
    /// Interior path variables exported by `Pairs` beyond the two endpoints, in
    /// output-column order (empty for endpoint-only GQL paths).
    extra_vars: Vec<PathVar>,
    /// Per-`MATCH` variable registry, used to map PMR `var_set` bits back to names
    /// when materialising [`extra_vars`](Self::extra_vars).
    reg: Arc<VariableRegistry>,
    /// Child plans: one property-constraint plan per interned constraint, in
    /// `constraint_id` order.
    children: Vec<Arc<dyn ExecutionPlan>>,
}

impl PathExec {
    /// Create a new [`PathExec`].
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        driver: Arc<Mutex<PathDriver>>,
        output: PathOutput,
        mode: PathMode,
        schema: SchemaRef,
        src_const: Option<Node>,
        dst_const: Option<Node>,
        extra_vars: Vec<PathVar>,
        reg: Arc<VariableRegistry>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Self {
        Self {
            cache: Self::compute_properties(schema.clone()),
            schema,
            driver,
            output,
            mode,
            src_const,
            dst_const,
            extra_vars,
            reg,
            children,
        }
    }

    /// Build the [`PlanProperties`] for this single-partition, bounded operator.
    ///
    /// No output ordering is declared: the PMR enumerations iterate hash sets, so
    /// the result is unordered.  (This is the conservative choice — DataFusion may
    /// insert a sort it would otherwise elide, but never elide a needed one.)
    fn compute_properties(schema: SchemaRef) -> PlanProperties {
        PlanProperties::new(
            EquivalenceProperties::new(schema),
            Partitioning::UnknownPartitioning(1),
            EmissionType::Final,
            Boundedness::Bounded,
        )
        .with_scheduling_type(SchedulingType::Cooperative)
    }
}

impl Debug for PathExec {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        write!(f, "PathExec")
    }
}

impl DisplayAs for PathExec {
    fn fmt_as(&self, t: DisplayFormatType, f: &mut Formatter) -> fmt::Result {
        match t {
            DisplayFormatType::Default | DisplayFormatType::Verbose => {
                let num_states = self.driver.lock().unwrap().ufa().num_states();
                write!(
                    f,
                    "PathExec({:?}, {:?}, ufa={} states)",
                    self.output, self.mode, num_states
                )
            }
            DisplayFormatType::TreeRender => write!(f, "PathExec"),
        }
    }
}

#[async_trait]
impl ExecutionPlan for PathExec {
    fn name(&self) -> &str {
        "PathExec"
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn properties(&self) -> &PlanProperties {
        &self.cache
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        self.children.iter().collect()
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        Ok(Arc::new(PathExec::new(
            self.driver.clone(),
            self.output,
            self.mode,
            self.schema.clone(),
            self.src_const,
            self.dst_const,
            self.extra_vars.clone(),
            self.reg.clone(),
            children,
        )))
    }

    fn execute(
        &self,
        _partition: usize,
        context: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        // Clone the UFA `Arc` under a brief lock so constraint materialisation (which drives
        // child plans via `block_on`) never holds the driver lock.
        let ufa = self.driver.lock().unwrap().ufa_arc();

        // Materialise the property-constraint children, but only when the automaton actually
        // interns constraints.
        let constraints = if self.children.is_empty() || ufa.constraints().is_empty() {
            Vec::new()
        } else {
            materialize_constraints(&self.children, ufa.constraints(), &context)?
        };

        // Seed the forward build from the source. A constant/identity anchor is a single node; a
        // GQL `Pairs` path with no anchor derives a finite seed set from the start endpoint's
        // label/property restriction (see `derive_initial_set`). Everything else (an
        // unrestricted GQL start) seeds over the whole node universe.
        let initial = if let Some(c) = self.src_const {
            GraphNodeSet::Some(HashSet::from([c]))
        } else if matches!(self.output, PathOutput::Pairs) {
            let graph = self.driver.lock().unwrap().graph_clone();
            derive_initial_set(&ufa, &constraints, &graph)?
        } else {
            GraphNodeSet::All
        };
        let accepting = self
            .dst_const
            .map(|c| GraphNodeSet::Some(HashSet::from([c])))
            .unwrap_or(GraphNodeSet::All);

        let pmr = self
            .driver
            .lock()
            .unwrap()
            .pmr(&initial, &accepting, &constraints);

        let batch = match self.output {
            PathOutput::Initial => {
                let nodes: Vec<Node> = pmr.get_initial_graph_nodes().into_iter().collect();
                RecordBatch::try_new(self.schema.clone(), vec![node_vec_to_arrow_array(nodes)])?
            }
            PathOutput::Targets => {
                let nodes: Vec<Node> = pmr.get_accepting_graph_nodes().into_iter().collect();
                RecordBatch::try_new(self.schema.clone(), vec![node_vec_to_arrow_array(nodes)])?
            }
            PathOutput::Pairs => pack_pairs(
                pmr,
                self.mode,
                &self.extra_vars,
                &self.reg,
                self.schema.clone(),
            )?,
        };

        Ok(Box::pin(PathStream {
            schema: self.schema.clone(),
            batch: Some(batch),
        }))
    }
}

/// Single-batch stream that yields the pre-computed [`RecordBatch`] once.
struct PathStream {
    /// Schema of the record batch.
    schema: SchemaRef,
    /// The batch to yield; taken on the first poll.
    batch: Option<RecordBatch>,
}

impl RecordBatchStream for PathStream {
    fn schema(&self) -> SchemaRef {
        self.schema.clone()
    }
}

impl Stream for PathStream {
    type Item = Result<RecordBatch>;

    fn poll_next(mut self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        Poll::Ready(self.batch.take().map(Ok))
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Pair packing (moved from the former operator_pg.rs)
// ─────────────────────────────────────────────────────────────────────────────

/// Safety cap on the number of paths a `Trail`/`Simple`/`Walk` enumeration emits
/// into one batch, guarding against pathological fan-out.
const PATH_ENUM_MAX_RESULTS: usize = 1_000_000;

/// Collect a lazy path enumeration into a `Vec`, capping at `cap` results and
/// reporting whether the enumeration was **truncated** — i.e. more results existed
/// beyond the cap. Pulls one item past the cap so that "exactly `cap` results" is
/// told apart from "`cap` and more"; a plain `len() == cap` check cannot.
fn collect_capped(iter: impl Iterator<Item = PathTuple>, cap: usize) -> (Vec<PathTuple>, bool) {
    let mut tuples: Vec<PathTuple> = iter.take(cap + 1).collect();
    let truncated = tuples.len() > cap;
    tuples.truncate(cap);
    (tuples, truncated)
}

/// Emit a diagnostic when a path enumeration hit its result cap, so a truncated
/// (incomplete) result is not silently mistaken for a complete one.
fn warn_if_truncated(truncated: bool, mode: PathMode, cap: usize) {
    if truncated {
        eprintln!(
            "PathScan: {mode:?} path enumeration reached the result cap of {cap}; the output is \
             truncated and therefore incomplete. Add a LIMIT or narrow the pattern."
        );
    }
}

/// Pack the `Pairs` result of an already-built `pmr` into a [`RecordBatch`],
/// according to the path-selection `mode`.
///
/// For `Any` (the default) with no interior variables the batch is the two endpoint
/// columns read off the cheap reachability enumeration ([`PMR::compute_res_tuples`]);
/// otherwise the interior node/edge variables are materialised with Any-Path
/// semantics ([`PMR::compute_any_path_tuples`]) — one representative shortest path
/// per `(source, target)` pair. For `Trail`/`Simple`/`Shortest` the
/// [`PathEnumerator`] emits one row *per path* (`Shortest`: every minimum-length
/// path per pair); `Walk` emits every path via the fair BFS-frontier [`WalkEnum`]
/// (cap-bounded).
fn pack_pairs(
    pmr: Arc<PMR>,
    mode: PathMode,
    extra_vars: &[PathVar],
    reg: &Arc<VariableRegistry>,
    schema: SchemaRef,
) -> Result<RecordBatch> {
    match mode {
        // Walk: all paths, fair BFS-frontier enumeration by increasing length (shortest first);
        // cap-bounded (infinite on a cyclic PMR — LIMIT pushdown is a separate follow-up).
        PathMode::Walk => {
            // `collect_capped` owns the result bound (so it can detect truncation); the
            // `WalkEnum`'s own `max_expansions` guard still bounds the degenerate no-accepting
            // frontier growth on a cyclic PMR.
            let (tuples, truncated) =
                collect_capped(WalkEnum::new(pmr, Arc::clone(reg)), PATH_ENUM_MAX_RESULTS);
            warn_if_truncated(truncated, mode, PATH_ENUM_MAX_RESULTS);
            return pack_path_tuples(schema, extra_vars, &tuples);
        }
        // Trail/Simple/Shortest: enumerate one row *per path* (not per pair) via the lazy
        // enumerator. Shortest yields every minimum-length path per pair.
        PathMode::Trail | PathMode::Simple | PathMode::Shortest => {
            let (tuples, truncated) = collect_capped(
                PathEnumerator::new(pmr, Arc::clone(reg), mode),
                PATH_ENUM_MAX_RESULTS,
            );
            warn_if_truncated(truncated, mode, PATH_ENUM_MAX_RESULTS);
            return pack_path_tuples(schema, extra_vars, &tuples);
        }
        // Fall through to the Any-Path packing below.
        PathMode::Any => {}
    }

    // Fast path: no interior variables requested, so reachability endpoints suffice.
    if extra_vars.is_empty() {
        let (subjects, objects) = pmr.compute_res_tuples();
        let src_col: Vec<u64> = subjects.into_iter().map(|n| n.id).collect();
        let dst_col: Vec<u64> = objects.into_iter().map(|n| n.id).collect();
        return vecs_to_record_batch(schema, vec![src_col, dst_col]);
    }

    // Any-Path: one representative path per (source, target) pair, with interior bindings.
    let tuples: Vec<PathTuple> = pmr
        .compute_any_path_tuples(reg)
        .into_iter()
        .map(PathTuple::from)
        .collect();
    pack_path_tuples(schema, extra_vars, &tuples)
}

/// Pack a list of [`PathTuple`]s into a `Pairs` record batch: two endpoint columns
/// (`src`, `dst`) followed by one column per interior variable in `extra_vars`
/// order — a `UInt64` column for a scalar variable, a `List(UInt64)` column for a
/// list variable. A scalar unbound on a path becomes NULL; a list matched zero
/// times becomes an empty (non-null) list.
fn pack_path_tuples(
    schema: SchemaRef,
    extra_vars: &[PathVar],
    tuples: &[PathTuple],
) -> Result<RecordBatch> {
    let mut src_col: Vec<u64> = Vec::with_capacity(tuples.len());
    let mut dst_col: Vec<u64> = Vec::with_capacity(tuples.len());
    // One column builder per interior variable, in `extra_vars` order.
    let mut scalar_cols: Vec<UInt64Builder> = Vec::new();
    let mut list_cols: Vec<ListBuilder<UInt64Builder>> = Vec::new();
    for v in extra_vars {
        if v.is_list {
            list_cols.push(ListBuilder::new(UInt64Builder::new()));
        } else {
            scalar_cols.push(UInt64Builder::new());
        }
    }

    for t in tuples {
        src_col.push(t.source.id);
        dst_col.push(t.target.id);

        let mut scalar_idx = 0;
        let mut list_idx = 0;
        for v in extra_vars {
            if v.is_list {
                let builder = &mut list_cols[list_idx];
                if let Some((_, seq)) = t.list_bindings.iter().find(|(name, _)| name == &v.name) {
                    for id in seq {
                        builder.values().append_value(id.id);
                    }
                }
                // A list variable that matched zero times becomes an empty (non-null) list.
                builder.append(true);
                list_idx += 1;
            } else {
                let builder = &mut scalar_cols[scalar_idx];
                match t.node_bindings.iter().find(|(name, _)| name == &v.name) {
                    Some((_, id)) => builder.append_value(id.id),
                    // Unbound on the chosen path (e.g. an optional branch) → NULL.
                    None => builder.append_null(),
                }
                scalar_idx += 1;
            }
        }
    }

    // Assemble the columns in schema order: src, dst, then each extra var.
    let mut columns: Vec<ArrayRef> = Vec::with_capacity(2 + extra_vars.len());
    columns.push(Arc::new(UInt64Array::from(src_col)));
    columns.push(Arc::new(UInt64Array::from(dst_col)));
    let mut scalar_idx = 0;
    let mut list_idx = 0;
    for v in extra_vars {
        if v.is_list {
            columns.push(Arc::new(list_cols[list_idx].finish()));
            list_idx += 1;
        } else {
            columns.push(Arc::new(scalar_cols[scalar_idx].finish()));
            scalar_idx += 1;
        }
    }

    RecordBatch::try_new(schema, columns).map_err(Into::into)
}

/// Assemble a [`RecordBatch`] from a parallel list of `UInt64` column vectors.
fn vecs_to_record_batch(schema: SchemaRef, columns: Vec<Vec<u64>>) -> Result<RecordBatch> {
    let arrays: Vec<Arc<dyn Array>> = columns
        .into_iter()
        .map(|col| Arc::new(UInt64Array::from(col)) as Arc<dyn Array>)
        .collect();
    RecordBatch::try_new(schema, arrays).map_err(Into::into)
}

/// Reinterprets a `Vec<Node>` as `Vec<u64>` and wraps it in an Arrow [`UInt64Array`].
///
/// # Safety
/// [`Node`] is `repr(transparent)` over `u64`, so the transmute is sound.
fn node_vec_to_arrow_array(column: Vec<Node>) -> Arc<dyn Array> {
    let column = unsafe { std::mem::transmute::<Vec<Node>, Vec<u64>>(column) };
    Arc::new(UInt64Array::new(Buffer::from_vec(column).into(), None))
}

// ─────────────────────────────────────────────────────────────────────────────
// Constraint materialisation (moved from the former operator_pg.rs)
// ─────────────────────────────────────────────────────────────────────────────

/// Drain each property-constraint child plan to completion and sort its rows into
/// a [`MaterializedConstraint`], indexed by `constraint_id` (child order).
///
/// Runs the children synchronously on the ambient multi-thread runtime via
/// `block_in_place` + `block_on`. The `kind` of each interned [`ConstraintSpec`]
/// selects the output shape: a `(from, edge, to)` edge adjacency or a sorted node
/// set. The caller must not hold the driver lock while this runs.
/// Derive the finite initial (seed) node set for a GQL `Pairs` path with no constant
/// source anchor, from the start endpoint's restriction encoded in the initial UFA
/// state's node-kind transitions:
///
/// - a **property constraint** (`{k: v}`, possibly `label ∧ property`) → its materialised
///   node set. If *every* start transition is a property constraint, seed directly from it
///   (this is what makes a target-anchored `+`/`*` fast after the pattern is reversed);
/// - a **plain label** (`:Person`) → all nodes carrying it, but only for a zero-edge-capable
///   path (`*`/`?`), where the whole-universe seeding cannot enumerate the single-node match;
///   otherwise `All` seeding (from the first edge's subjects, filtered by the label) is cheaper;
/// - an **identity** node (`:Q8`) → the node itself;
/// - a bare **wildcard** (`()`): unrestricted. For a zero-edge-capable path this is a genuine
///   "enumerate every node" request and is rejected; otherwise it falls back to `All`.
fn derive_initial_set(
    ufa: &UFA,
    constraints: &[MaterializedConstraint],
    graph: &RelationGraphDb,
) -> Result<GraphNodeSet> {
    // A zero-edge path (`source == target`, reached via node transitions only) needs an explicit
    // finite seed; `build_pmr`'s whole-universe seeding walks the first edge and so cannot
    // produce it. Reflexive automata (ε-acceptance) are handled inside `build_pmr`.
    let zero_edge = ufa.accepts_zero_edge_path() && !ufa.is_reflexive();

    let mut seed: HashSet<Node> = HashSet::new();
    let mut saw_node_trans = false;
    let mut all_constraint = true;
    let mut saw_wildcard = false;
    for &q0 in ufa.initial_nodes() {
        for (trans, _targets) in ufa.get_out_transitions(q0).iter() {
            if trans.kind() != TransitionKind::Node {
                continue;
            }
            saw_node_trans = true;
            let label = trans.label();
            if is_constraint(label) {
                if let MaterializedConstraint::Node(ids) =
                    &constraints[constraint_id(label) as usize]
                {
                    seed.extend(ids.iter().copied());
                }
            } else if is_wildcard(label) {
                saw_wildcard = true;
                all_constraint = false;
            } else {
                all_constraint = false;
                if matches!(
                    label.node_type(),
                    NodeType::WikidataidQ | NodeType::WikidataidP
                ) {
                    seed.insert(label); // identity: the node is the label itself
                } else {
                    seed.extend(graph.nodes_with_label(label));
                }
            }
        }
    }

    // A fully property-constrained start is always worth seeding directly.
    if saw_node_trans && all_constraint {
        return Ok(GraphNodeSet::Some(seed));
    }
    if zero_edge {
        if saw_wildcard {
            return Err(DataFusionError::NotImplemented(
                "PathExec cannot enumerate all nodes for a zero-edge path whose start node is an \
                 unrestricted wildcard `()`"
                    .to_string(),
            ));
        }
        return Ok(GraphNodeSet::Some(seed));
    }
    Ok(GraphNodeSet::All)
}

/// Execute each constraint child plan to completion and materialise its output,
/// one [`MaterializedConstraint`] per child. Per the paired [`ConstraintSpec`]'s
/// [`TransitionKind`], an edge constraint becomes a sorted `(from, edge, to)`
/// adjacency (via [`adjacency_from_batches`]) and a node constraint becomes a
/// node set (via [`nodes_from_batches`]). Returns an empty vec when there are no
/// children.
fn materialize_constraints(
    children: &[Arc<dyn ExecutionPlan>],
    specs: &[ConstraintSpec],
    context: &Arc<TaskContext>,
) -> Result<Vec<MaterializedConstraint>> {
    if children.is_empty() {
        return Ok(Vec::new());
    }
    let batches_per_child: Vec<Vec<RecordBatch>> = tokio::task::block_in_place(|| {
        tokio::runtime::Handle::current().block_on(async {
            let mut out: Vec<Vec<RecordBatch>> = Vec::with_capacity(children.len());
            for child in children {
                out.push(datafusion::physical_plan::collect(child.clone(), context.clone()).await?);
            }
            Ok::<_, DataFusionError>(out)
        })
    })?;

    Ok(batches_per_child
        .into_iter()
        .enumerate()
        .map(|(i, batches)| match specs[i].kind {
            TransitionKind::Edge => MaterializedConstraint::Edge(adjacency_from_batches(&batches)),
            TransitionKind::Node => MaterializedConstraint::nodes(nodes_from_batches(&batches)),
        })
        .collect())
}

/// The `UInt64` values of column `idx` across `batches`, as [`Node`]s.
fn node_column(batches: &[RecordBatch], idx: usize) -> impl Iterator<Item = Node> + '_ {
    batches.iter().flat_map(move |b| {
        let col = b
            .column(idx)
            .as_any()
            .downcast_ref::<UInt64Array>()
            .expect("constraint plan column must be UInt64");
        (0..col.len()).map(move |r| Node { id: col.value(r) })
    })
}

/// Build a `(from, edge, to)` sorted adjacency from an edge-constraint plan's
/// output (columns `0=from, 1=edge, 2=to`).
fn adjacency_from_batches(batches: &[RecordBatch]) -> SortedAdjacency {
    let mut rows: Vec<(Node, Node, Node)> = Vec::new();
    for b in batches {
        let from = b.column(0).as_any().downcast_ref::<UInt64Array>().unwrap();
        let edge = b.column(1).as_any().downcast_ref::<UInt64Array>().unwrap();
        let to = b.column(2).as_any().downcast_ref::<UInt64Array>().unwrap();
        for r in 0..b.num_rows() {
            rows.push((
                Node { id: from.value(r) },
                Node { id: edge.value(r) },
                Node { id: to.value(r) },
            ));
        }
    }
    SortedAdjacency::from_rows(rows)
}

/// Collect a node-constraint plan's single column (`0=node`) into a vec.
fn nodes_from_batches(batches: &[RecordBatch]) -> Vec<Node> {
    node_column(batches, 0).collect()
}

#[cfg(test)]
mod path_cap_tests {
    use super::*;

    /// A content-free [`PathTuple`], enough to count results in the cap logic.
    fn dummy_tuple() -> PathTuple {
        PathTuple {
            source: Node { id: 0 },
            target: Node { id: 0 },
            node_bindings: Vec::new(),
            list_bindings: Vec::new(),
        }
    }

    #[test]
    fn collect_capped_reports_truncation_precisely() {
        // Fewer than the cap: everything fits, not truncated.
        let (v, truncated) = collect_capped(std::iter::repeat_with(dummy_tuple).take(3), 5);
        assert_eq!(v.len(), 3);
        assert!(!truncated, "under-cap enumeration is complete");

        // Exactly the cap: the boundary a naive `len() == cap` check gets wrong — NOT truncated.
        let (v, truncated) = collect_capped(std::iter::repeat_with(dummy_tuple).take(5), 5);
        assert_eq!(v.len(), 5);
        assert!(!truncated, "exactly-cap enumeration is still complete");

        // More than the cap (here an unbounded enumeration, like a cyclic Walk): truncated,
        // output bounded to the cap — this is the signal that must be raised.
        let (v, truncated) = collect_capped(std::iter::repeat_with(dummy_tuple), 5);
        assert_eq!(v.len(), 5);
        assert!(truncated, "over-cap enumeration must report truncation");
    }
}
