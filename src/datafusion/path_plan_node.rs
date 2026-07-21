//! The unified logical plan node for PMR-backed path queries.
//!
//! [`PathPlanNode`] is the single [`UserDefinedLogicalNodeCore`] for PMR-backed
//! path queries.  It carries the [`PathDriver`] (graph view + compiled UFA,
//! wrapped for pointer-identity equality), the [`PathOutput`] selector, and the
//! projection config (`mode`/`extra_vars`/`reg`).  It is lowered to a
//! [`PathExec`](crate::datafusion::operator_path::PathExec) by the storage-free `PathPlanner` in
//! [`query_planner`](crate::datafusion::query_planner).

use crate::datafusion::operator_path::{PathDriver, PathOutput};
use crate::pmr::{PathMode, VariableRegistry};
use crate::storage::node::Node;
use core::fmt::{self, Formatter};
use datafusion_common::DFSchemaRef;
use datafusion_expr::{Expr, LogicalPlan, UserDefinedLogicalNodeCore};
use std::hash::{Hash, Hasher};
use std::sync::{Arc, Mutex};

// ─────────────────────────────────────────────────────────────────────────────
// Pointer-identity references
// ─────────────────────────────────────────────────────────────────────────────

/// A reference to the shared [`PathDriver`] embedded in a [`PathPlanNode`].
///
/// The driver owns a `UFA` and (lazily) a `PMR`, neither of which implements
/// [`PartialEq`] / [`Eq`] / [`Hash`], but the surrounding node needs those traits
/// for DataFusion plan deduplication.  Equality and hashing are defined by
/// **pointer identity** of the inner `Arc<Mutex<…>>`: two `DriverRef`s are equal
/// iff they share the same driver instance — e.g. when several plan nodes reuse
/// one PMR.
#[derive(Clone)]
pub struct DriverRef(pub Arc<Mutex<PathDriver>>);

impl fmt::Debug for DriverRef {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        write!(f, "DriverRef")
    }
}

impl PartialEq for DriverRef {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

impl Eq for DriverRef {}

impl Hash for DriverRef {
    fn hash<H: Hasher>(&self, state: &mut H) {
        (Arc::as_ptr(&self.0) as *const () as usize).hash(state);
    }
}

/// A reference to a [`VariableRegistry`] embedded in a [`PathPlanNode`].
///
/// Like [`DriverRef`], the registry does not implement [`PartialEq`] / [`Eq`] /
/// [`Hash`], so equality and hashing are defined by **pointer identity** of the
/// inner `Arc`.  A GQL `PathScan` carries the per-`MATCH` registry so the physical
/// operator can map interior `var_set` bits back to variable names when
/// materialising path bindings.
#[derive(Clone)]
pub struct VarRegRef(pub(crate) Arc<VariableRegistry>);

impl fmt::Debug for VarRegRef {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        write!(f, "VarRegRef")
    }
}

impl PartialEq for VarRegRef {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

impl Eq for VarRegRef {}

impl Hash for VarRegRef {
    fn hash<H: Hasher>(&self, state: &mut H) {
        (Arc::as_ptr(&self.0) as usize).hash(state);
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Small shared enums
// ─────────────────────────────────────────────────────────────────────────────

/// One interior path variable exported by a `Pairs` [`PathPlanNode`] beyond its
/// two endpoints, together with whether it is a list variable (bound under a
/// quantifier, materialised as a `List(UInt64)` column) or a scalar node/edge
/// variable (a single `UInt64` column).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct PathVar {
    /// The variable's column name.
    pub name: String,
    /// `true` if the variable sits under a repeating quantifier (`*`/`+`/`{m,n}`)
    /// and therefore binds a *sequence* (`List(UInt64)`); `false` for a scalar.
    pub is_list: bool,
}

/// Direction of an edge traversal, chosen by the GQL translator when lowering an
/// edge step to a [`RelationScan`](crate::datafusion::relation_scan::RelationScan).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum ScanDirection {
    /// Follow edges source → target (uses `edges_by_source`).
    Forward,
    /// Follow edges target → source (uses `edges_by_target`).
    Backward,
    /// Try both directions (union of `Forward` and `Backward`).
    Both,
}

// ─────────────────────────────────────────────────────────────────────────────
// PathPlanNode
// ─────────────────────────────────────────────────────────────────────────────

/// A node in the logical query plan that represents a PMR-backed path query.
///
/// The GQL translator builds one of these for each quantified `MATCH` pattern.
/// The physical planner lowers it to a
/// [`PathExec`](crate::datafusion::operator_path::PathExec).
#[derive(Clone, PartialEq, Eq, Hash)]
pub struct PathPlanNode {
    /// The output schema of this node.
    pub(crate) schema: DFSchemaRef,
    /// The shared driver that builds and caches the PMR.
    pub(crate) driver: DriverRef,
    /// Which relation to materialise from the PMR.
    pub(crate) output: PathOutput,
    /// Path-selection mode.
    pub(crate) mode: PathMode,
    /// Constant source anchor, folded from a constant/identity source endpoint.
    pub(crate) src_const: Option<Node>,
    /// Constant target anchor, folded from a constant/identity target endpoint.
    pub(crate) dst_const: Option<Node>,
    /// Interior path variables exported by a `Pairs` output (empty otherwise).
    pub(crate) extra_vars: Vec<PathVar>,
    /// Per-`MATCH` variable registry.
    pub(crate) reg: VarRegRef,
    /// Child plans: GQL property-constraint plans (in `constraint_id` order).
    pub(crate) children: Vec<LogicalPlan>,
    /// DataFusion expressions associated with this node (reserved; unused today).
    pub(crate) expressions: Vec<Expr>,
}

impl PathPlanNode {
    /// Construct a path node.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        schema: DFSchemaRef,
        driver: Arc<Mutex<PathDriver>>,
        output: PathOutput,
        mode: PathMode,
        src_const: Option<Node>,
        dst_const: Option<Node>,
        extra_vars: Vec<PathVar>,
        reg: Arc<VariableRegistry>,
        children: Vec<LogicalPlan>,
    ) -> Self {
        Self {
            schema,
            driver: DriverRef(driver),
            output,
            mode,
            src_const,
            dst_const,
            extra_vars,
            reg: VarRegRef(reg),
            children,
            expressions: vec![],
        }
    }
}

impl fmt::Debug for PathPlanNode {
    /// Formats the node using [`UserDefinedLogicalNodeCore::fmt_for_explain`] so
    /// that debug output matches the EXPLAIN representation.
    fn fmt(&self, f: &mut Formatter) -> fmt::Result {
        UserDefinedLogicalNodeCore::fmt_for_explain(self, f)
    }
}

impl UserDefinedLogicalNodeCore for PathPlanNode {
    /// Returns the logical node name used in EXPLAIN output.
    fn name(&self) -> &str {
        "Path"
    }

    /// Returns references to any child [`LogicalPlan`]s.
    fn inputs(&self) -> Vec<&LogicalPlan> {
        self.children.iter().collect()
    }

    /// Returns the output schema of this node.
    fn schema(&self) -> &DFSchemaRef {
        &self.schema
    }

    /// Returns any DataFusion expressions embedded in this node.
    fn expressions(&self) -> Vec<Expr> {
        self.expressions.clone()
    }

    /// Writes a compact human-readable description for EXPLAIN / ANALYZE output.
    ///
    /// The endpoint columns are read from the schema; a folded endpoint constant
    /// surfaces as `<var>=@<node>` (mirroring the former `PathScan` display).
    fn fmt_for_explain(&self, f: &mut Formatter) -> fmt::Result {
        let fields = self.schema.fields();
        // `<field name>` or `<field name>=@<node>` when an endpoint constant is folded.
        let endpoint = |idx: usize, konst: Option<Node>| -> String {
            let name = fields.get(idx).map(|f| f.name().as_str()).unwrap_or("?");
            match konst {
                Some(n) => format!("{name}=@{n:?}"),
                None => name.to_string(),
            }
        };
        match self.output {
            PathOutput::Pairs => {
                let src = endpoint(0, self.src_const);
                let dst = endpoint(1, self.dst_const);
                let extra = if self.extra_vars.is_empty() {
                    String::new()
                } else {
                    let names: Vec<String> = self
                        .extra_vars
                        .iter()
                        .map(|v| {
                            if v.is_list {
                                format!("{}*", v.name)
                            } else {
                                v.name.clone()
                            }
                        })
                        .collect();
                    format!(", vars=[{}]", names.join(", "))
                };
                write!(f, "Path(Pairs, {:?}, {src} ~> {dst}{extra})", self.mode)
            }
            // Single-column semi-join outputs; show the column and any anchor constant.
            PathOutput::Initial | PathOutput::Targets => {
                let name = fields.first().map(|f| f.name().as_str()).unwrap_or("?");
                let anchor = match self.src_const.or(self.dst_const) {
                    Some(n) => format!(" @{n:?}"),
                    None => String::new(),
                };
                write!(f, "Path({:?}, {name}{anchor})", self.output)
            }
        }
    }

    /// Reconstructs the node with replacement expressions and inputs, preserving
    /// the shared driver and projection config.
    fn with_exprs_and_inputs(
        &self,
        exprs: Vec<Expr>,
        inputs: Vec<LogicalPlan>,
    ) -> datafusion_common::Result<Self> {
        Ok(PathPlanNode {
            schema: self.schema.clone(),
            driver: self.driver.clone(),
            output: self.output,
            mode: self.mode,
            src_const: self.src_const,
            dst_const: self.dst_const,
            extra_vars: self.extra_vars.clone(),
            reg: self.reg.clone(),
            children: inputs,
            expressions: exprs,
        })
    }
}

impl PartialOrd for PathPlanNode {
    /// Returns `None` for all comparisons.
    ///
    /// `PartialOrd` is required by [`UserDefinedLogicalNodeCore`] but is not used
    /// for plan ordering at the logical level (the optimizer orders joins by
    /// cardinality, not node identity).
    fn partial_cmp(&self, _other: &Self) -> Option<std::cmp::Ordering> {
        None
    }
}

impl From<PathPlanNode> for LogicalPlan {
    /// Wraps the node in a [`LogicalPlan::Extension`] so it can be embedded
    /// anywhere a standard `LogicalPlan` is expected.
    fn from(node: PathPlanNode) -> Self {
        LogicalPlan::Extension(datafusion_expr::Extension {
            node: Arc::new(node),
        })
    }
}
