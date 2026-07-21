//! Translates a GQL [`Query`] into a DataFusion [`LogicalPlan`].
//!
//! # Evaluation model
//!
//! A GQL query is a sequence of statements that form a pipeline.  Each
//! statement extends or filters the current "working table":
//!
//! ```text
//! MATCH  → extend working table by matching graph patterns (inner join)
//! OPTIONAL MATCH → same, but with a left join
//! WHERE  → filter rows (attached to the preceding MATCH / WITH)
//! WITH   → project / rename columns, optionally filter, continue pipeline
//! UNWIND → cross-join the working table with the elements of a list
//! RETURN → final projection + ORDER BY / SKIP / LIMIT (terminates the pipeline)
//! ```
//!
//! # Property graph mapping
//!
//! Graph patterns are lowered to shared [`RelationScan`] leaves (and, for
//! quantified/cyclic patterns, a single [`PathPlanNode`]):
//!
//! | GQL pattern element         | Logical plan node                          |
//! |-----------------------------|--------------------------------------------|
//! | `(n)` / `(n IS Label)`      | `RelationScan` over `node_labels[_by_label]` |
//! | `-[e:Label]->` etc.         | `RelationScan` over `edges_by_label[_dst]` (+ `Union`/`Filter`/`Projection`) |
//! | `n.property` (in expr)      | `RelationScan` over `node_properties_by_key` |
//! | quantified / cyclic path    | `PathPlanNode` (`output = Pairs`) → `PathExec` |
//!
//! Adjacent scans that share variables are connected with DataFusion natural joins.
//!
//! Label alternatives (`Person|Employee`) produce `Union` plans.
//! Label conjunctions (`Person:Employee`) produce intersecting joins.

use crate::datafusion::expressions::node_cast::NodeToNumber;
use crate::datafusion::operator_path::{PathDriver, PathOutput};
use crate::datafusion::path_plan_node::{PathPlanNode, PathVar, ScanDirection};
use crate::datafusion::relation_scan::{RelationAccess, RelationScan};
use crate::datafusion::schema::{create_df_schema, create_df_schema_typed, unique_table_ref};
use crate::error::PathExtractorError;
use crate::pmr::{
    ConstraintSpec, EdgeDir, ElementWhere, PathMode, TransitionKind, UFA, UfaLinearPath, UfaShape,
    VariableRegistry, collect_gql_edge_variables, collect_gql_path_variables, constraint_id,
    is_constraint, is_wildcard, maybe_dump_ufa, register_collected_variables,
};
use crate::storage::data_types::DataValue;
use crate::storage::node::{Node, NodeConverter, NodeType};
use crate::storage::property_graph::rel_names;
use crate::storage::query_engine::DebugOptions;
use crate::storage::simple_relation::ProjectedColumn;
use arrow::datatypes::{DataType, Field};

use crate::constants::UFA_LOWER_MAX_PATHS;

use crate::gql::ast::{
    AbbreviatedEdgePattern, EdgePattern, ElementPattern, ElementPatternFiller,
    ElementPatternPredicate, Expression, ExpressionTerm, FullEdgePattern, InfixOp, LabelAtom,
    LabelInclusion, ListComprehension, MemberAccessKey, Modifiers, NamedExpression, NodePattern,
    OrderByItem, PathFactor, PathPattern, PathPatternExpression, PathPatternPrefix, PathPrimary,
    PathRestrictor, PathSelector, PostfixOp, PrefixOp, Query, ReturnItems, Statement,
};
use crate::storage::property_graph::PropertyGraph;
use datafusion::functions_aggregate::expr_fn::array_agg;
use datafusion::functions_window::expr_fn::row_number;
use datafusion_common::{Column, DFSchema, JoinType, ScalarValue, Spans, UnnestOptions};
use datafusion_expr::expr::{Exists, InSubquery, ScalarFunction};
use datafusion_expr::{
    BinaryExpr, Distinct, Expr, ExprFunctionExt, Limit, LogicalPlan, LogicalPlanBuilder, Projection,
    ScalarUDF, SortExpr, Subquery, lit, out_ref_col,
};
use ordered_float::OrderedFloat;
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{self, AtomicUsize};
use std::sync::{Arc, Mutex};
// ─────────────────────────────────────────────────────────────────────────────
// Public entry point
// ─────────────────────────────────────────────────────────────────────────────

/// Translate a parsed GQL [`Query`] into a DataFusion [`LogicalPlan`].
///
/// `pg` is the property graph that the query will be evaluated against.
/// Label strings in the AST are resolved to [`Node`] IDs at plan time via
/// [`resolve_label`], so the physical operators receive already-resolved nodes.
pub fn translate_gql_query(
    pg: &Arc<PropertyGraph>,
    query: Query,
    debug: &DebugOptions,
) -> Result<LogicalPlan, PathExtractorError> {
    let mut ctx = TranslationContext::new(pg.clone(), debug);
    for stmt in query.statements {
        ctx.translate_statement(stmt)?;
    }
    let plan = ctx
        .current_plan
        .ok_or_else(|| PathExtractorError::BadQuery("GQL query produced no plan.".into()))?;
    project_visible_columns(plan)
}

/// Project `plan` down to only its user-visible columns — those whose name does
/// not start with the `__` internal-column marker (e.g. `__path_src`,
/// `__path_dst`, `__match`, `__anon_*`). This is the final output boundary of a
/// GQL query: a query with no terminating `RETURN` (or a `RETURN *`) otherwise
/// exposes the working table's synthetic columns.
///
/// Returns `plan` unchanged when every column is already visible (no redundant
/// projection) or when *no* column is visible (a rare fully-anonymous query —
/// leaving it avoids producing an empty output schema).
fn project_visible_columns(plan: LogicalPlan) -> Result<LogicalPlan, PathExtractorError> {
    let names: Vec<String> = plan
        .schema()
        .fields()
        .iter()
        .map(|f| f.name().clone())
        .filter(|n| !n.starts_with("__"))
        .collect();
    if names.is_empty() || names.len() == plan.schema().fields().len() {
        return Ok(plan);
    }
    let exprs: Vec<Expr> = names
        .iter()
        .map(|n| Expr::Column(Column::from_name(n)))
        .collect();
    Ok(LogicalPlanBuilder::from(plan).project(exprs)?.build()?)
}

// ─────────────────────────────────────────────────────────────────────────────
// Translation context
// ─────────────────────────────────────────────────────────────────────────────

/// Mutable state threaded through the sequential statement translation pass.
///
/// GQL queries are a pipeline: each statement reads from and writes back to the
/// "working table".  `TranslationContext` tracks the plan accumulated so far so
/// that later statements can extend or filter it.
struct TranslationContext<'a> {
    /// The property graph the query is evaluated against.
    pg: Arc<PropertyGraph>,
    /// The plan built so far, or `None` before the first MATCH statement.
    current_plan: Option<LogicalPlan>,
    /// Names of every variable bound on an edge element seen so far in the
    /// pipeline. Used to classify `x.key` property accesses as edge- vs
    /// node-properties; collected from the pattern AST at each `MATCH` so it does
    /// not depend on how edges are lowered (leaf `EdgeScan`, `RelationScan`, …).
    edge_vars: HashSet<String>,
    /// Debug options for the current execution; used to dump UFAs.
    debug: &'a DebugOptions,
}

impl<'a> TranslationContext<'a> {
    /// Creates a fresh context with an empty working table.
    fn new(pg: Arc<PropertyGraph>, debug: &'a DebugOptions) -> Self {
        Self {
            pg,
            current_plan: None,
            edge_vars: HashSet::new(),
            debug,
        }
    }

    /// Dispatch a single [`Statement`] and update [`Self::current_plan`].
    fn translate_statement(&mut self, stmt: Statement) -> Result<(), PathExtractorError> {
        match stmt {
            Statement::Match(m) => {
                self.translate_match(&m.patterns, m.where_clause.as_ref(), false)
            }
            Statement::OptionalMatch(om) => {
                self.translate_match(&om.inner.patterns, om.inner.where_clause.as_ref(), true)
            }
            Statement::Return(r) => {
                let plan = self.translate_return(r.items, r.modifiers.as_ref())?;
                self.current_plan = Some(plan);
                Ok(())
            }
            Statement::With(w) => {
                self.translate_with(w.items, w.where_clause.as_ref(), w.modifiers.as_ref())
            }
            Statement::Unwind(u) => self.translate_unwind(u.expression),
            Statement::Set(_) => Err(PathExtractorError::NotImplemented(
                "SET is a write operation and is not supported in read queries.".into(),
            )),
            Statement::Call(_) => Err(PathExtractorError::NotImplemented(
                "CALL procedure is not yet supported.".into(),
            )),
        }
    }

    // ─────────────────────────────────────────────────────────────────────────
    // MATCH
    // ─────────────────────────────────────────────────────────────────────────

    /// Translate a `MATCH` (or `OPTIONAL MATCH`) statement and join its plan
    /// into the current working table.
    ///
    /// Multiple comma-separated patterns in the same `MATCH` are treated as an
    /// implicit cross-join followed by a natural join on shared variables.
    /// The optional `where_clause` is applied as a DataFusion `Filter` on top
    /// of the combined pattern plan before the join with the working table.
    ///
    /// When `is_optional` is `true` the join with the working table uses
    /// [`JoinType::Left`] so that rows from the working table without a match
    /// are preserved as NULL-extended tuples.
    fn translate_match(
        &mut self,
        patterns: &[PathPattern],
        where_clause: Option<&Expression>,
        is_optional: bool,
    ) -> Result<(), PathExtractorError> {
        // Classify and register every query variable of this MATCH up front, into one registry
        // shared across all of its path patterns (so a name used under a star in any pattern is a
        // list variable everywhere). The registry is then read while building each pattern's UFA.
        let mut registry = VariableRegistry::new();
        let mut occurrences = Vec::new();
        for pattern in patterns {
            collect_gql_path_variables(&pattern.expr, &mut occurrences);
            // Record this MATCH's edge variables so later `x.key` accesses are
            // classified as edge properties regardless of how the edge lowers.
            collect_gql_edge_variables(&pattern.expr, &mut self.edge_vars);
        }
        register_collected_variables(&occurrences, &mut registry)?;
        // Share the registry into any PathScan plan node so the physical operator can map
        // interior `var_set` bits back to variable names at execution time.
        let registry = Arc::new(registry);

        // Build a plan for all comma-separated path patterns (cross-joined). Each carries
        // its own ISO GQL prefix, so the execution mode is resolved per pattern.
        let mut match_plan: Option<LogicalPlan> = None;
        for pattern in patterns {
            let mode = resolve_path_mode(pattern.prefix.as_ref())?;
            let pattern_plan = translate_path_pattern_expression(
                mode,
                &self.pg,
                &pattern.expr,
                &registry,
                self.debug,
            )?;
            match_plan = Some(match match_plan {
                None => pattern_plan,
                Some(left) => translate_natural_join(left, pattern_plan, JoinType::Inner)?,
            });
        }

        let match_plan =
            match_plan.ok_or_else(|| PathExtractorError::BadQuery("MATCH with no patterns.".into()))?;

        // Apply WHERE filter, auto-injecting property scans as needed.
        let match_plan = match where_clause {
            None => match_plan,
            Some(expr) => {
                let mut bound = columns_from_plan(&match_plan);
                let accesses = collect_unbound_member_accesses_expr(expr, &bound);
                let match_plan = if !accesses.is_empty() {
                    let p = inject_property_scans(&self.pg, match_plan, accesses, &self.edge_vars)?;
                    bound = columns_from_plan(&p);
                    p
                } else {
                    match_plan
                };
                // Pass the match plan's schema so any correlated EXISTS/IN
                // subquery can qualify its outer references.
                let filter_expr = translate_expression(
                    &self.pg,
                    expr,
                    &bound,
                    None,
                    Some(match_plan.schema().as_ref()),
                    self.debug,
                )?;
                LogicalPlanBuilder::from(match_plan)
                    .filter(filter_expr)?
                    .build()?
            }
        };

        // Join with the existing working table.
        self.current_plan = Some(match &self.current_plan {
            None => match_plan,
            Some(existing) => {
                let join_type = if is_optional {
                    JoinType::Left
                } else {
                    JoinType::Inner
                };
                translate_natural_join(existing.clone(), match_plan, join_type)?
            }
        });
        Ok(())
    }

    // ─────────────────────────────────────────────────────────────────────────
    // RETURN
    // ─────────────────────────────────────────────────────────────────────────

    /// Translate a `RETURN` statement into a final [`LogicalPlan`].
    ///
    /// `RETURN *` passes the working table through unchanged.  `RETURN exprs`
    /// wraps it in a DataFusion [`Projection`].
    ///
    /// Before building the projection, any `n.key` member-access expressions
    /// that reference columns not yet in the working table are resolved by
    /// automatically joining in the appropriate node- or edge-property
    /// [`RelationScan`].  This allows `RETURN n.name`
    /// without a prior explicit property scan in the `MATCH` clause.
    ///
    /// The optional [`Modifiers`] (ORDER BY, SKIP, LIMIT) are applied on top
    /// via [`apply_modifiers`].
    fn translate_return(
        &self,
        items: ReturnItems,
        modifiers: Option<&Modifiers>,
    ) -> Result<LogicalPlan, PathExtractorError> {
        let base = self
            .current_plan
            .clone()
            .ok_or_else(|| PathExtractorError::BadQuery("RETURN without a preceding MATCH.".into()))?;

        let projected = self.project_items(base, &items)?;
        let bound = columns_from_plan(&projected);
        apply_modifiers(&self.pg, projected, modifiers, &bound, self.debug)
    }

    /// Build the projection for a `RETURN`/`WITH` item list.
    ///
    /// `RETURN *` / `WITH *` returns `base` unchanged. Otherwise: any top-level list
    /// comprehensions are rewritten into joined-in `List` columns
    /// (see [`rewrite_list_comprehensions`]); property scans for plain `n.key`
    /// accesses are auto-injected; and the resulting expressions are wrapped in a
    /// DataFusion [`Projection`].
    fn project_items(
        &self,
        base: LogicalPlan,
        items: &ReturnItems,
    ) -> Result<LogicalPlan, PathExtractorError> {
        let ReturnItems::Expressions(exprs) = items else {
            return Ok(base);
        };

        // Rewrite any top-level list comprehensions; each yields a joined-in column.
        let (base, comp_cols) = rewrite_list_comprehensions(&self.pg, base, exprs, self.debug)?;
        let mut bound = columns_from_plan(&base);

        // Auto-inject property scans for plain `n.key` accesses (comprehension items
        // are bare terms and contribute none here).
        let accesses = collect_unbound_member_accesses(exprs, &bound);
        let base = if accesses.is_empty() {
            base
        } else {
            let new_base = inject_property_scans(&self.pg, base, accesses, &self.edge_vars)?;
            bound = columns_from_plan(&new_base);
            new_base
        };

        let df_exprs = exprs
            .iter()
            .enumerate()
            .map(|(i, ne)| match comp_cols.get(&i) {
                Some(result_col) => {
                    let name = comprehension_output_name(ne);
                    Ok(Expr::Column(Column::from_name(result_col)).alias(name))
                }
                None => translate_named_expression(&self.pg, ne, &bound, self.debug),
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(LogicalPlan::Projection(Projection::try_new(
            df_exprs,
            Arc::new(base),
        )?))
    }

    // ─────────────────────────────────────────────────────────────────────────
    // WITH
    // ─────────────────────────────────────────────────────────────────────────

    /// Translate a `WITH` statement, replacing the current working table.
    ///
    /// `WITH` is structurally similar to `RETURN` except that the resulting
    /// plan becomes the new working table rather than the final output.  The
    /// optional `where_clause` is applied after the projection, and
    /// [`Modifiers`] (ORDER BY, SKIP, LIMIT) can further reshape the result.
    fn translate_with(
        &mut self,
        items: ReturnItems,
        where_clause: Option<&Expression>,
        modifiers: Option<&Modifiers>,
    ) -> Result<(), PathExtractorError> {
        let base = self
            .current_plan
            .clone()
            .ok_or_else(|| PathExtractorError::BadQuery("WITH without a preceding MATCH.".into()))?;

        let projected = self.project_items(base, &items)?;

        let filtered = match where_clause {
            None => projected,
            Some(expr) => {
                let new_bound = columns_from_plan(&projected);
                let filter_expr = translate_expression(
                    &self.pg,
                    expr,
                    &new_bound,
                    None,
                    Some(projected.schema().as_ref()),
                    self.debug,
                )?;
                LogicalPlanBuilder::from(projected)
                    .filter(filter_expr)?
                    .build()?
            }
        };

        let new_bound = columns_from_plan(&filtered);
        let plan = apply_modifiers(&self.pg, filtered, modifiers, &new_bound, self.debug)?;
        self.current_plan = Some(plan);
        Ok(())
    }

    // ─────────────────────────────────────────────────────────────────────────
    // UNWIND
    // ─────────────────────────────────────────────────────────────────────────

    /// Translate an `UNWIND` statement.
    ///
    /// `UNWIND expr AS alias` cross-joins the working table with the elements
    /// of the list value produced by `expr`.  This requires a DataFusion
    /// `Unnest` operator which is not yet wired up; the method returns
    /// [`PathExtractorError::NotImplemented`] for now.
    fn translate_unwind(
        &mut self,
        expr: crate::gql::ast::NamedExpression,
    ) -> Result<(), PathExtractorError> {
        let _ = expr;
        Err(PathExtractorError::NotImplemented(
            "UNWIND is not yet supported.".into(),
        ))
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Path pattern translation
// ─────────────────────────────────────────────────────────────────────────────

/// Build the predicate `col(var) == <node id>` constraining an already-realized
/// node column to an identity constant.  Node id columns are `UInt64`.
fn node_const_filter(var: &str, konst: Node) -> Expr {
    Expr::BinaryExpr(BinaryExpr::new(
        Box::new(Expr::Column(Column::from_name(var))),
        datafusion::logical_expr::Operator::Eq,
        Box::new(Expr::Literal(ScalarValue::UInt64(Some(konst.id)), None)),
    ))
}

/// Collapse an ISO GQL path pattern prefix — a (selector, restrictor) pair — onto
/// the executable [`PathMode`] that realizes it.
///
/// The two standard components are orthogonal, but the engine only implements the
/// five combinations below; anything else is rejected as
/// [`PathExtractorError::NotImplemented`] rather than silently approximated.
///
/// | Prefix | [`PathMode`] |
/// |---|---|
/// | *(none)* | [`Any`](PathMode::Any) |
/// | `WALK` / `ALL` / `ALL WALK` | [`Walk`](PathMode::Walk) |
/// | `TRAIL` / `ALL TRAIL` | [`Trail`](PathMode::Trail) |
/// | `SIMPLE` / `ACYCLIC` (with or without `ALL`) | [`Simple`](PathMode::Simple) |
/// | `ANY` / `ANY 1` / `ANY SHORTEST` (`WALK` or no mode) | [`Any`](PathMode::Any) |
/// | `ALL SHORTEST` (`WALK` or no mode) | [`Shortest`](PathMode::Shortest) |
///
/// Two deliberate deviations from ISO GQL:
///
/// * **No prefix resolves to [`Any`](PathMode::Any)**, not to the standard's
///   `ALL WALK`. `Any` binds one representative path per `(source, target)` pair
///   and is the cheap reachability route, which is the right default here.
/// * **`SIMPLE` is accepted for [`Simple`](PathMode::Simple)**, which actually
///   implements `ACYCLIC`: `PathEnumerator::seed` marks the start node visited, so
///   a closed path whose first node equals its last — legal under the standard's
///   `SIMPLE` — is not enumerated.
///
/// `ANY SHORTEST` → [`Any`](PathMode::Any) is exact rather than an approximation:
/// the Any-Path packing materializes one representative *shortest* path per pair.
/// A search prefix with no mode of its own means `WALK`, per the standard.
/// `PATH`/`PATHS` and the `GROUP` flag are parsed but carry no meaning here.
fn resolve_path_mode(prefix: Option<&PathPatternPrefix>) -> Result<PathMode, PathExtractorError> {
    use PathRestrictor as R;
    use PathSelector as S;

    // No prefix at all: keep the cheap one-path-per-pair default.
    let Some(prefix) = prefix else {
        return Ok(PathMode::Any);
    };
    let unsupported = |what: &str| {
        Err(PathExtractorError::NotImplemented(format!(
            "GQL path pattern prefix `{what}`"
        )))
    };
    // Both components default per the standard: `ALL` selector, `WALK` mode.
    let selector = prefix.selector.unwrap_or(S::All);
    let restrictor = prefix.restrictor.unwrap_or(R::Walk);

    match (selector, restrictor) {
        (S::All, R::Walk) => Ok(PathMode::Walk),
        (S::All, R::Trail) => Ok(PathMode::Trail),
        (S::All, R::Simple | R::Acyclic) => Ok(PathMode::Simple),
        // `ANY <k>` selects k paths per pair; only k = 1 is the plain `ANY` the
        // Any-Path packing implements.
        (S::Any(None | Some(1)), R::Walk) => Ok(PathMode::Any),
        (S::Any(Some(k)), R::Walk) => unsupported(&format!("ANY {k}")),
        (S::Any(_), r) => unsupported(&format!("ANY {}", mode_keyword(r))),
        (S::AnyShortest, R::Walk) => Ok(PathMode::Any),
        (S::AllShortest, R::Walk) => Ok(PathMode::Shortest),
        (S::AnyShortest, r) => unsupported(&format!("ANY SHORTEST {}", mode_keyword(r))),
        (S::AllShortest, r) => unsupported(&format!("ALL SHORTEST {}", mode_keyword(r))),
        (S::CountedShortest { count, group }, _) => unsupported(&format!(
            "SHORTEST {count}{}",
            if group { " GROUP" } else { "" }
        )),
    }
}

/// The GQL keyword spelling a [`PathRestrictor`], for error messages.
fn mode_keyword(restrictor: PathRestrictor) -> &'static str {
    match restrictor {
        PathRestrictor::Walk => "WALK",
        PathRestrictor::Trail => "TRAIL",
        PathRestrictor::Simple => "SIMPLE",
        PathRestrictor::Acyclic => "ACYCLIC",
    }
}

/// Translate a single [`PathPatternExpression`] into a [`LogicalPlan`].
///
/// Every pattern is first compiled to a minimal [`UFA`], which canonically
/// resolves node/edge alternation and juxtaposition (same-node) merging. The
/// automaton is then classified and lowered:
///
/// * [`UfaShape::Linear`] / [`UfaShape::Branching`] (acyclic) → a join /
///   `UNION` of [`RelationScan`] (and composed Filter/Projection) leaves that bind
///   **every** scalar variable as a real output column.
/// * [`UfaShape::Cyclic`] (Kleene `*`/`+`, or over the path cap) → the PMR
///   PMR path node ([`PathPlanNode`], `output = Pairs`), which binds only the endpoints.
///
/// Inline `{key: value}` property predicates are not represented in the UFA, so
/// they are collected from the AST and re-attached after lowering.
fn translate_path_pattern_expression(
    mode: PathMode,
    pg: &Arc<PropertyGraph>,
    expr: &PathPatternExpression,
    reg: &Arc<VariableRegistry>,
    debug: &DebugOptions,
) -> Result<LogicalPlan, PathExtractorError> {
    // Choose direction up front (AST-only): the PMR is
    // always built forward from its source endpoint, so seed it from the more-selective
    // endpoint by reversing the pattern when the target outranks the source. Building the
    // automaton from the reversed expression means the single UFA we build is the one we
    // execute — and the one we dump. `PathExec` derives the finite initial node set from the
    // resulting UFA's source restriction at execution time.
    let reverse = endpoint_rank(pg, extract_endpoint_node(expr, false))
        > endpoint_rank(pg, extract_endpoint_node(expr, true));
    let reversed_expr: Option<PathPatternExpression> = reverse.then(|| expr.reverse());
    let expr: &PathPatternExpression = reversed_expr.as_ref().unwrap_or(expr);

    let ufa = UFA::from_gql_path_with_vars(expr, &pg.graph_view(), reg.as_ref())?;
    maybe_dump_ufa(
        &ufa,
        debug.ufa_dir.as_deref(),
        pg.as_ref(),
        Some(reg.as_ref()),
    );

    // A non-default path mode (Trail/Simple/Walk/Shortest) is enforced only by the PMR
    // `PathScan` operator; the acyclic `Linear`/`Branching` lowerings ignore node/edge repetition.
    // So force the PathScan route whenever a mode other than the default `Any` is
    // requested, even for acyclic shapes.
    if mode != PathMode::Any {
        return translate_via_ufa_with(mode, pg, expr, ufa, reg, debug);
    }

    // Inline `{key: value}` specs are compiled into the UFA as constraint sentinels and realised
    // by the per-constraint plans spliced below (acyclic) or attached as PathScan children
    // (cyclic) — no post-hoc predicate re-attachment is needed.
    match ufa.analyze(UFA_LOWER_MAX_PATHS) {
        UfaShape::Linear(path) => {
            lower_linear_path(&path, reg.as_ref(), pg, ufa.constraints(), debug)
        }
        UfaShape::Branching(paths) => {
            lower_branching(&paths, reg.as_ref(), pg, ufa.constraints(), debug)
        }
        // Cyclic / over-cap: the PMR PathScan enforces interior and endpoint constraints.
        UfaShape::Cyclic => translate_via_ufa_with(mode, pg, expr, ufa, reg, debug),
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Property-constraint plans
// ─────────────────────────────────────────────────────────────────────────────

/// Internal edge source-column name in a constraint sub-plan (pre-projection).
const C_SRC: &str = "__c_src";
/// Internal edge-id-column name in a constraint sub-plan (pre-projection).
const C_EDGE: &str = "__c_edge";
/// Internal edge destination-column name in a constraint sub-plan (pre-projection).
const C_DST: &str = "__c_dst";
/// Internal node-column name in a node-constraint sub-plan (pre-projection).
const C_NODE: &str = "__c_node";

/// Build the DataFusion plan realising one property constraint: the edges (or
/// nodes) satisfying *label ∧ property* — a label-filtered scan hash-joined with
/// one property scan per `{key: value}` pair. This is the plan a
/// [`constraint_sentinel`](crate::pmr::constraint_sentinel) refers to.
///
/// Edge output is `(from, edge, to)` in **traversal** order: a reverse edge swaps
/// graph source/target so the current node is always `from`. Node output is a
/// single node column. `*_var` name the projected columns (a `None` column is
/// dropped); `*_const` fold an identity endpoint into an equality filter. The
/// cyclic (PathScan child) caller passes fixed `from`/`edge`/`to` (or `node`)
/// names and no consts; the acyclic splice passes the wired position/edge names.
#[allow(clippy::too_many_arguments)]
fn build_constraint_plan(
    pg: &Arc<PropertyGraph>,
    spec: &ConstraintSpec,
    from_var: Option<&str>,
    edge_var: Option<&str>,
    to_var: Option<&str>,
    from_const: Option<Node>,
    to_const: Option<Node>,
    debug: &DebugOptions,
) -> Result<LogicalPlan, PathExtractorError> {
    match spec.kind {
        TransitionKind::Edge => {
            // An edge carries at most one label (two distinct edge labels stay a merge
            // contradiction), already resolved to a node (reverse-bit-free) at UFA
            // construction.
            let label = spec.labels.first().copied();
            // Every edge of `label` as (src, edge, dst) in graph order; direction is applied
            // below by choosing which endpoint is the traversal `from`. A labeled edge is a
            // forward `edges_by_label` probe; a wildcard edge is a full `edges` scan.
            let edge_scan: LogicalPlan = match label {
                Some(l) => labeled_edge_scan(
                    pg,
                    l,
                    &ScanDirection::Forward,
                    None,
                    None,
                    Some(C_SRC),
                    Some(C_EDGE),
                    Some(C_DST),
                ),
                None => full_edges_scan(pg, C_SRC, C_EDGE, C_DST),
            };

            let mut plans = vec![edge_scan];
            for (i, pair) in spec.pairs.iter().enumerate() {
                plans.push(property_filter_plan(
                    pg,
                    C_EDGE,
                    &pair.key.0,
                    &pair.value,
                    i,
                    true,
                )?);
            }
            let joined = join_plans(plans)?;
            let joined = apply_where_conditions(pg, joined, &spec.wheres, C_EDGE, true, debug)?;

            let (from_col, to_col) = match spec.direction {
                EdgeDir::Reverse => (C_DST, C_SRC),
                EdgeDir::Forward | EdgeDir::Both => (C_SRC, C_DST),
            };
            let filtered =
                apply_const_filters(joined, &[(from_col, from_const), (to_col, to_const)])?;
            project_named(
                filtered,
                &[(from_col, from_var), (C_EDGE, edge_var), (to_col, to_var)],
            )
        }
        TransitionKind::Node => {
            // The label conjunction intersects on the shared node column: each real
            // label is a `node_labels_by_label` scan, while an identity label
            // (`Q`/`P`-typed) is a node-id equality applied as a filter. Two distinct
            // identities then filter to empty — a node has exactly one id.
            let mut plans: Vec<LogicalPlan> = Vec::new();
            let mut const_filters: Vec<(&str, Option<Node>)> = vec![(C_NODE, from_const)];
            for l in &spec.labels {
                match classify_node_label(*l) {
                    NodeLabelClass::Label(lbl) => {
                        plans.push(node_scan_plan(pg, C_NODE, Some(lbl))?)
                    }
                    NodeLabelClass::Identity(c) => const_filters.push((C_NODE, Some(c))),
                    NodeLabelClass::Wildcard => {}
                }
            }
            // A bare positive `EXISTS { … }` correlated on the element variable is
            // itself a node-set producer: the subquery's rows for that variable are
            // exactly the nodes satisfying the predicate. Translate such conditions
            // directly instead of filtering a base scan through a decorrelated semi
            // join — both cheaper and independent of the `node_labels` fallback below.
            let mut residual_wheres: Vec<ElementWhere> = Vec::new();
            for cond in &spec.wheres {
                match exists_node_set_plan(pg, cond, debug)? {
                    Some(plan) => plans.push(plan),
                    None => residual_wheres.push(cond.clone()),
                }
            }

            // A label-less / identity-only element still needs a base plan producing the
            // node column. Prefer deriving it from the element's own predicates: `{k: v}`
            // pairs and residual-WHERE property accesses each contribute a
            // `node_properties_by_key` scan that binds C_NODE by itself, so an all-nodes
            // base scan would only redundantly re-filter that result. Only when nothing
            // references a property does the element genuinely ask for the active domain.
            if plans.is_empty() && spec.pairs.is_empty() {
                match first_member_access(&residual_wheres) {
                    Some((base, key)) => plans.push(property_scan_plan(
                        pg,
                        C_NODE,
                        &key,
                        &format!("{base}__{key}"),
                        false,
                    )),
                    None => plans.push(node_scan_plan(pg, C_NODE, None)?),
                }
            }
            for (i, pair) in spec.pairs.iter().enumerate() {
                plans.push(property_filter_plan(
                    pg,
                    C_NODE,
                    &pair.key.0,
                    &pair.value,
                    i,
                    false,
                )?);
            }
            let joined = join_plans(plans)?;
            let joined =
                apply_where_conditions(pg, joined, &residual_wheres, C_NODE, false, debug)?;
            let filtered = apply_const_filters(joined, &const_filters)?;
            project_named(filtered, &[(C_NODE, from_var)])
        }
    }
}

/// Apply each inline `WHERE` predicate of a constraint to `plan`, using the same
/// property-scan auto-injection as a top-level `WHERE`.
///
/// The element's internal column (`element_col` — `C_NODE` for a node, `C_EDGE`
/// for an edge) is exposed under the predicate's own variable name so that
/// `n` resolves to it and `n.key` accesses inject a `NodePropertyScan` /
/// `EdgePropertyScan` producing an `n__key` column. The alias and injected value
/// columns are discarded by the caller's final `project_named`, so the constraint
/// plan's output columns are unchanged.
fn apply_where_conditions(
    pg: &Arc<PropertyGraph>,
    mut plan: LogicalPlan,
    wheres: &[ElementWhere],
    element_col: &str,
    is_edge: bool,
    debug: &DebugOptions,
) -> Result<LogicalPlan, PathExtractorError> {
    for cond in wheres {
        let var = cond.var.0.clone();
        // Expose the canonical element column under the predicate's variable name so
        // a bare `n` reference resolves to it. The property value columns below are
        // joined on the canonical column (like the `{key: value}` pair path), so no
        // duplicate-named join key — and hence no ambiguous reference — is created.
        if var != element_col {
            plan = apply_aliases(plan, &[(element_col.to_string(), var.clone())])?;
        }
        // Materialise each not-yet-present `n.key` as an `n__key` value column,
        // keyed on the canonical element column. Deriving `bound` from the live
        // schema skips a key a previous (merged) condition already injected.
        let bound = columns_from_plan(&plan);
        for (base, key) in collect_unbound_member_accesses_expr(&cond.expr, &bound) {
            let value_var = format!("{base}__{key}");
            let scan = property_scan_plan(pg, element_col, &key, &value_var, is_edge);
            plan = translate_natural_join(plan, scan, JoinType::Inner)?;
        }
        let bound = columns_from_plan(&plan);
        let filter_expr = translate_expression(
            pg,
            &cond.expr,
            &bound,
            None,
            Some(plan.schema().as_ref()),
            debug,
        )?;
        plan = LogicalPlanBuilder::from(plan)
            .filter(filter_expr)?
            .build()?;
    }
    Ok(plan)
}

/// The first `var.key` member access appearing in `wheres`, if any — used to
/// seed a constraint plan's base scan from a property relation instead of the
/// all-nodes fallback (see [`build_constraint_plan`]). The value-column naming
/// (`{base}__{key}`) matches what [`apply_where_conditions`] would inject, so
/// the seeded scan is recognised as already bound and not re-joined.
fn first_member_access(wheres: &[ElementWhere]) -> Option<(String, String)> {
    wheres.iter().find_map(|cond| {
        // Only the element's own variable counts as bound: accesses are
        // collected exactly when their base is a known column.
        let bound = HashSet::from([cond.var.0.clone()]);
        collect_unbound_member_accesses_expr(&cond.expr, &bound)
            .into_iter()
            .next()
    })
}

/// Translate a node-element `WHERE` that is a bare positive `EXISTS { … }`
/// correlated on the element variable directly into the node set it denotes:
/// `Distinct(project(subquery, var → C_NODE))`. Returns `None` for any other
/// condition shape (left to [`apply_where_conditions`]), including an
/// uncorrelated EXISTS (whose subquery does not bind the variable).
///
/// The direct translation replaces `universe ⋉ subquery` — the decorrelated form
/// [`apply_where_conditions`] would produce — with `Distinct(subquery)`, which is
/// equivalent because every subquery binding of the variable is a graph node.
/// It also avoids materialising an all-nodes semi join and sidesteps the
/// label-less fallback scan of `node_labels`, which does not enumerate the node
/// universe on Wikidata imports.
fn exists_node_set_plan(
    pg: &Arc<PropertyGraph>,
    cond: &ElementWhere,
    debug: &DebugOptions,
) -> Result<Option<LogicalPlan>, PathExtractorError> {
    let Expression::Term(ExpressionTerm::Exists(query)) = &cond.expr else {
        return Ok(None);
    };
    let inner = subquery_working_plan(pg, query, debug)?;
    if !columns_from_plan(&inner).contains(&cond.var.0) {
        return Ok(None);
    }
    let projected = project_named(inner, &[(&cond.var.0, Some(C_NODE))])?;
    Ok(Some(
        LogicalPlanBuilder::from(projected).distinct()?.build()?,
    ))
}

/// A property-scan sub-plan restricting `entity_var`'s `key` to equal `value`
/// (the literal is encoded as a node id, matching the stored value encoding).
fn property_filter_plan(
    pg: &Arc<PropertyGraph>,
    entity_var: &str,
    key: &str,
    value: &Expression,
    idx: usize,
    is_edge: bool,
) -> Result<LogicalPlan, PathExtractorError> {
    // Property literals cannot contain subqueries, so no live `DebugOptions` is needed.
    let value_expr = translate_expression(
        pg,
        value,
        &HashSet::new(),
        Some(GqlExprType::Node),
        None,
        &DebugOptions::default(),
    )?;
    // A literal value lowers to a UInt64 node id (see `literal_to_node`/`translate_term`).
    // Pin it as keys[1] so the indexed scan binary-searches the value column directly,
    // avoiding a linear `Filter` over the whole property-key group.
    if let Expr::Literal(ScalarValue::UInt64(Some(id)), _) = value_expr {
        return Ok(property_pinned_scan_plan(
            pg,
            entity_var,
            key,
            Node { id },
            is_edge,
        ));
    }
    // Fallback: value is not a plan-time constant — scan the whole group and filter.
    let value_var = format!("__c_v{idx}");
    let scan = property_scan_plan(pg, entity_var, key, &value_var, is_edge);
    let eq = Expr::BinaryExpr(BinaryExpr::new(
        Box::new(Expr::Column(Column::from_name(&value_var))),
        datafusion::logical_expr::Operator::Eq,
        Box::new(value_expr),
    ));
    Ok(LogicalPlanBuilder::from(scan).filter(eq)?.build()?)
}

/// Add a `col == const` equality filter for each `Some` constant.
fn apply_const_filters(
    plan: LogicalPlan,
    filters: &[(&str, Option<Node>)],
) -> Result<LogicalPlan, PathExtractorError> {
    let mut plan = plan;
    for &(col, konst) in filters {
        if let Some(k) = konst {
            plan = LogicalPlanBuilder::from(plan)
                .filter(node_const_filter(col, k))?
                .build()?;
        }
    }
    Ok(plan)
}

/// Monotonic counter giving every [`qualify_plan`] alias a unique table qualifier.
static QUALIFY_COUNT: AtomicUsize = AtomicUsize::new(0);

/// Wrap `plan` in a uniquely-named `SubqueryAlias`, re-qualifying every one of its
/// columns under a single fresh table reference.
///
/// An aliased projection expression (`col(x).alias(name)`) carries no table
/// qualifier, so a plan finished with such a projection exposes *unqualified*
/// columns. Natural-joining such a plan against a leaf scan — whose columns are
/// qualified `GQL{N}.…` by [`create_df_schema`] — leaves the joined schema holding
/// both an unqualified `p` and a qualified `GQL{N}.p`, which DataFusion rejects as
/// ambiguous. Re-qualifying under a distinct `GQLc{N}` prefix restores the
/// leaf-scan convention so every natural-join input is consistently qualified.
fn qualify_plan(plan: LogicalPlan) -> Result<LogicalPlan, PathExtractorError> {
    let n = QUALIFY_COUNT.fetch_add(1, atomic::Ordering::Relaxed);
    Ok(LogicalPlanBuilder::from(plan)
        .alias(format!("GQLc{n}"))?
        .build()?)
}

/// Project `col AS name` for each pair whose target name is `Some`. When all are
/// `None` (a fully anonymous element) a marker column keeps the plan valid.
///
/// The result is re-qualified via [`qualify_plan`] so its aliased columns do not
/// clash with the qualified columns of a leaf scan it is later natural-joined with.
fn project_named(
    plan: LogicalPlan,
    cols: &[(&str, Option<&str>)],
) -> Result<LogicalPlan, PathExtractorError> {
    let mut exprs: Vec<Expr> = cols
        .iter()
        .filter_map(|&(src, name)| name.map(|n| Expr::Column(Column::from_name(src)).alias(n)))
        .collect();
    if exprs.is_empty() {
        exprs.push(lit(true).alias("__match"));
    }
    qualify_plan(LogicalPlanBuilder::from(plan).project(exprs)?.build()?)
}

/// Locate the endpoint node pattern (leftmost when `take_first` is `true`,
/// rightmost otherwise) of a [`PathPatternExpression`].
///
/// Returns `None` if the endpoint is anonymous (e.g. an edge or quantified
/// sub-pattern with no surrounding node parenthesis) — the caller should mint
/// a placeholder variable name in that case.
fn extract_endpoint_node(expr: &PathPatternExpression, take_first: bool) -> Option<&NodePattern> {
    match expr {
        PathPatternExpression::Factor(PathFactor::Primary(PathPrimary::Element(
            ElementPattern::Node(np),
        ))) => Some(np),
        PathPatternExpression::Factor(PathFactor::Primary(PathPrimary::Parenthesized(paren))) => {
            extract_endpoint_node(&paren.expression, take_first)
        }
        PathPatternExpression::Concat { children } if !children.is_empty() => {
            let idx = if take_first { 0 } else { children.len() - 1 };
            extract_endpoint_node(&children[idx], take_first)
        }
        PathPatternExpression::Alternative { children }
        | PathPatternExpression::Multiset { children }
            if !children.is_empty() =>
        {
            // Trust the parser: each branch must share the same endpoint
            // variables.  Use the first branch's endpoints.
            extract_endpoint_node(&children[0], take_first)
        }
        _ => None,
    }
}

/// The constraint a node-kind UFA transition's label imposes on its graph node.
enum NodeLabelClass {
    /// No constraint (wildcard).
    Wildcard,
    /// The node must *be* this identity node (`:Q8` / `:P31`).
    Identity(Node),
    /// The node must carry this (non-identity) label (`:Person`).
    Label(Node),
}

/// Classify a node-kind transition label. Identity is `Q`/`P`-typed (mirror of
/// [`is_identity_label_name`] at the [`Node`] level); plain labels resolve to a
/// `String`/`Label`-typed node.
fn classify_node_label(label: Node) -> NodeLabelClass {
    if is_wildcard(label) {
        NodeLabelClass::Wildcard
    } else if matches!(
        label.node_type(),
        NodeType::WikidataidQ | NodeType::WikidataidP
    ) {
        NodeLabelClass::Identity(label)
    } else {
        NodeLabelClass::Label(label)
    }
}

/// Recover the **scalar** (non-list) query-variable names bound by `var_set`,
/// sorted. List variables (those under a quantifier) are skipped: they bind a
/// sequence and cannot map to a single output column, so — as with `PathScan` —
/// they are left unbound by the join lowering.
fn scalar_var_names(reg: &VariableRegistry, var_set: u64) -> Vec<String> {
    let mut names = Vec::new();
    let mut bits = var_set;
    while bits != 0 {
        let bit = bits & bits.wrapping_neg();
        bits ^= bit;
        if let Some(name) = reg.name_of(bit)
            && reg.is_list(name) == Some(false)
        {
            names.push(name.to_string());
        }
    }
    names.sort();
    names
}

/// Decompose an edge-kind transition label into its `EdgeScan` label (un-reversed,
/// `None` for a wildcard) and scan direction (`Backward` when the label was
/// reversed for a `<-` edge, else `Forward`). The `Both` direction surfaces as two
/// separate transitions and is handled one path at a time by [`lower_branching`].
fn edge_label_dir(label: Node) -> (Option<Node>, ScanDirection) {
    let (base, direction) = if label.is_reverse() {
        (label.reverse(), ScanDirection::Backward)
    } else {
        (label, ScanDirection::Forward)
    };
    let resolved = if is_wildcard(base) { None } else { Some(base) };
    (resolved, direction)
}

/// Build a leaf plan for a **labeled** forward/backward edge as a [`RelationScan`]
/// probe of `edges_by_label` / `edges_by_label_dst`.
///
/// The relation, key vector, and per-endpoint data-column mapping mirror the
/// former `edge_label_scan` in `operator_pg` (data layouts:
/// `edges_by_label = [src=0, edge=1, dst=2]`, `edges_by_label_dst = [dst=0, edge=1, src=2]`):
///
/// | Direction | const given | Relation             | keys             | src→ edge→ dst→ |
/// |-----------|-------------|----------------------|------------------|-----------------|
/// | Forward   | none / src  | `edges_by_label`     | `[label(, src)]` | 0, 1, 2         |
/// | Forward   | dst         | `edges_by_label_dst` | `[label, dst]`   | 2, 1, 0         |
/// | Backward  | none / dst  | `edges_by_label`     | `[label(, dst)]` | 2, 1, 0         |
/// | Backward  | src         | `edges_by_label_dst` | `[label, src]`   | 0, 1, 2         |
///
/// A projected column is emitted (in `src, edge, dst` order) exactly for each
/// endpoint whose variable is `Some`, matching the former `WantColumns`.
#[allow(clippy::too_many_arguments)]
fn labeled_edge_scan(
    pg: &Arc<PropertyGraph>,
    label: Node,
    direction: &ScanDirection,
    src_const: Option<Node>,
    dst_const: Option<Node>,
    src_var: Option<&str>,
    edge_var: Option<&str>,
    dst_var: Option<&str>,
) -> LogicalPlan {
    // (relation, keys, (src_col, edge_col, dst_col)); `Both` is split upstream and
    // never reaches a labeled linear edge, so only Forward/Backward occur here.
    let (relation, keys, (src_col, edge_col, dst_col)) = match direction {
        ScanDirection::Forward => match dst_const {
            Some(dc) => (rel_names::EDGES_BY_LABEL_DST, vec![label, dc], (2, 1, 0)),
            None => {
                let keys = src_const.map_or_else(|| vec![label], |sc| vec![label, sc]);
                (rel_names::EDGES_BY_LABEL, keys, (0, 1, 2))
            }
        },
        ScanDirection::Backward => match src_const {
            Some(sc) => (rel_names::EDGES_BY_LABEL_DST, vec![label, sc], (0, 1, 2)),
            None => {
                let keys = dst_const.map_or_else(|| vec![label], |dc| vec![label, dc]);
                (rel_names::EDGES_BY_LABEL, keys, (2, 1, 0))
            }
        },
        ScanDirection::Both => {
            unreachable!("`Both` direction is split upstream and never reaches labeled_edge_scan")
        }
    };

    // Emit one projected column per wanted endpoint, in (src, edge, dst) order —
    // the same (src, edge, dst) order the former EdgeScan output produced.
    let mut projection = Vec::with_capacity(3);
    let mut names: Vec<String> = Vec::with_capacity(3);
    for (want, col) in [(src_var, src_col), (edge_var, edge_col), (dst_var, dst_col)] {
        if let Some(name) = want {
            projection.push(col);
            names.push(name.to_string());
        }
    }

    let schema = create_df_schema(names, "GQL");
    RelationScan::new(
        pg.store().clone(),
        relation,
        RelationAccess::Indexed { keys, projection },
        schema,
    )
    .into()
}

/// Internal graph-source column of a residual edge scan (pre-projection).
const E_SRC: &str = "__e_src";
/// Internal edge-id column of a residual edge scan (pre-projection).
const E_EDGE: &str = "__e_edge";
/// Internal graph-target column of a residual edge scan (pre-projection).
const E_DST: &str = "__e_dst";

/// Full scan of `edges` as graph-order `(source, edge_id, target)` columns named
/// `s`/`e`/`d`, synthesizing the edge-id column from each row index (see
/// [`ProjectedColumn::EdgeId`]).
fn full_edges_scan(pg: &Arc<PropertyGraph>, s: &str, e: &str, d: &str) -> LogicalPlan {
    let schema = create_df_schema([s.to_string(), e.to_string(), d.to_string()], "GQL");
    RelationScan::new(
        pg.store().clone(),
        rel_names::EDGES,
        RelationAccess::Simple {
            projection: vec![
                ProjectedColumn::Data(0),
                ProjectedColumn::EdgeId,
                ProjectedColumn::Data(2),
            ],
        },
        schema,
    )
    .into()
}

/// Gather the edges incident to node id `key` via `anchor` (`edges_by_source` /
/// `edges_by_target`), emitting graph-order `(E_SRC, E_EDGE, E_DST)`.
fn incident_scan(pg: &Arc<PropertyGraph>, anchor: &str, key: Node) -> LogicalPlan {
    let schema = create_df_schema(
        [E_SRC.to_string(), E_EDGE.to_string(), E_DST.to_string()],
        "GQL",
    );
    RelationScan::new(
        pg.store().clone(),
        anchor,
        RelationAccess::IncidentEdges {
            edges_relation: rel_names::EDGES.to_string(),
            key,
        },
        schema,
    )
    .into()
}

/// Build a leaf plan for the **residual** edge cases that [`labeled_edge_scan`]
/// does not cover: unlabeled/wildcard edges (any const combination) and two-const
/// labeled point lookups.
///
/// Every case reduces to: (1) a base scan producing graph-order
/// `(E_SRC, E_EDGE, E_DST)` — an O(degree) gather anchored on a constant endpoint
/// ([`incident_scan`]), a labeled indexed probe (two-const case), or a full
/// [`full_edges_scan`] when no endpoint is constant; (2) an optional
/// `E_DST == const` filter for a graph-target constant the base scan's key/anchor
/// did not already enforce; (3) a projection mapping graph → logical endpoints per
/// `direction` and renaming to the wanted variables.
///
/// `direction` is `Forward`/`Backward` in practice (undirected edges are split
/// upstream by [`lower_branching`]); `Both` is handled defensively as a union.
#[allow(clippy::too_many_arguments)]
fn composite_edge_scan(
    pg: &Arc<PropertyGraph>,
    label: Option<Node>,
    direction: &ScanDirection,
    src_const: Option<Node>,
    dst_const: Option<Node>,
    src_var: Option<&str>,
    edge_var: Option<&str>,
    dst_var: Option<&str>,
) -> Result<LogicalPlan, PathExtractorError> {
    if matches!(direction, ScanDirection::Both) {
        let fwd = composite_edge_scan(
            pg,
            label,
            &ScanDirection::Forward,
            src_const,
            dst_const,
            src_var,
            edge_var,
            dst_var,
        )?;
        let bwd = composite_edge_scan(
            pg,
            label,
            &ScanDirection::Backward,
            src_const,
            dst_const,
            src_var,
            edge_var,
            dst_var,
        )?;
        return union_plans(vec![fwd, bwd]);
    }
    let forward = matches!(direction, ScanDirection::Forward);
    // Logical endpoint constants mapped onto graph endpoints.
    let (gsrc_const, gdst_const) = if forward {
        (src_const, dst_const)
    } else {
        (dst_const, src_const)
    };

    // (base scan producing graph (E_SRC, E_EDGE, E_DST), graph-dst const still to enforce)
    let (base, pending_dst): (LogicalPlan, Option<Node>) = match label {
        // Reached only for the two-const labeled case (≤1 const → labeled_edge_scan).
        Some(l) => {
            let gsc = gsrc_const.expect("two-const labeled edge must have a graph-source constant");
            let schema = create_df_schema(
                [E_SRC.to_string(), E_EDGE.to_string(), E_DST.to_string()],
                "GQL",
            );
            let scan = RelationScan::new(
                pg.store().clone(),
                rel_names::EDGES_BY_LABEL, // data [src=0, edge=1, dst=2]
                RelationAccess::Indexed {
                    keys: vec![l, gsc],
                    projection: vec![0, 1, 2],
                },
                schema,
            )
            .into();
            (scan, gdst_const)
        }
        None => {
            if let Some(gsc) = gsrc_const {
                (
                    incident_scan(pg, rel_names::EDGES_BY_SOURCE, gsc),
                    gdst_const,
                )
            } else if let Some(gdc) = gdst_const {
                (incident_scan(pg, rel_names::EDGES_BY_TARGET, gdc), None)
            } else {
                (full_edges_scan(pg, E_SRC, E_EDGE, E_DST), None)
            }
        }
    };

    let base = match pending_dst {
        Some(k) => LogicalPlanBuilder::from(base)
            .filter(node_const_filter(E_DST, k))?
            .build()?,
        None => base,
    };

    let (log_src_col, log_dst_col) = if forward {
        (E_SRC, E_DST)
    } else {
        (E_DST, E_SRC)
    };
    project_named(
        base,
        &[
            (log_src_col, src_var),
            (E_EDGE, edge_var),
            (log_dst_col, dst_var),
        ],
    )
}

/// Build a leaf node-scan plan over the [`RelationStore`](crate::storage::relation_store::RelationStore).
///
/// * `Some(label)` → a probe of `node_labels_by_label` (key = label, emits the
///   node column).
/// * `None` → the **active domain**: the deduplicated union of the node
///   columns of `node_labels`, `node_properties`, `edges_by_source`, and
///   `edges_by_target` — every node with a label, a property, or an incident
///   edge. Only queries that semantically ask for "all nodes" (an isolated
///   `MATCH (x)`, or a label-less element whose `WHERE` binds no property)
///   reach this arm; anything cheaper is derived from the element's own
///   predicates by the callers.
fn node_scan_plan(
    pg: &Arc<PropertyGraph>,
    node_var: &str,
    label: Option<Node>,
) -> Result<LogicalPlan, PathExtractorError> {
    let schema = create_df_schema([node_var.to_string()], "GQL");
    match label {
        Some(label_node) => Ok(RelationScan::new(
            pg.store().clone(),
            rel_names::NODE_LABELS_BY_LABEL,
            RelationAccess::Indexed {
                keys: vec![label_node],
                projection: vec![0],
            },
            schema,
        )
        .into()),
        None => {
            let scan = |relation: &'static str| -> LogicalPlan {
                RelationScan::new(
                    pg.store().clone(),
                    relation,
                    RelationAccess::Simple {
                        projection: vec![ProjectedColumn::Data(0)],
                    },
                    schema.clone(),
                )
                .into()
            };
            let union = union_plans(vec![
                scan(rel_names::NODE_LABELS),
                scan(rel_names::NODE_PROPERTIES),
                scan(rel_names::EDGES_BY_SOURCE),
                scan(rel_names::EDGES_BY_TARGET),
            ])?;
            let distinct = LogicalPlan::Distinct(Distinct::All(Arc::new(union)));
            // A UNION's derived schema strips all qualifiers; requalify so a
            // downstream natural join never sees the same column name both
            // unqualified and qualified (an ambiguous reference).
            Ok(LogicalPlanBuilder::from(distinct)
                .alias(unique_table_ref("GQL"))?
                .build()?)
        }
    }
}

/// Build a plan binding `var` to the constant node `c` — one row when `c` is
/// part of the graph's active domain (plan-time probe, see
/// [`PropertyGraph::node_exists`]), zero rows otherwise. Replaces enumerating
/// a node universe and filtering it down to the constant.
fn const_node_plan(
    pg: &Arc<PropertyGraph>,
    var: &str,
    c: Node,
) -> Result<LogicalPlan, PathExtractorError> {
    Ok(LogicalPlanBuilder::empty(pg.node_exists(c))
        .project(vec![lit(c.id).alias(var)])?
        .build()?)
}

/// Resolve a property-key name to the [`Node`] it is stored under, mirroring the
/// former exec-time `resolve_string_node`: Wikidata `P`/`Q` ids map by numeric id,
/// any other name maps to a string node (ids never stored yield empty lookups).
fn resolve_property_key(pg: &PropertyGraph, key: &str) -> Node {
    let value =
        DataValue::from_gql_label(key).unwrap_or_else(|_| DataValue::String(key.to_owned()));
    pg.datavalue_to_node(&value)
}

/// Build a leaf property-scan plan: probe `node_properties_by_key` /
/// `edge_properties_by_key` (per `is_edge`) for `key` and emit the
/// `(element_var, value_var)` columns. The key is resolved to its stored `Node`
/// at plan time (see [`resolve_property_key`]).
fn property_scan_plan(
    pg: &Arc<PropertyGraph>,
    element_var: &str,
    key: &str,
    value_var: &str,
    is_edge: bool,
) -> LogicalPlan {
    let key_node = resolve_property_key(pg, key);
    let relation = if is_edge {
        rel_names::EDGE_PROPERTIES_BY_KEY
    } else {
        rel_names::NODE_PROPERTIES_BY_KEY
    };
    let schema = create_df_schema([element_var.to_string(), value_var.to_string()], "GQL");
    RelationScan::new(
        pg.store().clone(),
        relation,
        RelationAccess::Indexed {
            keys: vec![key_node],
            // Data columns are [value, node] — emit (element, value) as (col 1, col 0).
            projection: vec![1, 0],
        },
        schema,
    )
    .into()
}

/// Build a leaf property-scan plan that pins both the property `key` and a constant
/// `value_node`, emitting only the `element_var` column. The value is passed as a
/// second index key so the scan binary-searches the (value-sorted) key group instead
/// of returning it whole for a linear `Filter` (see [`property_filter_plan`]).
fn property_pinned_scan_plan(
    pg: &Arc<PropertyGraph>,
    element_var: &str,
    key: &str,
    value_node: Node,
    is_edge: bool,
) -> LogicalPlan {
    let key_node = resolve_property_key(pg, key);
    let relation = if is_edge {
        rel_names::EDGE_PROPERTIES_BY_KEY
    } else {
        rel_names::NODE_PROPERTIES_BY_KEY
    };
    let schema = create_df_schema([element_var.to_string()], "GQL");
    RelationScan::new(
        pg.store().clone(),
        relation,
        RelationAccess::Indexed {
            keys: vec![key_node, value_node],
            // Data columns are [value, node] — value is pinned via keys[1], emit node.
            projection: vec![1],
        },
        schema,
    )
    .into()
}

/// Project every existing column plus `col(canonical) AS alias` for each
/// `(canonical, alias)` pair, so that several variable names denoting the same
/// merged node/edge all resolve to columns.
fn apply_aliases(
    plan: LogicalPlan,
    aliases: &[(String, String)],
) -> Result<LogicalPlan, PathExtractorError> {
    if aliases.is_empty() {
        return Ok(plan);
    }
    let mut exprs: Vec<Expr> = plan
        .schema()
        .fields()
        .iter()
        .map(|f| Expr::Column(Column::from_name(f.name())))
        .collect();
    for (canonical, alias) in aliases {
        exprs.push(Expr::Column(Column::from_name(canonical)).alias(alias));
    }
    // Re-qualify: the added aliases are unqualified, so this projection would
    // otherwise mix unqualified and qualified same-named columns when later
    // natural-joined against a leaf scan (see [`qualify_plan`]).
    qualify_plan(LogicalPlanBuilder::from(plan).project(exprs)?.build()?)
}

/// Lower a single linear UFA path (`Node, Edge, Node, …`) into a natural-join of
/// `NodeScan`/`EdgeScan` leaves that binds every scalar variable as a real
/// column.
///
/// Each node step is a graph-node *position*; each edge step connects two
/// consecutive positions. Identity labels at an anonymous endpoint fold into the
/// adjacent `EdgeScan`'s `src_const`/`dst_const`; identity labels on named or
/// interior positions become an equality `Filter`; plain labels become a
/// `NodeScan` join; wildcard interior positions get a minted column to wire two
/// edges together.
fn lower_linear_path(
    path: &UfaLinearPath,
    reg: &VariableRegistry,
    pg: &Arc<PropertyGraph>,
    constraints: &[ConstraintSpec],
    debug: &DebugOptions,
) -> Result<LogicalPlan, PathExtractorError> {
    // Partition the alternating steps into node positions and connecting edges.
    let node_steps: Vec<&crate::pmr::UfaStep> = path.steps.iter().step_by(2).collect();
    let edge_steps: Vec<&crate::pmr::UfaStep> = path.steps.iter().skip(1).step_by(2).collect();
    let n_nodes = node_steps.len();
    debug_assert_eq!(edge_steps.len(), n_nodes.saturating_sub(1));
    if n_nodes == 0 {
        return Err(PathExtractorError::InternalError(
            "linear UFA path has no node steps".into(),
        ));
    }

    let mut plans: Vec<LogicalPlan> = Vec::new();
    let mut filters: Vec<Expr> = Vec::new();
    let mut aliases: Vec<(String, String)> = Vec::new();
    let mut anon_seed = 0usize;
    let mut anon = || {
        let v = anon_var(anon_seed);
        anon_seed += 1;
        v
    };

    // Column (if any) and fold-constant (anonymous identity endpoint) per position.
    let mut col: Vec<Option<String>> = vec![None; n_nodes];
    let mut fold_const: Vec<Option<Node>> = vec![None; n_nodes];

    for i in 0..n_nodes {
        let scalars = scalar_var_names(reg, node_steps[i].var_set);

        // Property-constrained node: splice its constraint plan (label ∧ property) bound to the
        // position column, in place of the label-based `NodeScan`.
        if is_constraint(node_steps[i].label) {
            let spec = &constraints[constraint_id(node_steps[i].label) as usize];
            let name = scalars.first().cloned().unwrap_or_else(&mut anon);
            plans.push(build_constraint_plan(
                pg,
                spec,
                Some(&name),
                None,
                None,
                None,
                None,
                debug,
            )?);
            for extra in scalars.iter().skip(1) {
                aliases.push((name.clone(), extra.clone()));
            }
            col[i] = Some(name);
            continue;
        }

        let class = classify_node_label(node_steps[i].label);
        let is_endpoint = i == 0 || i == n_nodes - 1;
        let isolated = n_nodes == 1;
        let mut column = scalars.first().cloned();

        match class {
            NodeLabelClass::Identity(c) => {
                if isolated {
                    // No edge to fold into: a plan-time existence probe yields the
                    // constant as a one-row plan (empty when absent from the graph).
                    let name = column.clone().unwrap_or_else(&mut anon);
                    plans.push(const_node_plan(pg, &name, c)?);
                    column = Some(name);
                } else if is_endpoint {
                    // Fold the identity into the single adjacent edge's const slot
                    // (an indexed point lookup); keep the column too when named.
                    fold_const[i] = Some(c);
                } else {
                    // Interior identity: constrain the connecting column by filter.
                    let name = column.clone().unwrap_or_else(&mut anon);
                    filters.push(node_const_filter(&name, c));
                    column = Some(name);
                }
            }
            NodeLabelClass::Label(l) => {
                let name = column.clone().unwrap_or_else(&mut anon);
                plans.push(node_scan_plan(pg, &name, Some(l))?);
                column = Some(name);
            }
            NodeLabelClass::Wildcard => {
                if let Some(name) = column.clone() {
                    if isolated {
                        plans.push(node_scan_plan(pg, &name, None)?);
                    }
                } else if isolated {
                    let name = anon();
                    plans.push(node_scan_plan(pg, &name, None)?);
                    column = Some(name);
                } else if !is_endpoint {
                    column = Some(anon()); // interior connector
                }
                // anonymous wildcard endpoint: no column, edge endpoint stays open
            }
        }

        if let Some(canonical) = &column {
            for extra in scalars.iter().skip(1) {
                aliases.push((canonical.clone(), extra.clone()));
            }
        }
        col[i] = column;
    }

    // Emit one EdgeScan (or spliced constraint plan) per edge step, wiring position columns.
    for j in 0..edge_steps.len() {
        let edge_scalars = scalar_var_names(reg, edge_steps[j].var_set);
        let edge_var = edge_scalars.first().cloned();
        if let Some(canonical) = &edge_var {
            for extra in edge_scalars.iter().skip(1) {
                aliases.push((canonical.clone(), extra.clone()));
            }
        }
        let src_var = col[j].clone();
        let dst_var = col[j + 1].clone();
        // `fold_const` is only set on identity endpoints, which map to the src of
        // the first edge / the dst of the last edge; a named endpoint keeps both
        // its column (`src_var`/`dst_var`) and the point-lookup constant.
        let src_const = fold_const[j];
        let dst_const = fold_const[j + 1];

        // Property-constrained edge: splice its constraint plan (label ∧ property, direction
        // baked) projecting into the wired position/edge columns, in place of the `EdgeScan`.
        if is_constraint(edge_steps[j].label) {
            let spec = &constraints[constraint_id(edge_steps[j].label) as usize];
            plans.push(build_constraint_plan(
                pg,
                spec,
                src_var.as_deref(),
                edge_var.as_deref(),
                dst_var.as_deref(),
                src_const,
                dst_const,
                debug,
            )?);
            continue;
        }

        let (label, direction) = edge_label_dir(edge_steps[j].label);
        let scan = match label {
            // A labeled forward/backward edge with at most one folded endpoint is a
            // pure `IndexedRelation` probe over `edges_by_label` / `edges_by_label_dst`.
            // Unlabeled (wildcard) edges and the two-const labeled point-to-point case
            // are composed from `RelationScan`s + Filter/Projection by `composite_edge_scan`.
            Some(label_node)
                if !matches!(direction, ScanDirection::Both)
                    && (src_const.is_none() || dst_const.is_none()) =>
            {
                labeled_edge_scan(
                    pg,
                    label_node,
                    &direction,
                    src_const,
                    dst_const,
                    src_var.as_deref(),
                    edge_var.as_deref(),
                    dst_var.as_deref(),
                )
            }
            _ => composite_edge_scan(
                pg,
                label,
                &direction,
                src_const,
                dst_const,
                src_var.as_deref(),
                edge_var.as_deref(),
                dst_var.as_deref(),
            )?,
        };
        plans.push(scan);
    }

    if plans.is_empty() {
        return Err(PathExtractorError::InternalError(
            "linear UFA path produced no scans".into(),
        ));
    }

    let mut result = join_plans(plans)?;
    for f in filters {
        result = LogicalPlanBuilder::from(result).filter(f)?.build()?;
    }
    apply_aliases(result, &aliases)
}

/// Lower a set of acyclic UFA paths into a `UNION ALL` of their join chains.
///
/// Paths of different lengths (e.g. the 2-hop and 3-hop arms of `{2,3}`) mint a
/// different number of anonymous interior connector columns, so each branch is
/// first projected to the common set of **user-named** columns — the only ones
/// that are referenceable downstream and that every branch shares.
fn lower_branching(
    paths: &[UfaLinearPath],
    reg: &VariableRegistry,
    pg: &Arc<PropertyGraph>,
    constraints: &[ConstraintSpec],
    debug: &DebugOptions,
) -> Result<LogicalPlan, PathExtractorError> {
    let plans = paths
        .iter()
        .map(|p| lower_linear_path(p, reg, pg, constraints, debug))
        .collect::<Result<Vec<_>, _>>()?;

    // Common user-named output columns (anonymous connectors are branch-local).
    let mut names: Vec<String> = plans[0]
        .schema()
        .fields()
        .iter()
        .map(|f| f.name().clone())
        .filter(|n| !n.starts_with("__anon_"))
        .collect();
    names.sort();

    let projected = plans
        .into_iter()
        .map(|plan| project_branch_columns(plan, &names))
        .collect::<Result<Vec<_>, _>>()?;
    union_plans(projected)
}

/// Project a union branch to `names` (in order). When `names` is empty (a branch
/// with no user-named variables) a single constant column keeps the branch
/// schemas union-compatible while preserving the row count.
fn project_branch_columns(
    plan: LogicalPlan,
    names: &[String],
) -> Result<LogicalPlan, PathExtractorError> {
    let exprs: Vec<Expr> = if names.is_empty() {
        vec![lit(true).alias("__match")]
    } else {
        names
            .iter()
            .map(|n| Expr::Column(Column::from_name(n)))
            .collect()
    };
    Ok(LogicalPlanBuilder::from(plan).project(exprs)?.build()?)
}

/// Compile a quantified or optional [`PathPatternExpression`] into a single
/// [`PathPlanNode`] (`output = Pairs`) driven by a [`UFA`].
///
/// Endpoint identity-labels (e.g. `(:Q8)`) are extracted into the node's
/// `src_const` / `dst_const` so the physical operator can anchor the PMR build at
/// those nodes — the identity self-loop is still present in the UFA so the build is
/// correct even without further changes. Other endpoint labels remain encoded in
/// the UFA. Endpoint property predicates are attached as property [`RelationScan`]
/// joins.
///
/// Edge variables and intermediate node variables inside the quantified
/// region are not bound — referencing them downstream produces an "unknown
/// column" error from DataFusion.
///
/// `ufa` is the already-built (and already-dumped) automaton, so this does not
/// rebuild it.
fn translate_via_ufa_with(
    mode: PathMode,
    pg: &Arc<PropertyGraph>,
    expr: &PathPatternExpression,
    ufa: UFA,
    reg: &Arc<VariableRegistry>,
    debug: &DebugOptions,
) -> Result<LogicalPlan, PathExtractorError> {
    // `expr` and `ufa` arrive already in execution direction: the caller
    // (`translate_path_pattern_expression`) reverses the pattern up front so the
    // more-selective endpoint is the source, then builds the single UFA we run here.
    let src_node = extract_endpoint_node(expr, true);
    let dst_node = extract_endpoint_node(expr, false);

    let src_var = src_node
        .and_then(|n| n.filler.variable.as_ref())
        .map(|id| id.0.clone())
        .unwrap_or_else(|| "__path_src".to_string());
    let dst_var = dst_node
        .and_then(|n| n.filler.variable.as_ref())
        .map(|id| id.0.clone())
        .unwrap_or_else(|| "__path_dst".to_string());

    let src_const = extract_identity_const(pg, src_node)?;
    let dst_const = extract_identity_const(pg, dst_node)?;

    // Interior node/edge variables to export beyond the two endpoints, in textual order.
    // `compute_any_path_tuples` materialises these from the PMR edge payloads at execution.
    // Subpath (`p = (…)`) variables are deliberately not collected here — the PMR carries no
    // `var_set` bit for a whole-subpath binding, so they cannot be materialised.
    let mut element_vars = Vec::new();
    collect_element_var_names(expr, &mut element_vars);
    let mut seen = HashSet::new();
    let extra_vars: Vec<PathVar> = element_vars
        .into_iter()
        .filter(|n| *n != src_var && *n != dst_var)
        .filter(|n| seen.insert(n.clone()))
        .map(|name| {
            let is_list = reg.is_list(&name) == Some(true);
            PathVar { name, is_list }
        })
        .collect();

    // One constraint child plan per interned constraint (in id order); the physical PathScan
    // operator drains each into a sorted adjacency that the PMR traversal consults by id.
    // Fixed column names — the operator reads them positionally.
    let constraint_children: Vec<LogicalPlan> = ufa
        .constraints()
        .iter()
        .map(|spec| match spec.kind {
            TransitionKind::Edge => build_constraint_plan(
                pg,
                spec,
                Some("from"),
                Some("edge"),
                Some("to"),
                None,
                None,
                debug,
            ),
            TransitionKind::Node => {
                build_constraint_plan(pg, spec, Some("node"), None, None, None, None, debug)
            }
        })
        .collect::<Result<Vec<_>, _>>()?;

    // Output schema: `(src_var, dst_var, extra_vars…)`. Every column is a scalar `UInt64`
    // ([`Node`] wire type) except list interior variables, which are `List(UInt64)`.
    let mut fields: Vec<(String, DataType)> =
        vec![(src_var, DataType::UInt64), (dst_var, DataType::UInt64)];
    for v in &extra_vars {
        let ty = if v.is_list {
            DataType::List(Arc::new(Field::new("item", DataType::UInt64, true)))
        } else {
            DataType::UInt64
        };
        fields.push((v.name.clone(), ty));
    }
    let schema = create_df_schema_typed(fields, "GQL");

    // The property graph flows into the PMR build through the driver captured here; the physical
    // planner is storage-free. The UFA is already compiled (and dumped), so wrap it as-is.
    let driver = PathDriver::new(pg.graph_view(), Arc::new(ufa));

    let node = PathPlanNode::new(
        schema,
        Arc::new(Mutex::new(driver)),
        PathOutput::Pairs,
        mode,
        src_const,
        dst_const,
        extra_vars,
        Arc::clone(reg),
        constraint_children,
    );

    Ok(node.into())
}

/// Static selectivity rank of an endpoint's restriction, used to pick which
/// endpoint seeds the PMR build (higher = more selective): identity label (a single
/// node) `> ` inline property spec `>` a plain label `>` unrestricted. Purely
/// AST-driven — no cardinality lookups.
fn endpoint_rank(pg: &PropertyGraph, node: Option<&NodePattern>) -> u8 {
    let Some(node) = node else { return 0 };
    if extract_identity_const(pg, Some(node))
        .ok()
        .flatten()
        .is_some()
    {
        return 3;
    }
    if matches!(
        node.filler.predicate,
        Some(ElementPatternPredicate::Properties(_))
    ) {
        return 2;
    }
    if node.filler.label.is_some() {
        return 1;
    }
    0
}

/// If `node` carries a single identity-label (`Q\d+` / `P\d+`), resolve it to
/// a [`Node`] constant.  Yields `None` for missing nodes, missing labels,
/// label conjunctions/alternations, or non-identity labels, and an error for
/// an out-of-range Wikidata id.
fn extract_identity_const(
    pg: &PropertyGraph,
    node: Option<&NodePattern>,
) -> Result<Option<Node>, PathExtractorError> {
    node.and_then(|n| n.filler.label.as_ref())
        .and_then(|l| extract_single_label(&l.expression))
        .filter(|s| is_identity_label_name(s))
        .map(|s| resolve_label(pg, &s))
        .transpose()
}

/// Collect the variable names bound on **node and edge elements** of `expr`, in
/// textual order (endpoints included; subpath `p = (…)` variables excluded).
///
/// Unlike [`collect_gql_path_variables`],
/// this skips parenthesised-subpath variables, which the PMR cannot materialise
/// (no per-edge `var_set` bit corresponds to a whole-subpath binding).
fn collect_element_var_names(expr: &PathPatternExpression, out: &mut Vec<String>) {
    match expr {
        PathPatternExpression::Factor(f) => collect_factor_element_vars(f, out),
        PathPatternExpression::Concat { children }
        | PathPatternExpression::Alternative { children }
        | PathPatternExpression::Multiset { children } => {
            for c in children {
                collect_element_var_names(c, out);
            }
        }
    }
}

/// Helper for [`collect_element_var_names`] over a [`PathFactor`].
fn collect_factor_element_vars(factor: &PathFactor, out: &mut Vec<String>) {
    match factor {
        PathFactor::Primary(PathPrimary::Element(elem)) => {
            let filler = match elem {
                ElementPattern::Node(n) => Some(&n.filler),
                ElementPattern::Edge(e) => edge_pattern_parts(e).0,
            };
            if let Some(id) = filler.and_then(|f| f.variable.as_ref()) {
                out.push(id.0.clone());
            }
        }
        PathFactor::Primary(PathPrimary::Parenthesized(p)) => {
            collect_element_var_names(&p.expression, out);
        }
        PathFactor::Quantified { inner, .. } | PathFactor::Optional(inner) => {
            collect_factor_element_vars(inner, out);
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Expression translation
// ─────────────────────────────────────────────────────────────────────────────

/// The type an expression's operand is expected to have, used to reconcile
/// `Node`-encoded (`UInt64`) property-graph values with query literals.
///
/// Property values surface as `UInt64` node ids, but literals lower to native
/// scalars, so a bare `n.key <op> literal` is a type mismatch. The operator
/// dictates a target type that is pushed down to the leaves:
///
/// * [`Node`](GqlExprType::Node) — equality compares encoded ids directly, so
///   node columns stay raw `UInt64` and literals are interned to their node id.
/// * [`Number`](GqlExprType::Number) — ordered/arithmetic operators decode node
///   columns to `Float64` (via [`NodeToNumber`]) and lower literals to `Float64`.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum GqlExprType {
    /// Compare/keep the raw encoded node id (`UInt64`).
    Node,
    /// Decode to a `Float64` number.
    Number,
}

/// The type an infix operator expects of its two operands.
///
/// `None` means "no coercion": boolean connectives (`AND`/`OR`/`XOR`) take
/// operands that are themselves boolean comparisons, which re-derive their own
/// child types.
fn expected_child_type(op: &InfixOp) -> Option<GqlExprType> {
    match op {
        // Equality compares RDF-term identity: compare encoded node ids directly.
        InfixOp::Equal | InfixOp::Different | InfixOp::In | InfixOp::NotIn => {
            Some(GqlExprType::Node)
        }
        // Ordered comparisons only make sense numerically in this model.
        InfixOp::Superior | InfixOp::Inferior | InfixOp::SuperiorEqual | InfixOp::InferiorEqual => {
            Some(GqlExprType::Number)
        }
        // Arithmetic decodes both sides to numbers.
        InfixOp::Addition
        | InfixOp::Subtraction
        | InfixOp::Multiplication
        | InfixOp::Division
        | InfixOp::Modulo
        | InfixOp::Exponent => Some(GqlExprType::Number),
        // Boolean connectives: children are comparisons that carry their own types.
        InfixOp::And | InfixOp::Or | InfixOp::Xor => None,
    }
}

/// Coerce a `UInt64` node-id column to the expected primitive type, inserting a
/// [`NodeToNumber`] cast UDF when a number is required. Nodes are left raw.
fn coerce_node_column(expr: Expr, expected: Option<GqlExprType>) -> Expr {
    match expected {
        Some(GqlExprType::Number) => Expr::ScalarFunction(ScalarFunction::new_udf(
            Arc::new(ScalarUDF::new_from_impl(NodeToNumber::new())),
            vec![expr],
        )),
        // Node / None: compare the raw encoded id.
        _ => expr,
    }
}

/// Convert a literal [`ExpressionTerm`] to the [`DataValue`] it denotes so it can
/// be interned to a node id for equality. Returns `None` for terms that cannot
/// be a property value (e.g. an integer outside `i32`, or a non-literal term).
fn literal_term_to_datavalue(term: &ExpressionTerm) -> Option<DataValue> {
    match term {
        ExpressionTerm::String(s) => Some(DataValue::String(s.clone())),
        ExpressionTerm::Int(n) => i32::try_from(*n).ok().map(DataValue::NumberInt),
        ExpressionTerm::Num(f) => Some(DataValue::NumberFloat(OrderedFloat(*f as f32))),
        ExpressionTerm::True => Some(DataValue::Boolean(true)),
        ExpressionTerm::False => Some(DataValue::Boolean(false)),
        _ => None,
    }
}

/// Translate a GQL [`Expression`] into a DataFusion [`Expr`].
///
/// `bound` is the set of column names currently available in the working table.
/// It is used to resolve bare identifiers and member-access property names.
///
/// Member access (`n.name`) is translated to a column reference using the
/// naming convention `base__key` (e.g. `n__name`).  That column must have been
/// introduced into the plan by a prior node- or edge-property [`RelationScan`]
/// (see [`property_scan_plan`]) before this expression is evaluated.
/// `expected` is the primitive type the parent operator expects of this
/// expression. `Node` columns produced here (member access, bound variables)
/// are coerced accordingly, and literals are interned to node ids for equality —
/// see [`GqlExprType`].
pub fn translate_expression(
    pg: &Arc<PropertyGraph>,
    expr: &Expression,
    bound: &HashSet<String>,
    expected: Option<GqlExprType>,
    outer: Option<&DFSchema>,
    debug: &DebugOptions,
) -> Result<Expr, PathExtractorError> {
    match expr {
        Expression::Term(term) => translate_term(pg, term, bound, expected, outer, debug),

        Expression::Prefix { op, expr } => {
            // `NOT`/negation operands carry their own (boolean/numeric) type.
            let inner = translate_expression(pg, expr, bound, None, outer, debug)?;
            Ok(match op {
                PrefixOp::Not => Expr::Not(Box::new(inner)),
                PrefixOp::Negation => Expr::Negative(Box::new(inner)),
            })
        }

        Expression::Postfix { op, expr } => {
            let inner = translate_expression(pg, expr, bound, None, outer, debug)?;
            Ok(match op {
                PostfixOp::IsNull => Expr::IsNull(Box::new(inner)),
                PostfixOp::IsNotNull => Expr::IsNotNull(Box::new(inner)),
                PostfixOp::MemberAccess(ma) => {
                    // `n.key1.key2` → column `n__key1__key2`
                    // The column must have been added to the plan by a prior
                    // NodePropertyScan / EdgePropertyScan.
                    let base_col = match &inner {
                        Expr::Column(c) => c.name.clone(),
                        _ => {
                            return Err(PathExtractorError::BadQuery(
                                "Member access is only supported on bare variables.".into(),
                            ));
                        }
                    };
                    let suffix: String = ma
                        .members
                        .iter()
                        .map(|m| match m {
                            MemberAccessKey::Ident(id) => id.0.as_str(),
                            MemberAccessKey::String(s) => s.as_str(),
                        })
                        .collect::<Vec<_>>()
                        .join("__");
                    let col_name = format!("{base_col}__{suffix}");
                    // The property value is a `UInt64` node id; coerce for the
                    // comparison it feeds into.
                    coerce_node_column(Expr::Column(Column::from_name(col_name)), expected)
                }
                PostfixOp::IndexAccess(_idx) => {
                    return Err(PathExtractorError::NotImplemented(
                        "Index access is not yet supported.".into(),
                    ));
                }
                PostfixOp::RangeAccess(_) | PostfixOp::RangeAccessTo(_) => {
                    return Err(PathExtractorError::NotImplemented(
                        "Range access is not yet supported.".into(),
                    ));
                }
            })
        }

        Expression::Infix { op, left, right } => {
            // `x IN ( <subquery> )` / `x NOT IN ( <subquery> )`: the right operand
            // is a nested query, not a scalar. Intercept before lowering it so the
            // `Box<Query>` reaches the subquery translator instead of erroring in
            // `translate_term`.
            if matches!(op, InfixOp::In | InfixOp::NotIn)
                && let Expression::Term(ExpressionTerm::Subquery(query)) = right.as_ref()
            {
                let left_expr =
                    translate_expression(pg, left, bound, Some(GqlExprType::Node), outer, debug)?;
                return build_in_subquery(
                    pg,
                    left_expr,
                    query,
                    bound,
                    outer,
                    matches!(op, InfixOp::NotIn),
                    debug,
                );
            }
            // The operator dictates the type of its operands; push it down.
            let child = expected_child_type(op);
            let l = translate_expression(pg, left, bound, child, outer, debug)?;
            let r = translate_expression(pg, right, bound, child, outer, debug)?;
            translate_infix_op(op, l, r)
        }
    }
}

/// Translate an [`ExpressionTerm`] (a leaf of the expression tree) into a
/// DataFusion [`Expr`].
///
/// Literal values are converted to the closest DataFusion scalar type:
/// `Int` → `i64`, `Num` → `f64`, string literals → UTF-8 `lit`.
/// Bare identifiers are resolved as column references against `bound`; an
/// unbound identifier is an error rather than a `NULL`.
///
/// Several term variants (`Map`, `Array`, `LabelCheck`, `Parameter`,
/// `FunctionCall`, `FunctionStar`) are not yet supported and return
/// [`PathExtractorError::NotImplemented`].
fn translate_term(
    pg: &Arc<PropertyGraph>,
    term: &ExpressionTerm,
    bound: &HashSet<String>,
    expected: Option<GqlExprType>,
    outer: Option<&DFSchema>,
    debug: &DebugOptions,
) -> Result<Expr, PathExtractorError> {
    // Literal terms: for an equality (`Node`) context, intern to the node id so
    // the comparison is `UInt64 == UInt64`; for a numeric context lower to
    // `Float64` to match a `NodeToNumber`-decoded operand; otherwise keep the
    // native scalar (used by RETURN / ORDER BY / SKIP / LIMIT).
    if matches!(expected, Some(GqlExprType::Node)) {
        // Every pure literal must lower to a `UInt64` node id here so it lines up
        // with the raw node column it is compared against. `datavalue_to_node` is
        // a lookup-only probe — a value absent from the graph (or a literal that
        // can't be a property value, e.g. an out-of-`i32` int) yields
        // `Node::NULL`, which correctly matches no stored value.
        let node = match term {
            ExpressionTerm::String(_)
            | ExpressionTerm::Int(_)
            | ExpressionTerm::Num(_)
            | ExpressionTerm::True
            | ExpressionTerm::False => Some(
                literal_term_to_datavalue(term)
                    .map(|dv| pg.datavalue_to_node(&dv))
                    .unwrap_or(Node::NULL),
            ),
            _ => None,
        };
        if let Some(node) = node {
            return Ok(Expr::Literal(ScalarValue::UInt64(Some(node.id)), None));
        }
    }
    Ok(match term {
        ExpressionTerm::Null => Expr::Literal(ScalarValue::Null, None),
        ExpressionTerm::True => lit(true),
        ExpressionTerm::False => lit(false),
        ExpressionTerm::Int(n) if matches!(expected, Some(GqlExprType::Number)) => lit(*n as f64),
        ExpressionTerm::Num(f) if matches!(expected, Some(GqlExprType::Number)) => lit(*f),
        ExpressionTerm::Int(n) => lit(*n as i64),
        ExpressionTerm::Num(f) => lit(*f),
        ExpressionTerm::String(s) => lit(s.clone()),
        ExpressionTerm::Ident(id) => {
            // If the bare identifier corresponds to a bound column, treat it as
            // a column reference; otherwise raise an error. Bound columns are
            // `UInt64` node ids, so coerce for the comparison they feed into.
            if bound.contains(&id.0) {
                coerce_node_column(Expr::Column(Column::from_name(&id.0)), expected)
            } else {
                return Err(PathExtractorError::BadQuery(format!(
                    "Unbound variable '{}' in expression.",
                    id.0
                )));
            }
        }
        ExpressionTerm::Map(_) => {
            return Err(PathExtractorError::NotImplemented(
                "Map literals in expressions are not yet supported.".into(),
            ));
        }
        ExpressionTerm::Array(_) => {
            return Err(PathExtractorError::NotImplemented(
                "Array literals in expressions are not yet supported.".into(),
            ));
        }
        ExpressionTerm::ListComprehension(_) => {
            // Comprehensions are rewritten at the RETURN/WITH level (see
            // `rewrite_list_comprehensions`); reaching the generic expression path
            // means one was nested inside another expression, which is unsupported.
            return Err(PathExtractorError::NotImplemented(
                "List comprehensions are only supported as a top-level RETURN/WITH item.".into(),
            ));
        }
        ExpressionTerm::LabelCheck(lc) => {
            // `n:Label` — translate to a runtime label-membership check.
            // For now we emit a placeholder boolean column; the physical planner
            // must evaluate this against the node_labels relation.
            let _ = lc;
            return Err(PathExtractorError::NotImplemented(
                "Label-check expressions in WHERE are not yet supported.".into(),
            ));
        }
        ExpressionTerm::Parameter(_) => {
            return Err(PathExtractorError::NotImplemented(
                "Parameter expressions are not yet supported.".into(),
            ));
        }
        ExpressionTerm::FunctionCall(_) => {
            return Err(PathExtractorError::NotImplemented(
                "Function calls in expressions are not yet supported.".into(),
            ));
        }
        ExpressionTerm::FunctionStar(_) => {
            return Err(PathExtractorError::NotImplemented(
                "Aggregate function calls are not yet supported.".into(),
            ));
        }
        ExpressionTerm::Exists(query) => {
            return build_exists_subquery(pg, query, bound, outer, debug);
        }
        ExpressionTerm::Subquery(_) => {
            // A subquery term is only meaningful as the right operand of `IN`,
            // which is intercepted in `translate_expression`'s `Infix` arm before
            // the operand is lowered. Reaching here means it was used elsewhere.
            return Err(PathExtractorError::BadQuery(
                "A subquery is only valid as the right operand of IN.".into(),
            ));
        }
    })
}

// ─────────────────────────────────────────────────────────────────────────────
// Subqueries (EXISTS / IN)
// ─────────────────────────────────────────────────────────────────────────────
//
// Both predicates lower to native DataFusion subquery expressions
// (`Expr::Exists` / `Expr::InSubquery`). Because they always sit inside a WHERE
// (`Filter`), DataFusion's default `decorrelate_predicate_subquery` optimizer
// rule rewrites them — correlated or not — into semi/anti/mark joins that the
// default physical planner executes; no custom operators are involved.
//
// Correlation: a variable name shared between the outer scope and the subquery
// is the same (correlated) variable in GQL. DataFusion has no implicit
// name-matching correlation, so for each shared name `v` we add an inner filter
// `v = out_ref_col(v)` and register the `out_ref_col`s on the `Subquery`.

/// Translate an `EXISTS { … }` subquery into an [`Expr::Exists`].
///
/// EXISTS only tests row existence, so the subquery's projection is irrelevant;
/// we build its **pre-projection** working plan (all pattern variables present)
/// so correlation stays robust even when the subquery ends in a `RETURN` that
/// would drop a shared variable.
fn build_exists_subquery(
    pg: &Arc<PropertyGraph>,
    query: &Query,
    bound: &HashSet<String>,
    outer: Option<&DFSchema>,
    debug: &DebugOptions,
) -> Result<Expr, PathExtractorError> {
    let inner = subquery_working_plan(pg, query, debug)?;
    let (plan, outer_refs) = correlate_subquery(inner, bound, outer)?;
    Ok(Expr::Exists(Exists::new(
        make_subquery(plan, outer_refs),
        false,
    )))
}

/// Translate `expr IN ( <subquery> )` / `expr NOT IN ( <subquery> )` into an
/// [`Expr::InSubquery`]. `expr` is the already-lowered left operand.
///
/// The subquery must produce exactly one value column, so its `RETURN`
/// projection is kept (unlike EXISTS).
fn build_in_subquery(
    pg: &Arc<PropertyGraph>,
    expr: Expr,
    query: &Query,
    bound: &HashSet<String>,
    outer: Option<&DFSchema>,
    negated: bool,
    debug: &DebugOptions,
) -> Result<Expr, PathExtractorError> {
    let inner = translate_gql_query(pg, query.clone(), debug)?;
    let n_cols = inner.schema().fields().len();
    if n_cols != 1 {
        return Err(PathExtractorError::BadQuery(format!(
            "IN subquery must return exactly one column, but returns {n_cols}."
        )));
    }
    let (plan, outer_refs) = correlate_subquery(inner, bound, outer)?;
    Ok(Expr::InSubquery(InSubquery::new(
        Box::new(expr),
        make_subquery(plan, outer_refs),
        negated,
    )))
}

/// Build the pre-projection working plan of a subquery: run every non-`RETURN`
/// statement through a fresh [`TranslationContext`] and return the accumulated
/// working table (all pattern variables still present). Used by EXISTS.
fn subquery_working_plan(
    pg: &Arc<PropertyGraph>,
    query: &Query,
    debug: &DebugOptions,
) -> Result<LogicalPlan, PathExtractorError> {
    let mut ctx = TranslationContext::new(pg.clone(), debug);
    for stmt in &query.statements {
        if matches!(stmt, Statement::Return(_)) {
            continue;
        }
        ctx.translate_statement(stmt.clone())?;
    }
    ctx.current_plan
        .ok_or_else(|| PathExtractorError::BadQuery("EXISTS subquery produced no plan.".into()))
}

/// Correlate `inner` against the outer scope: for every column of `inner` whose
/// name also appears in the outer `bound` set, add an equality against the
/// corresponding outer reference. Returns the (possibly filtered) subquery plan
/// and the list of outer-reference columns to record on the [`Subquery`].
///
/// The outer reference must be **qualified** with the outer plan's table
/// qualifier for that column (e.g. `GQL12.a`): DataFusion's decorrelation strips
/// the outer marker and turns `inner.v = outer.v` into a join key, and an
/// unqualified `v = v` would collapse to a trivially-true predicate that the
/// optimizer discards. The qualifier is looked up in `outer` (the outer plan's
/// schema).
fn correlate_subquery(
    inner: LogicalPlan,
    bound: &HashSet<String>,
    outer: Option<&DFSchema>,
) -> Result<(Arc<LogicalPlan>, Vec<Expr>), PathExtractorError> {
    let shared: Vec<String> = inner
        .schema()
        .fields()
        .iter()
        .map(|f| f.name().clone())
        .filter(|n| bound.contains(n))
        .collect();
    if shared.is_empty() {
        return Ok((Arc::new(inner), Vec::new()));
    }
    let outer = outer.ok_or_else(|| {
        PathExtractorError::NotImplemented(
            "Correlated subqueries are only supported inside a WHERE clause.".into(),
        )
    })?;
    // For each shared name build `inner.v = outer_ref(<outer-qualifier>.v)`.
    let outer_refs: Vec<Expr> = shared
        .iter()
        .map(|n| {
            let qualifier = outer
                .qualified_field_with_unqualified_name(n)
                .ok()
                .and_then(|(q, _)| q.cloned());
            out_ref_col(DataType::UInt64, Column::new(qualifier, n))
        })
        .collect();
    let predicate = shared
        .iter()
        .zip(&outer_refs)
        .map(|(n, outer_ref)| Expr::Column(Column::from_name(n)).eq(outer_ref.clone()))
        .reduce(|a, b| a.and(b))
        .expect("shared is non-empty");
    let plan = LogicalPlanBuilder::from(inner).filter(predicate)?.build()?;
    Ok((Arc::new(plan), outer_refs))
}

/// Wrap a subquery plan and its outer references into a DataFusion [`Subquery`].
fn make_subquery(subquery: Arc<LogicalPlan>, outer_ref_columns: Vec<Expr>) -> Subquery {
    Subquery {
        subquery,
        outer_ref_columns,
        spans: Spans::new(),
    }
}

/// Map a GQL [`InfixOp`] and its two already-translated operands to a DataFusion [`Expr`].
///
/// Arithmetic and comparison operators map 1-to-1 to their DataFusion counterparts.
/// `XOR` is rewritten as `(l OR r) AND NOT (l AND r)`.
/// `IN` / `NOT IN` are not yet supported because DataFusion's `InList` requires
/// the RHS to be a statically-known list of scalars, which is not guaranteed at
/// this stage of translation.
fn translate_infix_op(op: &InfixOp, l: Expr, r: Expr) -> Result<Expr, PathExtractorError> {
    use datafusion::logical_expr::Operator as DfOp;
    let df_op = match op {
        InfixOp::Addition => DfOp::Plus,
        InfixOp::Subtraction => DfOp::Minus,
        InfixOp::Multiplication => DfOp::Multiply,
        InfixOp::Division => DfOp::Divide,
        InfixOp::Modulo => DfOp::Modulo,
        InfixOp::Exponent => {
            return Err(PathExtractorError::NotImplemented(
                "Exponent operator is not yet supported.".into(),
            ));
        }
        InfixOp::Or => DfOp::Or,
        InfixOp::And => DfOp::And,
        InfixOp::Xor => {
            // XOR = (a OR b) AND NOT (a AND b)
            let or = Expr::BinaryExpr(BinaryExpr::new(
                Box::new(l.clone()),
                DfOp::Or,
                Box::new(r.clone()),
            ));
            let and = Expr::BinaryExpr(BinaryExpr::new(Box::new(l), DfOp::And, Box::new(r)));
            return Ok(Expr::BinaryExpr(BinaryExpr::new(
                Box::new(or),
                DfOp::And,
                Box::new(Expr::Not(Box::new(and))),
            )));
        }
        InfixOp::Equal => DfOp::Eq,
        InfixOp::Different => DfOp::NotEq,
        InfixOp::In | InfixOp::NotIn => {
            // `x IN [a, b, c]` — DataFusion requires the RHS to be a list literal.
            // We approximate by wrapping in an InList expression when the RHS is
            // already a list; otherwise we fall back to an unsupported error.
            return Err(PathExtractorError::NotImplemented(
                "IN / NOT IN expressions are not yet supported.".into(),
            ));
        }
        InfixOp::SuperiorEqual => DfOp::GtEq,
        InfixOp::InferiorEqual => DfOp::LtEq,
        InfixOp::Superior => DfOp::Gt,
        InfixOp::Inferior => DfOp::Lt,
    };
    Ok(Expr::BinaryExpr(BinaryExpr::new(
        Box::new(l),
        df_op,
        Box::new(r),
    )))
}

/// Translate a [`NamedExpression`] (an expression with an optional `AS` alias)
/// into a DataFusion [`Expr`].
///
/// If no alias is present the expression is returned as-is.  When an alias is
/// given it is wrapped in [`Expr::alias`] so that the output column carries the
/// requested name.
fn translate_named_expression(
    pg: &Arc<PropertyGraph>,
    ne: &NamedExpression,
    bound: &HashSet<String>,
    debug: &DebugOptions,
) -> Result<Expr, PathExtractorError> {
    // Projection values keep their raw `UInt64` node ids so the result formatter
    // can decode them; no primitive coercion is applied here.
    let expr = translate_expression(pg, &ne.expression, bound, None, None, debug)?;
    Ok(match &ne.alias {
        None => expr,
        Some(alias) => expr.alias(alias.0.as_str()),
    })
}

// ─────────────────────────────────────────────────────────────────────────────
// Modifiers (ORDER BY / SKIP / LIMIT)
// ─────────────────────────────────────────────────────────────────────────────

/// Wrap `plan` in ORDER BY / SKIP / LIMIT nodes as specified by `modifiers`.
///
/// Each clause is only added when present:
/// * `order_by` — prepended as a DataFusion `Sort` before slicing.
/// * `skip` / `limit` — combined into a single [`LogicalPlan::Limit`].
///
/// If `modifiers` is `None` the original `plan` is returned unchanged.
fn apply_modifiers(
    pg: &Arc<PropertyGraph>,
    plan: LogicalPlan,
    modifiers: Option<&Modifiers>,
    bound: &HashSet<String>,
    debug: &DebugOptions,
) -> Result<LogicalPlan, PathExtractorError> {
    let Some(mods) = modifiers else {
        return Ok(plan);
    };

    let mut builder = LogicalPlanBuilder::from(plan);

    if let Some(order_by) = &mods.order_by {
        let sort_exprs = order_by
            .items
            .iter()
            .map(|item| {
                let (expr, asc) = match item {
                    OrderByItem::Asc(e) => (e, true),
                    OrderByItem::Desc(e) => (e, false),
                };
                translate_expression(pg, expr, bound, None, None, debug).map(|e| SortExpr {
                    expr: e,
                    asc,
                    nulls_first: !asc,
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        builder = builder.sort(sort_exprs)?;
    }

    let plan = builder.build()?;

    let skip = mods
        .skip
        .as_ref()
        .map(|e| translate_expression(pg, e, bound, None, None, debug))
        .transpose()?
        .map(Box::new);

    let fetch = mods
        .limit
        .as_ref()
        .map(|e| translate_expression(pg, e, bound, None, None, debug))
        .transpose()?
        .map(Box::new);

    if skip.is_some() || fetch.is_some() {
        Ok(LogicalPlan::Limit(Limit {
            skip,
            fetch,
            input: Arc::new(plan),
        }))
    } else {
        Ok(plan)
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Helpers
// ─────────────────────────────────────────────────────────────────────────────

// ─────────────────────────────────────────────────────────────────────────────
// Property-scan auto-injection
// ─────────────────────────────────────────────────────────────────────────────

/// Recursively collect `(base_var, key)` pairs for member-access expressions
/// (`n.key`) that are not yet materialised as a column in `bound`.
///
/// Only accesses where `base_var` itself is already bound are collected —
/// unbound base variables are a user error reported later by expression
/// translation.  `seen` prevents duplicates across nested calls.
fn collect_member_accesses_in_expr(
    expr: &Expression,
    bound: &HashSet<String>,
    seen: &mut HashSet<String>,
    out: &mut Vec<(String, String)>,
) {
    match expr {
        Expression::Postfix { op, expr: inner } => {
            if let PostfixOp::MemberAccess(ma) = op
                && let Expression::Term(ExpressionTerm::Ident(base)) = inner.as_ref()
            {
                let key: String = ma
                    .members
                    .iter()
                    .map(|m| match m {
                        MemberAccessKey::Ident(id) => id.0.as_str(),
                        MemberAccessKey::String(s) => s.as_str(),
                    })
                    .collect::<Vec<_>>()
                    .join("__");
                let col = format!("{}__{}", base.0, key);
                if bound.contains(&base.0) && !bound.contains(&col) && seen.insert(col) {
                    out.push((base.0.clone(), key));
                }
            }
            collect_member_accesses_in_expr(inner, bound, seen, out);
        }
        Expression::Infix { left, right, .. } => {
            collect_member_accesses_in_expr(left, bound, seen, out);
            collect_member_accesses_in_expr(right, bound, seen, out);
        }
        Expression::Prefix { expr, .. } => {
            collect_member_accesses_in_expr(expr, bound, seen, out);
        }
        Expression::Term(_) => {}
    }
}

/// Collect unresolved `(var, key)` pairs from a list of `RETURN`/`WITH`
/// expressions.
fn collect_unbound_member_accesses(
    exprs: &[NamedExpression],
    bound: &HashSet<String>,
) -> Vec<(String, String)> {
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for ne in exprs {
        collect_member_accesses_in_expr(&ne.expression, bound, &mut seen, &mut out);
    }
    out
}

/// Collect unresolved `(var, key)` pairs from a single `WHERE` expression.
fn collect_unbound_member_accesses_expr(
    expr: &Expression,
    bound: &HashSet<String>,
) -> Vec<(String, String)> {
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    collect_member_accesses_in_expr(expr, bound, &mut seen, &mut out);
    out
}

/// Join a node- or edge-property [`RelationScan`] (see [`property_scan_plan`])
/// into `plan` for each `(base_var, key)` pair, making `base_var__key` available
/// as an output column.
///
/// Whether a node or edge scan is used is decided by consulting `edge_vars`.
fn inject_property_scans(
    pg: &Arc<PropertyGraph>,
    mut plan: LogicalPlan,
    accesses: Vec<(String, String)>,
    edge_vars: &HashSet<String>,
) -> Result<LogicalPlan, PathExtractorError> {
    for (base_var, key) in accesses {
        let value_var = format!("{base_var}__{key}");
        let is_edge = edge_vars.contains(&base_var);
        let scan = property_scan_plan(pg, &base_var, &key, &value_var, is_edge);
        plan = translate_natural_join(plan, scan, JoinType::Inner)?;
    }
    Ok(plan)
}

/// Equijoin `right` onto `left` on a single column named `key` in both, producing
/// `left`'s columns followed by `right`'s non-key columns.
///
/// Unlike [`translate_natural_join`] (which uses `join_using`), this tolerates the
/// key being *unqualified on both sides* — the case for the comprehension's synthetic
/// `__cmp_rowid` / aliased loop variable — by renaming `right`'s key to a temporary
/// before the join and dropping it afterwards.
fn join_on_key(
    left: LogicalPlan,
    right: LogicalPlan,
    key: &str,
    join_type: JoinType,
) -> Result<LogicalPlan, PathExtractorError> {
    let tmp_key = format!("__joinkey_{key}");
    let right_cols: Vec<String> = right
        .schema()
        .fields()
        .iter()
        .map(|f| f.name().clone())
        .collect();
    let right_exprs: Vec<Expr> = right_cols
        .iter()
        .map(|n| {
            let c = Expr::Column(Column::from_name(n));
            if n == key { c.alias(&tmp_key) } else { c }
        })
        .collect();
    let right_renamed = LogicalPlanBuilder::from(right).project(right_exprs)?.build()?;

    let left_names: Vec<String> = left
        .schema()
        .fields()
        .iter()
        .map(|f| f.name().clone())
        .collect();
    let joined = LogicalPlanBuilder::from(left)
        .join(
            right_renamed,
            join_type,
            (
                vec![Column::from_name(key)],
                vec![Column::from_name(&tmp_key)],
            ),
            None,
        )?
        .build()?;

    let out_exprs: Vec<Expr> = left_names
        .iter()
        .chain(right_cols.iter().filter(|n| *n != key))
        .map(|n| Expr::Column(Column::from_name(n)))
        .collect();
    Ok(LogicalPlanBuilder::from(joined).project(out_exprs)?.build()?)
}

// ─────────────────────────────────────────────────────────────────────────────
// List comprehensions
// ─────────────────────────────────────────────────────────────────────────────

/// Rewrite top-level list-comprehension items (`[item IN x WHERE cond | body]`) in a
/// `RETURN`/`WITH` projection into joined-in `List` columns.
///
/// Returns the (possibly rewritten) `base` plan and a map from item index to the name
/// of the internal column holding that comprehension's `List` result. When there are
/// no comprehensions, `base` is returned unchanged with an empty map.
///
/// A comprehension is an `unnest → (LEFT property-join) → filter → project → ordered
/// array_agg` pipeline. A per-row id (`__cmp_rowid`) added to `base` groups each
/// comprehension's exploded elements back into a single list and rejoins the aggregate
/// to the originating row (LEFT join, so a row whose list was empty / fully filtered
/// survives with a `NULL` list).
fn rewrite_list_comprehensions(
    pg: &Arc<PropertyGraph>,
    base: LogicalPlan,
    exprs: &[NamedExpression],
    debug: &DebugOptions,
) -> Result<(LogicalPlan, HashMap<usize, String>), PathExtractorError> {
    let comps: Vec<(usize, &ListComprehension)> = exprs
        .iter()
        .enumerate()
        .filter_map(|(i, ne)| match &ne.expression {
            Expression::Term(ExpressionTerm::ListComprehension(lc)) => Some((i, lc)),
            _ => None,
        })
        .collect();
    let mut map = HashMap::new();
    if comps.is_empty() {
        return Ok((base, map));
    }

    let mut plan = append_window_renamed(base, row_number(), "__cmp_rowid")?;
    let rowid_base = plan.clone();
    for (slot, (item_idx, lc)) in comps.iter().enumerate() {
        let result_col = format!("__cmp_result_{slot}");
        let aggregate = build_comprehension_aggregate(pg, &rowid_base, lc, &result_col, debug)?;
        plan = join_on_key(plan, aggregate, "__cmp_rowid", JoinType::Left)?;
        map.insert(*item_idx, result_col);
    }
    Ok((plan, map))
}

/// Build the aggregate sub-plan for one list comprehension, producing the two-column
/// relation `(__cmp_rowid, <result_col>)` where `result_col` is a `List` of the body
/// value for every (surviving) element of the source list, in list order.
fn build_comprehension_aggregate(
    pg: &Arc<PropertyGraph>,
    rowid_base: &LogicalPlan,
    lc: &ListComprehension,
    result_col: &str,
    debug: &DebugOptions,
) -> Result<LogicalPlan, PathExtractorError> {
    // The source must be a bare list-typed variable.
    let source_col = match lc.source.as_ref() {
        Expression::Term(ExpressionTerm::Ident(id)) => id.0.clone(),
        _ => {
            return Err(PathExtractorError::BadQuery(
                "A list comprehension source must be a list variable.".into(),
            ));
        }
    };
    let is_list = rowid_base
        .schema()
        .fields()
        .iter()
        .find(|f| f.name() == &source_col)
        .map(|f| matches!(f.data_type(), DataType::List(_)))
        .ok_or_else(|| {
            PathExtractorError::BadQuery(format!(
                "List comprehension over unknown variable '{source_col}'."
            ))
        })?;
    if !is_list {
        return Err(PathExtractorError::BadQuery(format!(
            "List comprehension source '{source_col}' must be a list variable."
        )));
    }
    let var = lc.var.0.as_str();

    // Explode the list: project to `(__cmp_rowid, source AS item)`, then unnest.
    // `preserve_nulls = false` makes empty/NULL lists contribute no rows (→ an empty
    // result list after the LEFT join-back); path-produced lists never contain NULL
    // elements, so no interior element is dropped.
    let projected = LogicalPlanBuilder::from(rowid_base.clone())
        .project(vec![
            Expr::Column(Column::from_name("__cmp_rowid")),
            Expr::Column(Column::from_name(&source_col)).alias(var),
        ])?
        .build()?;
    let unnested = LogicalPlanBuilder::from(projected)
        .unnest_column_with_options(
            Column::from_name(var),
            UnnestOptions::new().with_preserve_nulls(false),
        )?
        .build()?;

    // Capture element position within each original row. Unnest flattens in list
    // order, so a partitioned `row_number()` over that arrival order recovers the
    // list index — the ordering key for the re-aggregation below.
    let pos_window = row_number()
        .partition_by(vec![Expr::Column(Column::from_name("__cmp_rowid"))])
        .build()?;
    let with_pos = append_window_renamed(unnested, pos_window, "__cmp_pos")?;

    // Inject property scans for any `item.<prop>` in the filter/body as LEFT joins
    // (missing property → NULL element). The loop variable binds nodes.
    let bound = columns_from_plan(&with_pos);
    let mut seen = HashSet::new();
    let mut accesses = Vec::new();
    if let Some(filter) = &lc.filter {
        collect_member_accesses_in_expr(filter, &bound, &mut seen, &mut accesses);
    }
    collect_member_accesses_in_expr(&lc.projection, &bound, &mut seen, &mut accesses);
    let mut joined = with_pos;
    for (base_var, key) in accesses {
        let value_var = format!("{base_var}__{key}");
        let scan = property_scan_plan(pg, &base_var, &key, &value_var, false);
        joined = join_on_key(joined, scan, &base_var, JoinType::Left)?;
    }

    // Optional WHERE filter over the elements.
    let filtered = match &lc.filter {
        None => joined,
        Some(filter) => {
            let bound = columns_from_plan(&joined);
            let pred = translate_expression(pg, filter, &bound, None, None, debug)?;
            LogicalPlanBuilder::from(joined).filter(pred)?.build()?
        }
    };

    // Evaluate the body per element, keeping the grouping id and position.
    let bound = columns_from_plan(&filtered);
    let body = translate_expression(pg, &lc.projection, &bound, None, None, debug)?;
    let body_plan = LogicalPlanBuilder::from(filtered)
        .project(vec![
            Expr::Column(Column::from_name("__cmp_rowid")),
            Expr::Column(Column::from_name("__cmp_pos")),
            body.alias("__cmp_val"),
        ])?
        .build()?;

    // Re-aggregate into one ordered list per original row.
    let agg = array_agg(Expr::Column(Column::from_name("__cmp_val")))
        .order_by(vec![SortExpr {
            expr: Expr::Column(Column::from_name("__cmp_pos")),
            asc: true,
            nulls_first: false,
        }])
        .build()?
        .alias(result_col);
    Ok(LogicalPlanBuilder::from(body_plan)
        .aggregate(vec![Expr::Column(Column::from_name("__cmp_rowid"))], vec![agg])?
        .build()?)
}

/// Append a single window expression to `plan`, renaming its generated output column
/// to `out` and preserving all input columns. Used for the comprehension helper
/// columns `__cmp_rowid` / `__cmp_pos` without depending on the window function's
/// auto-generated column name.
fn append_window_renamed(
    plan: LogicalPlan,
    window_expr: Expr,
    out: &str,
) -> Result<LogicalPlan, PathExtractorError> {
    let before: Vec<String> = plan
        .schema()
        .fields()
        .iter()
        .map(|f| f.name().clone())
        .collect();
    let windowed = LogicalPlanBuilder::from(plan).window(vec![window_expr])?.build()?;
    let generated = windowed
        .schema()
        .fields()
        .iter()
        .map(|f| f.name().clone())
        .find(|n| !before.contains(n))
        .ok_or_else(|| {
            PathExtractorError::InternalError("window produced no new column".into())
        })?;
    let exprs: Vec<Expr> = before
        .iter()
        .map(|n| Expr::Column(Column::from_name(n)))
        .chain(std::iter::once(
            Expr::Column(Column::from_name(&generated)).alias(out),
        ))
        .collect();
    Ok(LogicalPlanBuilder::from(windowed).project(exprs)?.build()?)
}

/// The output column name for a list-comprehension `RETURN`/`WITH` item: the explicit
/// `AS` alias if present; otherwise `<source>_<key>` when the body is `item.key` over a
/// bare source variable (e.g. `[item IN x | item.label]` → `x_label`), else `"list"`.
fn comprehension_output_name(ne: &NamedExpression) -> String {
    if let Some(alias) = &ne.alias {
        return alias.0.clone();
    }
    if let Expression::Term(ExpressionTerm::ListComprehension(lc)) = &ne.expression
        && let Expression::Term(ExpressionTerm::Ident(src)) = lc.source.as_ref()
        && let Expression::Postfix {
            op: PostfixOp::MemberAccess(ma),
            expr: inner,
        } = lc.projection.as_ref()
        && let Expression::Term(ExpressionTerm::Ident(loop_var)) = inner.as_ref()
        && loop_var.0 == lc.var.0
    {
        let key = ma
            .members
            .iter()
            .map(|m| match m {
                MemberAccessKey::Ident(id) => id.0.as_str(),
                MemberAccessKey::String(s) => s.as_str(),
            })
            .collect::<Vec<_>>()
            .join("_");
        return format!("{}_{}", src.0, key);
    }
    "list".to_string()
}

/// Return the set of column names present in `plan`'s output schema.
fn columns_from_plan(plan: &LogicalPlan) -> HashSet<String> {
    plan.schema()
        .fields()
        .iter()
        .map(|f| f.name().clone())
        .collect()
}

/// Build a left-deep inner-join tree from a non-empty list of plans.
///
/// Each consecutive pair is connected with a natural join (joining on all
/// columns that appear in both schemas).  Returns an error if `plans` is empty.
fn join_plans(mut plans: Vec<LogicalPlan>) -> Result<LogicalPlan, PathExtractorError> {
    if plans.is_empty() {
        return Err(PathExtractorError::BadQuery(
            "Cannot build join from empty plan list.".into(),
        ));
    }
    let mut result = plans.remove(0);
    // Greedily fold in a plan that shares a column with the accumulated result so
    // every join is keyed on a common variable. Folding in list order can place
    // two disconnected leaves adjacent — e.g. the two labelled endpoints of an
    // edge, whose `NodeScan`s both precede the connecting `EdgeScan` in
    // `lower_linear_path` — which would produce a key-less join, materialising a
    // needless Cartesian product. The pattern reaching this point is connected, so
    // a shared column exists at each step until `plans` is empty; the
    // `unwrap_or(0)` only matters for a genuinely disconnected input.
    while !plans.is_empty() {
        let bound = columns_from_plan(&result);
        let idx = plans
            .iter()
            .position(|p| p.schema().fields().iter().any(|f| bound.contains(f.name())))
            .unwrap_or(0);
        result = translate_natural_join(result, plans.remove(idx), JoinType::Inner)?;
    }
    Ok(result)
}

/// Build a `UNION ALL` plan from a non-empty list of plans.
///
/// The first plan is used as the base; each subsequent plan is unioned onto it
/// via [`LogicalPlanBuilder::union`].  Returns an error if `plans` is empty.
fn union_plans(plans: Vec<LogicalPlan>) -> Result<LogicalPlan, PathExtractorError> {
    let mut iter = plans.into_iter();
    let first = iter
        .next()
        .ok_or_else(|| PathExtractorError::BadQuery("Cannot union an empty plan list.".into()))?;
    iter.try_fold(first, |acc, plan| {
        LogicalPlanBuilder::from(acc)
            .union(plan)
            .and_then(|b| b.build())
            .map_err(PathExtractorError::from)
    })
}

/// Returns `true` if `name` is a Wikidata Q-item (`Q\d+`) or P-property
/// (`P\d+`) label — i.e. a label that directly encodes its own node identity.
fn is_identity_label_name(name: &str) -> bool {
    name.strip_prefix('P')
        .or_else(|| name.strip_prefix('Q'))
        .map(|rest| !rest.is_empty() && rest.chars().all(|c| c.is_ascii_digit()))
        .unwrap_or(false)
}

/// Resolve a label name string to its internal [`Node`] representation at plan time.
///
/// Wikidata property labels (`P\d+`) become [`DataValue::WikidataidP`] nodes;
/// Wikidata item labels (`Q\d+`) become [`DataValue::WikidataidQ`] nodes;
/// all other names are resolved as plain string nodes.
///
/// Returns [`PathExtractorError::BadQuery`] for a `P`/`Q` id too large to encode.
fn resolve_label(pg: &PropertyGraph, name: &str) -> Result<Node, PathExtractorError> {
    Ok(pg.datavalue_to_node(&DataValue::from_gql_label(name)?))
}

/// Extract the single label name from a [`LabelInclusion`] when it is
/// unambiguous (i.e., no conjunction `:`  and no disjunction `|`).
///
/// Returns `Some(name)` for a simple `:Person` expression, and `None` for
/// compound expressions such as `Person|Employee` or `Person:Employee`.
/// The caller is responsible for building a `Union` or intersection join for
/// the `None` cases.
fn extract_single_label(label: &LabelInclusion) -> Option<String> {
    if !label.tail.is_empty() {
        return None; // conjunction — multiple labels required
    }
    if !label.head.alternatives.is_empty() {
        return None; // disjunction — needs a Union plan
    }
    match &label.head.head {
        LabelAtom::Ident { name, .. } => Some(name.0.clone()),
        LabelAtom::Group(g) => extract_single_label(&g.inner),
    }
}

/// Decompose an [`EdgePattern`] into its [`ElementPatternFiller`] (if any) and
/// the [`ScanDirection`] implied by the arrow syntax.
///
/// For full edge patterns the filler holds the variable name and label; for
/// abbreviated patterns (bare `->`, `<-`, `~`, etc.) no filler exists.
/// The direction mapping is:
///
/// | AST variant                 | Direction   |
/// |-----------------------------|-------------|
/// | `PointingRight` / `->`      | `Forward`   |
/// | `PointingLeft` / `<-`       | `Backward`  |
/// | Everything else             | `Both`      |
fn edge_pattern_parts(edge: &EdgePattern) -> (Option<&ElementPatternFiller>, ScanDirection) {
    match edge {
        EdgePattern::Full(full) => match full {
            FullEdgePattern::PointingLeft(f) => (Some(f), ScanDirection::Backward),
            FullEdgePattern::PointingRight(f) => (Some(f), ScanDirection::Forward),
            FullEdgePattern::Undirected(f) => (Some(f), ScanDirection::Both),
            FullEdgePattern::LeftOrUndirected(f) => (Some(f), ScanDirection::Both),
            FullEdgePattern::UndirectedOrRight(f) => (Some(f), ScanDirection::Both),
            FullEdgePattern::LeftOrRight(f) => (Some(f), ScanDirection::Both),
            FullEdgePattern::AnyDirection(f) => (Some(f), ScanDirection::Both),
        },
        EdgePattern::Abbreviated(abbrev) => {
            let dir = match abbrev {
                AbbreviatedEdgePattern::RightArrow => ScanDirection::Forward,
                AbbreviatedEdgePattern::LeftArrow => ScanDirection::Backward,
                _ => ScanDirection::Both,
            };
            (None, dir)
        }
    }
}

/// Creates a logical plan for a natural join of two relations.
/// The resulting plan has a projection (to remove duplicate columns) and below the join of the two given plans.
/// The join expression lists all columns that appear in both relations.
pub(crate) fn translate_natural_join(
    left: LogicalPlan,
    right: LogicalPlan,
    join_type: JoinType,
) -> Result<LogicalPlan, PathExtractorError> {
    let left_cols: HashSet<&String> = left.schema().fields().iter().map(|f| f.name()).collect();
    let keys = compute_keys_for_join(&left, &right);

    // Variable-disjoint sides share no column, so there is nothing to key the join
    // on and the result is their Cartesian product — e.g. the comma-separated
    // `MATCH (a)-[e]->(b), (c)-[f]->(d)`. `join_using` would build a join with
    // neither keys nor filter, which the physical planner rejects with "filters
    // should not be None here", so build the product explicitly instead.
    if keys.is_empty() {
        let builder = LogicalPlanBuilder::from(left);
        return Ok(match join_type {
            JoinType::Inner => builder.cross_join(right)?.build()?,
            // An outer join must still emit its NULL-extended rows when the other
            // side is empty, which a cross join would swallow — so keep it a join,
            // on a trivially true condition.
            _ => builder.join_on(right, join_type, [lit(true)])?.build()?,
        });
    }

    let fields = left
        .schema()
        .iter()
        .map(|(t, f)| Column {
            relation: t.cloned(),
            name: f.name().clone(),
            spans: Default::default(),
        })
        .chain(right.schema().iter().filter_map(|(t, f)| {
            if left_cols.contains(f.name()) {
                None
            } else {
                Some(Column {
                    relation: t.cloned(),
                    name: f.name().clone(),
                    spans: Default::default(),
                })
            }
        }))
        .collect::<Vec<_>>();

    Ok(LogicalPlanBuilder::from(left)
        .join_using(right, join_type, keys)?
        .project(fields)?
        .build()?)
}

/// Returns columns that appear in both `left` and `right` schemas; used as join keys.
fn compute_keys_for_join(left: &LogicalPlan, right: &LogicalPlan) -> Vec<Column> {
    let left_cols: HashSet<&String> = left.schema().fields().iter().map(|f| f.name()).collect();
    right
        .schema()
        .fields()
        .iter()
        .map(|f| f.name())
        .filter(|f| left_cols.contains(f))
        .map(Column::from_name)
        .collect()
}

/// Generate a unique anonymous variable name for un-named pattern elements.
///
/// The name is prefixed with `__anon_` to avoid clashing with any user-defined
/// variable, since GQL identifiers must start with an ASCII letter.
fn anon_var(idx: usize) -> String {
    format!("__anon_{idx}")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gql::parser::parse_query;
    use crate::storage::property_graph::builder::ParallelPropertyGraphBuilder;
    use crate::wikidata::json_import::{ParserConfig, import_property_graph_parallel};
    use std::path::Path;
    use std::sync::{LazyLock, Mutex};

    type SharedPg = (tempfile::TempDir, Arc<PropertyGraph>);

    /// Shared property graph built once across all tests in this module.
    ///
    /// Each test loading the full Wikidata test fixture independently runs
    /// the process out of memory under parallel `cargo test`; sharing the
    /// built graph keeps memory bounded.  The `tempfile::TempDir` is held
    /// alongside the graph so the on-disk files survive for the graph's
    /// lifetime.
    static TEST_PG: LazyLock<Mutex<Option<SharedPg>>> = LazyLock::new(|| Mutex::new(None));

    fn build_test_pg() -> Arc<PropertyGraph> {
        let mut slot = TEST_PG.lock().unwrap();
        if slot.is_none() {
            let dir = tempfile::tempdir().unwrap();
            let builder = ParallelPropertyGraphBuilder::new(dir.path());
            let path = Path::new(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/tests/data/operator-test-data.json"
            ));
            let pg = Arc::new(import_property_graph_parallel(
                path,
                builder,
                ParserConfig::WdsWithQualifiers,
                &["en".to_owned()],
                false,
            ));
            *slot = Some((dir, pg));
        }
        slot.as_ref().unwrap().1.clone()
    }

    fn translate(pg: &Arc<PropertyGraph>, q: &str) -> LogicalPlan {
        let ast = parse_query(q).expect("parse");
        translate_gql_query(pg, ast, &DebugOptions::default()).expect("translate")
    }

    fn try_translate(pg: &Arc<PropertyGraph>, q: &str) -> Result<LogicalPlan, PathExtractorError> {
        let ast = parse_query(q).expect("parse");
        translate_gql_query(pg, ast, &DebugOptions::default())
    }

    fn columns(plan: &LogicalPlan) -> Vec<String> {
        plan.schema()
            .fields()
            .iter()
            .map(|f| f.name().clone())
            .collect()
    }

    #[test]
    fn no_return_hides_internal_path_columns() {
        let pg = build_test_pg();
        // Anonymous target: the endpoint has no user variable, so it would surface
        // as a synthetic `__path_dst` column without the final visible-column filter.
        let plan = translate(&pg, "MATCH (a)-[:P31]->+()");
        let cols = columns(&plan);
        assert!(
            cols.contains(&"a".to_string()),
            "expected `a`, got {cols:?}"
        );
        assert!(
            !cols.iter().any(|c| c.starts_with("__")),
            "no internal `__` column should leak, got {cols:?}"
        );
    }

    #[test]
    fn return_star_hides_internal_path_columns() {
        let pg = build_test_pg();
        let plan = translate(&pg, "MATCH (a)-[:P31]->+() RETURN *");
        let cols = columns(&plan);
        assert!(
            cols.contains(&"a".to_string()),
            "expected `a`, got {cols:?}"
        );
        assert!(
            !cols.iter().any(|c| c.starts_with("__")),
            "no internal `__` column should leak, got {cols:?}"
        );
    }

    #[test]
    fn return_named_columns_unchanged() {
        let pg = build_test_pg();
        // Both endpoints bound: the visible-column filter is a no-op here.
        let plan = translate(&pg, "MATCH (a)-[:P31]->+(b) RETURN a, b");
        assert_eq!(columns(&plan), vec!["a".to_string(), "b".to_string()]);
    }

    #[test]
    fn out_of_range_identity_label_errors_not_panics() {
        let pg = build_test_pg();
        // Q72057594037927936 == 2^56: one past the largest encodable Wikidata id.
        let err = try_translate(&pg, "MATCH (n:Q72057594037927936) RETURN n")
            .expect_err("out-of-range identity label must be a query error");
        assert!(matches!(err, PathExtractorError::BadQuery(_)), "got {err:?}");
    }

    #[test]
    fn out_of_range_label_in_path_errors_not_panics() {
        let pg = build_test_pg();
        // Routes through the UFA builder, exercising the label resolution there.
        let err = try_translate(&pg, "MATCH (a)-[r:P72057594037927936]->+(b) RETURN a, b")
            .expect_err("out-of-range path label must be a query error");
        assert!(matches!(err, PathExtractorError::BadQuery(_)), "got {err:?}");
    }

    #[test]
    fn valid_identity_label_translates() {
        let pg = build_test_pg();
        // A regular (in-range) identity label still resolves without error.
        translate(&pg, "MATCH (n:Q5) RETURN n");
    }

    #[test]
    fn quantified_group_routes_through_path_scan() {
        // A node-bounded group under `*` is genuinely cyclic, so it lowers to a
        // PMR PathScan. (Scalar endpoints `a`/`b` are needed because the inner
        // list variables `x`/`y` are not bound by the PathScan.)
        let pg = build_test_pg();
        let plan = translate(&pg, "MATCH (a) ((x)-[r:P31]->(y))* (b) RETURN a, b");
        let display = format!("{}", plan.display_indent());
        assert!(
            display.contains("Path("),
            "quantified group must lower to PathScan; got:\n{display}"
        );
    }

    #[test]
    fn plus_quantified_group_routes_through_path_scan() {
        let pg = build_test_pg();
        let plan = translate(&pg, "MATCH (a) ((x)-[r:P31]->(y))+ (b) RETURN a, b");
        let display = format!("{}", plan.display_indent());
        assert!(display.contains("Path("), "got:\n{display}");
    }

    #[test]
    fn bare_quantified_edge_merges_to_single_edge() {
        // Under the "adjacent edges merge like adjacent nodes" semantics, the
        // repeated edges of a bare `-[P31]->+` collapse into a single merged
        // edge, so the pattern is acyclic and lowers to an EdgeScan join — not a
        // PMR PathScan.
        let pg = build_test_pg();
        let plan = translate(&pg, "MATCH (a)-[r:P31]->+(b) RETURN a, b");
        let display = format!("{}", plan.display_indent());
        assert!(
            !display.contains("Path(") && display.contains("RelationScan(indexed edges_by_label"),
            "a bare quantified edge must merge into a single labeled edge scan; got:\n{display}"
        );
    }

    #[test]
    fn non_default_path_mode_forces_path_scan_route() {
        // A `TRAIL`/`SIMPLE` mode is enforced only by the PMR PathScan operator, so
        // even an otherwise-acyclic pattern that Any lowers to an EdgeScan
        // must route through PathScan when a mode is named.
        let pg = build_test_pg();
        for q in [
            "MATCH TRAIL (a)-[r:P31]->+(b) RETURN a, b",
            "MATCH SIMPLE (a)-[r:P31]->+(b) RETURN a, b",
            "MATCH ACYCLIC (a)-[r:P31]->+(b) RETURN a, b",
            "MATCH ALL TRAIL PATHS (a)-[r:P31]->+(b) RETURN a, b",
            "MATCH ALL SHORTEST (a)-[r:P31]->+(b) RETURN a, b",
            "MATCH ALL (a)-[r:P31]->+(b) RETURN a, b",
        ] {
            let display = format!("{}", translate(&pg, q).display_indent());
            assert!(
                display.contains("Path("),
                "a named path mode must route through PathScan; query `{q}` got:\n{display}"
            );
        }
    }

    /// Every supported (selector, restrictor) pair collapses onto the documented
    /// execution mode.
    #[test]
    fn supported_path_prefixes_resolve_to_their_execution_mode() {
        use PathRestrictor as R;
        use PathSelector as S;
        let prefix = |selector, restrictor| PathPatternPrefix {
            selector,
            restrictor,
        };
        let cases = [
            // No prefix keeps the cheap one-path-per-pair default, not the standard's ALL WALK.
            (None, PathMode::Any),
            (Some(prefix(None, Some(R::Walk))), PathMode::Walk),
            (Some(prefix(None, Some(R::Trail))), PathMode::Trail),
            (Some(prefix(None, Some(R::Simple))), PathMode::Simple),
            (Some(prefix(None, Some(R::Acyclic))), PathMode::Simple),
            (Some(prefix(Some(S::All), None)), PathMode::Walk),
            (Some(prefix(Some(S::All), Some(R::Walk))), PathMode::Walk),
            (Some(prefix(Some(S::All), Some(R::Trail))), PathMode::Trail),
            (Some(prefix(Some(S::All), Some(R::Simple))), PathMode::Simple),
            (
                Some(prefix(Some(S::All), Some(R::Acyclic))),
                PathMode::Simple,
            ),
            (Some(prefix(Some(S::Any(None)), None)), PathMode::Any),
            (Some(prefix(Some(S::Any(Some(1))), None)), PathMode::Any),
            (
                Some(prefix(Some(S::Any(None)), Some(R::Walk))),
                PathMode::Any,
            ),
            (Some(prefix(Some(S::AnyShortest), None)), PathMode::Any),
            (
                Some(prefix(Some(S::AnyShortest), Some(R::Walk))),
                PathMode::Any,
            ),
            (
                Some(prefix(Some(S::AllShortest), None)),
                PathMode::Shortest,
            ),
            (
                Some(prefix(Some(S::AllShortest), Some(R::Walk))),
                PathMode::Shortest,
            ),
        ];
        for (input, expected) in cases {
            assert_eq!(
                resolve_path_mode(input.as_ref()).unwrap(),
                expected,
                "prefix {input:?}"
            );
        }
    }

    /// Combinations the engine cannot execute are rejected outright rather than
    /// approximated by a neighbouring mode.
    #[test]
    fn unsupported_path_prefixes_are_not_implemented() {
        use PathRestrictor as R;
        use PathSelector as S;
        let prefix = |selector, restrictor| PathPatternPrefix {
            selector,
            restrictor,
        };
        let cases = [
            prefix(Some(S::Any(None)), Some(R::Trail)),
            prefix(Some(S::Any(None)), Some(R::Simple)),
            prefix(Some(S::Any(None)), Some(R::Acyclic)),
            prefix(Some(S::Any(Some(3))), None),
            prefix(Some(S::AnyShortest), Some(R::Trail)),
            prefix(Some(S::AllShortest), Some(R::Acyclic)),
            prefix(
                Some(S::CountedShortest {
                    count: 2,
                    group: false,
                }),
                None,
            ),
            prefix(
                Some(S::CountedShortest {
                    count: 2,
                    group: true,
                }),
                Some(R::Trail),
            ),
        ];
        for input in cases {
            assert!(
                matches!(
                    resolve_path_mode(Some(&input)),
                    Err(PathExtractorError::NotImplemented(_))
                ),
                "prefix {input:?} must be reported as not implemented"
            );
        }
    }

    /// The rejection reaches the user as a query error, not a panic.
    #[test]
    fn unsupported_prefix_fails_the_query() {
        let pg = build_test_pg();
        let err = try_translate(&pg, "MATCH ANY TRAIL (a)-[r:P31]->+(b) RETURN a, b")
            .expect_err("ANY TRAIL is not implemented");
        assert!(
            matches!(&err, PathExtractorError::NotImplemented(m) if m.contains("ANY TRAIL")),
            "expected a NotImplemented naming the prefix, got: {err:?}"
        );
    }

    #[test]
    fn bounded_quantified_group_lowers_to_multi_hop_union() {
        // A bounded `{2,3}` over a node-bounded group is acyclic, so it lowers to
        // a UNION of fixed-length join chains (2-hop and 3-hop), not a PathScan.
        let pg = build_test_pg();
        let plan = translate(&pg, "MATCH (a) ((x)-[r:P31]->(y)){2,3} (b) RETURN a, b");
        let display = format!("{}", plan.display_indent());
        assert!(
            display.contains("Union") && !display.contains("Path("),
            "bounded group quantifier should lower to a union of join chains; got:\n{display}"
        );
    }

    #[test]
    fn alternation_inside_quantified_group_routes_through_path_scan() {
        let pg = build_test_pg();
        let plan = translate(&pg, "MATCH (a) ((x)-[r:P31|P279]->(y))+ (b) RETURN a, b");
        let display = format!("{}", plan.display_indent());
        assert!(
            display.contains("Path("),
            "alternation inside a quantified group should be baked into the UFA; got:\n{display}"
        );
    }

    #[test]
    fn plain_alternation_keeps_union_route() {
        // With no quantifier present, alternation continues using UNION ALL —
        // PathScan must NOT appear.
        let pg = build_test_pg();
        let plan = translate(&pg, "MATCH (a)-[r:P31|P279]->(b) RETURN a, b");
        let display = format!("{}", plan.display_indent());
        assert!(
            !display.contains("Path("),
            "plain alternation should stay on UNION path; got:\n{display}"
        );
    }

    #[test]
    fn identity_label_endpoint_folds_into_path_scan_constant() {
        // `(:Q8)` at the source endpoint of a cyclic (path) pattern must be
        // lifted into src_const so the PathExec can anchor the PMR build via
        // GraphNodeSet::Some({Q8}); the EXPLAIN surfaces this as `<var>=@<node>`.
        let pg = build_test_pg();
        let plan = translate(&pg, "MATCH (:Q8) ((x)-[r:P31]->(y))+ (b) RETURN b");
        let display = format!("{}", plan.display_indent());
        assert!(
            display.contains("Path("),
            "quantified group must lower to PathScan; got:\n{display}"
        );
        assert!(
            display.contains("=@"),
            "identity-label endpoint must surface as a folded constant; got:\n{display}"
        );
    }

    #[test]
    fn non_identity_endpoint_label_stays_in_ufa() {
        // A non-identity label like `:Person` cannot be lifted into a
        // constant (it's a label, not a node id), so it stays in the UFA and
        // the PathScan must not carry a constant marker.
        let pg = build_test_pg();
        let plan = translate(&pg, "MATCH (:Person) ((x)-[r:P31]->(y))+ (b) RETURN b");
        let display = format!("{}", plan.display_indent());
        assert!(display.contains("Path("), "got:\n{display}");
        assert!(
            !display.contains("=@"),
            "non-identity label must not be folded; got:\n{display}"
        );
    }

    #[test]
    fn simple_edge_does_not_route_through_path_scan() {
        let pg = build_test_pg();
        let plan = translate(&pg, "MATCH (a)-[r:P31]->(b) RETURN a, b");
        let display = format!("{}", plan.display_indent());
        assert!(
            !display.contains("Path("),
            "simple edge must use EdgeScan, not PathScan; got:\n{display}"
        );
    }

    #[test]
    fn leading_identity_label_constrains_following_subpath() {
        // `(:Q8) ((x)-[y:P31]->(z))`: the leading `:Q8` and the sub-path's
        // leading node `x` are the same node, so the edge's source must be
        // folded to the Q8 constant.
        let pg = build_test_pg();
        let p31 = pg.datavalue_to_node(&DataValue::WikidataidP(31));
        let q8 = pg.datavalue_to_node(&DataValue::WikidataidQ(8));
        let plan = translate(&pg, "MATCH (:Q8) ((x)-[y:P31]->(z)) RETURN z");
        let display = format!("{}", plan.display_indent());
        assert!(
            display.contains(&format!("keys={:?}", vec![p31, q8])),
            "leading :Q8 must fold into the sub-path edge source as a point-lookup key; got:\n{display}"
        );

        // Without the juxtaposed constraint the source stays unconstrained (label key only).
        let baseline = translate(&pg, "MATCH (x)-[y:P31]->(z) RETURN z");
        let baseline_display = format!("{}", baseline.display_indent());
        assert!(
            baseline_display.contains(&format!("keys={:?}", vec![p31])),
            "baseline must not constrain the source; got:\n{baseline_display}"
        );
    }

    #[test]
    fn leading_identity_label_constrains_anonymous_subpath_node() {
        // Same as above, but the sub-path's leading node is anonymous: the
        // `:Q8` must still anchor the edge source.
        let pg = build_test_pg();
        let p31 = pg.datavalue_to_node(&DataValue::WikidataidP(31));
        let q8 = pg.datavalue_to_node(&DataValue::WikidataidQ(8));
        let plan = translate(&pg, "MATCH (:Q8) (()-[y:P31]->(z)) RETURN z");
        let display = format!("{}", plan.display_indent());
        assert!(
            display.contains(&format!("keys={:?}", vec![p31, q8])),
            "leading :Q8 must fold into the anonymous source as a point-lookup key; got:\n{display}"
        );
    }

    #[test]
    fn trailing_identity_label_constrains_preceding_edge() {
        // `()-[y:P31]->() (:Q5)`: the edge's trailing node and `:Q5` are the
        // same node, so the destination folds into the edge's `dst_const`.
        let pg = build_test_pg();
        let p31 = pg.datavalue_to_node(&DataValue::WikidataidP(31));
        let q5 = pg.datavalue_to_node(&DataValue::WikidataidQ(5));
        let plan = translate(&pg, "MATCH ()-[y:P31]->() (:Q5) RETURN y");
        let display = format!("{}", plan.display_indent());
        assert!(
            display.contains("edges_by_label_dst")
                && display.contains(&format!("keys={:?}", vec![p31, q5])),
            "trailing :Q5 must fold into the destination as a dst-keyed point lookup; got:\n{display}"
        );

        // The plain edge query has no destination constant (forward, label key only).
        let baseline = translate(&pg, "MATCH ()-[y:P31]->() RETURN y");
        let baseline_display = format!("{}", baseline.display_indent());
        assert!(
            !baseline_display.contains("edges_by_label_dst"),
            "baseline must not constrain the destination; got:\n{baseline_display}"
        );
    }

    #[test]
    fn both_endpoint_identity_labels_constrain_subpath() {
        // Both ends pinned: `(:Q8) ((x)-[y:P31]->(z)) (:Q5)` folds the source
        // constant into the labeled edge's index key and the destination constant
        // into a follow-up equality filter on the edge's target column.
        let pg = build_test_pg();
        let p31 = pg.datavalue_to_node(&DataValue::WikidataidP(31));
        let q8 = pg.datavalue_to_node(&DataValue::WikidataidQ(8));
        let q5 = pg.datavalue_to_node(&DataValue::WikidataidQ(5));
        let plan = translate(&pg, "MATCH (:Q8) ((x)-[y:P31]->(z)) (:Q5) RETURN x, z");
        let display = format!("{}", plan.display_indent());
        assert!(
            display.contains(&format!("keys={:?}", vec![p31, q8])),
            "leading :Q8 must fold into the edge's index key; got:\n{display}"
        );
        assert!(
            display.contains(&format!("UInt64({})", q5.id)),
            "trailing :Q5 must fold into a destination equality filter; got:\n{display}"
        );
    }

    #[test]
    fn interior_and_edge_variables_are_bound() {
        // Two-hop chain: the join lowering binds the interior node `z` and both
        // edge variables `y`/`w` as real columns (the PMR PathScan could not).
        let pg = build_test_pg();
        let plan = translate(
            &pg,
            "MATCH (x)-[y:P31]->(z)-[w:P279]->(v) RETURN x, y, z, w, v",
        );
        let cols = columns_from_plan(&plan);
        for c in ["x", "y", "z", "w", "v"] {
            assert!(cols.contains(c), "column {c} must be bound; got {cols:?}");
        }
    }

    #[test]
    fn quantified_group_exports_interior_list_variable() {
        // A quantified group lowers to a PathScan; its interior variables `x`/`y`
        // (edge `r`) are list variables and are now exported as `List(UInt64)`
        // columns via the Any-Path materialisation, not dropped.
        use arrow::datatypes::DataType;
        let pg = build_test_pg();
        let plan = translate(&pg, "MATCH (a) ((x)-[r:P31]->(y))+ (b) RETURN a, b, x, y");
        let cols = columns_from_plan(&plan);
        for c in ["a", "b", "x", "y"] {
            assert!(cols.contains(c), "column {c} must be bound; got {cols:?}");
        }

        // The interior list variables must carry a `List(UInt64)` type.
        // Find the PathScan node's schema by walking to a leaf that owns `y`.
        fn field_type<'a>(plan: &'a LogicalPlan, name: &str) -> Option<&'a DataType> {
            plan.schema()
                .fields()
                .iter()
                .find(|f| f.name() == name)
                .map(|f| f.data_type())
        }
        let y_ty = field_type(&plan, "y").expect("y column present");
        assert!(
            matches!(y_ty, DataType::List(_)),
            "interior list variable `y` must be List(UInt64); got {y_ty:?}"
        );
    }

    #[test]
    fn list_comprehension_returns_list_column() {
        use arrow::datatypes::DataType;
        let pg = build_test_pg();
        let plan = translate(
            &pg,
            "MATCH (a) ((x)-[r:P31]->(y))+ (b) RETURN a, [item IN y | item.label] AS labels",
        );
        let cols = columns_from_plan(&plan);
        assert!(cols.contains("labels"), "labels column present; got {cols:?}");
        let ty = plan
            .schema()
            .fields()
            .iter()
            .find(|f| f.name() == "labels")
            .map(|f| f.data_type().clone())
            .expect("labels field");
        assert!(matches!(ty, DataType::List(_)), "labels must be List; got {ty:?}");
        // The rewrite must introduce an Unnest and a re-aggregation (array_agg).
        let disp = format!("{}", plan.display_indent());
        assert!(disp.contains("Unnest"), "plan must unnest the list; got:\n{disp}");
        assert!(
            disp.contains("Aggregate"),
            "plan must re-aggregate the elements; got:\n{disp}"
        );
    }

    #[test]
    fn list_comprehension_unaliased_name_derives_from_source_and_key() {
        let pg = build_test_pg();
        let plan = translate(
            &pg,
            "MATCH (a) ((x)-[r:P31]->(y))+ (b) RETURN [item IN y | item.label]",
        );
        let cols = columns_from_plan(&plan);
        assert!(
            cols.contains("y_label"),
            "unaliased `[item IN y | item.label]` should be named `y_label`; got {cols:?}"
        );
    }

    #[test]
    fn list_comprehension_over_scalar_variable_errors() {
        let pg = build_test_pg();
        let err = try_translate(&pg, "MATCH (a)-[r:P31]->(b) RETURN [item IN a | item.label]")
            .expect_err("comprehension over a scalar variable must error");
        assert!(matches!(err, PathExtractorError::BadQuery(_)), "got {err:?}");
    }

    /// Execute `q` (whose first `ncols` output columns must be `List(UInt64)`) and
    /// return, per column, the per-row lists of `Option<u64>` (None = null element).
    fn run_list_columns(
        pg: &Arc<PropertyGraph>,
        q: &str,
        ncols: usize,
    ) -> Vec<Vec<Vec<Option<u64>>>> {
        use crate::storage::pg_engine::PgEngine;
        use crate::storage::query_engine::{Engine, QueryBackend};
        use arrow::array::{Array, ListArray, UInt64Array};
        use futures::StreamExt;

        let session_state = PropertyGraph::create_session_state(pg.clone());
        let engine: PgEngine = Engine {
            backend: pg.clone(),
            session_state,
        };
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        rt.block_on(async {
            let (mut stream, _temp) = engine.execute(q).await.expect("execute");
            let mut cols: Vec<Vec<Vec<Option<u64>>>> = vec![Vec::new(); ncols];
            while let Some(batch) = stream.next().await {
                let batch = batch.expect("batch");
                for (c, out) in cols.iter_mut().enumerate() {
                    let list = batch
                        .column(c)
                        .as_any()
                        .downcast_ref::<ListArray>()
                        .expect("list column");
                    for i in 0..list.len() {
                        if list.is_null(i) {
                            out.push(Vec::new());
                            continue;
                        }
                        let vals = list.value(i);
                        let u = vals
                            .as_any()
                            .downcast_ref::<UInt64Array>()
                            .expect("u64 elements");
                        out.push(
                            (0..u.len())
                                .map(|k| (!u.is_null(k)).then(|| u.value(k)))
                                .collect(),
                        );
                    }
                }
            }
            cols
        })
    }

    #[test]
    fn list_comprehension_identity_matches_source_end_to_end() {
        // `build_props_pg`'s Q1→Q2→Q3→Q4 chain yields multi-element list variables, so
        // this also checks that element *order* is preserved through the
        // unnest → row_number → ordered array_agg round-trip.
        let pg = build_props_pg();
        // `[item IN y | item]` must reproduce the source list `y`, element-for-element
        // and in order.
        let cols = run_list_columns(
            &pg,
            "MATCH (a) ((x)-[r:P31]->(y))+ (b) RETURN y, [item IN y | item] AS z",
            2,
        );
        let (ys, zs) = (&cols[0], &cols[1]);
        assert!(!ys.is_empty(), "fixture must yield at least one path row");
        assert!(
            ys.iter().any(|r| r.len() >= 2),
            "expected at least one multi-element list to exercise ordering; got {ys:?}"
        );
        assert_eq!(ys, zs, "identity comprehension must equal the source list");
    }

    #[test]
    fn list_comprehension_label_preserves_length_end_to_end() {
        let pg = build_test_pg();
        // NULL-placeholder semantics: the label list stays positionally aligned with
        // `y` (same length per row), even where a node lacks a `label`.
        let cols = run_list_columns(
            &pg,
            "MATCH (a) ((x)-[r:P31]->(y))+ (b) RETURN y, [item IN y | item.label] AS labels",
            2,
        );
        let (ys, labels) = (&cols[0], &cols[1]);
        assert!(!ys.is_empty(), "fixture must yield at least one path row");
        for (yr, lr) in ys.iter().zip(labels) {
            assert_eq!(
                yr.len(),
                lr.len(),
                "label list must be positionally aligned with y"
            );
        }
        // The fixture entities carry no labels, so every element must be a NULL
        // placeholder — exercising the LEFT-join missing-property path end-to-end
        // while keeping the list positionally aligned with `y`.
        assert!(
            labels.iter().flatten().all(|e| e.is_none()),
            "missing `label` must yield NULL placeholders; got {labels:?}"
        );
    }

    #[test]
    fn list_comprehension_resolves_existing_property_end_to_end() {
        // `build_props_pg` has a P31 chain Q1→Q2→Q3→Q4 with node property `P20` on
        // Q1/Q2/Q3 and *none* on Q4. Over the interior list variable `y` (P31 targets:
        // Q2/Q3/Q4), `[item IN y | item.P20]` must resolve non-NULL for Q2/Q3 and a NULL
        // placeholder for Q4 — positionally aligned with `y`.
        let pg = build_props_pg();
        let cols = run_list_columns(
            &pg,
            "MATCH (a) ((x)-[r:P31]->(y))+ (b) RETURN y, [item IN y | item.P20] AS ages",
            2,
        );
        let (ys, ages) = (&cols[0], &cols[1]);
        assert!(!ys.is_empty(), "fixture must yield at least one path row");
        let q4 = q_id(&pg, 4);
        let (mut saw_value, mut saw_null) = (false, false);
        for (yr, ar) in ys.iter().zip(ages) {
            assert_eq!(yr.len(), ar.len(), "ages must be positionally aligned with y");
            for (yid, age) in yr.iter().zip(ar) {
                let Some(yid) = yid else { continue };
                if *yid == q4 {
                    assert!(age.is_none(), "Q4 has no P20 → NULL placeholder");
                    saw_null = true;
                } else {
                    assert!(age.is_some(), "Q1/Q2/Q3 carry P20; node {yid} resolved NULL");
                    saw_value = true;
                }
            }
        }
        assert!(saw_value, "expected at least one resolved P20 value");
        assert!(saw_null, "expected at least one NULL placeholder for Q4");
    }

    #[test]
    fn list_comprehension_where_filters_elements_end_to_end() {
        // Over `y` (P31 targets Q2/Q3/Q4), `WHERE item.P20 = 30` keeps only Q3 (Q2=40,
        // Q4 has no P20 → predicate NULL → dropped), shortening the result list.
        let pg = build_props_pg();
        let cols = run_list_columns(
            &pg,
            "MATCH (a) ((x)-[r:P31]->(y))+ (b) RETURN y, [item IN y WHERE item.P20 = 30 | item] AS keep",
            2,
        );
        let (ys, keep) = (&cols[0], &cols[1]);
        assert!(!ys.is_empty(), "fixture must yield at least one path row");
        let q3 = q_id(&pg, 3);
        let mut shortened = false;
        for (yr, kr) in ys.iter().zip(keep) {
            for k in kr.iter().flatten() {
                assert_eq!(*k, q3, "only Q3 (P20 = 30) may survive the WHERE filter");
            }
            assert!(kr.len() <= yr.len(), "a filtered list cannot grow");
            shortened |= kr.len() < yr.len();
        }
        assert!(shortened, "WHERE must drop at least one element");
    }

    #[test]
    fn reversed_edge_uses_backward_direction() {
        let pg = build_test_pg();
        let backward = translate(&pg, "MATCH (a)<-[r:P31]-(b) RETURN a, b");
        let forward = translate(&pg, "MATCH (a)-[r:P31]->(b) RETURN a, b");
        let bd = format!("{}", backward.display_indent());
        let fd = format!("{}", forward.display_indent());
        // Backward reverses the endpoint→data-column mapping (src→graph-dst=2,
        // dst→graph-src=0) relative to forward (src→0, dst→2).
        assert!(
            bd.contains("proj=[2, 1, 0]"),
            "reversed edge must use the backward column mapping; got:\n{bd}"
        );
        assert!(
            fd.contains("proj=[0, 1, 2]"),
            "forward edge must use the forward column mapping; got:\n{fd}"
        );
    }

    /// Execute `q` and return the sorted `u64` values of its single output column.
    fn run_single_column(pg: &Arc<PropertyGraph>, q: &str) -> Vec<u64> {
        use crate::storage::pg_engine::PgEngine;
        use crate::storage::query_engine::{Engine, QueryBackend};
        use arrow::array::{Array, UInt64Array};
        use futures::StreamExt;

        let session_state = PropertyGraph::create_session_state(pg.clone());
        let engine: PgEngine = Engine {
            backend: pg.clone(),
            session_state,
        };
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();

        let mut vals: Vec<u64> = rt.block_on(async {
            let (mut stream, _temp) = engine.execute(q).await.expect("execute");
            let mut out = Vec::new();
            while let Some(batch) = stream.next().await {
                let batch = batch.expect("batch");
                let col = batch
                    .column(0)
                    .as_any()
                    .downcast_ref::<UInt64Array>()
                    .expect("u64 column");
                for i in 0..col.len() {
                    out.push(col.value(i));
                }
            }
            out
        });
        vals.sort_unstable();
        vals
    }

    #[test]
    fn leading_identity_label_filters_results_end_to_end() {
        // Fixture: Q1 -[P31]-> Q5, Q2 -[P31]-> Q5, Q3 -[P31]-> Q6.
        // The juxtaposed leading `:Q1` must restrict the source to Q1, giving
        // the same result as the explicit edge query — and fewer rows than the
        // unconstrained traversal.
        let pg = build_test_pg();
        let constrained = run_single_column(&pg, "MATCH (:Q1) ((x)-[y:P31]->(z)) RETURN z");
        let explicit = run_single_column(&pg, "MATCH (:Q1)-[y:P31]->(z) RETURN z");
        let unconstrained = run_single_column(&pg, "MATCH (x)-[y:P31]->(z) RETURN z");

        assert!(!constrained.is_empty(), "Q1 has a P31 edge");
        assert_eq!(
            constrained, explicit,
            "juxtaposed :Q1 must match the explicit edge query"
        );
        assert!(
            constrained.len() < unconstrained.len(),
            "the :Q1 constraint must drop rows: {constrained:?} vs {unconstrained:?}"
        );
    }

    #[test]
    fn trailing_identity_label_filters_results_end_to_end() {
        // Fixture: Q1 and Q2 both -[P31]-> Q5; Q3 -[P31]-> Q6.  The juxtaposed
        // trailing `:Q5` must keep only edges into Q5.
        let pg = build_test_pg();
        let constrained = run_single_column(&pg, "MATCH ()-[y:P31]->() (:Q5) RETURN y");
        let explicit = run_single_column(&pg, "MATCH ()-[y:P31]->(:Q5) RETURN y");
        let unconstrained = run_single_column(&pg, "MATCH ()-[y:P31]->() RETURN y");

        assert!(!constrained.is_empty(), "edges into Q5 exist");
        assert_eq!(
            constrained, explicit,
            "juxtaposed :Q5 must match the explicit edge query"
        );
        assert!(
            constrained.len() < unconstrained.len(),
            "the :Q5 constraint must drop rows: {constrained:?} vs {unconstrained:?}"
        );
    }

    /// End-to-end: a quantified path query is parsed, translated, planned,
    /// and executed; the result stream produces at least one row.
    ///
    /// `(a)-[r:P31]->+(b)` follows one-or-more `instance of` edges in the
    /// test dataset; if any P31 edge exists, the result set must be
    /// non-empty (every direct edge is a length-1 path).
    #[test]
    fn quantified_path_executes_end_to_end() {
        use crate::storage::pg_engine::PgEngine;
        use crate::storage::query_engine::{Engine, QueryBackend};
        use futures::StreamExt;

        let pg = build_test_pg();
        // Construct Engine directly so we can share the cached Arc<PropertyGraph>
        // instead of taking ownership (which would require `Arc::try_unwrap`).
        let session_state = PropertyGraph::create_session_state(pg.clone());
        let engine: PgEngine = Engine {
            backend: pg,
            session_state,
        };

        let rt = tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .build()
            .unwrap();

        let total_rows: usize = rt.block_on(async {
            let (mut stream, _temp) = engine
                .execute("MATCH (a)-[r:P31]->+(b) RETURN a, b")
                .await
                .expect("execute");
            let mut rows = 0usize;
            while let Some(batch) = stream.next().await {
                rows += batch.expect("batch").num_rows();
            }
            rows
        });

        assert!(
            total_rows > 0,
            "quantified P31 path should produce at least one (a, b) tuple",
        );
    }

    /// End-to-end: a quantified path that RETURNs an interior variable must
    /// materialise it as a `List(UInt64)` column (Any-Path binding), where at
    /// least one row carries a non-empty sequence.
    #[test]
    fn quantified_path_exports_interior_variable_end_to_end() {
        use crate::storage::pg_engine::PgEngine;
        use crate::storage::query_engine::{Engine, QueryBackend};
        use arrow::array::{Array, ListArray, UInt64Array};
        use futures::StreamExt;

        let pg = build_test_pg();
        let session_state = PropertyGraph::create_session_state(pg.clone());
        let engine: PgEngine = Engine {
            backend: pg,
            session_state,
        };

        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();

        let (rows, non_empty_lists) = rt.block_on(async {
            let (mut stream, _temp) = engine
                .execute("MATCH (a) ((x)-[r:P31]->(y))+ (b) RETURN a, b, y")
                .await
                .expect("execute");
            let mut rows = 0usize;
            let mut non_empty = 0usize;
            while let Some(batch) = stream.next().await {
                let batch = batch.expect("batch");
                rows += batch.num_rows();
                // Column `y` is the third output column and must be a List(UInt64).
                let (idx, _) = batch
                    .schema()
                    .column_with_name("y")
                    .expect("y column present");
                let list = batch
                    .column(idx)
                    .as_any()
                    .downcast_ref::<ListArray>()
                    .expect("y must be a List column");
                for i in 0..list.len() {
                    if list.is_valid(i) {
                        let seq = list.value(i);
                        let seq = seq
                            .as_any()
                            .downcast_ref::<UInt64Array>()
                            .expect("list items are u64");
                        if !seq.is_empty() {
                            non_empty += 1;
                        }
                    }
                }
            }
            (rows, non_empty)
        });

        assert!(
            rows > 0,
            "quantified P31 path should produce at least one row"
        );
        assert!(
            non_empty_lists > 0,
            "at least one row must bind a non-empty `y` sequence"
        );
    }

    #[test]
    fn undirected_quantified_path_executes_end_to_end() {
        use crate::storage::pg_engine::PgEngine;
        use crate::storage::query_engine::{Engine, QueryBackend};
        use futures::StreamExt;

        let pg = build_test_pg();
        let session_state = PropertyGraph::create_session_state(pg.clone());
        let engine: PgEngine = Engine {
            backend: pg,
            session_state,
        };

        let rt = tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .build()
            .unwrap();

        // Undirected edge inside a quantifier reverses labels in the UFA; with
        // an unconstrained source the PMR builds over all nodes, exercising
        // `subject_object_by_predicate` on a reversed predicate.
        let total_rows: usize = rt.block_on(async {
            let (mut stream, _temp) = engine
                .execute("MATCH (a)-[r:P31]-+(b) RETURN a, b")
                .await
                .expect("execute");
            let mut rows = 0usize;
            while let Some(batch) = stream.next().await {
                rows += batch.expect("batch").num_rows();
            }
            rows
        });

        assert!(
            total_rows > 0,
            "undirected quantified P31 path should produce at least one (a, b) tuple",
        );
    }

    // ─────────────────────────────────────────────────────────────────────────
    // Literal-vs-Node property comparisons
    // ─────────────────────────────────────────────────────────────────────────

    /// Shared graph for the property-comparison **and** edge-property tests, built once.
    ///
    /// Four `:Q100` nodes `Q1`..`Q4`. `Q1`/`Q2`/`Q3` carry scalar node properties — an
    /// integer `P20` (age) and a string `P10` (name): `Q1 = (30, "alice")`,
    /// `Q2 = (40, "bob")`, `Q3 = (30, "carol")`. A `P31` chain `Q1 → Q2 → Q3 → Q4`
    /// carries an edge property `P99`, `500` on the first two edges and `999` on the
    /// last, so a property-constrained path can tell the qualifying prefix from the tail.
    ///
    /// The two halves are orthogonal: node properties live only on `Q1`..`Q3` and the
    /// edges carry no node properties, so the property tests (which read node properties)
    /// and the edge-property tests (which walk the `P31`/`P99` edges) touch disjoint parts
    /// of the same graph and never interfere. `Q4` has no node properties, so it never
    /// shows up in a `MATCH (n) WHERE n.P… …` result.
    static PROPS_PG: LazyLock<Mutex<Option<SharedPg>>> = LazyLock::new(|| Mutex::new(None));

    fn build_props_pg() -> Arc<PropertyGraph> {
        use crate::storage::builder::PropertyGraphBuilder;
        use crate::storage::node::DataStore;
        let mut slot = PROPS_PG.lock().unwrap();
        if slot.is_none() {
            let dir = tempfile::tempdir().unwrap();
            let par = ParallelPropertyGraphBuilder::new(dir.path());
            {
                let mut b = par.get_storage_builder();
                let label = b.store_data(DataValue::WikidataidQ(100));
                let p_age = b.store_data(DataValue::WikidataidP(20));
                let p_name = b.store_data(DataValue::WikidataidP(10));
                let p31 = b.store_data(DataValue::WikidataidP(31));
                let p99 = b.store_data(DataValue::WikidataidP(99));

                let nodes: Vec<Node> = (1..=4u64)
                    .map(|q| {
                        let n = b.store_data(DataValue::WikidataidQ(q));
                        b.insert_node_label(n, label);
                        n
                    })
                    .collect();

                // Scalar node properties on Q1/Q2/Q3 (Q4 deliberately carries none).
                for (q, age, name) in [(1usize, 30i32, "alice"), (2, 40, "bob"), (3, 30, "carol")] {
                    let age_val = b.store_data(DataValue::NumberInt(age));
                    b.insert_node_property(nodes[q - 1], p_age, age_val);
                    let name_val = b.store_data(DataValue::String(name.to_string()));
                    b.insert_node_property(nodes[q - 1], p_name, name_val);
                }

                // P31 chain Q1→Q2→Q3→Q4 with edge property P99 (500, 500, 999).
                for (i, amount) in [(0usize, 500i32), (1, 500), (2, 999)] {
                    let e = b.insert_edge(nodes[i], p31, nodes[i + 1]);
                    let v = b.store_data(DataValue::NumberInt(amount));
                    b.insert_edge_property(e, p99, v);
                }
            }
            *slot = Some((dir, Arc::new(par.finalize())));
        }
        slot.as_ref().unwrap().1.clone()
    }

    /// The node id of `WikidataidQ(q)` within `pg`.
    fn q_id(pg: &PropertyGraph, q: u64) -> u64 {
        pg.datavalue_to_node(&DataValue::WikidataidQ(q)).id
    }

    /// A property key written as a Wikidata id (`P10`) must resolve to the
    /// `WikidataidP(10)` node it is stored under — like edge-label resolution —
    /// and not to the literal string `"P10"`. Non-Wikidata keys stay strings.
    /// (Formerly `resolve_string_node` on the retired property-scan operator.)
    #[test]
    fn resolve_property_key_maps_wikidata_ids_by_id() {
        let pg = build_props_pg();

        let resolved = resolve_property_key(&pg, "P10");
        assert_eq!(
            resolved,
            pg.datavalue_to_node(&DataValue::WikidataidP(10)),
            "P10 must map to WikidataidP(10)"
        );
        assert_ne!(
            resolved,
            pg.datavalue_to_node(&DataValue::String("P10".to_string())),
            "P10 must not be treated as the literal string \"P10\""
        );
        assert!(
            pg.node_properties_by_key().index.get(&resolved).is_some(),
            "resolved Wikidata key must be present in node_properties_by_key"
        );
        // A non-Wikidata key still resolves as a plain string node.
        assert_eq!(
            resolve_property_key(&pg, "color"),
            pg.datavalue_to_node(&DataValue::String("color".to_string()))
        );
    }

    #[test]
    fn where_int_property_equality_filters_end_to_end() {
        let pg = build_props_pg();
        // age == 30 → Q1 and Q3 (interned literal compares equal-by-id).
        let got = run_single_column(&pg, "MATCH (n) WHERE n.P20 = 30 RETURN n");
        let mut expected = vec![q_id(&pg, 1), q_id(&pg, 3)];
        expected.sort_unstable();
        assert_eq!(got, expected, "n.P20 = 30 must match Q1 and Q3");
    }

    #[test]
    fn where_int_property_ordered_filters_end_to_end() {
        let pg = build_props_pg();
        // age > 35 → only Q2 (40); decodes the Node column via NodeToNumber.
        let got = run_single_column(&pg, "MATCH (n) WHERE n.P20 > 35 RETURN n");
        assert_eq!(got, vec![q_id(&pg, 2)], "n.P20 > 35 must match only Q2");
    }

    #[test]
    fn where_string_property_equality_filters_end_to_end() {
        let pg = build_props_pg();
        // name == 'bob' → Q2 (string interned via lookup-only datavalue_to_node).
        let got = run_single_column(&pg, "MATCH (n) WHERE n.P10 = 'bob' RETURN n");
        assert_eq!(got, vec![q_id(&pg, 2)], "n.P10 = 'bob' must match only Q2");
    }

    #[test]
    fn where_absent_string_property_matches_nothing() {
        let pg = build_props_pg();
        // A value not present in the graph interns to Node::NULL and matches no row.
        let got = run_single_column(&pg, "MATCH (n) WHERE n.P10 = 'nobody' RETURN n");
        assert!(
            got.is_empty(),
            "a value absent from the graph must match nothing"
        );
    }

    #[test]
    fn inline_property_predicate_equality_filters_end_to_end() {
        let pg = build_props_pg();
        // Inline `{P10: 'alice'}` predicate takes the same literal-interning path.
        let got = run_single_column(&pg, "MATCH (n {P10: 'alice'}) RETURN n");
        assert_eq!(
            got,
            vec![q_id(&pg, 1)],
            "inline {{P10: 'alice'}} must match Q1"
        );
    }

    #[test]
    fn property_only_node_scans_properties_without_join() {
        // A label-less node with only an inline property spec is answered by the
        // single value-pinned `node_properties_by_key` probe; no full `node_labels`
        // enumeration is needed, so the plan must carry no Join/Distinct.
        let pg = build_props_pg();
        let plan = translate(&pg, "MATCH (n {P10: 'alice'}) RETURN n");
        let display = format!("{}", plan.display_indent());
        assert!(
            display.contains("RelationScan(indexed node_properties_by_key"),
            "must drive off the property index; got:\n{display}"
        );
        assert!(
            !display.contains("Inner Join") && !display.contains("Distinct"),
            "property-only node must not join a full node_labels scan; got:\n{display}"
        );
    }

    #[test]
    fn ordered_comparison_wraps_column_in_node_to_number() {
        let pg = build_props_pg();
        let plan = translate(&pg, "MATCH (n) WHERE n.P20 > 35 RETURN n");
        let display = format!("{}", plan.display_indent());
        assert!(
            display.contains("NodeToNumber"),
            "an ordered comparison must decode the Node column; got:\n{display}"
        );
    }

    #[test]
    fn element_where_ordered_filters_end_to_end() {
        let pg = build_props_pg();
        // The element-attached `WHERE n.P20 > 35` must match only Q2 — an ordered
        // comparison the equality-only inline `{…}` spec could not express.
        let got = run_single_column(&pg, "MATCH (n WHERE n.P20 > 35) RETURN n");
        assert_eq!(
            got,
            vec![q_id(&pg, 2)],
            "element WHERE n.P20 > 35 must match only Q2"
        );
    }

    #[test]
    fn element_where_matches_top_level_where() {
        let pg = build_props_pg();
        // An element-attached WHERE and the equivalent top-level WHERE agree on a
        // plain (non-quantified) pattern.
        let element = run_single_column(&pg, "MATCH (n WHERE n.P20 = 30) RETURN n");
        let top = run_single_column(&pg, "MATCH (n) WHERE n.P20 = 30 RETURN n");
        let mut expected = vec![q_id(&pg, 1), q_id(&pg, 3)];
        expected.sort_unstable();
        assert_eq!(
            element, top,
            "element WHERE must agree with top-level WHERE"
        );
        assert_eq!(element, expected, "n.P20 = 30 must match Q1 and Q3");
    }

    #[test]
    fn element_where_referencing_other_variable_is_rejected() {
        let pg = build_props_pg();
        // An element WHERE may only reference its own variable; referencing another
        // pattern variable requires cross-transition evaluation (not yet supported).
        let err = try_translate(&pg, "MATCH (n)-[r]->(m WHERE n.P20 > 30) RETURN m")
            .expect_err("cross-variable element WHERE must be rejected");
        assert!(
            matches!(err, PathExtractorError::NotImplemented(_)),
            "got {err:?}"
        );
    }

    #[test]
    fn constraint_node_joined_to_edge_is_unambiguous() {
        let pg = build_props_pg();
        // A node endpoint carrying an inline property map, connected by an edge to
        // the rest of an acyclic pattern, spliced its constraint sub-plan's
        // *unqualified* endpoint column against the edge scan's *qualified* one and
        // planning failed with "qualified field name … and unqualified field name …
        // would be ambiguous". Q1 (name 'alice') -[P31]-> Q2.
        let got = run_single_column(&pg, "MATCH (a {P10: 'alice'}) -[:P31]-> (b) RETURN b");
        assert_eq!(
            got,
            vec![q_id(&pg, 2)],
            "inline property map on an edge endpoint must plan and return Q2"
        );
    }

    #[test]
    fn inline_property_map_plus_element_where_end_to_end() {
        let pg = build_props_pg();
        // Full reported shape: a property map on one endpoint and an inline WHERE on
        // the other, joined by an edge. Q1 (name 'alice') -[P31]-> Q2 (age 40).
        let matching = run_single_column(
            &pg,
            "MATCH (a {P10: 'alice'}) -[:P31]-> (b WHERE b.P20 = 40) RETURN b",
        );
        assert_eq!(matching, vec![q_id(&pg, 2)], "b.P20 = 40 must keep Q2");
        // The element WHERE still filters: Q2's age is 40, not 30.
        let empty = run_single_column(
            &pg,
            "MATCH (a {P10: 'alice'}) -[:P31]-> (b WHERE b.P20 = 30) RETURN b",
        );
        assert!(
            empty.is_empty(),
            "b.P20 = 30 must exclude Q2, got {empty:?}"
        );
    }

    // ─────────────────────────────────────────────────────────────────────────
    // Unlabelled nodes: active domain, plan-time identity probe, property seeds
    // ─────────────────────────────────────────────────────────────────────────

    /// Fixture exercising the **unlabelled-node** paths: `Q1` is labelled
    /// (`Q100`) and carries `P20 = 30`; `Q2` is unlabelled but carries the same
    /// `P20 = 30`; `Q3` is unlabelled and property-less, present only as the
    /// target of a `Q1 -[P31]-> Q3` edge. `Q9` is entirely absent.
    static UNLABELLED_PG: LazyLock<Mutex<Option<SharedPg>>> = LazyLock::new(|| Mutex::new(None));

    fn build_unlabelled_pg() -> Arc<PropertyGraph> {
        use crate::storage::builder::PropertyGraphBuilder;
        use crate::storage::node::DataStore;
        let mut slot = UNLABELLED_PG.lock().unwrap();
        if slot.is_none() {
            let dir = tempfile::tempdir().unwrap();
            let par = ParallelPropertyGraphBuilder::new(dir.path());
            {
                let mut b = par.get_storage_builder();
                let label = b.store_data(DataValue::WikidataidQ(100));
                let p_age = b.store_data(DataValue::WikidataidP(20));
                let p31 = b.store_data(DataValue::WikidataidP(31));
                let thirty = b.store_data(DataValue::NumberInt(30));

                let q1 = b.store_data(DataValue::WikidataidQ(1));
                let q2 = b.store_data(DataValue::WikidataidQ(2));
                let q3 = b.store_data(DataValue::WikidataidQ(3));

                b.insert_node_label(q1, label);
                b.insert_node_property(q1, p_age, thirty);
                b.insert_node_property(q2, p_age, thirty);
                b.insert_edge(q1, p31, q3);
            }
            *slot = Some((dir, Arc::new(par.finalize())));
        }
        slot.as_ref().unwrap().1.clone()
    }

    #[test]
    fn element_where_property_finds_unlabelled_nodes() {
        let pg = build_unlabelled_pg();
        // The element WHERE seeds its base plan from `node_properties_by_key`, so
        // the unlabelled Q2 matches alongside the labelled Q1 — and no
        // `node_labels` relation appears anywhere in the plan.
        let got = run_single_column(&pg, "MATCH (n WHERE n.P20 = 30) RETURN n");
        let mut expected = vec![q_id(&pg, 1), q_id(&pg, 2)];
        expected.sort_unstable();
        assert_eq!(got, expected, "unlabelled Q2 must match n.P20 = 30");

        let plan = translate(&pg, "MATCH (n WHERE n.P20 = 30) RETURN n");
        let display = format!("{}", plan.display_indent());
        assert!(
            !display.contains("node_labels"),
            "a property-seeded element WHERE must not scan node_labels; got:\n{display}"
        );
    }

    #[test]
    fn element_where_constraint_in_path_finds_unlabelled_nodes() {
        let pg = build_unlabelled_pg();
        // The constrained endpoint is spliced into a linear path: both the
        // labelled Q1 and the unlabelled Q2 satisfy `a.P20 = 30`, but only Q1
        // has an outgoing P31 edge, to Q3.
        let got = run_single_column(&pg, "MATCH (a WHERE a.P20 = 30)-[:P31]->(b) RETURN b");
        assert_eq!(got, vec![q_id(&pg, 3)], "the path must end at Q3");
    }

    #[test]
    fn element_where_constraint_in_quantified_path_finds_unlabelled_nodes() {
        let pg = build_unlabelled_pg();
        // Same constraint, but under a quantifier: the constraint plan is handed
        // to the PathScan as a child instead of being spliced into a join chain.
        let got = run_single_column(&pg, "MATCH (a WHERE a.P20 = 30)-[:P31]->+(b) RETURN b");
        assert_eq!(got, vec![q_id(&pg, 3)], "the path must end at Q3");
    }

    #[test]
    fn isolated_identity_finds_edge_only_node() {
        let pg = build_unlabelled_pg();
        // Q3 exists only as an edge target — unlabelled, property-less. The
        // plan-time existence probe must still bind it.
        let got = run_single_column(&pg, "MATCH (n:Q3) RETURN n");
        assert_eq!(got, vec![q_id(&pg, 3)], "edge-only Q3 must be found");
    }

    #[test]
    fn isolated_identity_absent_node_is_empty() {
        let pg = build_unlabelled_pg();
        let got = run_single_column(&pg, "MATCH (n:Q9) RETURN n");
        assert!(got.is_empty(), "Q9 is not in the graph, got {got:?}");
    }

    #[test]
    fn match_all_nodes_returns_active_domain() {
        let pg = build_unlabelled_pg();
        // The label-less scan enumerates the active domain — labelled (Q1),
        // property-only (Q2), and edge-endpoint-only (Q3) — exactly once each.
        let got = run_single_column(&pg, "MATCH (n) RETURN n");
        let mut expected = vec![q_id(&pg, 1), q_id(&pg, 2), q_id(&pg, 3)];
        expected.sort_unstable();
        assert_eq!(got, expected, "active domain must be Q1, Q2, Q3");
    }

    // ─────────────────────────────────────────────────────────────────────────
    // Inline edge-property constraints on path patterns
    // ─────────────────────────────────────────────────────────────────────────

    /// Execute `q` and collect its first two `UInt64` columns as sorted `(a, b)`
    /// pairs. Uses a multi-thread runtime because a constrained `PathScan`
    /// materialises its child plans via `block_in_place`.
    fn run_pairs(pg: &Arc<PropertyGraph>, q: &str) -> Vec<(u64, u64)> {
        use crate::storage::pg_engine::PgEngine;
        use crate::storage::query_engine::{Engine, QueryBackend};
        use arrow::array::UInt64Array;
        use futures::StreamExt;

        let session_state = PropertyGraph::create_session_state(pg.clone());
        let engine: PgEngine = Engine {
            backend: pg.clone(),
            session_state,
        };
        let rt = tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .build()
            .unwrap();
        let mut pairs = rt.block_on(async {
            let (mut stream, _temp) = engine.execute(q).await.expect("execute");
            let mut out = Vec::new();
            while let Some(batch) = stream.next().await {
                let batch = batch.expect("batch");
                let a = batch
                    .column(0)
                    .as_any()
                    .downcast_ref::<UInt64Array>()
                    .unwrap();
                let b = batch
                    .column(1)
                    .as_any()
                    .downcast_ref::<UInt64Array>()
                    .unwrap();
                for i in 0..batch.num_rows() {
                    out.push((a.value(i), b.value(i)));
                }
            }
            out
        });
        pairs.sort_unstable();
        pairs
    }

    #[test]
    fn interior_edge_property_constraint_filters_quantified_path() {
        let pg = build_props_pg();
        // Only paths whose *every* interior edge has P99 = 500: Q1→Q2, Q2→Q3, Q1→Q3.
        // Q3→Q4 (P99 = 999) is excluded, so no path reaches Q4.
        let got = run_pairs(&pg, "MATCH (y) (()-[x {P99: 500}]->())+ (z) RETURN y, z");
        let (q1, q2, q3) = (q_id(&pg, 1), q_id(&pg, 2), q_id(&pg, 3));
        let mut expected = vec![(q1, q2), (q2, q3), (q1, q3)];
        expected.sort_unstable();
        assert_eq!(
            got, expected,
            "interior {{P99: 500}} must gate the quantified path"
        );
    }

    #[test]
    fn interior_edge_property_constraint_nonmatching_value_is_empty() {
        let pg = build_props_pg();
        // No edge has P99 = 123, so the +-path matches nothing.
        let got = run_pairs(&pg, "MATCH (y) (()-[x {P99: 123}]->())+ (z) RETURN y, z");
        assert!(got.is_empty(), "no interior edge satisfies P99 = 123");
    }

    #[test]
    fn interior_edge_property_constraint_absent_matches_all() {
        let pg = build_props_pg();
        // Without the spec every P31 edge is traversable: all reachable prefixes.
        let got = run_pairs(&pg, "MATCH (y) (()-[x:P31]->())+ (z) RETURN y, z");
        let (q1, q2, q3, q4) = (q_id(&pg, 1), q_id(&pg, 2), q_id(&pg, 3), q_id(&pg, 4));
        let mut expected = vec![(q1, q2), (q2, q3), (q3, q4), (q1, q3), (q2, q4), (q1, q4)];
        expected.sort_unstable();
        assert_eq!(got, expected, "unconstrained +-path reaches every prefix");
    }

    #[test]
    fn plus_path_reverses_to_selective_property_target() {
        let pg = build_props_pg();
        // Selective target `{P10: 'carol'}` (= Q3) is more selective than the wildcard
        // source, so the pattern is reversed and the PMR is seeded backward from Q3.
        // Nodes reaching Q3 via one-or-more P31 hops: Q1 (Q1→Q2→Q3) and Q2 (Q2→Q3).
        let got = run_pairs(
            &pg,
            "MATCH (y) (()-[x:P31]->())+ (z {P10: 'carol'}) RETURN y, z",
        );
        let (q1, q2, q3) = (q_id(&pg, 1), q_id(&pg, 2), q_id(&pg, 3));
        let mut expected = vec![(q1, q3), (q2, q3)];
        expected.sort_unstable();
        assert_eq!(
            got, expected,
            "target-anchored +-path must reverse and reach Q3 from Q1 and Q2"
        );
    }

    #[test]
    fn reversed_target_surfaces_in_ufa_dump() {
        use crate::storage::query_engine::DebugOptions;
        // The dumped automaton must be the one actually executed. The property target
        // `{P10: 'carol'}` outranks the wildcard source, so the pattern is reversed and the
        // *initial* state must carry that constraint — before the reversal decision was hoisted
        // ahead of the UFA build, the dump showed the pre-reversal (wildcard-source) automaton.
        let pg = build_props_pg();
        let dir = tempfile::tempdir().unwrap();
        let debug = DebugOptions {
            ufa_dir: Some(dir.path().to_path_buf()),
            ..Default::default()
        };
        let ast = parse_query("MATCH (y) (()-[x:P31]->())+ (z {P10: 'carol'}) RETURN y, z")
            .expect("parse");
        translate_gql_query(&pg, ast, &debug).expect("translate");

        let dot = std::fs::read_dir(dir.path())
            .unwrap()
            .filter_map(|e| e.ok())
            .map(|e| std::fs::read_to_string(e.path()).unwrap())
            .find(|s| s.contains("digraph UFA"))
            .expect("a UFA dot file was written");

        // The initial state is the target of `__start__ -> N;`; its outgoing transitions must
        // name the selective property, proving the reversed automaton is what got dumped.
        let init = dot
            .lines()
            .find_map(|l| {
                l.trim()
                    .strip_prefix("__start__ -> ")
                    .and_then(|r| r.strip_suffix(';'))
            })
            .expect("initial state edge");
        let mentions_carol = dot
            .lines()
            .filter(|l| l.trim_start().starts_with(&format!("{init} -> ")))
            .any(|l| l.contains("carol"));
        assert!(
            mentions_carol,
            "reversed initial state must test the selective property; dot:\n{dot}"
        );
    }

    #[test]
    fn zero_edge_star_reverses_to_selective_property_target() {
        let pg = build_props_pg();
        // The `*` makes the path zero-edge-capable. With an unrestricted source this used
        // to error ("cannot enumerate all nodes"); now the selective target `{P10: 'carol'}`
        // (Q3) drives a reversed, seeded build. The zero-edge match adds the self-pair
        // (Q3, Q3) on top of the +-path prefixes.
        let got = run_pairs(
            &pg,
            "MATCH (y) (()-[x:P31]->())* (z {P10: 'carol'}) RETURN y, z",
        );
        let (q1, q2, q3) = (q_id(&pg, 1), q_id(&pg, 2), q_id(&pg, 3));
        let mut expected = vec![(q1, q3), (q2, q3), (q3, q3)];
        expected.sort_unstable();
        assert_eq!(
            got, expected,
            "target-anchored *-path must add the zero-edge self-pair (Q3, Q3)"
        );
    }

    #[test]
    fn zero_edge_star_seeds_from_property_restricted_source() {
        let pg = build_props_pg();
        // Selective source `{P10: 'carol'}` (= Q3), unrestricted target: no reversal, but the
        // zero-edge `*` still needs a finite seed, taken from the source constraint. Forward
        // from Q3: the zero-edge self-pair (Q3, Q3) and the one P31 hop Q3→Q4.
        let got = run_pairs(
            &pg,
            "MATCH (y {P10: 'carol'}) (()-[x:P31]->())* (z) RETURN y, z",
        );
        let (q3, q4) = (q_id(&pg, 3), q_id(&pg, 4));
        let mut expected = vec![(q3, q3), (q3, q4)];
        expected.sort_unstable();
        assert_eq!(
            got, expected,
            "source-anchored zero-edge *-path must seed from Q3 and go forward"
        );
    }

    #[test]
    fn acyclic_edge_property_constraint_filters() {
        let pg = build_props_pg();
        // A single (Linear) constrained edge is spliced directly: only P99 = 500 edges.
        let got = run_pairs(&pg, "MATCH (a)-[x:P31 {P99: 500}]->(b) RETURN a, b");
        let (q1, q2, q3) = (q_id(&pg, 1), q_id(&pg, 2), q_id(&pg, 3));
        let mut expected = vec![(q1, q2), (q2, q3)];
        expected.sort_unstable();
        assert_eq!(got, expected, "acyclic {{P99: 500}} edge must be filtered");
    }

    #[test]
    fn acyclic_edge_where_filters() {
        let pg = build_props_pg();
        // An element-attached edge WHERE behaves like the inline `{P99: 500}` spec.
        let got = run_pairs(&pg, "MATCH (a)-[x:P31 WHERE x.P99 = 500]->(b) RETURN a, b");
        let (q1, q2, q3) = (q_id(&pg, 1), q_id(&pg, 2), q_id(&pg, 3));
        let mut expected = vec![(q1, q2), (q2, q3)];
        expected.sort_unstable();
        assert_eq!(
            got, expected,
            "edge WHERE x.P99 = 500 must filter like the inline spec"
        );
    }

    #[test]
    fn edge_where_ordered_comparison_filters() {
        let pg = build_props_pg();
        // An ordered comparison on an edge property (decoded via NodeToNumber):
        // P99 < 999 keeps the two 500-edges and drops the 999-edge.
        let got = run_pairs(&pg, "MATCH (a)-[x:P31 WHERE x.P99 < 999]->(b) RETURN a, b");
        let (q1, q2, q3) = (q_id(&pg, 1), q_id(&pg, 2), q_id(&pg, 3));
        let mut expected = vec![(q1, q2), (q2, q3)];
        expected.sort_unstable();
        assert_eq!(
            got, expected,
            "edge WHERE x.P99 < 999 must drop the 999-edge"
        );
    }

    #[test]
    fn edge_where_prunes_quantified_path_per_hop() {
        let pg = build_props_pg();
        // The case a top-level filter could not express: the WHERE is evaluated at
        // each hop of the +-quantified edge, so only prefixes whose *every* edge
        // has P99 = 500 survive (Q3→Q4 with P99 = 999 is excluded).
        let got = run_pairs(
            &pg,
            "MATCH (y) (()-[x:P31 WHERE x.P99 = 500]->())+ (z) RETURN y, z",
        );
        let (q1, q2, q3) = (q_id(&pg, 1), q_id(&pg, 2), q_id(&pg, 3));
        let mut expected = vec![(q1, q2), (q2, q3), (q1, q3)];
        expected.sort_unstable();
        assert_eq!(
            got, expected,
            "edge WHERE must gate each hop of the quantified path"
        );
    }

    #[test]
    fn adjacent_edge_specs_conjoin_acyclic() {
        let pg = build_props_pg();
        // Two adjacent edge patterns with no node between them mean the *same* edge must satisfy
        // both: `-[:P31]-> -[{P99:500}]->` ⇒ an edge that is P31 AND P99=500. The UFA merge
        // conjoins the label and the property into one constraint (their plans are joined).
        let got = run_pairs(&pg, "MATCH (a)-[:P31]->-[{P99: 500}]->(b) RETURN a, b");
        let (q1, q2, q3) = (q_id(&pg, 1), q_id(&pg, 2), q_id(&pg, 3));
        let mut expected = vec![(q1, q2), (q2, q3)];
        expected.sort_unstable();
        assert_eq!(
            got, expected,
            "adjacent label+property must conjoin to P31 ∧ P99=500"
        );
    }

    #[test]
    fn adjacent_edge_specs_conjoin_in_quantified_path() {
        let pg = build_props_pg();
        // The reported query shape: the conjoined edge (P31 ∧ P99=500) repeated. Q3→Q4 (P99=999)
        // is excluded. Also exercises cyclic-merge termination (idempotent conjunction).
        let got = run_pairs(
            &pg,
            "MATCH (y) (()-[:P31]->-[{P99: 500}]->())+ (z) RETURN y, z",
        );
        let (q1, q2, q3) = (q_id(&pg, 1), q_id(&pg, 2), q_id(&pg, 3));
        let mut expected = vec![(q1, q2), (q2, q3), (q1, q3)];
        expected.sort_unstable();
        assert_eq!(
            got, expected,
            "conjoined edge must gate the quantified path"
        );
    }

    #[test]
    fn conflicting_adjacent_edge_labels_match_nothing() {
        let pg = build_props_pg();
        // A concrete label conflict survives the constraint machinery: no edge is both P31 and P50.
        let got = run_pairs(&pg, "MATCH (a)-[:P31]->-[:P50 {P99: 500}]->(b) RETURN a, b");
        assert!(
            got.is_empty(),
            "an edge cannot carry two different concrete labels"
        );
    }

    #[test]
    fn reverse_edge_property_constraint_swaps_endpoints() {
        let pg = build_props_pg();
        // `<-` reverses traversal: the constraint's adjacency is keyed on the graph target, so
        // for each P99 = 500 edge b→a the result is (a, b) = (target, source).
        let got = run_pairs(&pg, "MATCH (a)<-[x:P31 {P99: 500}]-(b) RETURN a, b");
        let (q1, q2, q3) = (q_id(&pg, 1), q_id(&pg, 2), q_id(&pg, 3));
        let mut expected = vec![(q2, q1), (q3, q2)];
        expected.sort_unstable();
        assert_eq!(
            got, expected,
            "reverse constrained edge must swap endpoints"
        );
    }

    // ─────────────────────────────────────────────────────────────────────────
    // Path modes (Trail / Simple / Walk) end-to-end
    // ─────────────────────────────────────────────────────────────────────────

    /// Two **parallel** `P31` edges `Q1 ⇒ Q2` (distinct edge ids, same
    /// source/label/target). A `Trail` enumeration distinguishes them (two
    /// trails), while `Any` collapses them to one representative path.
    fn build_parallel_edge_pg() -> (tempfile::TempDir, Arc<PropertyGraph>) {
        use crate::storage::builder::PropertyGraphBuilder;
        use crate::storage::node::DataStore;
        let dir = tempfile::tempdir().unwrap();
        let par = ParallelPropertyGraphBuilder::new(dir.path());
        {
            let mut b = par.get_storage_builder();
            let label = b.store_data(DataValue::WikidataidQ(100));
            let p31 = b.store_data(DataValue::WikidataidP(31));
            let q1 = b.store_data(DataValue::WikidataidQ(1));
            let q2 = b.store_data(DataValue::WikidataidQ(2));
            b.insert_node_label(q1, label);
            b.insert_node_label(q2, label);
            // Two parallel edges Q1 -[P31]-> Q2.
            b.insert_edge(q1, p31, q2);
            b.insert_edge(q1, p31, q2);
        }
        (dir, Arc::new(par.finalize()))
    }

    /// Execute `q`, returning `Ok(row_count)` or the execution error (surfaced
    /// while polling the result stream). Uses a multi-thread runtime because a
    /// `PathScan` may materialise child plans via `block_in_place`.
    fn try_run_row_count(pg: &Arc<PropertyGraph>, q: &str) -> Result<usize, PathExtractorError> {
        use crate::storage::pg_engine::PgEngine;
        use crate::storage::query_engine::{Engine, QueryBackend};
        use futures::StreamExt;

        let session_state = PropertyGraph::create_session_state(pg.clone());
        let engine: PgEngine = Engine {
            backend: pg.clone(),
            session_state,
        };
        let rt = tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .build()
            .unwrap();
        rt.block_on(async {
            let (mut stream, _temp) = engine.execute(q).await?;
            let mut rows = 0usize;
            while let Some(batch) = stream.next().await {
                rows += batch?.num_rows();
            }
            Ok(rows)
        })
    }

    /// Comma-separated patterns that share no variable are a Cartesian product.
    /// They used to reach `join_using` with an empty key list, which the physical
    /// planner rejected with "filters should not be None here".
    #[test]
    fn variable_disjoint_patterns_cross_join_end_to_end() {
        let pg = build_test_pg();
        let one = try_run_row_count(&pg, "MATCH (a)-[e]->(b) RETURN a, b")
            .expect("a single pattern executes");
        assert!(one >= 2, "the fixture needs several edges to square");
        let product = try_run_row_count(&pg, "MATCH (a)-[e]->(b), (c)-[f]->(d) RETURN a, b, c, d")
            .expect("variable-disjoint patterns execute");
        assert_eq!(
            product,
            one * one,
            "disjoint patterns must produce their Cartesian product"
        );
    }

    /// A disjoint `OPTIONAL MATCH` that matches nothing must still NULL-extend its
    /// left rows — the case that stops the empty-key path from becoming a plain
    /// cross join, which would swallow them.
    #[test]
    fn variable_disjoint_optional_match_preserves_left_rows_end_to_end() {
        let pg = build_test_pg();
        let left = try_run_row_count(&pg, "MATCH (a)-[e]->(b) RETURN a, b")
            .expect("a single pattern executes");
        // `P9999` does not occur in the fixture, so the right side is empty.
        let rows = try_run_row_count(
            &pg,
            "MATCH (a)-[e]->(b) OPTIONAL MATCH (c)-[f:P9999]->(d) RETURN a, b, c, d",
        )
        .expect("disjoint OPTIONAL MATCH executes");
        assert_eq!(
            rows, left,
            "an unmatched disjoint OPTIONAL MATCH must preserve the left rows"
        );
    }

    #[test]
    fn trail_mode_enumerates_parallel_edges_end_to_end() {
        let (_dir, pg) = build_parallel_edge_pg();
        // The quantified group routes through PathScan under both modes, isolating
        // the mode's effect: TRAIL yields one row per distinct trail (both parallel
        // edges), while the default Any keeps one representative per pair.
        let group = "((x)-[e:P31]->(y))+";
        let trail = try_run_row_count(&pg, &format!("MATCH TRAIL (a) {group} (b) RETURN a, b"))
            .expect("TRAIL executes");
        let any = try_run_row_count(&pg, &format!("MATCH (a) {group} (b) RETURN a, b"))
            .expect("default executes");
        assert_eq!(
            trail, 2,
            "TRAIL must enumerate both parallel edges as distinct trails"
        );
        assert_eq!(any, 1, "Any must collapse the parallel edges to one path");
    }

    /// A directed single-label chain `Q1 →P31→ Q2 →P31→ Q3`.
    fn build_chain_pg() -> (tempfile::TempDir, Arc<PropertyGraph>) {
        use crate::storage::builder::PropertyGraphBuilder;
        use crate::storage::node::DataStore;
        let dir = tempfile::tempdir().unwrap();
        let par = ParallelPropertyGraphBuilder::new(dir.path());
        {
            let mut b = par.get_storage_builder();
            let p31 = b.store_data(DataValue::WikidataidP(31));
            let q1 = b.store_data(DataValue::WikidataidQ(1));
            let q2 = b.store_data(DataValue::WikidataidQ(2));
            let q3 = b.store_data(DataValue::WikidataidQ(3));
            b.insert_edge(q1, p31, q2);
            b.insert_edge(q2, p31, q3);
        }
        (dir, Arc::new(par.finalize()))
    }

    /// A directed *mixed-label* chain `Q1 →P31→ Q2 →P279→ Q3`, to exercise the reverse **wildcard**
    /// seeding path (`all_labels_rev`, the union over every label reversed) in `build_pmr`.
    fn build_mixed_label_chain_pg() -> (tempfile::TempDir, Arc<PropertyGraph>) {
        use crate::storage::builder::PropertyGraphBuilder;
        use crate::storage::node::DataStore;
        let dir = tempfile::tempdir().unwrap();
        let par = ParallelPropertyGraphBuilder::new(dir.path());
        {
            let mut b = par.get_storage_builder();
            let p31 = b.store_data(DataValue::WikidataidP(31));
            let p279 = b.store_data(DataValue::WikidataidP(279));
            let q1 = b.store_data(DataValue::WikidataidQ(1));
            let q2 = b.store_data(DataValue::WikidataidQ(2));
            let q3 = b.store_data(DataValue::WikidataidQ(3));
            b.insert_edge(q1, p31, q2);
            b.insert_edge(q2, p279, q3);
        }
        (dir, Arc::new(par.finalize()))
    }

    #[test]
    fn reverse_edge_quantified_path_swaps_endpoints_end_to_end() {
        // A reverse edge inside a `+` group routes through the PMR PathScan (cyclic). All existing
        // `<-[…]-` tests are acyclic single edges, so this covers the reverse traversal in the PMR.
        let (_dir, pg) = build_chain_pg();
        let (q1, q2, q3) = (q_id(&pg, 1), q_id(&pg, 2), q_id(&pg, 3));

        let fwd = run_pairs(&pg, "MATCH (a) ((x)-[r:P31]->(y))+ (b) RETURN a, b");
        let mut expected_fwd = vec![(q1, q2), (q2, q3), (q1, q3)];
        expected_fwd.sort_unstable();
        assert_eq!(fwd, expected_fwd, "forward P31 chain reachability");

        // The reverse `+` must yield exactly the forward pairs with endpoints swapped.
        let rev = run_pairs(&pg, "MATCH (a) ((x)<-[r:P31]-(y))+ (b) RETURN a, b");
        let mut expected_rev: Vec<(u64, u64)> = expected_fwd.iter().map(|&(s, t)| (t, s)).collect();
        expected_rev.sort_unstable();
        assert_eq!(
            rev, expected_rev,
            "reverse edge traverses the P31 chain backward"
        );
    }

    #[test]
    fn reverse_wildcard_quantified_path_end_to_end() {
        // Label-less edges in a `+` group are wildcard transitions; the reverse form exercises the
        // `all_labels_rev` seeding/traversal branch on a graph with more than one edge label.
        let (_dir, pg) = build_mixed_label_chain_pg();
        let (q1, q2, q3) = (q_id(&pg, 1), q_id(&pg, 2), q_id(&pg, 3));

        let fwd = run_pairs(&pg, "MATCH (a) ((x)-[r]->(y))+ (b) RETURN a, b");
        let mut expected_fwd = vec![(q1, q2), (q2, q3), (q1, q3)];
        expected_fwd.sort_unstable();
        assert_eq!(
            fwd, expected_fwd,
            "forward wildcard chain reachability (P31 then P279)"
        );

        let rev = run_pairs(&pg, "MATCH (a) ((x)<-[r]-(y))+ (b) RETURN a, b");
        let mut expected_rev: Vec<(u64, u64)> = expected_fwd.iter().map(|&(s, t)| (t, s)).collect();
        expected_rev.sort_unstable();
        assert_eq!(
            rev, expected_rev,
            "reverse wildcard traverses every label backward"
        );
    }

    /// `s→a→t` (length 2) plus a longer detour `s→c→d→t` (length 3), all `P31`. Acyclic, so `Walk`
    /// is finite: the `(s, t)` pair has two paths (lengths 2 and 3), every other pair exactly one.
    fn build_two_length_pg() -> (tempfile::TempDir, Arc<PropertyGraph>) {
        use crate::storage::builder::PropertyGraphBuilder;
        use crate::storage::node::DataStore;
        let dir = tempfile::tempdir().unwrap();
        let par = ParallelPropertyGraphBuilder::new(dir.path());
        {
            let mut b = par.get_storage_builder();
            let p31 = b.store_data(DataValue::WikidataidP(31));
            let s = b.store_data(DataValue::WikidataidQ(1));
            let a = b.store_data(DataValue::WikidataidQ(2));
            let t = b.store_data(DataValue::WikidataidQ(3));
            let c = b.store_data(DataValue::WikidataidQ(4));
            let d = b.store_data(DataValue::WikidataidQ(5));
            b.insert_edge(s, p31, a);
            b.insert_edge(a, p31, t);
            b.insert_edge(s, p31, c);
            b.insert_edge(c, p31, d);
            b.insert_edge(d, p31, t);
        }
        (dir, Arc::new(par.finalize()))
    }

    #[test]
    fn walk_mode_enumerates_all_paths_end_to_end() {
        let (_dir, pg) = build_two_length_pg();
        // Interior variable `x` is returned so both modes materialise one row per path.
        let group = "((x)-[e:P31]->(y))+";
        let walk = try_run_row_count(
            &pg,
            &format!("MATCH WALK (n1) {group} (n2) RETURN n1, n2, x"),
        )
        .expect("WALK executes");
        let shortest = try_run_row_count(
            &pg,
            &format!("MATCH ALL SHORTEST (n1) {group} (n2) RETURN n1, n2, x"),
        )
        .expect("ALL SHORTEST executes");
        // Only (s, t) differs: Walk keeps both its paths (lengths 2 and 3), Shortest only the
        // length-2 one — so Walk yields exactly one extra row.
        assert!(shortest >= 1, "the graph has reachable pairs");
        assert_eq!(
            walk,
            shortest + 1,
            "WALK enumerates the extra length-3 s→t path that SHORTEST drops"
        );
    }

    /// Diamond `s→a→t`, `s→b→t` (all `P31`): the `(s, t)` pair has two equal-length
    /// shortest paths; every other reachable pair has exactly one.
    fn build_diamond_pg() -> (tempfile::TempDir, Arc<PropertyGraph>) {
        use crate::storage::builder::PropertyGraphBuilder;
        use crate::storage::node::DataStore;
        let dir = tempfile::tempdir().unwrap();
        let par = ParallelPropertyGraphBuilder::new(dir.path());
        {
            let mut b = par.get_storage_builder();
            let p31 = b.store_data(DataValue::WikidataidP(31));
            let s = b.store_data(DataValue::WikidataidQ(1));
            let a = b.store_data(DataValue::WikidataidQ(2));
            let bn = b.store_data(DataValue::WikidataidQ(3));
            let t = b.store_data(DataValue::WikidataidQ(4));
            b.insert_edge(s, p31, a);
            b.insert_edge(s, p31, bn);
            b.insert_edge(a, p31, t);
            b.insert_edge(bn, p31, t);
        }
        (dir, Arc::new(par.finalize()))
    }

    #[test]
    fn shortest_mode_enumerates_all_shortest_end_to_end() {
        let (_dir, pg) = build_diamond_pg();
        // Interior variable `x` is returned so *both* modes materialise one row per path
        // (not the endpoint-only reachability fast path), isolating the mode's effect.
        let group = "((x)-[e:P31]->(y))+";
        let shortest = try_run_row_count(
            &pg,
            &format!("MATCH ALL SHORTEST (n1) {group} (n2) RETURN n1, n2, x"),
        )
        .expect("ALL SHORTEST executes");
        let any = try_run_row_count(&pg, &format!("MATCH (n1) {group} (n2) RETURN n1, n2, x"))
            .expect("default (Any) executes");
        // Every reachable pair has exactly one shortest path except (s, t), which has two.
        // So SHORTEST yields exactly one extra row over Any's one-representative-per-pair.
        assert!(any >= 1, "the diamond has reachable pairs");
        assert_eq!(
            shortest,
            any + 1,
            "SHORTEST enumerates both shortest s→t paths; Any collapses them to one"
        );
    }

    /// Acyclic graph separating Any/Shortest from the (acyclic-equal) Simple/Trail/Walk: two
    /// length-2 paths `s→a→t`, `s→p→t` plus a longer `s→c→d→t` (length 3), all `P31`. Acyclic ⇒
    /// Walk is finite and every path is both simple and a trail.
    fn build_cross_mode_acyclic_pg() -> (tempfile::TempDir, Arc<PropertyGraph>) {
        use crate::storage::builder::PropertyGraphBuilder;
        use crate::storage::node::DataStore;
        let dir = tempfile::tempdir().unwrap();
        let par = ParallelPropertyGraphBuilder::new(dir.path());
        {
            let mut b = par.get_storage_builder();
            let p31 = b.store_data(DataValue::WikidataidP(31));
            let s = b.store_data(DataValue::WikidataidQ(1));
            let a = b.store_data(DataValue::WikidataidQ(2));
            let t = b.store_data(DataValue::WikidataidQ(3));
            let p = b.store_data(DataValue::WikidataidQ(4));
            let c = b.store_data(DataValue::WikidataidQ(5));
            let d = b.store_data(DataValue::WikidataidQ(6));
            b.insert_edge(s, p31, a);
            b.insert_edge(a, p31, t);
            b.insert_edge(s, p31, p);
            b.insert_edge(p, p31, t);
            b.insert_edge(s, p31, c);
            b.insert_edge(c, p31, d);
            b.insert_edge(d, p31, t);
        }
        (dir, Arc::new(par.finalize()))
    }

    #[test]
    fn all_modes_row_counts_ordered_end_to_end() {
        let (_dir, pg) = build_cross_mode_acyclic_pg();
        // Interior variable `x` is returned so every mode materialises one row per path.
        let group = "((x)-[e:P31]->(y))+";
        let rows = |mode: &str| {
            try_run_row_count(
                &pg,
                &format!("MATCH {mode} (n1) {group} (n2) RETURN n1, n2, x"),
            )
            .unwrap_or_else(|e| panic!("mode {mode:?} executes: {e:?}"))
        };
        let any = rows("");
        let shortest = rows("ALL SHORTEST");
        let simple = rows("SIMPLE");
        let trail = rows("TRAIL");
        let walk = rows("WALK");

        // Any (one representative per pair) < Shortest (all shortest) < Simple; and on an acyclic
        // graph every path is a simple path, a trail and a walk, so those three coincide.
        assert!(any >= 1);
        assert!(
            any < shortest,
            "Any keeps one rep/pair; Shortest keeps all shortest ({any} vs {shortest})"
        );
        assert!(
            shortest < simple,
            "Shortest drops the longer s→t path Simple keeps ({shortest} vs {simple})"
        );
        assert_eq!(simple, trail, "acyclic: every path is a trail");
        assert_eq!(trail, walk, "acyclic: every path is a walk");
    }

    /// `run_single_column` with adjacent duplicates removed (already sorted).
    fn run_distinct(pg: &Arc<PropertyGraph>, q: &str) -> Vec<u64> {
        let mut v = run_single_column(pg, q);
        v.dedup();
        v
    }

    // Fixture edges: Q1 -P31-> Q5, Q2 -P31-> Q5, Q3 -P31-> Q6, Q3 -P279-> Q5.
    // So the P31 sources are {Q1, Q2, Q3} and only Q3 additionally has a P279 edge.

    #[test]
    fn correlated_exists_subquery_end_to_end() {
        let pg = build_test_pg();
        let p31 = run_distinct(&pg, "MATCH (a)-[:P31]->(c) RETURN a");
        let p279 = run_distinct(&pg, "MATCH (a)-[:P279]->(d) RETURN a");

        // EXISTS must correlate on `a`: keep only P31 sources that also have a
        // P279 edge (i.e. {Q3}), NOT every P31 source.
        let corr = run_distinct(
            &pg,
            "MATCH (a)-[:P31]->(c) WHERE EXISTS { (a)-[:P279]->(d) } RETURN a",
        );
        let expected: Vec<u64> = p31.iter().copied().filter(|a| p279.contains(a)).collect();
        assert_eq!(corr, expected, "correlated EXISTS = P31 ∩ has-P279");
        assert!(!corr.is_empty(), "Q3 has both P31 and P279");
        assert!(
            corr.len() < p31.len(),
            "correlation must drop P31 sources without a P279 edge: {corr:?} vs {p31:?}"
        );
    }

    #[test]
    fn correlated_not_exists_subquery_end_to_end() {
        let pg = build_test_pg();
        let p31 = run_distinct(&pg, "MATCH (a)-[:P31]->(c) RETURN a");
        let p279 = run_distinct(&pg, "MATCH (a)-[:P279]->(d) RETURN a");

        // NOT EXISTS is the complement within the P31 sources.
        let anti = run_distinct(
            &pg,
            "MATCH (a)-[:P31]->(c) WHERE NOT EXISTS { (a)-[:P279]->(d) } RETURN a",
        );
        let expected: Vec<u64> = p31.iter().copied().filter(|a| !p279.contains(a)).collect();
        assert_eq!(anti, expected, "NOT EXISTS = P31 minus has-P279");
        assert!(!anti.is_empty(), "Q1/Q2 have P31 but no P279");
    }

    #[test]
    fn in_and_not_in_subquery_end_to_end() {
        let pg = build_test_pg();
        let p31 = run_distinct(&pg, "MATCH (a)-[:P31]->(c) RETURN a");
        let p279 = run_distinct(&pg, "MATCH (a)-[:P279]->(d) RETURN a");

        // `a IN ( P279 sources )` keeps the P31 sources that are P279 sources.
        let in_res = run_distinct(
            &pg,
            "MATCH (a)-[:P31]->(c) WHERE a IN ( MATCH (x)-[:P279]->(t) RETURN x ) RETURN a",
        );
        let expected: Vec<u64> = p31.iter().copied().filter(|a| p279.contains(a)).collect();
        assert_eq!(in_res, expected, "IN keeps P31 ∩ P279-sources");

        // NOT IN is the complement.
        let not_in = run_distinct(
            &pg,
            "MATCH (a)-[:P31]->(c) WHERE a NOT IN ( MATCH (x)-[:P279]->(t) RETURN x ) RETURN a",
        );
        let expected_not: Vec<u64> = p31.iter().copied().filter(|a| !p279.contains(a)).collect();
        assert_eq!(not_in, expected_not, "NOT IN is the complement");
    }

    #[test]
    fn uncorrelated_exists_subquery_end_to_end() {
        let pg = build_test_pg();
        let p31 = run_distinct(&pg, "MATCH (a)-[:P31]->(c) RETURN a");

        // The subquery shares no variable with the outer scope, so it is a plain
        // existence test — some P279 edge exists, so every P31 source survives.
        let uncorr = run_distinct(
            &pg,
            "MATCH (a)-[:P31]->(c) WHERE EXISTS { (x)-[:P279]->(y) } RETURN a",
        );
        assert_eq!(uncorr, p31, "uncorrelated EXISTS keeps every outer row");
    }

    #[test]
    fn subquery_delimiters_are_interchangeable_end_to_end() {
        let pg = build_test_pg();
        // Braces and parens must produce identical results for both predicates.
        let exists_braces = run_distinct(
            &pg,
            "MATCH (a)-[:P31]->(c) WHERE EXISTS { (a)-[:P279]->(d) } RETURN a",
        );
        let exists_parens = run_distinct(
            &pg,
            "MATCH (a)-[:P31]->(c) WHERE EXISTS ( (a)-[:P279]->(d) ) RETURN a",
        );
        assert_eq!(exists_braces, exists_parens);

        let in_parens = run_distinct(
            &pg,
            "MATCH (a)-[:P31]->(c) WHERE a IN ( MATCH (x)-[:P279]->(t) RETURN x ) RETURN a",
        );
        let in_braces = run_distinct(
            &pg,
            "MATCH (a)-[:P31]->(c) WHERE a IN { MATCH (x)-[:P279]->(t) RETURN x } RETURN a",
        );
        assert_eq!(in_parens, in_braces);
    }

    #[test]
    fn in_subquery_multi_column_is_rejected() {
        use crate::storage::pg_engine::PgEngine;
        use crate::storage::query_engine::{Engine, QueryBackend};
        let pg = build_test_pg();
        let session_state = PropertyGraph::create_session_state(pg.clone());
        let engine: PgEngine = Engine {
            backend: pg.clone(),
            session_state,
        };
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let err = rt.block_on(async {
            engine
                .execute("MATCH (a)-[:P31]->(c) WHERE a IN ( MATCH (x)-[:P31]->(t) ) RETURN a")
                .await
                .err()
        });
        let msg = format!("{:?}", err.expect("multi-column IN subquery must error"));
        assert!(
            msg.contains("exactly one column"),
            "expected a single-column error, got: {msg}"
        );
    }

    /// A station-chain graph built directly from edges — crucially with **no
    /// `node_labels` rows**, mirroring a Wikidata import (whose only labels are
    /// "novalue" snaks): `Q100 -P197-> Q101 -P197-> Q102`, a distractor
    /// `Q100 -P197-> Q200` (no P31), and the class structure
    /// `Q101 -P31-> Q50 -P279-> Q55`, `Q102 -P31-> Q55`.
    fn build_station_chain_pg() -> (tempfile::TempDir, Arc<PropertyGraph>) {
        use crate::storage::builder::PropertyGraphBuilder;
        use crate::storage::node::{NodeType, from_wikidata_id};
        let dir = tempfile::tempdir().unwrap();
        let builder = ParallelPropertyGraphBuilder::new(dir.path());
        let p = |n: u64| from_wikidata_id(n, NodeType::WikidataidP);
        let q = |n: u64| from_wikidata_id(n, NodeType::WikidataidQ);
        {
            let mut b = builder.get_storage_builder();
            b.insert_edge(q(100), p(197), q(101));
            b.insert_edge(q(101), p(197), q(102));
            b.insert_edge(q(100), p(197), q(200));
            b.insert_edge(q(101), p(31), q(50));
            b.insert_edge(q(50), p(279), q(55));
            b.insert_edge(q(102), p(31), q(55));
        }
        (dir, Arc::new(builder.finalize()))
    }

    /// The user-reported query shape: a starred hop whose interior node carries a
    /// correlated `EXISTS` path predicate.
    const STATION_CHAIN_QUERY: &str = "MATCH (:Q100) ( () -[:P197]-> \
        (p WHERE EXISTS { (p)-[:P31]->(()-[:P279]->())* (:Q55) } ) )* (x) RETURN x";

    /// Regression: an `EXISTS` node predicate inside a quantified path must accept
    /// interior nodes on a graph without `node_labels` rows. The constraint set is
    /// now derived from the subquery itself; previously it was semi-joined against
    /// a `Distinct(node_labels)` "universe" that is empty here, so only the
    /// zero-repetition row survived.
    #[test]
    fn exists_in_quantified_path_matches_chain_end_to_end() {
        use crate::storage::node::{NodeType, from_wikidata_id};
        use crate::storage::pg_engine::PgEngine;
        use crate::storage::query_engine::{Engine, QueryBackend};
        use arrow::array::UInt64Array;
        use futures::StreamExt;

        let (_dir, pg) = build_station_chain_pg();
        let session_state = PropertyGraph::create_session_state(pg.clone());
        let engine: PgEngine = Engine {
            backend: pg,
            session_state,
        };
        // Multi-thread runtime: constraint materialisation uses `block_in_place`.
        let rt = tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .build()
            .unwrap();

        let mut xs: Vec<u64> = rt.block_on(async {
            let (mut stream, _temp) = engine.execute(STATION_CHAIN_QUERY).await.expect("execute");
            let mut out = Vec::new();
            while let Some(batch) = stream.next().await {
                let batch = batch.expect("batch");
                let col = batch
                    .column(0)
                    .as_any()
                    .downcast_ref::<UInt64Array>()
                    .expect("u64 column");
                for i in 0..col.len() {
                    out.push(col.value(i));
                }
            }
            out
        });
        xs.sort_unstable();
        xs.dedup();

        let q = |n: u64| from_wikidata_id(n, NodeType::WikidataidQ).id;
        assert_eq!(
            xs,
            vec![q(100), q(101), q(102)],
            "zero, one, and two repetitions must match; the EXISTS-failing Q200 must not",
        );
    }

    /// `ufa_dir` must dump the UFA of every path pattern, including one inside an
    /// `EXISTS` subquery — previously the subquery was translated with default
    /// `DebugOptions`, silently skipping its dump.
    #[test]
    fn ufa_dir_dumps_subquery_ufas() {
        let (_dir, pg) = build_station_chain_pg();
        let dump_dir = tempfile::tempdir().unwrap();
        let debug = DebugOptions {
            ufa_dir: Some(dump_dir.path().to_path_buf()),
            ..DebugOptions::default()
        };
        let ast = parse_query(STATION_CHAIN_QUERY).expect("parse");
        translate_gql_query(&pg, ast, &debug).expect("translate");

        let dots = std::fs::read_dir(dump_dir.path())
            .unwrap()
            .filter(|e| {
                e.as_ref()
                    .unwrap()
                    .path()
                    .extension()
                    .and_then(|x| x.to_str())
                    == Some("dot")
            })
            .count();
        assert_eq!(
            dots, 2,
            "both the outer path UFA and the EXISTS subquery UFA must be dumped",
        );
    }
}
