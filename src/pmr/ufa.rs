//! Unambiguous Finite Automaton (UFA) construction from Regular Path Query (RPQ) expressions.
//!
//! A [`UFA`] is an NFA in which every input word has *at most one* accepting run.  This
//! property is required by the PMR construction so that each `(source, target)` pair is
//! counted exactly once.
//!
//! Construction starts with [`UFA::from_gql_path`], which recursively builds an NFA from a
//! GQL path pattern and then calls [`UFA::construct_trim_ufa`], which finishes
//! by minimising the automaton ([`UFA::minimize`]). Minimisation determinises (so the result is
//! unambiguous — every DEA is a UFA) and trims in one step, and is always applied as the very last
//! build step.

use std::collections::{HashMap, HashSet};
use std::fmt::Write;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};

use super::{
    GraphDB, GraphNode, UFANodeID, VarKind, VariableRegistry, constraint_id, constraint_sentinel,
    is_constraint, is_wildcard, wildcard_label,
};
use crate::error::PathExtractorError;
use std::cell::RefCell;

use crate::gql::ast::{
    EdgePattern, ElementPattern, ElementPatternFiller, ElementPatternPredicate, Expression,
    ExpressionTerm, FullEdgePattern, GraphPatternQuantifier, Ident, IsLabelExpression,
    LabelAlternative, LabelAtom, LabelInclusion, PathFactor, PathPatternExpression, PathPrimary,
    PostfixOp, PropertyKeyValuePair,
};
use crate::storage::data_types::DataValue;
use crate::storage::node::{HexNodeConverter, NodeConverter};

/// Process-wide monotonic counter used to name UFA dump files.
static UFA_DUMP_COUNTER: AtomicUsize = AtomicUsize::new(0);

/// Write `ufa` to `dir` as a Graphviz DOT file if `dir` is `Some`; no-op
/// otherwise. File names follow `ufa_NNNN.dot` with a process-wide monotonic
/// counter so that the order of dumps within a session is preserved.
///
/// Used by the GQL translator to expose the UFAs that arise during query
/// processing when the user enables `:ufa-dir <path>` in the TUI.
pub(crate) fn maybe_dump_ufa<C: NodeConverter>(
    ufa: &UFA,
    dir: Option<&Path>,
    converter: &C,
    reg: Option<&VariableRegistry>,
) {
    let Some(dir) = dir else { return };
    let idx = UFA_DUMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let path = dir.join(format!("ufa_{idx:04}.dot"));
    match std::fs::write(&path, ufa.to_dot_with_labels(converter, reg)) {
        Ok(()) => println!("Wrote UFA to {}", path.display()),
        Err(e) => eprintln!("Failed to write UFA to {}: {e}", path.display()),
    }
}

/// Whether a UFA transition matches a graph **node** or a graph **edge**.
///
/// A GQL path alternates node, edge, node, …; the kind is part of the transition symbol so the
/// alternation merge, determinisation and minimisation all keep node- and edge-matches distinct.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) enum TransitionKind {
    /// Matches a graph node (stays at the same graph node when consumed by the PMR).
    Node,
    /// Matches a graph edge (advances to a neighbour when consumed by the PMR).
    Edge,
}

/// The inline property specification of a path element (`-[x {amount: 500}]->`,
/// `(n :Label {amount: 500})`), interned in the [`UFA`]'s constraint registry.
///
/// A constrained transition drops its real graph label in favour of a
/// [`constraint_sentinel`] that indexes this
/// registry. The spec holds the resolved label node plus the `{key: value}`
/// pairs so the translator can build a DataFusion plan computing exactly the
/// qualifying edges/nodes (label ∧ property). Direction is part of the spec, so a
/// forward and a reverse edge over the same spec get **distinct** ids and the
/// traversal never re-tests direction.
///
/// When two consecutive same-kind transitions merge (an element that must satisfy
/// *both*, e.g. `(:A)(:B)` or `-[:P31]-> -[{amount: 500}]->`), their specs are
/// conjoined into a fresh spec — the union of labels and of pairs — so the merged
/// plan is the join of the two ([`combine_labels`]). `PartialEq` (with labels and
/// pairs treated as sets) makes that conjunction idempotent, which keeps cyclic
/// merges terminating.
#[derive(Clone, Debug)]
pub(crate) struct ConstraintSpec {
    /// Whether the constrained element is a node or an edge.
    pub kind: TransitionKind,
    /// Traversal direction (relevant only for edges; [`EdgeDir::Forward`] for nodes).
    pub direction: EdgeDir,
    /// Resolved labels the element must carry — a conjunction (reverse-bit-free,
    /// deduplicated). Empty for a label-less element / wildcard. On a node, each
    /// label is realized as a scan (real label) or an identity equality
    /// (`Q`/`P`-typed) and the results intersected. Edges carry at most one label
    /// (two distinct edge labels remain a merge contradiction).
    pub labels: Vec<GraphNode>,
    /// The `{ key: value }` pairs (a conjunction, deduplicated), carried from the AST.
    pub pairs: Vec<PropertyKeyValuePair>,
    /// Inline `WHERE <expr>` predicates on the element (a conjunction, deduplicated).
    /// Each references only the element's own variable; carried from the AST.
    pub wheres: Vec<ElementWhere>,
}

/// One inline `WHERE` predicate attached to an element pattern.
///
/// `var` is the element's own variable name; the predicate references only that
/// variable (and its properties), so the constraint plan binds the element column
/// under `var` before evaluating `expr`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ElementWhere {
    /// The element's own variable name the predicate is scoped to.
    pub var: Ident,
    /// The boolean predicate expression.
    pub expr: Expression,
}

impl PartialEq for ConstraintSpec {
    /// Two specs are equal when they impose the same constraint: same kind,
    /// direction, **set** of labels, **set** of pairs and **set** of WHERE
    /// predicates (order-insensitive). Used to canonicalise merged constraints so
    /// idempotent conjunction terminates.
    fn eq(&self, other: &Self) -> bool {
        self.kind == other.kind
            && self.direction == other.direction
            && self.labels.len() == other.labels.len()
            && self.labels.iter().all(|l| other.labels.contains(l))
            && self.pairs.len() == other.pairs.len()
            && self.pairs.iter().all(|p| other.pairs.contains(p))
            && self.wheres.len() == other.wheres.len()
            && self.wheres.iter().all(|w| other.wheres.contains(w))
    }
}

/// The input symbol on a UFA transition: a matched graph **label**, the set of query **variables**
/// bound when the transition is traversed, and whether it matches a node or an edge (**kind**).
///
/// A `UFAEdge` is the *key* of a state's adjacency map (`HashMap<UFAEdge, HashSet<UFANodeID>>`),
/// i.e. the symbol the transition function δ maps to a set of target states. The endpoints of an
/// edge come from the owning [`UFANode`] and the target-id set, not from this type.
///
/// Because `var_set` and `kind` are part of the symbol, the Brzozowski minimisation treats two
/// otherwise identical edges with different variable sets or kinds as distinct alphabet symbols and
/// never merges them.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) struct UFAEdge {
    /// The matched graph label — a concrete predicate or a wildcard.
    label: GraphNode,
    /// Bitmask of bound query variables (low 32 bits: list variables, high 32 bits: node
    /// variables). `0` when no variable is bound on this transition.
    var_set: u64,
    /// Whether this transition matches a graph node or a graph edge.
    kind: TransitionKind,
}

impl UFAEdge {
    /// A plain label-only edge of the given `kind` that binds no variables.
    fn new(label: GraphNode, kind: TransitionKind) -> Self {
        UFAEdge {
            label,
            var_set: 0,
            kind,
        }
    }

    /// Returns this edge with the label's direction reversed; var_set and kind are unchanged.
    fn reverse(self) -> Self {
        UFAEdge {
            label: self.label.reverse(),
            ..self
        }
    }

    /// Returns this edge with `mask` OR-ed into its variable set; label and kind are unchanged.
    fn or_var_set(self, mask: u64) -> Self {
        UFAEdge {
            var_set: self.var_set | mask,
            ..self
        }
    }

    /// Returns the matched graph label of this edge.
    pub(crate) fn label(&self) -> GraphNode {
        self.label
    }

    /// Returns the bitmask of query variables bound when this transition is traversed.
    pub(crate) fn var_set(&self) -> u64 {
        self.var_set
    }

    /// Returns whether this transition matches a graph node or edge.
    pub(crate) fn kind(&self) -> TransitionKind {
        self.kind
    }
}

/// One step along a path through the UFA: a matched label, the variables bound
/// when it is traversed, and whether it matches a graph node or a graph edge.
#[derive(Clone, Copy, Debug)]
pub(crate) struct UfaStep {
    /// Matched graph label — a concrete predicate / identity, or a wildcard.
    pub(crate) label: GraphNode,
    /// Bitmask of query variables bound on this step (see [`VariableRegistry`]).
    pub(crate) var_set: u64,
    /// Whether this step matches a graph node or a graph edge.
    pub(crate) kind: TransitionKind,
}

/// A single start→accept path through an acyclic UFA: an ordered, strictly
/// alternating sequence of node/edge steps that always begins and ends on a node
/// step (guaranteed by [`wrap_with_wildcard_nodes`] + [`merge_alternate`]).
#[derive(Clone, Debug)]
pub(crate) struct UfaLinearPath {
    /// The steps in path order (`Node, Edge, Node, …`).
    pub(crate) steps: Vec<UfaStep>,
}

/// Structural classification of a minimized UFA, used to pick a lowering
/// strategy (join chain, union of chains, or PMR `PathScan`).
pub(crate) enum UfaShape {
    /// Exactly one start→accept path.
    Linear(UfaLinearPath),
    /// A small bounded number (`>1`) of acyclic start→accept paths.
    Branching(Vec<UfaLinearPath>),
    /// Cyclic (`*`/`+`), non-deterministic, empty, or over the path cap.
    Cyclic,
}

/// DFS coloring used by [`UFA::has_cycle`].
#[derive(Clone, Copy, PartialEq, Eq)]
enum CycleColor {
    /// On the current DFS recursion stack.
    Grey,
    /// Fully explored.
    Black,
}

/// Threaded context for GQL-path → NFA construction: the per-CRPQ [`VariableRegistry`] used to look
/// up each variable's `var_set` bit, plus the shared constraint registry that collects inline
/// property specs.
struct GqlBuildCtx<'a> {
    /// Per-CRPQ registry mapping variable names to their `var_set` bit-masks.
    reg: &'a VariableRegistry,
    /// Shared, append-only registry of interned [`ConstraintSpec`]s. Ids are global across the whole
    /// path (indices into this vec), so they stay valid through sub-automaton merges and
    /// minimisation without renumbering. Moved into the final [`UFA`] at the end of construction.
    constraints: &'a RefCell<Vec<ConstraintSpec>>,
}

impl GqlBuildCtx<'_> {
    /// Interns a [`ConstraintSpec`] and returns its `constraint_id`.
    fn intern_constraint(&self, spec: ConstraintSpec) -> u32 {
        intern_constraint(self.constraints, spec)
    }

    /// Resolves the `var_set` bit-mask of the registered variable `name`. Errors if it was not
    /// registered by the caller's pre-pass (a bug).
    fn var_mask_of(&self, name: &str) -> Result<u64, PathExtractorError> {
        self.reg.mask_of(name).ok_or_else(|| {
            PathExtractorError::InternalError(format!(
                "query variable `{name}` was not registered before UFA construction"
            ))
        })
    }

    /// Resolves the `var_set` bit-mask bound by `variable`, or `0` when there is no variable.
    fn var_mask(&self, variable: &Option<crate::gql::ast::Ident>) -> Result<u64, PathExtractorError> {
        match variable {
            Some(id) => self.var_mask_of(&id.0),
            None => Ok(0),
        }
    }
}

/// A single state in a [`UFA`].
#[derive(Clone)]
struct UFANode {
    /// The numeric identifier of this state within its containing [`UFA`].
    id: UFANodeID,

    /// Incoming transitions: maps each edge to the set of predecessor state IDs.
    in_trans: HashMap<UFAEdge, HashSet<UFANodeID>>,
    /// Outgoing transitions: maps each edge to the set of successor state IDs.
    out_trans: HashMap<UFAEdge, HashSet<UFANodeID>>,
}

impl UFANode {
    /// Creates a new isolated state with the given `id` and no transitions.
    fn new(id: UFANodeID) -> Self {
        UFANode {
            id,
            in_trans: HashMap::new(),
            out_trans: HashMap::new(),
        }
    }

    /// Returns the map of incoming transitions (edge → set of predecessor IDs).
    fn get_in_trans(&self) -> &HashMap<UFAEdge, HashSet<UFANodeID>> {
        &self.in_trans
    }

    /// Returns the map of outgoing transitions (edge → set of successor IDs).
    fn get_out_trans(&self) -> &HashMap<UFAEdge, HashSet<UFANodeID>> {
        &self.out_trans
    }

    /// Removes the single incoming edge `src --edge-->` this node.
    fn del_in_trans(&mut self, edge: &UFAEdge, src: &UFANodeID) {
        if let Some(src_nodes) = self.in_trans.get_mut(edge) {
            src_nodes.remove(src);
            if src_nodes.is_empty() {
                self.in_trans.remove(edge);
            }
        }
    }

    /// Removes the single outgoing edge `this --edge--> tgt`.
    fn del_out_trans(&mut self, edge: &UFAEdge, tgt: &UFANodeID) {
        if let Some(tgt_nodes) = self.out_trans.get_mut(edge) {
            tgt_nodes.remove(tgt);
            if tgt_nodes.is_empty() {
                self.out_trans.remove(edge);
            }
        }
    }

    /// Shifts all state IDs in this node's transition maps upward by `incr`.
    ///
    /// Used when merging two UFAs to avoid ID collisions: the nodes of the second UFA are
    /// renumbered by adding the first UFA's `next_node_id` as an offset.
    fn incr_by(&mut self, incr: UFANodeID) {
        self.id += incr;

        self.in_trans.iter_mut().for_each(|(_, src_node_ids)| {
            *src_node_ids = src_node_ids
                .iter()
                .map(|src_node_id| src_node_id + incr)
                .collect();
        });

        self.out_trans.iter_mut().for_each(|(_, tgt_node_ids)| {
            *tgt_node_ids = tgt_node_ids
                .iter()
                .map(|tgt_node_id| tgt_node_id + incr)
                .collect();
        });
    }
}

/// An Unambiguous Finite Automaton over [`GraphNode`] labels.
///
/// Every word (sequence of edge labels) has at most one accepting run in a UFA.  Construction
/// finishes with Brzozowski minimisation ([`UFA::minimize`]), which yields a minimal DEA — and a
/// DEA is trivially unambiguous — so the guarantee holds by construction.
#[derive(Clone)]
pub struct UFA {
    /// All states, keyed by their [`UFANodeID`].
    nodes: HashMap<UFANodeID, UFANode>,

    // TODO: Refactor UFA to only have one initial state
    /// The set of initial (start) states.
    initial_nodes: HashSet<UFANodeID>,
    /// The set of accepting (final) states.
    accepting_nodes: HashSet<UFANodeID>,

    /// Counter used to assign fresh, unique state IDs.
    next_node_id: UFANodeID,

    /// Property-constraint specs, indexed by the `constraint_id` encoded in a
    /// [`constraint_sentinel`] transition label.
    /// Populated only on the final automaton built by
    /// [`from_gql_path_with_vars`](Self::from_gql_path_with_vars); empty for RPQ /
    /// intermediate automata (which never emit sentinels).
    constraints: Vec<ConstraintSpec>,
}

impl UFA {
    /// Creates an empty UFA with no states.
    fn new() -> Self {
        UFA {
            nodes: HashMap::new(),
            initial_nodes: HashSet::new(),
            accepting_nodes: HashSet::new(),
            next_node_id: 0,
            constraints: Vec::new(),
        }
    }

    /// The interned property-constraint specs, indexed by `constraint_id`.
    pub(crate) fn constraints(&self) -> &[ConstraintSpec] {
        &self.constraints
    }

    /// Adds a new state to the UFA and returns its freshly assigned ID.
    fn add_node(&mut self) -> UFANodeID {
        let node_id = self.next_node_id;
        self.nodes.insert(node_id, UFANode::new(node_id));
        self.next_node_id += 1;
        node_id
    }

    /// Returns a reference to the state with the given `node_id`.
    ///
    /// Assumes that the state exists.
    fn get_node(&self, node_id: UFANodeID) -> &UFANode {
        self.nodes.get(&node_id).unwrap()
    }

    /// Removes the state with `node_id` from the UFA, also removing all incident transitions.
    fn del_node(&mut self, node_id: &UFANodeID) {
        // Remove state from UFA
        let node = self.nodes.remove(node_id).unwrap();
        self.initial_nodes.remove(node_id);
        self.accepting_nodes.remove(node_id);

        // Remove all links for incoming edges
        node.get_in_trans().iter().for_each(|(edge, src_node_ids)| {
            src_node_ids.iter().for_each(|src_node_id| {
                let src_node = self.nodes.get_mut(src_node_id).unwrap();
                src_node.del_out_trans(edge, node_id);
            });
        });

        node.get_out_trans()
            .iter()
            .for_each(|(edge, tgt_node_ids)| {
                tgt_node_ids.iter().for_each(|tgt_node_id| {
                    let tgt_node = self.nodes.get_mut(tgt_node_id).unwrap();
                    tgt_node.del_in_trans(edge, node_id);
                });
            });
    }

    /// Adds the transition `src_id --edge--> tgt_id`, updating both endpoints.
    fn add_trans(&mut self, src_id: UFANodeID, edge: UFAEdge, tgt_id: UFANodeID) {
        self.nodes
            .get_mut(&src_id)
            .unwrap()
            .out_trans
            .entry(edge)
            .or_default()
            .insert(tgt_id);
        self.nodes
            .get_mut(&tgt_id)
            .unwrap()
            .in_trans
            .entry(edge)
            .or_default()
            .insert(src_id);
    }

    /// Returns the number of states in this UFA.
    pub fn num_states(&self) -> usize {
        self.nodes.len()
    }

    /// Returns the set of initial states.
    pub fn initial_nodes(&self) -> &HashSet<UFANodeID> {
        &self.initial_nodes
    }

    /// Returns the set of accepting states.
    pub fn accepting_nodes(&self) -> &HashSet<UFANodeID> {
        &self.accepting_nodes
    }

    /// Returns `true` if the UFA accepts the empty word (i.e. some initial state is also accepting).
    pub fn is_reflexive(&self) -> bool {
        if let Some(initial) = self.initial_nodes.iter().next() {
            self.accepting_nodes.contains(initial)
        } else {
            false
        }
    }

    /// Returns `true` if the automaton accepts a **zero-edge path** — an accepting state reachable
    /// from an initial state using only node-kind transitions (no edge traversal). Such a path
    /// matches a single graph node (`source == target`).
    ///
    /// With an unrestricted (`All`) initial node set this would require materialising *every* graph
    /// node, which the PMR build deliberately avoids; the caller rejects that combination. This
    /// replaces the old `is_reflexive`-based precondition in the alternating node/edge model (where
    /// the wrap makes the initial state never accepting, so `is_reflexive` is always `false`).
    pub fn accepts_zero_edge_path(&self) -> bool {
        let mut stack: Vec<UFANodeID> = self.initial_nodes.iter().copied().collect();
        let mut seen: HashSet<UFANodeID> = self.initial_nodes.clone();
        while let Some(q) = stack.pop() {
            if self.accepting_nodes.contains(&q) {
                return true;
            }
            for (edge, tgts) in self.get_node(q).get_out_trans() {
                if edge.kind() == TransitionKind::Node {
                    for &t in tgts {
                        if seen.insert(t) {
                            stack.push(t);
                        }
                    }
                }
            }
        }
        false
    }

    /// Removes the empty word ε from the language accepted by this automaton, leaving
    /// every non-empty word unchanged.
    ///
    /// ε is in the language exactly when an initial state is also accepting (see
    /// [`UFA::is_reflexive`]). For each such initial state two cases arise:
    ///
    /// * **No incoming transitions** (the common case for freshly built, non-minimised
    ///   automata): a run of a non-empty word can never end on the initial state, so simply
    ///   dropping it from the accepting set removes exactly ε. O(1), no extra states.
    ///
    /// * **Has incoming transitions** (e.g. the self-loop of a minimised `a*`): the initial
    ///   state is re-entered by non-empty words, so the simple removal would also reject those.
    ///   Instead split off a fresh, non-accepting initial state `new_init` that mirrors the old
    ///   initial state's outgoing transitions; the old state stays accepting and keeps its
    ///   incoming edges. ε is rejected (the new initial state is not accepting) while every
    ///   non-empty word keeps its run. Costs a single extra state — no blow-up — and preserves
    ///   determinism and the single-initial-state invariant.
    pub fn disable_empty_word(&mut self) {
        let accepting_initials = self
            .initial_nodes
            .iter()
            .copied()
            .filter(|initial| self.accepting_nodes.contains(initial))
            .collect::<Vec<_>>();

        for initial in accepting_initials {
            if self.get_node(initial).get_in_trans().is_empty() {
                // Fast path: the initial state is never re-entered, so dropping it from the
                // accepting set removes exactly ε.
                self.accepting_nodes.remove(&initial);
            } else {
                // The initial state has incoming edges; split off a fresh, non-accepting start
                // state that copies its outgoing transitions.
                let new_init = self.add_node();
                self.merge_out_trans(initial, new_init);
                self.initial_nodes.remove(&initial);
                self.initial_nodes.insert(new_init);
            }
        }
    }

    /// Returns all outgoing transitions of `src_node` as a map from edge to target-state set.
    pub(crate) fn get_out_transitions(
        &self,
        src_node: UFANodeID,
    ) -> &HashMap<UFAEdge, HashSet<UFANodeID>> {
        self.get_node(src_node).get_out_trans()
    }

    /// Returns all incoming transitions of `tgt_node` as a map from edge to source-state set.
    pub(crate) fn get_in_transitions(
        &self,
        tgt_node: UFANodeID,
    ) -> &HashMap<UFAEdge, HashSet<UFANodeID>> {
        self.get_node(tgt_node).get_in_trans()
    }

    /// Returns the set of states reachable from `src_node_id` via `edge`, or `None` if there
    /// are no such transitions.
    pub(crate) fn get_out_transitions_by_label(
        &self,
        src_node_id: UFANodeID,
        edge: UFAEdge,
    ) -> Option<&HashSet<UFANodeID>> {
        let src_node = self.get_node(src_node_id);
        src_node.get_out_trans().get(&edge)
    }

    /// Returns the set of states that can reach `tgt_node_id` via `edge`, or `None` if there
    /// are no such transitions.
    pub(crate) fn get_in_transitions_by_label(
        &self,
        tgt_node_id: UFANodeID,
        edge: UFAEdge,
    ) -> Option<&HashSet<UFANodeID>> {
        let tgt_node = self.get_node(tgt_node_id);
        tgt_node.get_in_trans().get(&edge)
    }

    /// Returns `true` if `node_id` is an initial state.
    pub fn is_initial_node(&self, node_id: UFANodeID) -> bool {
        self.initial_nodes.contains(&node_id)
    }

    /// Returns `true` if `node_id` is an accepting state.
    pub fn is_accepting_node(&self, node_id: UFANodeID) -> bool {
        self.accepting_nodes.contains(&node_id)
    }

    /// Classify this minimized UFA for lowering to a DataFusion plan.
    ///
    /// Returns [`UfaShape::Linear`] when the automaton accepts exactly one
    /// start→accept path, [`UfaShape::Branching`] for a small bounded number
    /// (`2..=max_paths`) of acyclic paths, and [`UfaShape::Cyclic`] when it has a
    /// cycle (Kleene `*`/`+`), is non-deterministic, accepts nothing, or has more
    /// than `max_paths` paths — in all of which cases the caller should fall back
    /// to the PMR `PathScan`.
    ///
    /// Because [`from_gql_path_with_vars`](UFA::from_gql_path_with_vars) returns a
    /// minimal DFA with strict node/edge alternation, each enumerated path is an
    /// alternating `Node, Edge, Node, …` sequence that always starts and ends on a
    /// node step.
    pub(crate) fn analyze(&self, max_paths: usize) -> UfaShape {
        if self.initial_nodes.len() != 1 || !self.is_dfa() {
            return UfaShape::Cyclic;
        }
        let init = *self.initial_nodes.iter().next().unwrap();
        if self.has_cycle(init, &mut HashMap::new()) {
            return UfaShape::Cyclic;
        }
        let mut paths: Vec<UfaLinearPath> = Vec::new();
        let mut current: Vec<UfaStep> = Vec::new();
        if !self.enumerate_paths(init, &mut current, &mut paths, max_paths) {
            return UfaShape::Cyclic;
        }
        match paths.len() {
            0 => UfaShape::Cyclic,
            1 => UfaShape::Linear(paths.pop().unwrap()),
            _ => UfaShape::Branching(paths),
        }
    }

    /// DFS back-edge detection: `true` if any state is reachable from itself.
    /// `colors` maps a state to grey (on the current DFS stack) or black (done).
    fn has_cycle(&self, q: UFANodeID, colors: &mut HashMap<UFANodeID, CycleColor>) -> bool {
        colors.insert(q, CycleColor::Grey);
        for tgts in self.get_node(q).get_out_trans().values() {
            for &t in tgts {
                match colors.get(&t) {
                    Some(CycleColor::Grey) => return true,
                    Some(CycleColor::Black) => {}
                    None => {
                        if self.has_cycle(t, colors) {
                            return true;
                        }
                    }
                }
            }
        }
        colors.insert(q, CycleColor::Black);
        false
    }

    /// Enumerate every start→accept path from `q`, appending each as a
    /// [`UfaLinearPath`] to `out`.  Returns `false` (abort) once `out` would
    /// exceed `max_paths`.  Assumes the automaton is acyclic.
    fn enumerate_paths(
        &self,
        q: UFANodeID,
        current: &mut Vec<UfaStep>,
        out: &mut Vec<UfaLinearPath>,
        max_paths: usize,
    ) -> bool {
        if self.accepting_nodes.contains(&q) {
            out.push(UfaLinearPath {
                steps: current.clone(),
            });
            if out.len() > max_paths {
                return false;
            }
        }
        // Deterministic ordering so generated plans (and tests) are stable.
        let mut steps: Vec<(UFAEdge, UFANodeID)> = Vec::new();
        for (edge, tgts) in self.get_node(q).get_out_trans() {
            for &t in tgts {
                steps.push((*edge, t));
            }
        }
        steps.sort_by_key(|(e, t)| (e.label().id, e.var_set(), e.kind() as u8, *t));
        for (edge, t) in steps {
            current.push(UfaStep {
                label: edge.label(),
                var_set: edge.var_set(),
                kind: edge.kind(),
            });
            let ok = self.enumerate_paths(t, current, out, max_paths);
            current.pop();
            if !ok {
                return false;
            }
        }
        true
    }

    /// Returns `true` if this automaton is deterministic (a DEA).
    ///
    /// An automaton is deterministic when it has exactly one initial state and, for every state
    /// and every label, at most one outgoing transition on that label.  Determinism is strictly
    /// stronger than the unambiguity (UFA) property: every DEA is a UFA, but not the other way
    /// around.  This is a purely structural test.
    pub(crate) fn is_dfa(&self) -> bool {
        self.initial_nodes.len() == 1
            && self.nodes.values().all(|node| {
                node.get_out_trans()
                    .values()
                    .all(|tgt_set| tgt_set.len() <= 1)
            })
    }

    /// Determinises this NFA using the classical subset construction.
    ///
    /// Each DFA state represents a sorted set of NFA states.  An initial DFA state is created
    /// from all NFA initial states; its successors are explored in BFS order.  A DFA state is
    /// accepting if any member NFA state is accepting.
    fn construct_dfa(&self) -> Self {
        let mut dfa = Self::new();
        let mut dfa_states = HashMap::new();

        let mut ws = Vec::new();

        // Add initial state to DFA and working set
        let mut dfa_initial_vec = self.initial_nodes.iter().cloned().collect::<Vec<_>>();
        dfa_initial_vec.sort();

        let dfa_initial_id = dfa.add_node();

        dfa.initial_nodes.insert(dfa_initial_id);
        dfa_initial_vec
            .iter()
            .any(|&node_id| self.is_accepting_node(node_id))
            .then(|| dfa.accepting_nodes.insert(dfa_initial_id));

        dfa_states.insert(dfa_initial_vec.clone(), dfa_initial_id);
        ws.push(dfa_initial_vec);

        // While there are states in the working set
        while let Some(dfa_cur_vec) = ws.pop() {
            let dfa_cur_id = *dfa_states.get(&dfa_cur_vec).unwrap();

            // Collect all labels of out-transitions
            let mut labels = HashSet::new();
            dfa_cur_vec.iter().for_each(|&node_id| {
                let node = self.get_node(node_id);
                node.get_out_trans().keys().for_each(|&label| {
                    labels.insert(label);
                });
            });

            // For each label, consider the next set of states
            labels.iter().for_each(|&label| {
                let mut dfa_tgt_set = HashSet::new();

                // For each state in the current DFA state
                dfa_cur_vec
                    .iter()
                    .map(|&src_node_id| self.get_node(src_node_id))
                    .for_each(|src_node| {
                        if let Some(tgt_set) = src_node.get_out_trans().get(&label) {
                            // Collect all target states for the current label
                            tgt_set.iter().for_each(|&tgt_node_id| {
                                dfa_tgt_set.insert(tgt_node_id);
                            });
                        }
                    });

                // Collect and sort the set of target states
                let mut dfa_tgt_vec = dfa_tgt_set.into_iter().collect::<Vec<_>>();
                dfa_tgt_vec.sort();

                let dfa_tgt_id = if let Some(&dfa_tgt_id) = dfa_states.get(&dfa_tgt_vec) {
                    dfa_tgt_id
                } else {
                    let new_id = dfa.add_node();

                    // If any of the target states is an accepting state, mark the new state as accepting
                    dfa_tgt_vec
                        .iter()
                        .any(|&node_id| self.is_accepting_node(node_id))
                        .then(|| {
                            dfa.accepting_nodes.insert(new_id);
                        });

                    dfa_states.insert(dfa_tgt_vec.clone(), new_id);
                    ws.push(dfa_tgt_vec);

                    new_id
                };

                dfa.add_trans(dfa_cur_id, label, dfa_tgt_id);
            });
        }

        dfa
    }

    /// Returns the reversal of this automaton: every transition `p --a--> q` becomes
    /// `q --a--> p`, and the initial and accepting state sets are swapped.  Edge labels are
    /// left untouched (this reverses transition *direction*, not labels — unlike
    /// [`reverse_all_labels`]).  The result may have several initial states; that is fine for
    /// [`UFA::construct_dfa`], which handles multiple start states.
    fn construct_reverse(&self) -> Self {
        let mut rev = self.clone();
        for node in rev.nodes.values_mut() {
            std::mem::swap(&mut node.in_trans, &mut node.out_trans);
        }
        std::mem::swap(&mut rev.initial_nodes, &mut rev.accepting_nodes);
        rev
    }

    /// Determinises *and* minimises this automaton via Brzozowski's double-reversal algorithm,
    /// returning the unique minimal DEA for the same language: `D(R(D(R(self))))`.
    ///
    /// The algorithm is correct for **any** NFA, not just deterministic input: each of the two
    /// subset constructions determinises, so an ambiguous or non-deterministic `self` is handled
    /// transparently.  Each subset construction only ever generates reachable states (and never
    /// the empty "dead" subset), so the result is a trimmed, partial minimal DEA with exactly one
    /// initial state.
    fn minimize(&self) -> Self {
        self.construct_reverse()
            .construct_dfa()
            .construct_reverse()
            .construct_dfa()
    }

    /// Trims the automaton by removing states that are neither forward- nor backward-reachable.
    fn trim(&mut self) {
        self.trim_bwd();
        self.trim_fwd();
    }

    /// Removes states not reachable from any initial state (forward trim).
    fn trim_fwd(&mut self) {
        // Initialize reachable set and workset with initial states
        let mut reachable = self.initial_nodes.clone();
        let mut ws = self.initial_nodes.iter().cloned().collect::<Vec<_>>();

        // While there are states in the workset
        while let Some(curr_node_id) = ws.pop() {
            let curr_node = self.get_node(curr_node_id);

            // For each out-transition of the current state
            curr_node.get_out_trans().values().for_each(|tgt_node_ids| {
                tgt_node_ids.iter().for_each(|&tgt_node_id| {
                    if reachable.insert(tgt_node_id) {
                        ws.push(tgt_node_id);
                    }
                });
            });
        }

        // Delete all unreachable nodes
        let del_nodes = self
            .nodes
            .keys()
            .filter(|node_id| !reachable.contains(node_id))
            .cloned()
            .collect::<Vec<_>>();
        del_nodes.iter().for_each(|node_id| {
            self.del_node(node_id);
        });
    }

    /// Removes states from which no accepting state is reachable (backward trim).
    fn trim_bwd(&mut self) {
        // Initialize reachable set and workset with accepting states
        let mut reachable = self.accepting_nodes.clone();
        let mut ws = self.accepting_nodes.iter().cloned().collect::<Vec<_>>();

        // While there are states in the workset
        while let Some(curr_node_id) = ws.pop() {
            let curr_node = self.get_node(curr_node_id);

            // For each in-transition of the current state
            curr_node.get_in_trans().values().for_each(|src_node_ids| {
                src_node_ids.iter().for_each(|&src_node_id| {
                    if reachable.insert(src_node_id) {
                        ws.push(src_node_id);
                    }
                });
            });
        }

        // Delete all unreachable nodes
        let del_nodes = self
            .nodes
            .keys()
            .filter(|node_id| !reachable.contains(node_id))
            .cloned()
            .collect::<Vec<_>>();
        del_nodes.iter().for_each(|node_id| {
            self.del_node(node_id);
        });
    }

    /// Finalises construction by minimising `self`, consuming it and returning the unique minimal
    /// DEA for the same language.
    ///
    /// This is always the *last* build step: [`UFA::minimize`] both determinises (so the result
    /// is unambiguous — every DEA is a UFA) and trims (unreachable and dead states fall away
    /// through the two subset constructions).  Minimisation must not run earlier, because the
    /// in-place construction helpers rely on invariants — a single initial state, an initial state
    /// without incoming transitions — that a minimal DEA need not satisfy.
    fn construct_trim_ufa(self) -> Self {
        self.minimize()
    }

    /// Merges `other` into `self` by renumbering `other`'s state IDs to avoid collisions.
    ///
    /// Returns `(other_initials, other_acceptings)` using the renumbered IDs so that the
    /// caller can wire the two automata together.
    fn merge_with_nfa(&mut self, other: UFA) -> (HashSet<UFANodeID>, HashSet<UFANodeID>) {
        let incr = self.next_node_id;

        other.nodes.into_iter().for_each(|(node_id, mut node)| {
            let new_id = node_id + incr;
            node.incr_by(incr);
            self.nodes.insert(new_id, node);
        });

        self.next_node_id += other.next_node_id;

        let other_initials = other
            .initial_nodes
            .into_iter()
            .map(|id| id + incr)
            .collect();
        let other_acceptings = other
            .accepting_nodes
            .into_iter()
            .map(|id| id + incr)
            .collect();

        (other_initials, other_acceptings)
    }

    /// Copies all outgoing transitions of `merge_from` onto `merge_to`.
    ///
    /// Used during ε-elimination when two states are merged: the source state's outgoing
    /// transitions are replicated on the target state before the source is deleted.
    fn merge_out_trans(&mut self, merge_from: UFANodeID, merge_to: UFANodeID) {
        // Get out-transitions of merge_from
        let from_node = self.get_node(merge_from);
        let out_trans = from_node.get_out_trans().clone();

        out_trans.iter().for_each(|(&label, tgt_set)| {
            tgt_set.iter().for_each(|&tgt| {
                self.add_trans(merge_to, label, tgt);
            });
        });
    }

    /// Constructs a two-state NFA that accepts only the single word `[graph_node]`, the transition
    /// tagged with `kind` (whether it matches a graph node or edge).
    fn from_label(graph_node: GraphNode, kind: TransitionKind) -> Self {
        let mut ufa = UFA::new();

        let n1 = ufa.add_node();
        let n2 = ufa.add_node();

        ufa.add_trans(n1, UFAEdge::new(graph_node, kind), n2);

        ufa.initial_nodes.insert(n1);
        ufa.accepting_nodes.insert(n2);

        ufa
    }

    /// Appends `other` to `self` in sequence (concatenation), eliminating the ε-transition
    /// between the accepting states of `self` and the initial state of `other`.
    fn construct_sequence(&mut self, other: UFA) {
        // Merge both UFAs
        let (other_initial, other_accepting) = self.merge_with_nfa(other);

        // Merge out-transitions of the other initial node into the self accepting nodes
        let &other_initial_id = other_initial.iter().next().unwrap();
        self.accepting_nodes.clone().iter().for_each(|&acc_node| {
            self.merge_out_trans(other_initial_id, acc_node);
        });

        // If the initial state of other was an accepting state, we want to keep all accepting states of self
        // I.e. if not, then we want to drop all accepting states of self
        if !other_accepting.contains(&other_initial_id) {
            std::mem::take(&mut self.accepting_nodes);
        }

        // Add accepting states of other as accepting states
        self.accepting_nodes.extend(other_accepting);

        // Drop the initial state of other, as it is now superfluous
        self.del_node(&other_initial_id);
    }

    /// Merges `other` into `self` as an alternative (union), eliminating the extra initial
    /// state of `other` by folding its transitions into `self`'s initial state.
    fn construct_alternative(&mut self, other: UFA) {
        // Merge both UFAs
        let (other_initial, other_accepting) = self.merge_with_nfa(other);

        // Get initial node ids of both UFAs
        let &self_initial_id = self.initial_nodes.iter().next().unwrap();
        let &other_initial_id = other_initial.iter().next().unwrap();

        // If the initial state of other is an accepting state, mark the initial state of self as accepting
        if other_accepting.contains(&other_initial_id) {
            self.accepting_nodes.insert(self_initial_id);
        }

        // Merge accepting states
        self.accepting_nodes.extend(other_accepting);

        // Merge out-transitions of the initial state of other into the initial state of self
        self.merge_out_trans(other_initial_id, self_initial_id);

        // Drop the initial state of other, as it is now superfluous
        self.del_node(&other_initial_id);
    }

    /// Modifies `self` in-place to accept zero or more repetitions (Kleene star).
    ///
    /// The initial state is marked accepting and its transitions are duplicated onto every
    /// accepting state, creating the loop-back edges.
    fn construct_kleene_star(&mut self) {
        // Get the ID of the initial state
        let &initial_id = self.initial_nodes.iter().next().unwrap();

        // Mark the initial state as accepting
        self.accepting_nodes.insert(initial_id);

        // Merge out-transitions of the initial state into the accepting states
        self.accepting_nodes
            .clone()
            .iter()
            .for_each(|&acc_node_id| {
                self.merge_out_trans(initial_id, acc_node_id);
            });
    }

    /// Modifies `self` in-place to also accept the empty word (makes `self` optional).
    fn construct_option(&mut self) {
        // Set initial state as accepting state
        self.initial_nodes.clone().iter().for_each(|&initial_id| {
            self.accepting_nodes.insert(initial_id);
        });
    }

    /// Builds a [`UFA`] for a single GQL path pattern, binding its own query variables.
    ///
    /// Convenience entry for callers that have just one path (the `gql-ufa` debug dump, tests):
    /// it builds a fresh [`VariableRegistry`] and registers the path's variables. The CRPQ-aware
    /// query translator instead shares one registry across all patterns — see
    /// [`UFA::from_gql_path_with_vars`].
    pub fn from_gql_path(
        path: &PathPatternExpression,
        graph_db: &impl GraphDB,
    ) -> Result<Self, PathExtractorError> {
        let mut reg = VariableRegistry::new();
        register_gql_path_variables(path, &mut reg)?;
        Self::from_gql_path_with_vars(path, graph_db, &reg)
    }

    /// Builds a [`UFA`] for a GQL path pattern, OR-ing each element's query variables into the
    /// `var_set` of its transition(s).
    ///
    /// Constructs an NFA via [`UFA::nfa_from_gql_path`] and then minimises it via
    /// [`UFA::construct_trim_ufa`] into the unique minimal DEA.
    ///
    /// `reg` is the per-CRPQ [`VariableRegistry`] (already filled by the caller's pre-pass).
    ///
    /// After building the raw typed NFA, the path is wrapped with a wildcard node at each end (so it
    /// begins and ends on a node — RPQ endpoints are always nodes) and consecutive same-kind
    /// transitions are merged into a strictly alternating node/edge automaton ([`merge_alternate`])
    /// before the final minimisation.
    ///
    /// Path queries can fail at conversion time when they contain features the
    /// UFA model does not yet express (e.g. abbreviated edges) or malformed
    /// quantifier bounds, so this returns a [`Result`].
    pub(crate) fn from_gql_path_with_vars(
        path: &PathPatternExpression,
        graph_db: &impl GraphDB,
        reg: &VariableRegistry,
    ) -> Result<Self, PathExtractorError> {
        let constraints = RefCell::new(Vec::new());
        let ctx = GqlBuildCtx {
            reg,
            constraints: &constraints,
        };
        let nfa = Self::nfa_from_gql_path(path, graph_db, &ctx)?;
        let wrapped = wrap_with_wildcard_nodes(nfa);
        // `merge_alternate` may intern conjoined constraints (adjacent same-kind transitions), so
        // it shares the same registry that construction populated.
        let mut ufa = merge_alternate(&wrapped, &constraints).construct_trim_ufa();
        ufa.constraints = constraints.into_inner();
        ufa.prune_constraints();
        Ok(ufa)
    }

    /// Drops constraint specs no longer referenced by any transition and compacts the
    /// registry, rewriting sentinel labels to their new ids.
    ///
    /// Merging two consecutive constrained transitions ([`combine_labels`]) interns a
    /// fresh conjoined spec and leaves the two originals in the registry; minimisation
    /// can likewise remove the last transition carrying a spec. Since the translator
    /// builds one constraint-child plan per registry entry (indexed by `constraint_id`),
    /// a stale entry would materialise a plan for a constraint that is no longer part of
    /// the automaton. Pruning keeps the child count equal to the live constraint count.
    fn prune_constraints(&mut self) {
        // Referenced constraint ids, in ascending order for a deterministic remap.
        let mut used: Vec<u32> = self
            .nodes
            .values()
            .flat_map(|node| node.out_trans.keys())
            .filter(|&edge| is_constraint(edge.label))
            .map(|edge| constraint_id(edge.label))
            .collect();
        used.sort_unstable();
        used.dedup();
        if used.len() == self.constraints.len() {
            return; // every constraint is live; ids are already compact.
        }
        // old constraint_id → new (compact) constraint_id.
        let remap: HashMap<u32, u32> = used
            .iter()
            .enumerate()
            .map(|(new, &old)| (old, new as u32))
            .collect();
        self.constraints = used
            .iter()
            .map(|&old| self.constraints[old as usize].clone())
            .collect();
        for node in self.nodes.values_mut() {
            node.in_trans = remap_constraint_labels(std::mem::take(&mut node.in_trans), &remap);
            node.out_trans = remap_constraint_labels(std::mem::take(&mut node.out_trans), &remap);
        }
    }

    /// Recursive worker that builds the NFA for a [`PathPatternExpression`].
    ///
    /// The GQL multiset alternation `|+|` is treated as plain alternation for
    /// the automaton: multiset-vs-set semantics affect result-multiplicity,
    /// not the regular language being matched.
    fn nfa_from_gql_path(
        path: &PathPatternExpression,
        graph_db: &impl GraphDB,
        ctx: &GqlBuildCtx,
    ) -> Result<Self, PathExtractorError> {
        match path {
            PathPatternExpression::Factor(f) => Self::nfa_from_gql_factor(f, graph_db, ctx),
            PathPatternExpression::Concat { children } => {
                Self::fold_children(children, graph_db, ctx, UFA::construct_sequence)
            }
            PathPatternExpression::Alternative { children }
            | PathPatternExpression::Multiset { children } => {
                Self::fold_children(children, graph_db, ctx, UFA::construct_alternative)
            }
        }
    }

    /// Folds a non-empty list of sub-paths with the given binary composition.
    fn fold_children(
        children: &[PathPatternExpression],
        graph_db: &impl GraphDB,
        ctx: &GqlBuildCtx,
        compose: fn(&mut UFA, UFA),
    ) -> Result<Self, PathExtractorError> {
        let mut iter = children.iter();
        let first = iter
            .next()
            .ok_or_else(|| PathExtractorError::InternalError("path pattern with no children".into()))?;
        let mut acc = Self::nfa_from_gql_path(first, graph_db, ctx)?;
        for child in iter {
            let next = Self::nfa_from_gql_path(child, graph_db, ctx)?;
            compose(&mut acc, next);
        }
        Ok(acc)
    }

    /// Builds the NFA for a [`PathFactor`], applying any postfix quantifier or `?` marker.
    fn nfa_from_gql_factor(
        factor: &PathFactor,
        graph_db: &impl GraphDB,
        ctx: &GqlBuildCtx,
    ) -> Result<Self, PathExtractorError> {
        match factor {
            PathFactor::Primary(p) => Self::nfa_from_gql_primary(p, graph_db, ctx),
            PathFactor::Optional(inner) => {
                let mut ufa = Self::nfa_from_gql_factor(inner, graph_db, ctx)?;
                ufa.construct_option();
                Ok(ufa)
            }
            PathFactor::Quantified { quantifier, inner } => {
                let inner_ufa = Self::nfa_from_gql_factor(inner, graph_db, ctx)?;
                Self::apply_quantifier(inner_ufa, quantifier)
            }
        }
    }

    /// Builds the NFA for a [`PathPrimary`] (a single element or a parenthesised sub-path).
    ///
    /// A parenthesised sub-path may carry a subpath variable (`p = (...)`), whose bit is OR-ed into
    /// every transition of the sub-path.
    fn nfa_from_gql_primary(
        primary: &PathPrimary,
        graph_db: &impl GraphDB,
        ctx: &GqlBuildCtx,
    ) -> Result<Self, PathExtractorError> {
        match primary {
            PathPrimary::Element(e) => Self::nfa_from_element(e, graph_db, ctx),
            PathPrimary::Parenthesized(p) => {
                let nfa = Self::nfa_from_gql_path(&p.expression, graph_db, ctx)?;
                let mask = match &p.variable {
                    Some(decl) => ctx.var_mask_of(&decl.name.0)?,
                    None => 0,
                };
                Ok(or_var_set(nfa, mask))
            }
        }
    }

    /// Builds the NFA for a single node or edge element pattern.
    ///
    /// Every node becomes one **node**-kind transition (its identity label, or the wildcard label
    /// when unlabelled), carrying the node variable's `var_set`. Edges become **edge**-kind
    /// transitions. Consecutive same-kind transitions are merged later (see [`merge_alternate`]).
    fn nfa_from_element(
        element: &ElementPattern,
        graph_db: &impl GraphDB,
        ctx: &GqlBuildCtx,
    ) -> Result<Self, PathExtractorError> {
        match element {
            ElementPattern::Node(node) => {
                let mask = ctx.var_mask(&node.filler.variable)?;
                let nfa = match &node.filler.predicate {
                    // A predicate-constrained node drops its real label in favour of a constraint
                    // sentinel; the label ∧ predicate test is realised by the constraint's plan.
                    Some(pred) => {
                        let (pairs, wheres) =
                            constraint_body_from_predicate(pred, &node.filler.variable)?;
                        let id = ctx.intern_constraint(ConstraintSpec {
                            kind: TransitionKind::Node,
                            direction: EdgeDir::Forward,
                            labels: resolve_constraint_labels(
                                node.filler.label.as_ref(),
                                graph_db,
                            )?,
                            pairs,
                            wheres,
                        });
                        Self::from_label(constraint_sentinel(id), TransitionKind::Node)
                    }
                    None => match &node.filler.label {
                        Some(is_label) => Self::nfa_from_label_inclusion(
                            &is_label.expression,
                            graph_db,
                            TransitionKind::Node,
                        )?,
                        None => Self::from_label(wildcard_label(), TransitionKind::Node),
                    },
                };
                Ok(or_var_set(nfa, mask))
            }
            ElementPattern::Edge(EdgePattern::Full(full)) => {
                Self::nfa_from_full_edge(full, graph_db, ctx)
            }
            ElementPattern::Edge(EdgePattern::Abbreviated(_)) => {
                Err(PathExtractorError::NotImplemented(
                    "Abbreviated edge patterns are not yet supported in path queries.".into(),
                ))
            }
        }
    }

    /// Builds the NFA for a [`FullEdgePattern`], handling direction by reversing labels
    /// in the post-built NFA when needed.
    ///
    /// A label-less edge (`-[e]->`) matches any edge and is built over the [`wildcard_label`]. The
    /// edge's variable, if any, is OR-ed onto every resulting (edge-kind) transition.
    fn nfa_from_full_edge(
        full: &FullEdgePattern,
        graph_db: &impl GraphDB,
        ctx: &GqlBuildCtx,
    ) -> Result<Self, PathExtractorError> {
        let (filler, direction) = match full {
            FullEdgePattern::PointingRight(f) => (f, EdgeDir::Forward),
            FullEdgePattern::PointingLeft(f) => (f, EdgeDir::Reverse),
            FullEdgePattern::Undirected(f)
            | FullEdgePattern::AnyDirection(f)
            | FullEdgePattern::LeftOrRight(f)
            | FullEdgePattern::LeftOrUndirected(f)
            | FullEdgePattern::UndirectedOrRight(f) => (f, EdgeDir::Both),
        };

        // A predicate-constrained edge drops its real label and direction bit in favour of a
        // constraint sentinel whose spec captures both, so it never flows through
        // `reverse_all_labels`. Direction lives in the spec (forward vs reverse ⇒ distinct ids),
        // so the PMR traversal looks the neighbours up in the pre-built adjacency with no
        // direction test. `Both` becomes an alternation of a forward and a reverse constraint.
        if let Some(pred) = &filler.predicate {
            let labels = resolve_constraint_labels(filler.label.as_ref(), graph_db)?;
            if labels.len() > 1 {
                return Err(PathExtractorError::NotImplemented(
                    "compound label on a property-constrained edge".into(),
                ));
            }
            let (pairs, wheres) = constraint_body_from_predicate(pred, &filler.variable)?;
            let make = |dir: EdgeDir| {
                let id = ctx.intern_constraint(ConstraintSpec {
                    kind: TransitionKind::Edge,
                    direction: dir,
                    labels: labels.clone(),
                    pairs: pairs.clone(),
                    wheres: wheres.clone(),
                });
                Self::from_label(constraint_sentinel(id), TransitionKind::Edge)
            };
            let directed = match direction {
                EdgeDir::Forward => make(EdgeDir::Forward),
                EdgeDir::Reverse => make(EdgeDir::Reverse),
                EdgeDir::Both => {
                    let mut both = make(EdgeDir::Forward);
                    both.construct_alternative(make(EdgeDir::Reverse));
                    both
                }
            };
            return Ok(or_var_set(directed, ctx.var_mask(&filler.variable)?));
        }

        let forward = match filler.label.as_ref() {
            Some(label_expr) => Self::nfa_from_label_inclusion(
                &label_expr.expression,
                graph_db,
                TransitionKind::Edge,
            )?,
            None => Self::from_label(wildcard_label(), TransitionKind::Edge),
        };

        let directed = match direction {
            EdgeDir::Forward => forward,
            EdgeDir::Reverse => reverse_all_labels(forward),
            EdgeDir::Both => {
                let mut both = forward.clone();
                both.construct_alternative(reverse_all_labels(forward));
                both
            }
        };

        Ok(or_var_set(directed, ctx.var_mask(&filler.variable)?))
    }

    /// Builds the NFA for a [`LabelInclusion`] (a `:`-separated conjunction of label
    /// alternatives).  On a node, conjunction is a sequence of identity self-loops
    /// because each step must return to the same graph node. `kind` tags every produced transition
    /// (node vs edge), set by the enclosing element.
    fn nfa_from_label_inclusion(
        label: &LabelInclusion,
        graph_db: &impl GraphDB,
        kind: TransitionKind,
    ) -> Result<Self, PathExtractorError> {
        let mut ufa = Self::nfa_from_label_alternative(&label.head, graph_db, kind)?;
        for tail in &label.tail {
            let next = Self::nfa_from_label_inclusion(tail, graph_db, kind)?;
            ufa.construct_sequence(next);
        }
        Ok(ufa)
    }

    /// Builds the NFA for a [`LabelAlternative`] (a `|`-separated alternation).
    fn nfa_from_label_alternative(
        alt: &LabelAlternative,
        graph_db: &impl GraphDB,
        kind: TransitionKind,
    ) -> Result<Self, PathExtractorError> {
        let mut ufa = Self::nfa_from_label_atom(&alt.head, graph_db, kind)?;
        for child in &alt.alternatives {
            let other = Self::nfa_from_label_inclusion(child, graph_db, kind)?;
            ufa.construct_alternative(other);
        }
        Ok(ufa)
    }

    /// Builds the NFA for a single [`LabelAtom`] — either a parenthesised sub-expression
    /// or a single identifier resolved via [`GraphDB::data_value_to_graph_node`].
    fn nfa_from_label_atom(
        atom: &LabelAtom,
        graph_db: &impl GraphDB,
        kind: TransitionKind,
    ) -> Result<Self, PathExtractorError> {
        match atom {
            LabelAtom::Group(g) => Self::nfa_from_label_inclusion(&g.inner, graph_db, kind),
            LabelAtom::Ident { name, .. } => {
                let dv = DataValue::from_gql_label(&name.0)?;
                Ok(Self::from_label(
                    graph_db.data_value_to_graph_node(&dv),
                    kind,
                ))
            }
        }
    }

    /// Applies a [`GraphPatternQuantifier`] to an already-built inner NFA, desugaring
    /// bounded ranges into compositions of [`construct_sequence`](UFA::construct_sequence),
    /// [`construct_kleene_star`](UFA::construct_kleene_star), and
    /// [`construct_option`](UFA::construct_option).
    fn apply_quantifier(
        inner: UFA,
        quantifier: &GraphPatternQuantifier,
    ) -> Result<Self, PathExtractorError> {
        match quantifier {
            GraphPatternQuantifier::Star => {
                let mut ufa = inner;
                ufa.construct_kleene_star();
                Ok(ufa)
            }
            GraphPatternQuantifier::Plus => {
                let mut ufa = inner.clone();
                let mut star = inner;
                star.construct_kleene_star();
                ufa.construct_sequence(star);
                Ok(ufa)
            }
            GraphPatternQuantifier::Fixed(n) => Self::repeat_exact(inner, nonneg(*n)?),
            GraphPatternQuantifier::General(m, n) => match (m, n) {
                (None, None) => Err(PathExtractorError::InternalError(
                    "general quantifier with no bounds".into(),
                )),
                (Some(m), Some(n)) => {
                    let m = nonneg(*m)?;
                    let n = nonneg(*n)?;
                    if m > n {
                        return Err(PathExtractorError::InternalError(format!(
                            "quantifier lower bound {m} exceeds upper bound {n}"
                        )));
                    }
                    // e{m} · (e?){n-m}
                    let mut acc = Self::repeat_exact(inner.clone(), m)?;
                    let mut opt = inner;
                    opt.construct_option();
                    let opt_tail = Self::repeat_exact(opt, n - m)?;
                    acc.construct_sequence(opt_tail);
                    Ok(acc)
                }
                (Some(m), None) => {
                    let m = nonneg(*m)?;
                    // e{m} · e*
                    let mut acc = Self::repeat_exact(inner.clone(), m)?;
                    let mut star = inner;
                    star.construct_kleene_star();
                    acc.construct_sequence(star);
                    Ok(acc)
                }
                (None, Some(n)) => {
                    let n = nonneg(*n)?;
                    // (e?){n}
                    let mut opt = inner;
                    opt.construct_option();
                    Self::repeat_exact(opt, n)
                }
            },
        }
    }

    /// Concatenates `ufa` with itself `n` times. `n == 0` yields the empty-word
    /// UFA, which is a valid identity for [`UFA::construct_sequence`].
    fn repeat_exact(ufa: UFA, n: u32) -> Result<Self, PathExtractorError> {
        if n == 0 {
            return Ok(Self::empty_word());
        }
        let mut acc = ufa.clone();
        for _ in 1..n {
            acc.construct_sequence(ufa.clone());
        }
        Ok(acc)
    }

    /// One state, marked both initial and accepting, with no transitions —
    /// the unit of [`UFA::construct_sequence`].
    fn empty_word() -> Self {
        let mut ufa = UFA::new();
        let n = ufa.add_node();
        ufa.initial_nodes.insert(n);
        ufa.accepting_nodes.insert(n);
        ufa
    }

    /// Render the UFA as a Graphviz DOT digraph using a dependency-free
    /// [`HexNodeConverter`] for transition labels. Convenient for ad-hoc
    /// debugging when no real storage is available.
    pub fn to_dot(&self) -> String {
        self.to_dot_with_labels(&HexNodeConverter::default(), None)
    }

    /// Render the UFA as a Graphviz DOT digraph, resolving each transition
    /// label through `converter.node_to_datavalue(...)`. Pass a real
    /// `&PropertyGraph` / `&Storage` (or any [`NodeConverter`]) to get
    /// human-readable labels; pass [`HexNodeConverter`] for raw hex ids.
    ///
    /// State ids and transitions are emitted in sorted order so the output
    /// is deterministic and diff-friendly. Accepting states use the
    /// `doublecircle` shape; initial states are marked with arrows from an
    /// invisible `__start__` point node.
    pub(crate) fn to_dot_with_labels(
        &self,
        converter: &impl NodeConverter,
        reg: Option<&VariableRegistry>,
    ) -> String {
        let mut out = String::new();
        out.push_str("digraph UFA {\n");
        out.push_str("    rankdir=LR;\n");
        out.push_str("    node [shape=circle];\n");
        out.push_str("    __start__ [shape=point, label=\"\"];\n");

        let mut ids: Vec<UFANodeID> = self.nodes.keys().copied().collect();
        ids.sort_unstable();

        for &id in &ids {
            if self.accepting_nodes.contains(&id) {
                writeln!(out, "    {id} [shape=doublecircle];").unwrap();
            }
        }

        let mut inits: Vec<UFANodeID> = self.initial_nodes.iter().copied().collect();
        inits.sort_unstable();
        for init in inits {
            writeln!(out, "    __start__ -> {init};").unwrap();
        }

        for &id in &ids {
            let node = &self.nodes[&id];
            let mut trans: Vec<(&UFAEdge, &HashSet<UFANodeID>)> = node.out_trans.iter().collect();
            trans.sort_by_key(|(edge, _)| edge.label.id);
            for (edge, tgts) in trans {
                let (resolved, prefix) = if edge.label.is_reverse() {
                    (edge.label.reverse(), "^")
                } else {
                    (edge.label, "")
                };
                let kind_mark = match edge.kind() {
                    TransitionKind::Node => "N:",
                    TransitionKind::Edge => "E:",
                };
                let mut label_text = if is_constraint(edge.label) {
                    // A constraint sentinel has no real `DataValue`; render the interned spec
                    // it points at (`label ∧ {k: v, …}`). Edge direction lives in the spec, not
                    // the reverse bit, so re-derive the `^` marker from it.
                    let spec = &self.constraints[constraint_id(edge.label) as usize];
                    let rev =
                        edge.kind() == TransitionKind::Edge && spec.direction == EdgeDir::Reverse;
                    let rev_prefix = if rev { "^" } else { "" };
                    format!(
                        "{kind_mark}{rev_prefix}{}",
                        render_constraint_spec(spec, converter)
                    )
                } else if is_wildcard(edge.label) {
                    format!("{kind_mark}{prefix}_") // wildcard label: no real DataValue to resolve
                } else {
                    let dv = converter.node_to_datavalue(resolved);
                    format!("{kind_mark}{prefix}{dv:?}")
                };
                // Annotate the bound query variables when a registry is available.
                if let Some(reg) = reg {
                    let vars = reg.names_of(edge.var_set());
                    if !vars.is_empty() {
                        write!(label_text, " {{{}}}", vars.join(", ")).unwrap();
                    }
                }
                let label_str = escape_dot_string(&label_text);
                let mut tgt_ids: Vec<UFANodeID> = tgts.iter().copied().collect();
                tgt_ids.sort_unstable();
                for tgt in tgt_ids {
                    writeln!(out, "    {id} -> {tgt} [label=\"{label_str}\"];").unwrap();
                }
            }
        }

        out.push_str("}\n");
        out
    }
}

/// Human-readable rendering of a node/edge property [`ConstraintSpec`] for
/// [`UFA::to_dot_with_labels`]: `label ∧ {k: v, …}`, with any inline `WHERE`
/// predicates noted by count. Used because a constraint-sentinel transition label
/// has no real [`DataValue`] to resolve through the converter.
fn render_constraint_spec(spec: &ConstraintSpec, converter: &impl NodeConverter) -> String {
    let mut parts: Vec<String> = Vec::new();
    for label in &spec.labels {
        parts.push(format!("{:?}", converter.node_to_datavalue(*label)));
    }
    if !spec.pairs.is_empty() {
        let pairs = spec
            .pairs
            .iter()
            .map(|p| format!("{}: {}", p.key.0, render_pair_value(&p.value)))
            .collect::<Vec<_>>()
            .join(", ");
        parts.push(format!("{{{pairs}}}"));
    }
    if !spec.wheres.is_empty() {
        parts.push(format!("WHERE×{}", spec.wheres.len()));
    }
    if parts.is_empty() {
        "{}".to_string()
    } else {
        parts.join(" ∧ ")
    }
}

/// Compact rendering of an inline `{key: value}` pair's value [`Expression`] for
/// the DOT dump. Handles the literal forms a property spec commonly carries and
/// falls back to `Debug` for anything more complex.
fn render_pair_value(value: &Expression) -> String {
    match value {
        Expression::Term(ExpressionTerm::String(s)) => format!("{s:?}"),
        Expression::Term(ExpressionTerm::Int(n)) => n.to_string(),
        Expression::Term(ExpressionTerm::Num(f)) => f.to_string(),
        Expression::Term(ExpressionTerm::True) => "true".to_string(),
        Expression::Term(ExpressionTerm::False) => "false".to_string(),
        Expression::Term(ExpressionTerm::Ident(id)) => id.0.clone(),
        other => format!("{other:?}"),
    }
}

/// Escape backslashes and double-quotes so the result is safe to drop inside
/// a DOT-quoted string.
fn escape_dot_string(s: &str) -> String {
    s.replace('\\', "\\\\").replace('"', "\\\"")
}

/// Direction of a [`FullEdgePattern`] reduced to the three cases the UFA
/// needs to distinguish.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum EdgeDir {
    /// `-[…]->` — forward traversal of the labelled edge.
    Forward,
    /// `<-[…]-` — reverse traversal (labels are negated via [`Node::reverse`](crate::storage::node::Node::reverse)).
    Reverse,
    /// `~[…]~`, `-[…]-`, `<-[…]->`, etc. — alternation of forward and reverse.
    Both,
}

/// Returns `ufa` with every transition label replaced by its [`Node::reverse`](crate::storage::node::Node::reverse).
fn reverse_all_labels(mut ufa: UFA) -> UFA {
    for node in ufa.nodes.values_mut() {
        node.in_trans = std::mem::take(&mut node.in_trans)
            .into_iter()
            .map(|(label, srcs)| (label.reverse(), srcs))
            .collect();
        node.out_trans = std::mem::take(&mut node.out_trans)
            .into_iter()
            .map(|(label, tgts)| (label.reverse(), tgts))
            .collect();
    }
    ufa
}

/// Returns `ufa` with `mask` OR-ed into the variable set of *every* transition.
///
/// Used to attach a query variable's bit to all transitions of the sub-automaton built for the
/// element (or parenthesised sub-path) that binds it. A `mask` of `0` is a no-op.
fn or_var_set(mut ufa: UFA, mask: u64) -> UFA {
    if mask == 0 {
        return ufa;
    }
    for node in ufa.nodes.values_mut() {
        node.in_trans = std::mem::take(&mut node.in_trans)
            .into_iter()
            .map(|(edge, srcs)| (edge.or_var_set(mask), srcs))
            .collect();
        node.out_trans = std::mem::take(&mut node.out_trans)
            .into_iter()
            .map(|(edge, tgts)| (edge.or_var_set(mask), tgts))
            .collect();
    }
    ufa
}

/// Wraps `nfa` with a wildcard **node**-transition at each end so the path begins and ends on a
/// node (RPQ endpoints are always nodes). When the path already begins/ends with a node, the wrap
/// node merges into it (wildcard loses to the specific label, contributes no variable); when it
/// begins/ends with an edge, the wrap node supplies the missing boundary node.
fn wrap_with_wildcard_nodes(nfa: UFA) -> UFA {
    let mut wrapped = UFA::from_label(wildcard_label(), TransitionKind::Node);
    wrapped.construct_sequence(nfa);
    wrapped.construct_sequence(UFA::from_label(wildcard_label(), TransitionKind::Node));
    wrapped
}

/// Interns `spec` into `constraints`, deduplicating: an equal spec (see
/// [`ConstraintSpec`]'s `PartialEq`) returns its existing `constraint_id` rather
/// than a fresh one. Deduplication makes constraint conjunction idempotent, which
/// is what lets cyclic same-kind merges reach a fixpoint.
fn intern_constraint(constraints: &RefCell<Vec<ConstraintSpec>>, spec: ConstraintSpec) -> u32 {
    let mut regs = constraints.borrow_mut();
    if let Some(i) = regs.iter().position(|s| *s == spec) {
        return i as u32;
    }
    let id = regs.len() as u32;
    regs.push(spec);
    id
}

/// Resolves a constrained element's optional label expression to its conjunction
/// of graph nodes (reverse-bit-free, deduplicated). A plain `:A` yields one label;
/// a compound `:A:B` yields both (each realized as a scan/identity and intersected).
/// Alternation (`A|B`) and grouped labels are still unsupported — a disjunction is
/// not a single conjunctive constraint.
fn resolve_constraint_labels(
    label: Option<&IsLabelExpression>,
    graph_db: &impl GraphDB,
) -> Result<Vec<GraphNode>, PathExtractorError> {
    let Some(is_label) = label else {
        return Ok(Vec::new());
    };
    let mut labels = Vec::new();
    collect_inclusion_labels(&is_label.expression, graph_db, &mut labels)?;
    Ok(labels)
}

/// Append each conjunct of a [`LabelInclusion`] (`:A:B` → `A`, `B`) to `out`,
/// deduplicating. Errors on alternation (`A|B`) or a grouped/parenthesised label.
fn collect_inclusion_labels(
    incl: &LabelInclusion,
    graph_db: &impl GraphDB,
    out: &mut Vec<GraphNode>,
) -> Result<(), PathExtractorError> {
    collect_alternative_label(&incl.head, graph_db, out)?;
    for tail in &incl.tail {
        collect_inclusion_labels(tail, graph_db, out)?;
    }
    Ok(())
}

/// Append the single label named by a [`LabelAlternative`] to `out`. Errors when the
/// alternative carries `|` branches or resolves to a grouped label.
fn collect_alternative_label(
    alt: &LabelAlternative,
    graph_db: &impl GraphDB,
    out: &mut Vec<GraphNode>,
) -> Result<(), PathExtractorError> {
    if !alt.alternatives.is_empty() {
        return Err(PathExtractorError::NotImplemented(
            "alternation label on a property-constrained element".into(),
        ));
    }
    match &alt.head {
        LabelAtom::Ident { name, .. } => {
            let node = graph_db.data_value_to_graph_node(&DataValue::from_gql_label(&name.0)?);
            if !out.contains(&node) {
                out.push(node);
            }
            Ok(())
        }
        LabelAtom::Group(_) => Err(PathExtractorError::NotImplemented(
            "grouped label on a property-constrained element".into(),
        )),
    }
}

/// Decompose an element's inline predicate into a [`ConstraintSpec`]'s `pairs` and
/// `wheres`.
///
/// A `{ key: value }` property specification becomes equality `pairs`. A
/// `WHERE <expr>` predicate becomes a single [`ElementWhere`] — but only after
/// validating that `expr` references nothing but the element's own `variable`.
/// A `WHERE` that reads another transition's variable requires cross-transition
/// evaluation, which is not yet supported.
fn constraint_body_from_predicate(
    pred: &ElementPatternPredicate,
    variable: &Option<Ident>,
) -> Result<(Vec<PropertyKeyValuePair>, Vec<ElementWhere>), PathExtractorError> {
    match pred {
        ElementPatternPredicate::Properties(spec) => Ok((spec.pairs.pairs.clone(), Vec::new())),
        ElementPatternPredicate::Where(expr) => {
            let Some(var) = variable.clone() else {
                return Err(PathExtractorError::NotImplemented(
                    "WHERE on an element pattern requires the element to have a variable.".into(),
                ));
            };
            let mut refs = HashSet::new();
            collect_expr_vars(expr, &mut refs);
            if refs.iter().any(|r| r != &var.0) {
                return Err(PathExtractorError::NotImplemented(
                    "WHERE on an element pattern may only reference that element's own variable."
                        .into(),
                ));
            }
            Ok((
                Vec::new(),
                vec![ElementWhere {
                    var,
                    expr: expr.clone(),
                }],
            ))
        }
    }
}

/// Collect the names of every query variable referenced by `expr` into `out`.
///
/// A variable appears as a bare identifier term, the base of a member access
/// (`n.key` → `n`), or the subject of a label check (`n:Label` → `n`). Property
/// keys inside a member access are not variables and are never visited (they live
/// in [`PostfixOp::MemberAccess`], not in the operand expression).
fn collect_expr_vars(expr: &Expression, out: &mut HashSet<String>) {
    match expr {
        Expression::Term(term) => collect_term_vars(term, out),
        Expression::Prefix { expr, .. } => collect_expr_vars(expr, out),
        Expression::Postfix { op, expr } => {
            collect_expr_vars(expr, out);
            match op {
                PostfixOp::RangeAccess(r) => {
                    collect_expr_vars(&r.from, out);
                    if let Some(to) = &r.to {
                        collect_expr_vars(to, out);
                    }
                }
                PostfixOp::RangeAccessTo(e) | PostfixOp::IndexAccess(e) => {
                    collect_expr_vars(e, out)
                }
                PostfixOp::MemberAccess(_) | PostfixOp::IsNull | PostfixOp::IsNotNull => {}
            }
        }
        Expression::Infix { left, right, .. } => {
            collect_expr_vars(left, out);
            collect_expr_vars(right, out);
        }
    }
}

/// Collect variable names referenced by a single [`ExpressionTerm`] into `out`.
fn collect_term_vars(term: &ExpressionTerm, out: &mut HashSet<String>) {
    match term {
        ExpressionTerm::Ident(id) => {
            out.insert(id.0.clone());
        }
        ExpressionTerm::LabelCheck(lc) => {
            out.insert(lc.subject.0.clone());
        }
        ExpressionTerm::FunctionCall(fc) => {
            for arg in &fc.args {
                collect_expr_vars(arg, out);
            }
        }
        ExpressionTerm::Map(m) => {
            for pair in &m.pairs {
                collect_expr_vars(&pair.value, out);
            }
        }
        ExpressionTerm::Array(a) => {
            for elem in &a.elements {
                collect_expr_vars(elem, out);
            }
        }
        ExpressionTerm::ListComprehension(lc) => {
            // The source references outer variables (e.g. the list `x`). The loop
            // variable is bound locally, so collect the filter/body references and
            // drop the loop variable before merging.
            collect_expr_vars(&lc.source, out);
            let mut inner = HashSet::new();
            if let Some(filter) = &lc.filter {
                collect_expr_vars(filter, &mut inner);
            }
            collect_expr_vars(&lc.projection, &mut inner);
            inner.remove(&lc.var.0);
            out.extend(inner);
        }
        // Subqueries may reference outer variables (correlated subqueries), but
        // collecting those is deferred to the translation step, which currently
        // rejects EXISTS/IN subqueries as not-yet-supported.
        ExpressionTerm::Exists(_) | ExpressionTerm::Subquery(_) => {}
        ExpressionTerm::Null
        | ExpressionTerm::True
        | ExpressionTerm::False
        | ExpressionTerm::Num(_)
        | ExpressionTerm::Int(_)
        | ExpressionTerm::String(_)
        | ExpressionTerm::Parameter(_)
        | ExpressionTerm::FunctionStar(_) => {}
    }
}

/// Label coverage for the cheap plain-label merge: identical labels keep the label; a
/// wildcard yields to a specific label. Two different specific labels do **not** cover
/// (`None`) — for an edge that is a dead end, but for a node [`combine_labels`] reads
/// the `None` as a cue to intersect the two labels via a sentinel instead. Never
/// produces a new/compound label.
///
/// Direction is part of the label (the reverse bit): opposite-direction edges are always in
/// conflict and never cover, even when one side is a wildcard (`-[]-> <-[]-` is a dead end). Node
/// labels are always forward, so the check is a no-op for them.
fn covered_label(l1: GraphNode, l2: GraphNode) -> Option<GraphNode> {
    if l1.is_reverse() != l2.is_reverse() {
        None
    } else if l1 == l2 {
        Some(l1)
    } else if is_wildcard(l1) {
        Some(l2)
    } else if is_wildcard(l2) {
        Some(l1)
    } else {
        None
    }
}

/// Rewrites the constraint-sentinel labels of a transition map through `remap` (old
/// `constraint_id` → new), merging any target sets that collide after renumbering.
/// Non-sentinel labels pass through unchanged.
fn remap_constraint_labels(
    map: HashMap<UFAEdge, HashSet<UFANodeID>>,
    remap: &HashMap<u32, u32>,
) -> HashMap<UFAEdge, HashSet<UFANodeID>> {
    let mut out: HashMap<UFAEdge, HashSet<UFANodeID>> = HashMap::new();
    for (mut edge, targets) in map {
        if is_constraint(edge.label) {
            edge.label = constraint_sentinel(remap[&constraint_id(edge.label)]);
        }
        out.entry(edge).or_default().extend(targets);
    }
    out
}

/// A transition label decomposed for constraint conjunction: its direction, the
/// labels it requires (empty ⇒ no label constraint / wildcard), and its property
/// pairs. A plain label carries a single label and no pairs; a wildcard carries no
/// labels; a constraint sentinel is read out of the registry.
struct LabelView {
    /// Traversal direction (always [`EdgeDir::Forward`] for node-kind labels).
    direction: EdgeDir,
    /// The required labels (a conjunction), empty for a wildcard / label-less element.
    labels: Vec<GraphNode>,
    /// The `{key: value}` property pairs the element must carry.
    pairs: Vec<PropertyKeyValuePair>,
    /// The inline `WHERE` predicates the element must satisfy.
    wheres: Vec<ElementWhere>,
}

/// Decompose transition label `l` into a [`LabelView`]. Plain labels carry their
/// direction in the reverse bit and impose only that label; nodes are always
/// [`EdgeDir::Forward`].
fn label_view(l: GraphNode, constraints: &RefCell<Vec<ConstraintSpec>>) -> LabelView {
    if is_constraint(l) {
        let spec = constraints.borrow()[constraint_id(l) as usize].clone();
        LabelView {
            direction: spec.direction,
            labels: spec.labels,
            pairs: spec.pairs,
            wheres: spec.wheres,
        }
    } else {
        let direction = if l.is_reverse() {
            EdgeDir::Reverse
        } else {
            EdgeDir::Forward
        };
        let labels = if is_wildcard(l) {
            Vec::new()
        } else if l.is_reverse() {
            vec![l.reverse()]
        } else {
            vec![l]
        };
        LabelView {
            direction,
            labels,
            pairs: Vec::new(),
            wheres: Vec::new(),
        }
    }
}

/// Conjoin two label sets for a merged same-kind run. **Node** labels intersect,
/// so the result is their deduplicated union — a node may carry any number of
/// labels. **Edge** labels do not: an edge scan carries a single label, so two
/// distinct edge labels are a contradiction (`None`); an empty set (wildcard)
/// yields to the other. Edge sets always hold at most one label.
fn combine_label_sets(
    kind: TransitionKind,
    a: &[GraphNode],
    b: &[GraphNode],
) -> Option<Vec<GraphNode>> {
    match kind {
        TransitionKind::Node => {
            let mut labels = a.to_vec();
            for &l in b {
                if !labels.contains(&l) {
                    labels.push(l);
                }
            }
            Some(labels)
        }
        TransitionKind::Edge => match (a.first(), b.first()) {
            (None, _) => Some(b.to_vec()),
            (_, None) => Some(a.to_vec()),
            (Some(x), Some(y)) if x == y => Some(vec![*x]),
            (Some(_), Some(_)) => None,
        },
    }
}

/// Conjoin two consecutive same-`kind` transition labels (the merged run must
/// satisfy *both*). Node labels intersect: two distinct node labels are not a
/// contradiction (a node can carry both) but a conjunction, realized as a sentinel
/// whose plan joins the two. Edge labels do not intersect — an edge scan carries a
/// single label, so two distinct edge labels (or opposite directions) yield `None`,
/// a dead-end. Directions must agree; label sets combine per [`combine_label_sets`];
/// pair/WHERE sets union — into a freshly interned (deduplicated) sentinel, so the
/// merged plan is the join of the two.
fn combine_labels(
    l1: GraphNode,
    l2: GraphNode,
    kind: TransitionKind,
    constraints: &RefCell<Vec<ConstraintSpec>>,
) -> Option<GraphNode> {
    // Fast path: neither side is a constraint sentinel.
    if !is_constraint(l1) && !is_constraint(l2) {
        if let Some(covered) = covered_label(l1, l2) {
            return Some(covered);
        }
        // `covered_label` gave up. For an edge this is a genuine contradiction
        // (opposite directions or two distinct edge labels). For a node, two
        // distinct labels are not a contradiction — a node can carry both — so
        // intern a sentinel that intersects them. (Both are concrete forward node
        // labels here; wildcards would have been covered.)
        if kind != TransitionKind::Node {
            return None;
        }
        let id = intern_constraint(
            constraints,
            ConstraintSpec {
                kind,
                direction: EdgeDir::Forward,
                labels: vec![l1, l2],
                pairs: Vec::new(),
                wheres: Vec::new(),
            },
        );
        return Some(constraint_sentinel(id));
    }
    // General path: at least one side carries a constraint spec.
    let v1 = label_view(l1, constraints);
    let v2 = label_view(l2, constraints);
    if v1.direction != v2.direction {
        return None;
    }
    let labels = combine_label_sets(kind, &v1.labels, &v2.labels)?;
    // Union the pair sets (dedup keeps the conjunction idempotent for cyclic merges).
    let mut pairs = v1.pairs;
    for p in v2.pairs {
        if !pairs.contains(&p) {
            pairs.push(p);
        }
    }
    // Union the WHERE predicates likewise (the merged run must satisfy both).
    let mut wheres = v1.wheres;
    for w in v2.wheres {
        if !wheres.contains(&w) {
            wheres.push(w);
        }
    }
    let id = intern_constraint(
        constraints,
        ConstraintSpec {
            kind,
            direction: v1.direction,
            labels,
            pairs,
            wheres,
        },
    );
    Some(constraint_sentinel(id))
}

/// Which kind of element a state expects to read next (used to enforce node/edge alternation).
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Phase {
    /// About to read a node — take the node-closure next.
    PreNode,
    /// About to read an edge — take the edge-closure next.
    PreEdge,
}

impl Phase {
    /// The transition kind read out of a state in this phase.
    fn kind(self) -> TransitionKind {
        match self {
            Phase::PreNode => TransitionKind::Node,
            Phase::PreEdge => TransitionKind::Edge,
        }
    }
    /// The phase reached after reading this phase's kind (alternation).
    fn flip(self) -> Self {
        match self {
            Phase::PreNode => Phase::PreEdge,
            Phase::PreEdge => Phase::PreNode,
        }
    }
}

/// From `start`, every `(label, var_set, end)` reachable over **one or more** `kind`-transitions,
/// where `label` is the successive [`covered_label`] of the run (paths that fail to cover are
/// dropped) and `var_set` the union along the run. Computed as a fixpoint over `(state, label,
/// var_set)`, so cyclic same-kind runs (e.g. a starred node) terminate.
fn kind_closure(
    nfa: &UFA,
    start: UFANodeID,
    kind: TransitionKind,
    constraints: &RefCell<Vec<ConstraintSpec>>,
) -> Vec<(GraphNode, u64, UFANodeID)> {
    let mut results: HashSet<(GraphNode, u64, UFANodeID)> = HashSet::new();
    let mut seen: HashSet<(UFANodeID, GraphNode, u64)> = HashSet::new();
    let mut work: Vec<(UFANodeID, GraphNode, u64)> = Vec::new();

    for (edge, targets) in &nfa.nodes[&start].out_trans {
        if edge.kind == kind {
            for &t in targets {
                work.push((t, edge.label, edge.var_set));
            }
        }
    }
    while let Some((s, label, var_set)) = work.pop() {
        if !seen.insert((s, label, var_set)) {
            continue;
        }
        results.insert((label, var_set, s));
        for (edge, targets) in &nfa.nodes[&s].out_trans {
            if edge.kind != kind {
                continue;
            }
            let Some(next_label) = combine_labels(label, edge.label, kind, constraints) else {
                continue;
            };
            let next_var_set = var_set | edge.var_set;
            for &t in targets {
                work.push((t, next_label, next_var_set));
            }
        }
    }
    results.into_iter().collect()
}

/// Merges consecutive same-kind transitions so the result strictly alternates node/edge.
///
/// Phase-product BFS: each new state is `(origState, phase)` with `phase` ∈ {PreNode, PreEdge}.
/// From a `PreNode` state we take the node [`kind_closure`] (merging a run of node-transitions into
/// one) and land in `PreEdge`, and vice versa. The phase separates the cases where the same
/// original state is reachable post-node and post-edge (e.g. `((a)-[e]-> | (b)) (c)`). Accepting
/// states are the `PreEdge` images of accepting original states (every accepted path ends on a
/// node). The result is an NFA; the caller minimises it.
fn merge_alternate(nfa: &UFA, constraints: &RefCell<Vec<ConstraintSpec>>) -> UFA {
    let mut m = UFA::new();
    let mut statemap: HashMap<(UFANodeID, Phase), UFANodeID> = HashMap::new();
    let mut work: Vec<(UFANodeID, Phase)> = Vec::new();
    let mut processed: HashSet<(UFANodeID, Phase)> = HashSet::new();

    for &q0 in &nfa.initial_nodes {
        let key = (q0, Phase::PreNode);
        let id = *statemap.entry(key).or_insert_with(|| m.add_node());
        m.initial_nodes.insert(id);
        work.push(key);
    }

    while let Some(key) = work.pop() {
        if !processed.insert(key) {
            continue;
        }
        let (q, phase) = key;
        let m_q = statemap[&key];
        let kind = phase.kind();
        let next_phase = phase.flip();
        for (label, var_set, r) in kind_closure(nfa, q, kind, constraints) {
            let rkey = (r, next_phase);
            let m_r = *statemap.entry(rkey).or_insert_with(|| m.add_node());
            m.add_trans(
                m_q,
                UFAEdge {
                    label,
                    var_set,
                    kind,
                },
                m_r,
            );
            work.push(rkey);
        }
    }

    for (&(q, phase), &m_id) in &statemap {
        if phase == Phase::PreEdge && nfa.accepting_nodes.contains(&q) {
            m.accepting_nodes.insert(m_id);
        }
    }
    m
}

/// Registers every query variable of a single GQL path into `reg` (collect + assign in one step).
pub(crate) fn register_gql_path_variables(
    path: &PathPatternExpression,
    reg: &mut VariableRegistry,
) -> Result<(), PathExtractorError> {
    let mut occurrences = Vec::new();
    collect_gql_path_variables(path, &mut occurrences);
    register_collected_variables(&occurrences, reg)
}

/// Appends every query variable occurrence in `path` to `occurrences` as `(name, under_counter)`,
/// where `under_counter` is `true` iff the occurrence sits under a counting quantifier (`*`, `+`,
/// any `{m,n}`). An optional `?` does **not** count. Order is the textual occurrence order.
///
/// This is the per-path half of the CRPQ-wide pre-pass: the translator calls it for every pattern
/// of a `MATCH` and then [`register_collected_variables`] once, so a name used under a star in any
/// pattern becomes a list variable everywhere.
pub(crate) fn collect_gql_path_variables(
    path: &PathPatternExpression,
    occurrences: &mut Vec<(String, bool)>,
) {
    collect_path_vars(path, false, occurrences);
}

/// Inserts the variable name bound on each **edge** element of `path` into `edge_vars`.
///
/// Edge-ness is a positional property of the pattern (a variable bound on an edge
/// element), not a [`VarKind`] — the registry records an edge variable as a scalar
/// `Node`. The GQL translator uses this set to classify `x.key` property accesses
/// as edge- vs node-properties, independently of how the edge is lowered (a leaf
/// `EdgeScan`, a `RelationScan`, or inside a `PathScan`).
pub(crate) fn collect_gql_edge_variables(
    path: &PathPatternExpression,
    edge_vars: &mut HashSet<String>,
) {
    match path {
        PathPatternExpression::Factor(f) => collect_edge_vars_factor(f, edge_vars),
        PathPatternExpression::Concat { children }
        | PathPatternExpression::Alternative { children }
        | PathPatternExpression::Multiset { children } => {
            for child in children {
                collect_gql_edge_variables(child, edge_vars);
            }
        }
    }
}

/// Edge-variable counterpart of [`collect_factor_vars`].
fn collect_edge_vars_factor(factor: &PathFactor, edge_vars: &mut HashSet<String>) {
    match factor {
        PathFactor::Primary(p) => collect_edge_vars_primary(p, edge_vars),
        PathFactor::Optional(inner) | PathFactor::Quantified { inner, .. } => {
            collect_edge_vars_factor(inner, edge_vars)
        }
    }
}

/// Edge-variable counterpart of [`collect_primary_vars`].
fn collect_edge_vars_primary(primary: &PathPrimary, edge_vars: &mut HashSet<String>) {
    match primary {
        PathPrimary::Element(ElementPattern::Edge(EdgePattern::Full(full))) => {
            if let Some(id) = &full_edge_filler(full).variable {
                edge_vars.insert(id.0.clone());
            }
        }
        // Node elements and abbreviated (variable-less) edges bind no edge variable.
        PathPrimary::Element(_) => {}
        PathPrimary::Parenthesized(p) => collect_gql_edge_variables(&p.expression, edge_vars),
    }
}

/// Assigns each collected variable a bit in `reg`, once per name in first-occurrence order. The
/// kind is `List` if the name occurs under a counter anywhere (list dominates), else `Node`.
/// Assigning each name exactly once with its final kind avoids the scalar-before-list conflict.
pub(crate) fn register_collected_variables(
    occurrences: &[(String, bool)],
    reg: &mut VariableRegistry,
) -> Result<(), PathExtractorError> {
    let mut is_list: HashMap<&str, bool> = HashMap::new();
    for (name, under_counter) in occurrences {
        *is_list.entry(name).or_insert(false) |= under_counter;
    }
    let mut seen: HashSet<&str> = HashSet::new();
    for (name, _) in occurrences {
        if seen.insert(name) {
            let kind = if is_list[name.as_str()] {
                VarKind::List
            } else {
                VarKind::Node
            };
            reg.get_or_assign(name, kind)?;
        }
    }
    Ok(())
}

/// Recursive worker for [`collect_gql_path_variables`] over a [`PathPatternExpression`].
fn collect_path_vars(
    path: &PathPatternExpression,
    under_counter: bool,
    occurrences: &mut Vec<(String, bool)>,
) {
    match path {
        PathPatternExpression::Factor(f) => collect_factor_vars(f, under_counter, occurrences),
        PathPatternExpression::Concat { children }
        | PathPatternExpression::Alternative { children }
        | PathPatternExpression::Multiset { children } => {
            for child in children {
                collect_path_vars(child, under_counter, occurrences);
            }
        }
    }
}

/// Collects variables of a [`PathFactor`], turning `under_counter` on inside a counting quantifier.
fn collect_factor_vars(
    factor: &PathFactor,
    under_counter: bool,
    occurrences: &mut Vec<(String, bool)>,
) {
    match factor {
        PathFactor::Primary(p) => collect_primary_vars(p, under_counter, occurrences),
        // `?` binds at most one match — it does not make a variable a list.
        PathFactor::Optional(inner) => collect_factor_vars(inner, under_counter, occurrences),
        // Any counting quantifier (`*`, `+`, `{m,n}`) makes enclosed variables lists.
        PathFactor::Quantified { inner, .. } => collect_factor_vars(inner, true, occurrences),
    }
}

/// Collects variables of a [`PathPrimary`], including a parenthesised sub-path's subpath variable.
fn collect_primary_vars(
    primary: &PathPrimary,
    under_counter: bool,
    occurrences: &mut Vec<(String, bool)>,
) {
    match primary {
        PathPrimary::Element(e) => collect_element_vars(e, under_counter, occurrences),
        PathPrimary::Parenthesized(p) => {
            if let Some(decl) = &p.variable {
                occurrences.push((decl.name.0.clone(), under_counter));
            }
            collect_path_vars(&p.expression, under_counter, occurrences);
        }
    }
}

/// Records the variable bound on a node or edge element, if any (abbreviated edges carry none).
fn collect_element_vars(
    element: &ElementPattern,
    under_counter: bool,
    occurrences: &mut Vec<(String, bool)>,
) {
    let filler = match element {
        ElementPattern::Node(node) => &node.filler,
        ElementPattern::Edge(EdgePattern::Full(full)) => full_edge_filler(full),
        ElementPattern::Edge(EdgePattern::Abbreviated(_)) => return,
    };
    if let Some(id) = &filler.variable {
        occurrences.push((id.0.clone(), under_counter));
    }
}

/// Returns the [`ElementPatternFiller`] of any [`FullEdgePattern`] variant.
fn full_edge_filler(full: &FullEdgePattern) -> &ElementPatternFiller {
    match full {
        FullEdgePattern::PointingRight(f)
        | FullEdgePattern::PointingLeft(f)
        | FullEdgePattern::Undirected(f)
        | FullEdgePattern::AnyDirection(f)
        | FullEdgePattern::LeftOrRight(f)
        | FullEdgePattern::LeftOrUndirected(f)
        | FullEdgePattern::UndirectedOrRight(f) => f,
    }
}

/// Convert a signed GQL quantifier bound to an unsigned repetition count,
/// rejecting negative values and bounds that don't fit in `u32`.
fn nonneg(n: i128) -> Result<u32, PathExtractorError> {
    if n < 0 {
        Err(PathExtractorError::InternalError(format!(
            "negative quantifier bound: {n}"
        )))
    } else if n > u32::MAX as i128 {
        Err(PathExtractorError::InternalError(format!(
            "quantifier bound too large: {n}"
        )))
    } else {
        Ok(n as u32)
    }
}

#[cfg(test)]
mod gql_tests {
    use super::*;
    use crate::gql::ast::{
        EdgePattern, ElementPattern, ElementPatternFiller, ElementPatternPredicate,
        ElementPropertySpecification, Expression, ExpressionTerm, FullEdgePattern,
        GraphPatternQuantifier, Ident, IsLabelExpression, LabelAlternative, LabelAtom,
        LabelInclusion, NodePattern, ParenthesizedPathPatternExpression, PathFactor,
        PathPatternExpression, PathPrimary, PropertyKeyValuePair, PropertyKeyValuePairList,
        SubpathVariableDeclaration,
    };
    use crate::storage::node::{HexNodeConverter, Node, NodeType, from_wikidata_id};
    use GraphPatternQuantifier::{Fixed, General, Plus, Star};

    /// Minimal `GraphDB` for NFA-construction tests. Only `data_value_to_graph_node` is exercised.
    struct MockGraphDB;
    impl GraphDB for MockGraphDB {
        fn subject_object_by_predicate(&self, _: GraphNode) -> (&[GraphNode], &[GraphNode]) {
            (&[], &[])
        }
        fn object_by_subject_predicate(&self, _: GraphNode, _: GraphNode) -> &[GraphNode] {
            &[]
        }
        fn object_edge_by_subject_predicate(
            &self,
            _: GraphNode,
            _: GraphNode,
        ) -> (&[GraphNode], &[GraphNode]) {
            (&[], &[])
        }
        fn subject_by_predicate_object(&self, _: GraphNode, _: GraphNode) -> &[GraphNode] {
            &[]
        }
        fn edge_labels(&self) -> Vec<GraphNode> {
            Vec::new()
        }
        fn data_value_to_graph_node(&self, dv: &DataValue) -> GraphNode {
            match dv {
                DataValue::WikidataidP(n) => from_wikidata_id(*n, NodeType::WikidataidP),
                DataValue::WikidataidQ(n) => from_wikidata_id(*n, NodeType::WikidataidQ),
                _ => panic!("test mock only handles Wikidata P/Q ids"),
            }
        }
        fn node_matches_label(&self, node: GraphNode, label: GraphNode) -> bool {
            is_wildcard(label) || node == label
        }
    }

    // ── AST builders ──────────────────────────────────────────────────────────────────────────

    fn ident(name: &str) -> Ident {
        Ident(name.to_string())
    }

    fn single_label(name: &str) -> IsLabelExpression {
        IsLabelExpression {
            expression: LabelInclusion {
                head: LabelAlternative {
                    head: LabelAtom::Ident {
                        colon: true,
                        name: ident(name),
                    },
                    alternatives: vec![],
                },
                tail: vec![],
            },
        }
    }

    fn filler(var: Option<&str>, label: Option<&str>) -> ElementPatternFiller {
        ElementPatternFiller {
            variable: var.map(ident),
            label: label.map(single_label),
            predicate: None,
        }
    }

    /// A node `(var :label {key: int})` carrying an inline property spec, so it compiles to a
    /// constraint sentinel.
    fn prop_node(
        var: Option<&str>,
        label: Option<&str>,
        key: &str,
        value: i128,
    ) -> PathPatternExpression {
        let mut f = filler(var, label);
        f.predicate = Some(ElementPatternPredicate::Properties(
            ElementPropertySpecification {
                pairs: PropertyKeyValuePairList {
                    pairs: vec![PropertyKeyValuePair {
                        key: ident(key),
                        value: Expression::Term(ExpressionTerm::Int(value)),
                    }],
                },
            },
        ));
        PathPatternExpression::Factor(PathFactor::Primary(PathPrimary::Element(
            ElementPattern::Node(NodePattern { filler: f }),
        )))
    }

    /// A node `(var :label)` (both optional).
    fn node(var: Option<&str>, label: Option<&str>) -> PathPatternExpression {
        PathPatternExpression::Factor(PathFactor::Primary(PathPrimary::Element(
            ElementPattern::Node(NodePattern {
                filler: filler(var, label),
            }),
        )))
    }

    /// A forward edge `-[var :label]->` (both optional).
    fn edge_right(var: Option<&str>, label: Option<&str>) -> PathPatternExpression {
        PathPatternExpression::Factor(PathFactor::Primary(PathPrimary::Element(
            ElementPattern::Edge(EdgePattern::Full(FullEdgePattern::PointingRight(filler(
                var, label,
            )))),
        )))
    }

    /// A left-pointing edge `<-[var :label]-` (both optional).
    fn edge_left(var: Option<&str>, label: Option<&str>) -> PathPatternExpression {
        PathPatternExpression::Factor(PathFactor::Primary(PathPrimary::Element(
            ElementPattern::Edge(EdgePattern::Full(FullEdgePattern::PointingLeft(filler(
                var, label,
            )))),
        )))
    }

    fn concat(children: Vec<PathPatternExpression>) -> PathPatternExpression {
        PathPatternExpression::Concat { children }
    }

    fn alternation(children: Vec<PathPatternExpression>) -> PathPatternExpression {
        PathPatternExpression::Alternative { children }
    }

    /// A parenthesised group (no subpath variable), usable as a quantifier target.
    fn group(inner: PathPatternExpression) -> PathPatternExpression {
        PathPatternExpression::Factor(PathFactor::Primary(PathPrimary::Parenthesized(
            ParenthesizedPathPatternExpression {
                variable: None,
                expression: Box::new(inner),
            },
        )))
    }

    /// A parenthesised sub-path bound to subpath variable `var` (`var = (...)`).
    fn subpath(var: &str, inner: PathPatternExpression) -> PathPatternExpression {
        PathPatternExpression::Factor(PathFactor::Primary(PathPrimary::Parenthesized(
            ParenthesizedPathPatternExpression {
                variable: Some(SubpathVariableDeclaration { name: ident(var) }),
                expression: Box::new(inner),
            },
        )))
    }

    fn quantified(
        inner: PathPatternExpression,
        quant: GraphPatternQuantifier,
    ) -> PathPatternExpression {
        let PathPatternExpression::Factor(factor) = inner else {
            panic!("quantified expects a Factor");
        };
        PathPatternExpression::Factor(PathFactor::Quantified {
            quantifier: quant,
            inner: Box::new(factor),
        })
    }

    fn optional(inner: PathPatternExpression) -> PathPatternExpression {
        let PathPatternExpression::Factor(factor) = inner else {
            panic!("optional expects a Factor");
        };
        PathPatternExpression::Factor(PathFactor::Optional(Box::new(factor)))
    }

    fn p(num: u64) -> Node {
        from_wikidata_id(num, NodeType::WikidataidP)
    }
    fn q(num: u64) -> Node {
        from_wikidata_id(num, NodeType::WikidataidQ)
    }

    // ── Automaton inspection (kind-aware) ───────────────────────────────────────────────────────

    /// A node-kind symbol for [`accepts`].
    fn nn(label: Node) -> (Node, TransitionKind) {
        (label, TransitionKind::Node)
    }
    /// An edge-kind symbol for [`accepts`].
    fn ee(label: Node) -> (Node, TransitionKind) {
        (label, TransitionKind::Edge)
    }
    /// The wildcard label.
    fn wc() -> Node {
        wildcard_label()
    }

    fn registry_for(path: &PathPatternExpression) -> VariableRegistry {
        let mut reg = VariableRegistry::new();
        register_gql_path_variables(path, &mut reg).unwrap();
        reg
    }

    /// Builds the UFA for `path` plus the registry (so tests can resolve variable masks).
    fn build(path: &PathPatternExpression) -> (UFA, VariableRegistry) {
        let reg = registry_for(path);
        let ufa = UFA::from_gql_path_with_vars(path, &MockGraphDB, &reg).unwrap();
        (ufa, reg)
    }

    /// Total number of transitions (counting parallel targets).
    fn transition_count(ufa: &UFA) -> usize {
        ufa.nodes
            .values()
            .map(|node| node.out_trans.values().map(|t| t.len()).sum::<usize>())
            .sum()
    }

    /// All distinct var_sets of transitions matching `(label, kind)`, sorted.
    fn var_sets_for(ufa: &UFA, label: Node, kind: TransitionKind) -> Vec<u64> {
        let mut v: Vec<u64> = ufa
            .nodes
            .values()
            .flat_map(|node| node.out_trans.keys())
            .filter(|edge| edge.label == label && edge.kind == kind)
            .map(|edge| edge.var_set)
            .collect::<HashSet<_>>()
            .into_iter()
            .collect();
        v.sort_unstable();
        v
    }

    /// The single var_set of transitions matching `(label, kind)`; panics if none or if they differ.
    fn var_set_for(ufa: &UFA, label: Node, kind: TransitionKind) -> u64 {
        let sets = var_sets_for(ufa, label, kind);
        assert_eq!(
            sets.len(),
            1,
            "expected one var_set for ({label:?}, {kind:?}), got {sets:?}"
        );
        sets[0]
    }

    /// Whether a transition with exactly `(label, var_set, kind)` exists anywhere.
    fn has_transition(ufa: &UFA, label: Node, var_set: u64, kind: TransitionKind) -> bool {
        ufa.nodes
            .values()
            .flat_map(|node| node.out_trans.keys())
            .any(|edge| edge.label == label && edge.var_set == var_set && edge.kind == kind)
    }

    /// Whether some accepting state is reachable from an initial state — i.e. the
    /// language is non-empty — ignoring transition labels.
    fn is_nonempty(ufa: &UFA) -> bool {
        let mut seen: HashSet<UFANodeID> = ufa.initial_nodes.iter().copied().collect();
        let mut work: Vec<UFANodeID> = seen.iter().copied().collect();
        while let Some(s) = work.pop() {
            if ufa.accepting_nodes.contains(&s) {
                return true;
            }
            for tgts in ufa.nodes[&s].out_trans.values() {
                for &t in tgts {
                    if seen.insert(t) {
                        work.push(t);
                    }
                }
            }
        }
        false
    }

    /// Simulates the automaton over a word of `(label, kind)` symbols (var_sets ignored).
    fn accepts(ufa: &UFA, word: &[(Node, TransitionKind)]) -> bool {
        let mut current = ufa.initial_nodes.clone();
        for &(label, kind) in word {
            let mut next = HashSet::new();
            for &state in &current {
                for (edge, tgts) in &ufa.nodes[&state].out_trans {
                    if edge.label == label && edge.kind == kind {
                        next.extend(tgts.iter().copied());
                    }
                }
            }
            current = next;
        }
        current.iter().any(|id| ufa.accepting_nodes.contains(id))
    }

    // ── Node merge ──────────────────────────────────────────────────────────────────────────────

    #[test]
    fn node_alternation_merges_with_preceding_node() {
        // (x:P31) ((y:P31) | (z) | (u:P32))
        //   → ({x,y}:P31) | ({x,z}:P31) | ({x,u}: P31 ∧ P32)
        // The u-branch is no longer a conflict: a node may carry both P31 and P32, so
        // the merge interns a two-label constraint sentinel instead of dead-ending.
        let path = concat(vec![
            node(Some("x"), Some("P31")),
            alternation(vec![
                node(Some("y"), Some("P31")),
                node(Some("z"), None),
                node(Some("u"), Some("P32")),
            ]),
        ]);
        let (ufa, reg) = build(&path);
        let (x, y, z, u) = (
            reg.mask_of("x").unwrap(),
            reg.mask_of("y").unwrap(),
            reg.mask_of("z").unwrap(),
            reg.mask_of("u").unwrap(),
        );
        let mut want = vec![x | y, x | z];
        want.sort_unstable();
        assert_eq!(var_sets_for(&ufa, p(31), TransitionKind::Node), want);
        // The u-branch merged into a two-label sentinel, not a plain P32 transition.
        assert!(var_sets_for(&ufa, p(32), TransitionKind::Node).is_empty());
        assert_eq!(ufa.constraints().len(), 1);
        let spec = &ufa.constraints()[0];
        assert_eq!(spec.kind, TransitionKind::Node);
        assert!(spec.labels.contains(&p(31)) && spec.labels.contains(&p(32)));
        assert_eq!(spec.labels.len(), 2);
        assert_eq!(
            var_set_for(&ufa, constraint_sentinel(0), TransitionKind::Node),
            x | u
        );
        assert!(accepts(&ufa, &[nn(p(31))]));
        assert!(!accepts(&ufa, &[nn(p(32))]));
    }

    #[test]
    fn three_consecutive_nodes_merge() {
        // (a:P31)(b)(c:P31) → one Node[P31, {a,b,c}]
        let path = concat(vec![
            node(Some("a"), Some("P31")),
            node(Some("b"), None),
            node(Some("c"), Some("P31")),
        ]);
        let (ufa, reg) = build(&path);
        let mask =
            reg.mask_of("a").unwrap() | reg.mask_of("b").unwrap() | reg.mask_of("c").unwrap();
        assert_eq!(var_set_for(&ufa, p(31), TransitionKind::Node), mask);
        assert_eq!(transition_count(&ufa), 1);
    }

    #[test]
    fn consecutive_node_labels_intersect() {
        // (:P31)(:P32): a node position that must satisfy both labels. Distinct node
        // labels are not a contradiction (a node may carry both) — they merge into a
        // single two-label constraint sentinel, so the language is non-empty.
        let path = concat(vec![node(None, Some("P31")), node(None, Some("P32"))]);
        let (ufa, _) = build(&path);
        assert_eq!(transition_count(&ufa), 1);
        assert_eq!(ufa.constraints().len(), 1);
        let spec = &ufa.constraints()[0];
        assert_eq!(spec.kind, TransitionKind::Node);
        assert_eq!(spec.labels.len(), 2);
        assert!(spec.labels.contains(&p(31)) && spec.labels.contains(&p(32)));
        assert!(spec.pairs.is_empty() && spec.wheres.is_empty());
        // No plain single-label transition survives; the merged transition is a sentinel.
        assert!(var_sets_for(&ufa, p(31), TransitionKind::Node).is_empty());
        assert!(var_sets_for(&ufa, p(32), TransitionKind::Node).is_empty());
        assert!(is_nonempty(&ufa));
    }

    #[test]
    fn starred_subpath_tail_label_meets_endpoint_stays_nonempty() {
        // Regression for the reported empty-automaton bug:
        //   (:P30) ( () -[:P197]-> (:P31) )* (:P32)
        // Every accepting path merges two distinct node labels — the zero-iteration
        // branch merges the start (:P30) with the endpoint (:P32); each ≥1-iteration
        // branch merges the star's tail (:P31) with (:P32). Those merges are
        // intersections (a node may hold both labels), so the automaton is non-empty
        // and interns two-label constraints instead of collapsing to the empty language.
        let group_inner = concat(vec![
            node(None, None),
            edge_right(None, Some("P197")),
            node(None, Some("P31")),
        ]);
        let path = concat(vec![
            node(None, Some("P30")),
            quantified(group(group_inner), Star),
            node(None, Some("P32")),
        ]);
        let (ufa, _) = build(&path);
        assert!(
            is_nonempty(&ufa),
            "the intersected automaton must be non-empty"
        );
        assert!(
            ufa.constraints()
                .iter()
                .any(|s| s.kind == TransitionKind::Node && s.labels.len() == 2),
            "a two-label node constraint must be interned"
        );
    }

    #[test]
    fn wildcard_loses_to_specific_label() {
        // (z)(x:P31) → Node[P31, {x,z}]; no bare-wildcard node survives.
        let path = concat(vec![node(Some("z"), None), node(Some("x"), Some("P31"))]);
        let (ufa, reg) = build(&path);
        assert_eq!(
            var_set_for(&ufa, p(31), TransitionKind::Node),
            reg.mask_of("x").unwrap() | reg.mask_of("z").unwrap()
        );
        assert!(var_sets_for(&ufa, wc(), TransitionKind::Node).is_empty());
    }

    // ── Edge merge (symmetric) ──────────────────────────────────────────────────────────────────

    #[test]
    fn edge_alternation_merges() {
        // -[a:P31]-> (-[b:P31]-> | -[c]-> | -[d:P32]->) → Edge[P31,{a,b}], Edge[P31,{a,c}]; d conflicts.
        let path = concat(vec![
            edge_right(Some("a"), Some("P31")),
            alternation(vec![
                edge_right(Some("b"), Some("P31")),
                edge_right(Some("c"), None),
                edge_right(Some("d"), Some("P32")),
            ]),
        ]);
        let (ufa, reg) = build(&path);
        let (a, b, c) = (
            reg.mask_of("a").unwrap(),
            reg.mask_of("b").unwrap(),
            reg.mask_of("c").unwrap(),
        );
        let mut want = vec![a | b, a | c];
        want.sort_unstable();
        assert_eq!(var_sets_for(&ufa, p(31), TransitionKind::Edge), want);
        assert!(var_sets_for(&ufa, p(32), TransitionKind::Edge).is_empty());
        assert!(accepts(&ufa, &[nn(wc()), ee(p(31)), nn(wc())]));
    }

    #[test]
    fn conflicting_consecutive_edges_is_empty_language() {
        let path = concat(vec![
            edge_right(None, Some("P31")),
            edge_right(None, Some("P32")),
        ]);
        let (ufa, _) = build(&path);
        assert!(!accepts(&ufa, &[nn(wc()), ee(p(31)), nn(wc())]));
        assert!(!accepts(&ufa, &[nn(wc()), ee(p(32)), nn(wc())]));
    }

    #[test]
    fn opposite_direction_wildcard_edges_do_not_merge() {
        // `-[]-> <-[]-` : two consecutive edge-kind transitions in opposite directions. They can
        // never be satisfied by a single edge step, so the merged run is a dead end — no accepting
        // run over one forward or one reverse edge, and no surviving edge transition.
        let path = concat(vec![edge_right(None, None), edge_left(None, None)]);
        let (ufa, _) = build(&path);
        assert!(!accepts(&ufa, &[nn(wc()), ee(wc()), nn(wc())]));
        assert!(!accepts(&ufa, &[nn(wc()), ee(wc().reverse()), nn(wc())]));
        assert!(var_sets_for(&ufa, wc(), TransitionKind::Edge).is_empty());
        assert!(var_sets_for(&ufa, wc().reverse(), TransitionKind::Edge).is_empty());
    }

    // ── Constraint registry pruning ──────────────────────────────────────────────────────────────

    #[test]
    fn merged_constraint_prunes_orphaned_spec() {
        // (({amount: 5}) (:P31) -[]-> ())+ : the two consecutive nodes merge into a single
        // conjoined constraint (label P31 ∧ amount:5), orphaning the amount-only spec. The
        // registry must keep only the live merged constraint, so exactly one constraint-child
        // plan is built downstream.
        let inner = concat(vec![
            prop_node(None, None, "amount", 5),
            node(None, Some("P31")),
            edge_right(None, None),
            node(None, None),
        ]);
        let path = quantified(group(inner), Plus);
        let (ufa, _) = build(&path);
        assert_eq!(ufa.constraints().len(), 1);
        let spec = &ufa.constraints()[0];
        assert_eq!(spec.kind, TransitionKind::Node);
        assert_eq!(spec.labels, vec![p(31)]);
        assert_eq!(spec.pairs.len(), 1);
        // Every constraint sentinel still points inside the compacted registry.
        for node in ufa.nodes.values() {
            for edge in node.out_trans.keys() {
                if is_constraint(edge.label) {
                    assert!((constraint_id(edge.label) as usize) < ufa.constraints().len());
                }
            }
        }
    }

    // ── Alternation / structure ─────────────────────────────────────────────────────────────────

    #[test]
    fn node_edge_node_alternates() {
        // (a)-[e:P31]->(b) → Node[wc,{a}] · Edge[P31,{e}] · Node[wc,{b}]
        let path = concat(vec![
            node(Some("a"), None),
            edge_right(Some("e"), Some("P31")),
            node(Some("b"), None),
        ]);
        let (ufa, reg) = build(&path);
        assert_eq!(
            var_set_for(&ufa, p(31), TransitionKind::Edge),
            reg.mask_of("e").unwrap()
        );
        let mut want = vec![reg.mask_of("a").unwrap(), reg.mask_of("b").unwrap()];
        want.sort_unstable();
        assert_eq!(var_sets_for(&ufa, wc(), TransitionKind::Node), want);
        assert_eq!(transition_count(&ufa), 3);
        assert!(accepts(&ufa, &[nn(wc()), ee(p(31)), nn(wc())]));
        assert!(!accepts(&ufa, &[nn(wc())]));
    }

    #[test]
    fn labeled_endpoints() {
        // (a:Q5)-[e:P31]->(b:Q8)
        let path = concat(vec![
            node(Some("a"), Some("Q5")),
            edge_right(Some("e"), Some("P31")),
            node(Some("b"), Some("Q8")),
        ]);
        let (ufa, reg) = build(&path);
        assert_eq!(
            var_set_for(&ufa, q(5), TransitionKind::Node),
            reg.mask_of("a").unwrap()
        );
        assert_eq!(
            var_set_for(&ufa, p(31), TransitionKind::Edge),
            reg.mask_of("e").unwrap()
        );
        assert_eq!(
            var_set_for(&ufa, q(8), TransitionKind::Node),
            reg.mask_of("b").unwrap()
        );
        assert!(accepts(&ufa, &[nn(q(5)), ee(p(31)), nn(q(8))]));
    }

    #[test]
    fn reverse_edge_flips_label() {
        let path = edge_left(Some("e"), Some("P31"));
        let (ufa, _) = build(&path);
        assert!(accepts(&ufa, &[nn(wc()), ee(p(31).reverse()), nn(wc())]));
        assert!(!accepts(&ufa, &[nn(wc()), ee(p(31)), nn(wc())]));
    }

    // ── Wrap ────────────────────────────────────────────────────────────────────────────────────

    #[test]
    fn bare_edge_gets_wildcard_endpoint_nodes() {
        // -[e:P31]-> → Node[wc,{}] · Edge[P31,{e}] · Node[wc,{}]
        let path = edge_right(Some("e"), Some("P31"));
        let (ufa, reg) = build(&path);
        assert_eq!(
            var_set_for(&ufa, p(31), TransitionKind::Edge),
            reg.mask_of("e").unwrap()
        );
        assert_eq!(var_set_for(&ufa, wc(), TransitionKind::Node), 0);
        assert_eq!(transition_count(&ufa), 3);
        assert!(accepts(&ufa, &[nn(wc()), ee(p(31)), nn(wc())]));
    }

    #[test]
    fn single_node_zero_edges() {
        // (a) → one Node[wc,{a}]
        let path = node(Some("a"), None);
        let (ufa, reg) = build(&path);
        assert_eq!(
            var_set_for(&ufa, wc(), TransitionKind::Node),
            reg.mask_of("a").unwrap()
        );
        assert_eq!(transition_count(&ufa), 1);
        assert!(accepts(&ufa, &[nn(wc())]));
        assert!(!accepts(&ufa, &[]));
        assert!(!accepts(&ufa, &[nn(wc()), nn(wc())]));
    }

    // ── Quantifiers ─────────────────────────────────────────────────────────────────────────────

    #[test]
    fn star_inner_node_merges() {
        // ((y)-[]->(z))*
        let inner = concat(vec![
            node(Some("y"), None),
            edge_right(Some("e"), None),
            node(Some("z"), None),
        ]);
        let (ufa, reg) = build(&quantified(group(inner), Star));
        let (y, z) = (reg.mask_of("y").unwrap(), reg.mask_of("z").unwrap());
        assert!(accepts(&ufa, &[nn(wc())])); // 0 iterations → single node
        assert!(accepts(&ufa, &[nn(wc()), ee(wc()), nn(wc())])); // 1 iteration
        assert!(accepts(
            &ufa,
            &[nn(wc()), ee(wc()), nn(wc()), ee(wc()), nn(wc())]
        )); // 2 iterations
        assert!(has_transition(&ufa, wc(), y | z, TransitionKind::Node)); // merged inner node
    }

    #[test]
    fn star_with_endpoints_merges_all_boundary_cases() {
        // (x) ((y)-[]->(z))* (v) — the boundary merges are *positional*, not "all x/y / all z/v":
        //   0 iterations → one node {x,v};   start node {x,y};   end node {z,v};   inner node {y,z}.
        // Each is a separate transition in the final automaton.
        let body = concat(vec![
            node(Some("y"), None),
            edge_right(Some("e"), None),
            node(Some("z"), None),
        ]);
        let path = concat(vec![
            node(Some("x"), None),
            quantified(group(body), Star),
            node(Some("v"), None),
        ]);
        let (ufa, reg) = build(&path);
        let (x, y, z, v) = (
            reg.mask_of("x").unwrap(),
            reg.mask_of("y").unwrap(),
            reg.mask_of("z").unwrap(),
            reg.mask_of("v").unwrap(),
        );
        let mut want = vec![x | v, x | y, z | v, y | z];
        want.sort_unstable();
        assert_eq!(var_sets_for(&ufa, wc(), TransitionKind::Node), want);
        assert!(accepts(&ufa, &[nn(wc())])); // 0 iterations: single node {x,v}
        assert!(accepts(&ufa, &[nn(wc()), ee(wc()), nn(wc())])); // 1 iteration
        assert!(accepts(
            &ufa,
            &[nn(wc()), ee(wc()), nn(wc()), ee(wc()), nn(wc())]
        )); // 2 iterations
    }

    #[test]
    fn plus_requires_at_least_one_edge() {
        let inner = concat(vec![
            node(Some("y"), None),
            edge_right(Some("e"), Some("P31")),
            node(Some("z"), None),
        ]);
        let (ufa, _) = build(&quantified(group(inner), Plus));
        assert!(!accepts(&ufa, &[nn(wc())]));
        assert!(accepts(&ufa, &[nn(wc()), ee(p(31)), nn(wc())]));
        assert!(accepts(
            &ufa,
            &[nn(wc()), ee(p(31)), nn(wc()), ee(p(31)), nn(wc())]
        ));
    }

    #[test]
    fn fixed_repeats_exactly_twice() {
        let inner = concat(vec![
            node(None, None),
            edge_right(None, Some("P31")),
            node(None, None),
        ]);
        let (ufa, _) = build(&quantified(group(inner), Fixed(2)));
        assert!(!accepts(&ufa, &[nn(wc()), ee(p(31)), nn(wc())]));
        assert!(accepts(
            &ufa,
            &[nn(wc()), ee(p(31)), nn(wc()), ee(p(31)), nn(wc())]
        ));
        assert!(!accepts(
            &ufa,
            &[
                nn(wc()),
                ee(p(31)),
                nn(wc()),
                ee(p(31)),
                nn(wc()),
                ee(p(31)),
                nn(wc())
            ]
        ));
    }

    #[test]
    fn general_bounded_range() {
        // {1,2}
        let inner = concat(vec![
            node(None, None),
            edge_right(None, Some("P31")),
            node(None, None),
        ]);
        let (ufa, _) = build(&quantified(group(inner), General(Some(1), Some(2))));
        assert!(!accepts(&ufa, &[nn(wc())]));
        assert!(accepts(&ufa, &[nn(wc()), ee(p(31)), nn(wc())]));
        assert!(accepts(
            &ufa,
            &[nn(wc()), ee(p(31)), nn(wc()), ee(p(31)), nn(wc())]
        ));
        assert!(!accepts(
            &ufa,
            &[
                nn(wc()),
                ee(p(31)),
                nn(wc()),
                ee(p(31)),
                nn(wc()),
                ee(p(31)),
                nn(wc())
            ]
        ));
    }

    #[test]
    fn optional_zero_or_one_edge() {
        // ((a)-[e:P31]->(b))?
        let inner = concat(vec![
            node(Some("a"), None),
            edge_right(Some("e"), Some("P31")),
            node(Some("b"), None),
        ]);
        let (ufa, _) = build(&optional(group(inner)));
        assert!(accepts(&ufa, &[nn(wc())])); // skipped
        assert!(accepts(&ufa, &[nn(wc()), ee(p(31)), nn(wc())])); // taken
        assert!(!accepts(
            &ufa,
            &[nn(wc()), ee(p(31)), nn(wc()), ee(p(31)), nn(wc())]
        ));
    }

    // ── Subpath variable ────────────────────────────────────────────────────────────────────────

    #[test]
    fn subpath_variable_on_inner_transition() {
        // p = (-[e:P31]->) — p's bit on the edge transition alongside e's.
        let (ufa, reg) = build(&subpath("p", edge_right(Some("e"), Some("P31"))));
        assert_eq!(
            var_set_for(&ufa, p(31), TransitionKind::Edge),
            reg.mask_of("p").unwrap() | reg.mask_of("e").unwrap()
        );
    }

    // ── Combined / complex ──────────────────────────────────────────────────────────────────────

    #[test]
    fn complex_combination_builds_alternating_dfa() {
        // (x) ((a:P31)|(b))? (-[e:P5]->(c))* (y)
        let path = concat(vec![
            node(Some("x"), None),
            optional(group(alternation(vec![
                node(Some("a"), Some("P31")),
                node(Some("b"), None),
            ]))),
            quantified(
                group(concat(vec![
                    edge_right(Some("e"), Some("P5")),
                    node(Some("c"), None),
                ])),
                Star,
            ),
            node(Some("y"), None),
        ]);
        let (ufa, _) = build(&path);
        assert!(ufa.is_dfa());
        assert!(accepts(&ufa, &[nn(wc())]));
        assert!(accepts(&ufa, &[nn(wc()), ee(p(5)), nn(wc())]));
    }

    // ── Variable classification (registry) ──────────────────────────────────────────────────────

    #[test]
    fn classify_counters_as_list_optional_as_node() {
        for quant in [Star, Plus, Fixed(2), General(Some(0), Some(1))] {
            let path = quantified(edge_right(Some("e"), Some("P31")), quant);
            assert_eq!(registry_for(&path).is_list("e"), Some(true));
        }
        let opt = optional(edge_right(Some("e"), Some("P31")));
        assert_eq!(registry_for(&opt).is_list("e"), Some(false));
        assert_eq!(
            registry_for(&edge_right(Some("e"), Some("P31"))).is_list("e"),
            Some(false)
        );
    }

    #[test]
    fn list_dominates_across_patterns() {
        let scalar = node(Some("a"), Some("Q5"));
        let starred = quantified(edge_right(Some("a"), Some("P31")), Star);
        let mut occ = Vec::new();
        collect_gql_path_variables(&scalar, &mut occ);
        collect_gql_path_variables(&starred, &mut occ);
        let mut reg = VariableRegistry::new();
        register_collected_variables(&occ, &mut reg).unwrap();
        assert_eq!(reg.is_list("a"), Some(true));
    }

    // ── Machinery sanity ────────────────────────────────────────────────────────────────────────

    #[test]
    fn from_gql_path_result_is_dfa() {
        let path = concat(vec![
            node(Some("a"), None),
            edge_right(Some("e"), Some("P31")),
            node(Some("b"), None),
        ]);
        assert!(build(&path).0.is_dfa());
    }

    #[test]
    fn accepts_zero_edge_path_detects_node_only_paths() {
        // `(a)` — a single node, zero edges: a zero-edge path (the All-seeding guard case).
        assert!(build(&node(Some("a"), None)).0.accepts_zero_edge_path());
        // `(a)-[e:P31]->(b)` — every accepting path traverses an edge.
        let with_edge = concat(vec![
            node(Some("a"), None),
            edge_right(Some("e"), Some("P31")),
            node(Some("b"), None),
        ]);
        assert!(!build(&with_edge).0.accepts_zero_edge_path());
    }

    #[test]
    fn minimize_is_idempotent() {
        let inner = concat(vec![
            node(Some("y"), None),
            edge_right(None, Some("P31")),
            node(Some("z"), None),
        ]);
        let ufa = build(&quantified(group(inner), Star)).0;
        let again = ufa.minimize();
        assert_eq!(ufa.nodes.len(), again.nodes.len());
        assert!(again.is_dfa());
    }

    #[test]
    fn minimize_determinises_ambiguous_nfa() {
        // init has two P31 edge-transitions to two accepting sinks; minimize must determinise.
        let mut nfa = UFA::new();
        let init = nfa.add_node();
        let a = nfa.add_node();
        let b = nfa.add_node();
        nfa.add_trans(init, UFAEdge::new(p(31), TransitionKind::Edge), a);
        nfa.add_trans(init, UFAEdge::new(p(31), TransitionKind::Edge), b);
        nfa.initial_nodes.insert(init);
        nfa.accepting_nodes.insert(a);
        nfa.accepting_nodes.insert(b);
        assert!(!nfa.is_dfa());

        let min = nfa.minimize();
        assert!(min.is_dfa());
        assert!(accepts(&min, &[ee(p(31))]));
        assert!(!accepts(&min, &[]));
        assert!(!accepts(&min, &[ee(p(31)), ee(p(31))]));
    }

    #[test]
    fn disable_empty_word_removes_only_epsilon() {
        // A reflexive automaton (initial state accepting) accepts ε *and* `P31`. The alternating
        // GQL construction never yields a reflexive automaton (the wrap forces ≥1 node), but one
        // constructed directly can — `disable_empty_word` must drop ε and keep the non-empty word.
        let mut ufa = UFA::new();
        let init = ufa.add_node();
        let acc = ufa.add_node();
        ufa.add_trans(init, UFAEdge::new(p(31), TransitionKind::Edge), acc);
        ufa.initial_nodes.insert(init);
        ufa.accepting_nodes.insert(init); // ε in the language
        ufa.accepting_nodes.insert(acc);
        assert!(ufa.is_reflexive());

        ufa.disable_empty_word();
        assert!(!ufa.is_reflexive());
        assert!(!accepts(&ufa, &[])); // ε removed
        assert!(accepts(&ufa, &[ee(p(31))])); // non-empty word kept
    }

    #[test]
    fn abbreviated_edge_errors() {
        let path = PathPatternExpression::Factor(PathFactor::Primary(PathPrimary::Element(
            ElementPattern::Edge(EdgePattern::Abbreviated(
                crate::gql::ast::AbbreviatedEdgePattern::RightArrow,
            )),
        )));
        assert!(matches!(
            UFA::from_gql_path(&path, &MockGraphDB),
            Err(PathExtractorError::NotImplemented(_))
        ));
    }

    #[test]
    fn to_dot_marks_node_and_edge_kinds() {
        let (ufa, reg) = build(&edge_right(Some("e"), Some("P31")));
        let dot = ufa.to_dot_with_labels(&HexNodeConverter::default(), Some(&reg));
        assert!(dot.contains("N:")); // wrap node-transitions
        assert!(dot.contains("E:")); // the edge-transition
    }

    #[test]
    fn to_dot_renders_constraint_sentinel_readably() {
        // A property-constrained node compiles to a constraint sentinel, which has no real
        // `DataValue`. The dump must render its `{key: value}` spec rather than the
        // `DataValue::Error(unknown NodeType byte …)` that resolving the sentinel would yield.
        let (ufa, reg) = build(&prop_node(Some("a"), None, "amount", 500));
        let dot = ufa.to_dot_with_labels(&HexNodeConverter::default(), Some(&reg));
        assert!(dot.contains("amount: 500"), "spec pairs must render: {dot}");
        assert!(
            !dot.contains("DataValue::Error"),
            "sentinel must not surface as an error value: {dot}"
        );
    }

    #[test]
    fn analyze_single_node_is_linear_one_step() {
        let (ufa, _) = build(&node(Some("a"), None));
        match ufa.analyze(64) {
            UfaShape::Linear(p) => {
                assert_eq!(p.steps.len(), 1);
                assert_eq!(p.steps[0].kind, TransitionKind::Node);
            }
            _ => panic!("single node should be a linear one-step path"),
        }
    }

    #[test]
    fn analyze_simple_edge_is_linear_node_edge_node() {
        let path = concat(vec![
            node(Some("a"), None),
            edge_right(Some("e"), Some("P31")),
            node(Some("b"), None),
        ]);
        let (ufa, _) = build(&path);
        match ufa.analyze(64) {
            UfaShape::Linear(p) => {
                let kinds: Vec<_> = p.steps.iter().map(|s| s.kind).collect();
                assert_eq!(
                    kinds,
                    vec![
                        TransitionKind::Node,
                        TransitionKind::Edge,
                        TransitionKind::Node
                    ]
                );
            }
            _ => panic!("simple edge should be a single linear path"),
        }
    }

    #[test]
    fn analyze_edge_alternation_is_branching() {
        let path = concat(vec![
            node(Some("a"), None),
            alternation(vec![
                edge_right(Some("e"), Some("P31")),
                edge_right(Some("e"), Some("P279")),
            ]),
            node(Some("b"), None),
        ]);
        let (ufa, _) = build(&path);
        match ufa.analyze(64) {
            UfaShape::Branching(paths) => assert_eq!(paths.len(), 2),
            _ => panic!("edge alternation should branch into two paths"),
        }
    }

    #[test]
    fn analyze_star_is_cyclic() {
        let inner = group(concat(vec![
            node(None, None),
            edge_right(Some("e"), Some("P31")),
            node(None, None),
        ]));
        let path = quantified(inner, GraphPatternQuantifier::Star);
        let (ufa, _) = build(&path);
        assert!(matches!(ufa.analyze(64), UfaShape::Cyclic));
    }

    #[test]
    fn analyze_plus_is_cyclic() {
        let inner = group(concat(vec![
            node(None, None),
            edge_right(Some("e"), Some("P31")),
            node(None, None),
        ]));
        let path = quantified(inner, GraphPatternQuantifier::Plus);
        let (ufa, _) = build(&path);
        assert!(matches!(ufa.analyze(64), UfaShape::Cyclic));
    }

    #[test]
    fn analyze_respects_path_cap() {
        let path = concat(vec![
            node(Some("a"), None),
            alternation(vec![
                edge_right(Some("e"), Some("P31")),
                edge_right(Some("e"), Some("P279")),
            ]),
            node(Some("b"), None),
        ]);
        let (ufa, _) = build(&path);
        assert!(matches!(ufa.analyze(1), UfaShape::Cyclic));
    }
}
