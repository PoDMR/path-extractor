//! Path Multiset Representation (PMR) construction and query interface.
//!
//! A [`PMR`] is a graph whose nodes are `(ufa_state, graph_node)` pairs.  It is built by
//! simulating a [`UFA`] on a graph database: starting from a set of initial graph nodes,
//! the construction follows graph edges whose labels match UFA transitions and materialises
//! every reachable `(state, node)` pair as a PMR node.
//!
//! Once built, the PMR can be queried for all `(source, target)` pairs where `source` is an
//! initial graph node and `target` is reachable via an accepting PMR path, using
//! [`PMR::compute_res_tuples`].

use super::{
    GraphDB, GraphNode, GraphNodeSet, MaterializedConstraint, UFANodeID, VariableRegistry,
    constraint_id, is_constraint, is_wildcard, wildcard_label,
    ufa::{TransitionKind, UFA},
};
use small_hash_map::SmallHashMap;
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::rc::Rc;
use std::sync::Arc;

/// The path-selection mode applied when enumerating paths over a (faithful multiset) [`PMR`].
///
/// The PMR itself always holds *all* paths; the mode only decides which of them a consumer
/// enumerates. The modes follow the selector modes of the PMR paper (arXiv:2207.13541):
///
/// - [`Any`](Self::Any): one representative path per `(source, target)` pair (today's
///   [`PMR::compute_any_path_tuples`], which picks a shortest one via BFS).
/// - [`Shortest`](Self::Shortest): the shortest path(s) per pair.
/// - [`Walk`](Self::Walk): all paths, unrestricted (may be infinite on a cyclic PMR — only safe
///   under lazy evaluation with a `LIMIT`).
/// - [`Trail`](Self::Trail): no graph **edge** repeated on a path.
/// - [`Simple`](Self::Simple): no graph **node** repeated on a path.
///
/// Only `Trail`/`Simple` are currently implemented (via [`PathEnumerator`]); the others are the
/// documented next steps and default to `Any`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum PathMode {
    /// One representative path per `(source, target)` pair (current default).
    #[default]
    Any,
    /// The shortest path(s) per `(source, target)` pair.
    Shortest,
    /// All paths, unrestricted (may be infinite on a cyclic PMR).
    Walk,
    /// No graph edge repeated on a path.
    Trail,
    /// No graph node repeated on a path.
    Simple,
}

/// Compound node identifier in a [`PMR`]: the pair of a UFA state and a graph node.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
struct PMRNodeID(UFANodeID, GraphNode);

impl PMRNodeID {
    /// Creates a new compound node ID from a UFA state and a graph node.
    fn new(ufa_node: UFANodeID, graph_node: GraphNode) -> Self {
        PMRNodeID(ufa_node, graph_node)
    }

    /// Returns the UFA state component of this node ID.
    fn get_ufa_node(&self) -> &UFANodeID {
        &self.0
    }

    /// Returns the graph node component of this node ID.
    fn get_graph_node(&self) -> &GraphNode {
        &self.1
    }
}

// impl Into<(UFANodeID, GraphNode)> for PMRNodeID {
//     fn into(self) -> (UFANodeID, GraphNode) {
//         (self.0, self.1)
//     }
// }

impl From<PMRNodeID> for (UFANodeID, GraphNode) {
    fn from(value: PMRNodeID) -> Self {
        (value.0, value.1)
    }
}

/// A single outgoing edge of a [`PMRNode`], carrying the payload needed to
/// materialise variable bindings along a path.
///
/// The PMR is a faithful multigraph: parallel edges are **not** collapsed.  Two
/// edges with the same `target` but different `var_set` (e.g. from a query
/// alternation over the same label) are kept apart, and so are two edges via
/// distinct graph edge ids.  Both are genuine distinct paths in the multiset.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct PmrOutEdge {
    /// The successor PMR node this edge points to.
    target: PMRNodeID,
    /// The bound graph object: a **graph node id** for a node-transition (stays at
    /// the same graph node) or an **edge id** for an edge-transition.  For an RDF
    /// backend without edge ids this holds the target node as a harmless placeholder
    /// (never materialised).
    id: GraphNode,
    /// Bitmask of query variables bound when this edge is traversed (see
    /// [`VariableRegistry`]).
    var_set: u64,
    /// `true` if this edge came from an **edge**-transition (traversed a real graph edge to a
    /// neighbour), `false` for a **node**-transition (stayed at the same graph node while only the
    /// UFA state advanced). Trail/Simple enumeration only counts real edge steps: a node-transition
    /// neither consumes a graph edge (Trail) nor revisits a graph node (Simple).
    is_edge_step: bool,
}

/// A node in a [`PMR`].
///
/// Outgoing edges are stored as [`out_edges`](Self::out_edges): a **multiset** of
/// [`PmrOutEdge`], the authoritative edge store carrying every payload (`id`,
/// `var_set`).  Nothing is collapsed, so all paths — and all variable bindings —
/// are preserved for every query mode.
///
/// [`in_neighbors`](Self::in_neighbors) is a pure **backward reachability index**
/// (`who points at me`) used only by `trim_bwd`.  It carries no payloads and no
/// multiplicity; this loses no path information, since every edge together with
/// its id lives on the `out_edges` side.
#[derive(Clone, PartialEq, Eq, Debug)]
struct PMRNode {
    /// The compound identifier of this node.
    id: PMRNodeID,
    /// Outgoing edges: the multiset of successor edges with payloads.
    out_edges: Vec<PmrOutEdge>,
    /// Incoming neighbours: backward reachability index only (no payloads).
    in_neighbors: HashSet<PMRNodeID>,
}

impl PMRNode {
    /// Creates a new isolated PMR node for the given `(ufa_node, graph_node)` pair.
    fn new(ufa_node: UFANodeID, graph_node: GraphNode) -> Self {
        PMRNode {
            id: PMRNodeID::new(ufa_node, graph_node),

            out_edges: Vec::new(),
            in_neighbors: HashSet::new(),
        }
    }

    /// Appends an outgoing edge (no dedup — parallel edges are kept).
    fn add_out_edge(&mut self, edge: PmrOutEdge) {
        self.out_edges.push(edge);
    }

    /// Adds an incoming edge `subject --> this`.
    fn add_in_edge(&mut self, subject: PMRNodeID) {
        self.in_neighbors.insert(subject);
    }

    /// Returns the set of incoming neighbours.
    fn get_in_neighbors(&self) -> &HashSet<PMRNodeID> {
        &self.in_neighbors
    }

    /// Returns the outgoing edge multiset.
    fn get_out_edges(&self) -> &[PmrOutEdge] {
        &self.out_edges
    }

    /// Removes the incoming edge `src --> this`.
    fn del_in_edge(&mut self, src: &PMRNodeID) {
        self.in_neighbors.remove(src);
    }

    /// Removes **all** outgoing edges to `tgt` (there may be several, parallel).
    fn del_out_edge(&mut self, tgt: &PMRNodeID) {
        self.out_edges.retain(|e| &e.target != tgt);
    }

    /// Returns the `(ufa_state, graph_node)` pair that identifies this node.
    fn as_tuple(&self) -> (&UFANodeID, &GraphNode) {
        (self.id.get_ufa_node(), self.id.get_graph_node())
    }

    /// Returns the graph-node component of this PMR node's ID.
    fn get_graph_node(&self) -> &GraphNode {
        self.id.get_graph_node()
    }
}

impl From<PMRNodeID> for PMRNode {
    fn from(node_id: PMRNodeID) -> Self {
        PMRNode::new(*node_id.get_ufa_node(), *node_id.get_graph_node())
    }
}

/// A Path Multiset Representation: a graph over `(UFA state, graph node)` pairs.
///
/// The PMR is built once per regular path query and graph-database snapshot by
/// [`PMR::build_pmr`].  After restricting the initial and accepting node sets with
/// [`PMR::set_initial_graph_nodes`] / [`PMR::set_accepting_graph_nodes`] and trimming, the
/// result tuples `(source, target)` are retrieved via [`PMR::compute_res_tuples`].
#[derive(Clone, Debug)]
pub struct PMR {
    /// All materialised PMR nodes, keyed by their compound ID.
    nodes: SmallHashMap<PMRNodeID, PMRNode, 1>,

    /// The set of initial PMR nodes (restricted to nodes whose graph-node component is in the
    /// initial graph-node set).
    initial: HashSet<PMRNodeID>,
    /// The set of accepting PMR nodes (restricted to nodes whose graph-node component is in the
    /// accepting graph-node set and whose UFA-state component is an accepting UFA state).
    accepting: HashSet<PMRNodeID>,

    /// `true` if the UFA accepts the empty word, meaning every graph node is a trivial
    /// `(source, source)` result.
    reflexive: bool,

    /// Marks the initial set as dirty after the accepting set is restricted, requiring a forward
    /// trim before the initial set can be used.
    initial_dirty: bool,
    /// Marks the accepting set as dirty after the initial set is restricted, requiring a backward
    /// trim before the accepting set can be used.
    accepting_dirty: bool,
}

impl PMR {
    /// Inserts a new node with `pmr_node_id` if it does not already exist.
    ///
    /// Returns `true` if the node was newly added, `false` if it already existed.
    fn add_node(&mut self, pmr_node_id: PMRNodeID) -> bool {
        let entry = self.nodes.get(&pmr_node_id);
        if entry.is_some() {
            false
        } else {
            self.nodes.insert(pmr_node_id, PMRNode::from(pmr_node_id));
            true
        }
    }

    /// Removes the node with `node_id` and all incident edges from the PMR.
    fn del_node(&mut self, node_id: &PMRNodeID) {
        if let Some(node) = self.nodes.remove(node_id) {
            // Remove the dangling back-references from every predecessor.
            node.get_in_neighbors().iter().for_each(|src_node_id| {
                if let Some(src_node) = self.nodes.get_mut(src_node_id) {
                    src_node.del_out_edge(node_id);
                }
            });

            // Remove the dangling back-references from every successor.
            node.get_out_edges().iter().for_each(|edge| {
                if let Some(tgt_node) = self.nodes.get_mut(&edge.target) {
                    tgt_node.del_in_edge(node_id);
                }
            });
        }
    }

    /// Adds the directed edge `src_id --> tgt_id` with its payload (`id`, `var_set`,
    /// `is_edge_step`), updating both endpoints. Parallel edges are appended, not collapsed.
    fn add_trans(
        &mut self,
        src_id: PMRNodeID,
        tgt_id: PMRNodeID,
        id: GraphNode,
        var_set: u64,
        is_edge_step: bool,
    ) {
        self.nodes.get_mut(&src_id).unwrap().add_out_edge(PmrOutEdge {
            target: tgt_id,
            id,
            var_set,
            is_edge_step,
        });
        self.nodes.get_mut(&tgt_id).unwrap().add_in_edge(src_id);
    }

    /// Marks `node_id` as an initial PMR node.
    fn set_initial(&mut self, node_id: PMRNodeID) {
        self.initial.insert(node_id);
    }

    /// Marks `node_id` as an accepting PMR node.
    fn set_accepting(&mut self, node_id: PMRNodeID) {
        self.accepting.insert(node_id);
    }

    /// Creates an empty PMR, flagging it as reflexive if the UFA accepts the empty word.
    fn new(is_reflexive: bool) -> Self {
        PMR {
            nodes: SmallHashMap::new(),

            initial: HashSet::new(),
            accepting: HashSet::new(),

            reflexive: is_reflexive,

            initial_dirty: false,
            accepting_dirty: true,
        }
    }

    /// Returns the graph-node components of all current initial PMR nodes.
    // TODO: Trim first if dirty
    pub fn get_initial_graph_nodes(&self) -> HashSet<GraphNode> {
        self.initial
            .iter()
            .map(|node_id| *node_id.get_graph_node())
            .collect()
    }

    /// Returns the graph-node components of all current accepting PMR nodes.
    // TODO: Trim first if dirty
    pub fn get_accepting_graph_nodes(&self) -> HashSet<GraphNode> {
        self.accepting
            .iter()
            .map(|node_id| *node_id.get_graph_node())
            .collect()
    }

    /// Does NOT handle materializing PMRNodes that weren't materialized before. See also documentation of build_pmr().
    pub fn set_initial_graph_nodes(&mut self, initial_nodeset: &GraphNodeSet) {
        if self.reflexive {
            self.initial = self
                .nodes
                .keys()
                .filter(|node_id| initial_nodeset.contains(node_id.get_graph_node()))
                .cloned()
                .collect();
        } else {
            self.initial
                .retain(|node_id| initial_nodeset.contains(node_id.get_graph_node()));
        }

        self.accepting_dirty = true;
    }

    /// Does NOT handle materializing PMRNodes that weren't materialized before. See also documentation of build_pmr().
    pub fn set_accepting_graph_nodes(&mut self, accepting_nodeset: &GraphNodeSet) {
        if self.reflexive {
            self.accepting = self
                .nodes
                .keys()
                .filter(|node_id| accepting_nodeset.contains(node_id.get_graph_node()))
                .cloned()
                .collect();
        } else {
            self.accepting
                .retain(|node_id| accepting_nodeset.contains(node_id.get_graph_node()));
        }

        self.initial_dirty = true;
    }

    /// Returns `true` if the initial set needs a forward trim before it can be relied upon.
    pub fn get_initial_dirty(&self) -> bool {
        self.initial_dirty
    }

    /// Returns `true` if the accepting set needs a backward trim before it can be relied upon.
    pub fn get_accepting_dirty(&self) -> bool {
        self.accepting_dirty
    }

    // TODO: Implement separate build for special case with only one initial graph node
    // TODO: Implement separate build for special case with a trimmed initial graph node set, i.e. where GraphNodeSet is Some(set)
    // TODO: For case with Some(set) of Initial GraphNodes, maybe implement build of grouped PMRs directly? (i.e. result will consist of as many PMRs as there are initial graph nodes)
    // TODO: Let Datafusion handle partitioning. Implement special case with only one initial node, Datafusion will handle parallelization and call build with one node each, for example.
    /// Only works properly if initial_graph_nodes != GraphNodeSet::All or ufa does not accept \varepsilon.
    pub fn build_pmr(
        graph_db: &impl GraphDB,
        ufa: &UFA,
        initial_graph_nodes: &GraphNodeSet,
        accepting_graph_nodes: &GraphNodeSet,
        constraints: &[MaterializedConstraint],
    ) -> Self {
        // If the initial UFA state is accepting, flag the PMR as reflexive
        let mut pmr = Self::new(ufa.is_reflexive());

        // Working sets for BFS
        let mut ws_cur: Vec<PMRNodeID>;
        let mut ws_next: Vec<PMRNodeID> = Vec::new();

        // Wildcard transitions (label-less GQL elements) match an edge of *any* label, so
        // they are expanded into the union over all real edge labels. Precompute the label
        // sets once: `all_labels` for a forward wildcard, `all_labels_rev` (each reversed)
        // for a reverse wildcard.
        let all_labels = graph_db.edge_labels();
        let all_labels_rev: Vec<GraphNode> = all_labels.iter().map(|l| l.reverse()).collect();

        // Whether edge transitions can record real edge ids (property graph) or must fall back
        // to a placeholder id (RDF, which has no edge ids and is never materialised).
        let has_edge_ids = graph_db.has_edge_ids();

        // Whether `node` satisfies a node-transition `label`: a constraint sentinel resolves to
        // membership in the constraint's precomputed node set; any other label is tested against
        // the graph's node labels as usual.
        let node_ok = |node: GraphNode, label: GraphNode| -> bool {
            if is_constraint(label) {
                constraints[constraint_id(label) as usize].contains_node(node)
            } else {
                graph_db.node_matches_label(node, label)
            }
        };

        // TODO: Optimize for case where |initial graph nodes| > |triples by predicate|. GraphDB should offer separate function to get #(triples)

        // Build initial PMR nodes with outgoing edges, 2 possible cases:

        if let GraphNodeSet::All = initial_graph_nodes {
            // Case 1 (whole node universe): candidate start nodes are the *subjects* of the path's
            // first edge, seeded as `(q0, subject)` so the BFS can continue. Only edge-touched nodes
            // are materialised — never the whole graph. (An unconstrained node-only language + All
            // would need every node and is rejected by the caller; see the `build_pmr` precondition.)
            //
            // Two UFA shapes reach here, so the first edge is located from either:
            //  - Alternating node/edge model (GQL paths): `q0 -[Node,Ln]-> q1 -[Edge,Le]-> q2`; the
            //    first edges hang off `q1` and the seed subject must match the start node label `Ln`.
            //  - Edge-only model: `q0 -[Edge,Le]-> q1`; the first edges hang off `q0`
            //    itself and there is no start-node label — any subject qualifies (wildcard label).
            let mut seeds: HashSet<PMRNodeID> = HashSet::new();
            for &ufa_init in ufa.initial_nodes() {
                // The UFA states carrying the first edge transitions, each paired with the start-node
                // label its seed subjects must satisfy.
                let mut edge_states: Vec<(UFANodeID, GraphNode)> = Vec::new();
                let mut has_edge_first = false;
                for (trans, q1s) in ufa.get_out_transitions(ufa_init).iter() {
                    match trans.kind() {
                        TransitionKind::Edge => has_edge_first = true,
                        TransitionKind::Node => {
                            for &q1 in q1s {
                                edge_states.push((q1, trans.label()));
                            }
                        }
                    }
                }
                // Edge-only automaton: seed off the initial state's own edges, unlabelled.
                if has_edge_first {
                    edge_states.push((ufa_init, wildcard_label()));
                }

                for (q_edge, node_label) in edge_states {
                    for (graph_edge, _) in ufa.get_out_transitions(q_edge).iter() {
                        if graph_edge.kind() != TransitionKind::Edge {
                            continue;
                        }
                        let lbl = graph_edge.label();
                        // Constrained first edge: candidate subjects are the `from` keys of the
                        // pre-built adjacency (already direction-baked), filtered by the start
                        // node label.
                        if is_constraint(lbl) {
                            let adj = constraints[constraint_id(lbl) as usize].adjacency();
                            for subject in adj.distinct_sources() {
                                if node_ok(subject, node_label) {
                                    seeds.insert(PMRNodeID::new(ufa_init, subject));
                                }
                            }
                            continue;
                        }
                        let labels: &[GraphNode] = if is_wildcard(lbl) {
                            if lbl.is_reverse() { &all_labels_rev } else { &all_labels }
                        } else {
                            std::slice::from_ref(&lbl)
                        };
                        for &label in labels {
                            let (subjects, _) = graph_db.subject_object_by_predicate(label);
                            for &subject in subjects {
                                if node_ok(subject, node_label) {
                                    seeds.insert(PMRNodeID::new(ufa_init, subject));
                                }
                            }
                        }
                    }
                }
            }
            for pmr_src_id in seeds {
                pmr.add_node(pmr_src_id);
                pmr.set_initial(pmr_src_id);
                if ufa.is_accepting_node(*pmr_src_id.get_ufa_node())
                    && accepting_graph_nodes.contains(pmr_src_id.get_graph_node())
                {
                    pmr.set_accepting(pmr_src_id);
                }
                ws_next.push(pmr_src_id);
            }
        } else if let GraphNodeSet::Some(initial_graph_nodes) = initial_graph_nodes {
            // Case 2: Initial graph node set is a subset of all graph nodes. Build initial PMR nodes from this subset and the initial UFA state.

            // For all initial UFA states (of which there is only one)
            ufa.initial_nodes().iter().for_each(|&ufa_init| {
                // For all graph nodes in the initial graph node set
                initial_graph_nodes.iter().for_each(|&graph_node| {
                    let pmr_src_id = PMRNodeID::new(ufa_init, graph_node);

                    pmr.add_node(pmr_src_id);
                    pmr.set_initial(pmr_src_id);

                    if ufa.is_accepting_node(ufa_init)
                        && accepting_graph_nodes.contains(&graph_node)
                    {
                        pmr.set_accepting(pmr_src_id);
                    }

                    ws_next.push(pmr_src_id);
                });
            });
        }

        // BFS over the product `(UFA state, graph node)`. A **node**-kind UFA transition stays at
        // the same graph node (only the UFA state advances) and requires the graph node to match
        // the node label; an **edge**-kind transition traverses a graph edge to a neighbour.
        while !ws_next.is_empty() {
            ws_cur = std::mem::take(&mut ws_next);

            for &pmr_src_id in &ws_cur {
                let (ufa_src, graph_subject) = pmr_src_id.into();
                for (edge, ufa_targets) in ufa.get_out_transitions(ufa_src).iter() {
                    match edge.kind() {
                        // Node transition: stay at `graph_subject` iff it matches the node label,
                        // or — for a constrained node — iff it is in the constraint's node set.
                        TransitionKind::Node => {
                            if !node_ok(graph_subject, edge.label()) {
                                continue;
                            }
                            for &ufa_target in ufa_targets {
                                let pmr_tgt_id = PMRNodeID::new(ufa_target, graph_subject);
                                if pmr.add_node(pmr_tgt_id) {
                                    if ufa.is_accepting_node(ufa_target)
                                        && accepting_graph_nodes.contains(&graph_subject)
                                    {
                                        pmr.set_accepting(pmr_tgt_id);
                                    }
                                    ws_next.push(pmr_tgt_id);
                                }
                                // Node-transition payload: the bound object is the graph
                                // node itself (we stay at `graph_subject`). `is_edge_step = false`.
                                pmr.add_trans(
                                    pmr_src_id,
                                    pmr_tgt_id,
                                    graph_subject,
                                    edge.var_set(),
                                    false,
                                );
                            }
                        }
                        // Edge transition: traverse to every neighbour (wildcard ⇒ all labels).
                        TransitionKind::Edge => {
                            let lbl = edge.label();
                            let var_set = edge.var_set();
                            // Constrained edge: the qualifying `(neighbour, edge-id)` pairs come
                            // from the pre-built, direction-baked adjacency — no label loop, no
                            // `object_edge_by_subject_predicate`, no direction test.
                            if is_constraint(lbl) {
                                let adj = constraints[constraint_id(lbl) as usize].adjacency();
                                for &ufa_target in ufa_targets {
                                    for (graph_object, edge_id) in adj.neighbors_of(graph_subject) {
                                        let pmr_tgt_id = PMRNodeID::new(ufa_target, graph_object);
                                        if pmr.add_node(pmr_tgt_id) {
                                            if ufa.is_accepting_node(ufa_target)
                                                && accepting_graph_nodes.contains(&graph_object)
                                            {
                                                pmr.set_accepting(pmr_tgt_id);
                                            }
                                            ws_next.push(pmr_tgt_id);
                                        }
                                        // Constrained edge = real graph edge: `is_edge_step = true`.
                                        pmr.add_trans(
                                            pmr_src_id,
                                            pmr_tgt_id,
                                            edge_id,
                                            var_set,
                                            true,
                                        );
                                    }
                                }
                                continue;
                            }
                            let labels: &[GraphNode] = if is_wildcard(lbl) {
                                if lbl.is_reverse() { &all_labels_rev } else { &all_labels }
                            } else {
                                std::slice::from_ref(&lbl)
                            };
                            for &label in labels {
                                // `(object, edge-id)` pairs. Backends with edge ids report the
                                // traversed edge; the RDF backend has none, so we use the target
                                // node as a placeholder id (never materialised).
                                let objects_ids: Vec<(GraphNode, GraphNode)> = if has_edge_ids {
                                    let (objs, eids) = graph_db
                                        .object_edge_by_subject_predicate(graph_subject, label);
                                    objs.iter().copied().zip(eids.iter().copied()).collect()
                                } else {
                                    graph_db
                                        .object_by_subject_predicate(graph_subject, label)
                                        .iter()
                                        .copied()
                                        .map(|o| (o, o))
                                        .collect()
                                };
                                for &ufa_target in ufa_targets {
                                    for &(graph_object, edge_id) in &objects_ids {
                                        let pmr_tgt_id = PMRNodeID::new(ufa_target, graph_object);
                                        if pmr.add_node(pmr_tgt_id) {
                                            if ufa.is_accepting_node(ufa_target)
                                                && accepting_graph_nodes.contains(&graph_object)
                                            {
                                                pmr.set_accepting(pmr_tgt_id);
                                            }
                                            ws_next.push(pmr_tgt_id);
                                        }
                                        // Edge-transition: `is_edge_step = true`.
                                        pmr.add_trans(
                                            pmr_src_id,
                                            pmr_tgt_id,
                                            edge_id,
                                            var_set,
                                            true,
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        pmr
    }

    /// Trims the PMR backwards, starting from the accepting nodes
    fn trim_bwd(&mut self) {
        let mut reachable: HashSet<PMRNodeID> = self.accepting.clone();
        let mut ws: Vec<PMRNodeID> = self.accepting.iter().cloned().collect();

        // Collect all reachable nodes starting from the accepting nodes
        // For each node in the working set
        while let Some(node_id) = ws.pop() {
            // For each incoming neighbour of the node
            self.nodes
                .get(&node_id)
                .unwrap()
                .get_in_neighbors()
                .iter()
                .for_each(|src_node_id| {
                    // Add to reachable. And to worklist if not yet reached
                    if reachable.insert(*src_node_id) {
                        ws.push(*src_node_id);
                    }
                });
        }

        // Remove all unreachable nodes
        let del_nodes: Vec<PMRNodeID> = self
            .nodes
            .keys()
            .filter(|node_id| !reachable.contains(node_id))
            .cloned()
            .collect();
        del_nodes.iter().for_each(|node_id| {
            self.del_node(node_id);
        });

        self.initial_dirty = false;
    }

    /// Removes PMR nodes not reachable from any initial node (forward trim).
    ///
    /// Clears the `accepting_dirty` flag after completion.
    fn trim_fwd(&mut self) {
        let mut reachable: HashSet<PMRNodeID> = self.initial.clone();
        let mut ws: Vec<PMRNodeID> = self.initial.iter().cloned().collect();

        // Collect all reachable nodes starting from the initial nodes
        // For each node in the working set
        while let Some(node_id) = ws.pop() {
            // For each outgoing neighbour of the node
            self.nodes
                .get(&node_id)
                .unwrap()
                .get_out_edges()
                .iter()
                .for_each(|edge| {
                    let tgt_node_id = &edge.target;
                    // Add to reachable. And to worklist if not yet reached
                    if reachable.insert(*tgt_node_id) {
                        ws.push(*tgt_node_id);
                    }
                });
        }

        // Remove all unreachable nodes
        let del_nodes: Vec<PMRNodeID> = self
            .nodes
            .keys()
            .filter(|node_id| !reachable.contains(node_id))
            .cloned()
            .collect();
        del_nodes.iter().for_each(|node_id| {
            self.del_node(node_id);
        });

        self.accepting_dirty = false;
    }

    /// Computes all result `(source, target)` pairs by DFS from each initial PMR node.
    ///
    /// For every initial node `(q0, s)`, all accepting nodes `(q_f, t)` reachable via the PMR
    /// graph contribute the tuple `(s, t)` to the result.  Returns two parallel vectors
    /// `(subjects, objects)`.
    pub fn compute_res_tuples(&self) -> (Vec<GraphNode>, Vec<GraphNode>) {
        let mut res_subjects = Vec::new();
        let mut res_objects = Vec::new();

        // For each initial PMR node, do a DFS and collect all GraphNodes of reachable accepting PMR nodes
        self.initial.iter().for_each(|&initial_node_id| {
            let &initial_graph_node = self.nodes.get(&initial_node_id).unwrap().get_graph_node();

            let mut visited: HashSet<PMRNodeID> = HashSet::new();
            let mut ws: Vec<PMRNodeID> = vec![initial_node_id];

            visited.insert(initial_node_id);

            // Get next node in working set until empty
            while let Some(curr_node_id) = ws.pop() {
                let curr_node = self.nodes.get(&curr_node_id).unwrap();

                // If current node is accepting, add tuple (initial_graph_node, curr_graph_node) to result set
                if self.accepting.contains(&curr_node_id) {
                    let &curr_graph_node = curr_node.get_graph_node();
                    res_subjects.push(initial_graph_node);
                    res_objects.push(curr_graph_node);
                }

                // Add all outgoing neighbors to working set and visited if not yet visited
                curr_node.get_out_edges().iter().for_each(|edge| {
                    if visited.insert(edge.target) {
                        ws.push(edge.target);
                    }
                });
            }
        });

        (res_subjects, res_objects)
    }

    /// Any-Path materialisation: for each connected `(source, target)` graph-node **pair**
    /// return **one** representative path's variable bindings.
    ///
    /// The PMR itself stays the full multiset; the Any-Path selection happens only here.  A
    /// BFS from every initial PMR node explores the whole reachable subgraph (a `visited` set
    /// prevents following cycles), records a predecessor edge per node, and — the first time a
    /// given target graph node is reached (i.e. via a shortest path) — reconstructs that path
    /// and reads off the node/list variable bindings from the [`PmrOutEdge`] payloads.
    ///
    /// One [`AnyPathTuple`] is produced per `(source, target)` pair.  Only variables actually
    /// bound along the chosen path appear; a list variable that matched zero times is simply
    /// absent (an empty sequence).
    pub(crate) fn compute_any_path_tuples(&self, reg: &VariableRegistry) -> Vec<AnyPathTuple> {
        let mut results = Vec::new();

        for &initial_node_id in &self.initial {
            let source = *self.nodes.get(&initial_node_id).unwrap().get_graph_node();

            // BFS with predecessor edges for path reconstruction.
            let mut visited: HashSet<PMRNodeID> = HashSet::new();
            let mut pred: HashMap<PMRNodeID, (PMRNodeID, PmrOutEdge)> = HashMap::new();
            let mut seen_targets: HashSet<GraphNode> = HashSet::new();
            let mut queue: VecDeque<PMRNodeID> = VecDeque::new();

            visited.insert(initial_node_id);
            queue.push_back(initial_node_id);

            while let Some(cur) = queue.pop_front() {
                let cur_node = self.nodes.get(&cur).unwrap();

                // Emit one tuple per (source, target) graph-node pair (Any-Path picks the
                // shortest, since BFS reaches the nearest accepting node first).
                if self.accepting.contains(&cur) {
                    let target = *cur_node.get_graph_node();
                    if seen_targets.insert(target) {
                        results.push(materialize_bindings(source, target, cur, &pred, reg));
                    }
                }

                for edge in cur_node.get_out_edges() {
                    if visited.insert(edge.target) {
                        pred.insert(edge.target, (cur, *edge));
                        queue.push_back(edge.target);
                    }
                }
            }
        }

        results
    }
}

/// One Any-Path result tuple: a connected `(source, target)` pair together with the
/// variable bindings materialised from one representative path.
///
/// Node (scalar) variables bind a single id; list variables (under a quantifier) bind a
/// sequence in path order.  Both id kinds are graph ids (a node id, or an edge id for edge
/// variables).  Bindings are sorted by variable name for deterministic output.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct AnyPathTuple {
    /// Source graph node of the path.
    pub source: GraphNode,
    /// Target graph node of the path.
    pub target: GraphNode,
    /// Scalar (node) variable bindings: `(name, id)`.
    pub node_bindings: Vec<(String, GraphNode)>,
    /// List variable bindings: `(name, sequence)` in path order.
    pub list_bindings: Vec<(String, Vec<GraphNode>)>,
}

/// Reconstruct the path from `end` back to the initial node via `pred`, then accumulate the
/// node/list variable bindings along it (in forward path order).
fn materialize_bindings(
    source: GraphNode,
    target: GraphNode,
    end: PMRNodeID,
    pred: &HashMap<PMRNodeID, (PMRNodeID, PmrOutEdge)>,
    reg: &VariableRegistry,
) -> AnyPathTuple {
    // Collect the path's edges by walking predecessors, then reverse to path order.
    let mut edges: Vec<PmrOutEdge> = Vec::new();
    let mut cur = end;
    while let Some((prev, edge)) = pred.get(&cur) {
        edges.push(*edge);
        cur = *prev;
    }
    edges.reverse();

    // BTreeMaps keep the output sorted by variable name.
    let mut node_map: BTreeMap<String, GraphNode> = BTreeMap::new();
    let mut list_map: BTreeMap<String, Vec<GraphNode>> = BTreeMap::new();
    for edge in &edges {
        let mut bits = edge.var_set;
        while bits != 0 {
            let bit = bits & bits.wrapping_neg(); // lowest set bit
            bits ^= bit;
            let Some(name) = reg.name_of(bit) else {
                continue;
            };
            if reg.is_list(name) == Some(true) {
                list_map.entry(name.to_string()).or_default().push(edge.id);
            } else {
                node_map.insert(name.to_string(), edge.id);
            }
        }
    }

    AnyPathTuple {
        source,
        target,
        node_bindings: node_map.into_iter().collect(),
        list_bindings: list_map.into_iter().collect(),
    }
}

/// One enumerated path result: a connected `(source, target)` pair together with the variable
/// bindings read off that concrete path.
///
/// Shaped exactly like [`AnyPathTuple`], but produced lazily by [`PathEnumerator`] one path at a
/// time (rather than one representative per pair). Node (scalar) variables bind a single id; list
/// variables (under a quantifier) bind a sequence in path order. Bindings are sorted by variable
/// name for deterministic output.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct PathTuple {
    /// Source graph node of the path.
    pub source: GraphNode,
    /// Target graph node of the path.
    pub target: GraphNode,
    /// Scalar (node) variable bindings: `(name, id)`.
    pub node_bindings: Vec<(String, GraphNode)>,
    /// List variable bindings: `(name, sequence)` in path order.
    pub list_bindings: Vec<(String, Vec<GraphNode>)>,
}

/// [`AnyPathTuple`] and [`PathTuple`] are structurally identical; this lets a single consumer
/// (e.g. the GQL `PathScan` operator) pack either into a record batch through one code path.
impl From<AnyPathTuple> for PathTuple {
    fn from(t: AnyPathTuple) -> Self {
        PathTuple {
            source: t.source,
            target: t.target,
            node_bindings: t.node_bindings,
            list_bindings: t.list_bindings,
        }
    }
}

/// One frame of the DFS backtracking stack: the PMR node we are at, the index of the next
/// outgoing edge still to try from it, and the edge we traversed to arrive here.
#[derive(Clone, Copy, Debug)]
struct Frame {
    /// The PMR node this frame sits at.
    node: PMRNodeID,
    /// Index of the next `out_edges` entry to try (the resumption cursor).
    next_edge: usize,
    /// The edge traversed to reach `node`; `None` at a DFS root.
    edge_in: Option<PmrOutEdge>,
}

/// A lazy path enumerator over a [`PMR`]: an [`Iterator`] that yields one [`PathTuple`] per
/// `next()`, so `first N`, batching, and full enumeration all share one code path.
///
/// This engine implements the **DFS-backtracking** modes [`PathMode::Trail`] (no graph edge
/// repeated) and [`PathMode::Simple`] (no graph node repeated), and the **shortest-path** mode
/// [`PathMode::Shortest`] (all minimum-length paths per `(source, target)` pair). The live path is
/// held as an explicit [`Frame`] stack — the stack *is* the resumption token, so no
/// coroutine/generator is needed.
///
/// - `Trail`/`Simple`: a single mutable per-path constraint set (edge ids for `Trail`, node ids for
///   `Simple`) is maintained incrementally: inserted on descent, removed on backtrack.
/// - `Shortest`: on seeding each initial a **hollow BFS** (frontier + distances only, no path
///   information) fills [`dist`](Self::dist)/[`target_min`](Self::target_min); the DFS then walks
///   only distance-increasing edges (the shortest-path DAG) and emits at accepting nodes on the
///   minimum distance for their graph node. This enumerates *all* shortest paths lazily with only
///   `O(path length)` working memory — the BFS is the cheap `O(V+E)` precompute, the DFS the
///   output-sensitive enumeration.
///
/// The enumerator owns the PMR and registry via [`Arc`] (rather than borrowing), so it can later
/// live inside a streaming operator without a self-referential borrow.
///
/// All three modes terminate on any finite graph (trail ≤ #edges, simple ≤ #nodes, shortest walks a
/// DAG). The optional `max_results` cap is only a safety valve for exponentially many results.
pub(crate) struct PathEnumerator {
    /// The PMR being enumerated (shared, read-only).
    pmr: Arc<PMR>,
    /// The variable registry used to decode `var_set` bits into names.
    reg: Arc<VariableRegistry>,
    /// The selection mode (`Trail`, `Simple`, or `Shortest`).
    mode: PathMode,
    /// DFS roots: every initial PMR node, one independent search each.
    initials: Vec<PMRNodeID>,
    /// Cursor into `initials`: the next root to seed once the stack empties.
    initial_idx: usize,
    /// The live DFS path as an explicit backtracking stack.
    stack: Vec<Frame>,
    /// `Trail`: the graph edge ids currently on the path (reject reuse).
    on_path_edges: HashSet<GraphNode>,
    /// `Simple`: the graph node ids currently on the path (reject re-entry).
    on_path_nodes: HashSet<GraphNode>,
    /// `Shortest`: shortest PMR distance from the current initial to each reachable node
    /// (recomputed per seeded initial). Empty for `Trail`/`Simple`.
    dist: HashMap<PMRNodeID, u32>,
    /// `Shortest`: minimum accepting distance per target graph node, from the current initial
    /// (recomputed per seeded initial). Empty for `Trail`/`Simple`.
    target_min: HashMap<GraphNode, u32>,
    /// Number of paths emitted so far (for the `max_results` cap).
    emitted: usize,
    /// Optional hard cap on emitted results (safety valve for pathological outputs).
    max_results: Option<usize>,
}

impl PathEnumerator {
    /// Creates an enumerator for `mode` (`Trail`, `Simple`, or `Shortest`) over `pmr`.
    ///
    /// DFS roots are all initial PMR nodes, sorted by graph node for deterministic ordering.
    pub(crate) fn new(pmr: Arc<PMR>, reg: Arc<VariableRegistry>, mode: PathMode) -> Self {
        debug_assert!(
            matches!(mode, PathMode::Trail | PathMode::Simple | PathMode::Shortest),
            "PathEnumerator implements only Trail/Simple/Shortest; got {mode:?}"
        );
        let mut initials: Vec<PMRNodeID> = pmr.initial.iter().copied().collect();
        initials.sort_by_key(|id| *id.get_graph_node());
        PathEnumerator {
            pmr,
            reg,
            mode,
            initials,
            initial_idx: 0,
            stack: Vec::new(),
            on_path_edges: HashSet::new(),
            on_path_nodes: HashSet::new(),
            dist: HashMap::new(),
            target_min: HashMap::new(),
            emitted: 0,
            max_results: None,
        }
    }

    /// Sets a hard cap on the number of results this enumerator will yield.
    #[allow(dead_code)]
    pub(crate) fn with_max_results(mut self, max: usize) -> Self {
        self.max_results = Some(max);
        self
    }

    /// Whether traversing `edge` from `cur` is allowed under the mode's constraint.
    ///
    /// `Shortest`: only distance-increasing edges (stay on the shortest-path DAG); this applies to
    /// every PMR edge, node- and edge-transitions alike. `Trail`/`Simple`: only real edge steps are
    /// constrained — a node-transition never consumes a graph edge (`Trail`) nor revisits a graph
    /// node (`Simple`).
    fn admissible(&self, cur: PMRNodeID, edge: &PmrOutEdge) -> bool {
        if self.mode == PathMode::Shortest {
            let Some(&dc) = self.dist.get(&cur) else {
                return false;
            };
            return self.dist.get(&edge.target) == Some(&(dc + 1));
        }
        if !edge.is_edge_step {
            return true;
        }
        match self.mode {
            PathMode::Trail => !self.on_path_edges.contains(&edge.id),
            PathMode::Simple => !self.on_path_nodes.contains(edge.target.get_graph_node()),
            _ => true,
        }
    }

    /// Descends across `edge`: records its constraint contribution and pushes a child frame.
    fn enter(&mut self, edge: PmrOutEdge) {
        if edge.is_edge_step {
            match self.mode {
                PathMode::Trail => {
                    self.on_path_edges.insert(edge.id);
                }
                PathMode::Simple => {
                    self.on_path_nodes.insert(*edge.target.get_graph_node());
                }
                _ => {}
            }
        }
        self.stack.push(Frame {
            node: edge.target,
            next_edge: 0,
            edge_in: Some(edge),
        });
    }

    /// Seeds a DFS root frame at `node`, recording its constraint contribution (`Simple` counts
    /// the start node as visited; `Shortest` (re)computes the shortest-distance layering from here).
    fn seed(&mut self, node: PMRNodeID) {
        match self.mode {
            PathMode::Simple => {
                self.on_path_nodes.insert(*node.get_graph_node());
            }
            PathMode::Shortest => self.compute_shortest_dists(node),
            _ => {}
        }
        self.stack.push(Frame {
            node,
            next_edge: 0,
            edge_in: None,
        });
    }

    /// `Shortest`: hollow BFS from `init` (frontier + distances only, no path information) filling
    /// [`dist`](Self::dist) (shortest PMR distance to every reachable node) and
    /// [`target_min`](Self::target_min) (minimum accepting distance per target graph node). BFS
    /// pops nodes in order of increasing distance (nearest first), so the first accepting node seen
    /// for a graph node fixes its minimum.
    fn compute_shortest_dists(&mut self, init: PMRNodeID) {
        let pmr = Arc::clone(&self.pmr);
        self.dist.clear();
        self.target_min.clear();
        let mut queue: VecDeque<PMRNodeID> = VecDeque::new();
        self.dist.insert(init, 0);
        queue.push_back(init);
        while let Some(cur) = queue.pop_front() {
            let d = self.dist[&cur];
            if pmr.accepting.contains(&cur) {
                self.target_min.entry(*cur.get_graph_node()).or_insert(d);
            }
            for edge in &pmr.nodes.get(&cur).unwrap().out_edges {
                if let std::collections::hash_map::Entry::Vacant(slot) =
                    self.dist.entry(edge.target)
                {
                    slot.insert(d + 1);
                    queue.push_back(edge.target);
                }
            }
        }
    }

    /// Whether entering `node` should emit a result: it must be accepting, and for `Shortest` it
    /// must sit at the minimum accepting distance for its graph node (so that only the *shortest*
    /// paths to each target — not a farther accepting state of the same graph node — are emitted).
    fn should_emit(&self, node: &PMRNodeID, pmr: &PMR) -> bool {
        if !pmr.accepting.contains(node) {
            return false;
        }
        match self.mode {
            PathMode::Shortest => self.dist.get(node) == self.target_min.get(node.get_graph_node()),
            _ => true,
        }
    }

    /// Backtracks: pops the top frame and undoes its constraint contribution.
    fn leave(&mut self) {
        let frame = self.stack.pop().expect("leave on empty stack");
        match frame.edge_in {
            Some(edge) if edge.is_edge_step => match self.mode {
                PathMode::Trail => {
                    self.on_path_edges.remove(&edge.id);
                }
                PathMode::Simple => {
                    self.on_path_nodes.remove(edge.target.get_graph_node());
                }
                _ => {}
            },
            // Root frame: undo the `Simple` start-node insert from `seed`.
            None if self.mode == PathMode::Simple => {
                self.on_path_nodes.remove(frame.node.get_graph_node());
            }
            _ => {}
        }
    }

    /// Materialises the current path (`stack`) into a [`PathTuple`], reading the variable bindings
    /// off each frame's incoming edge in forward path order.
    fn materialize(&self) -> PathTuple {
        let source = *self.stack[0].node.get_graph_node();
        let target = *self.stack.last().unwrap().node.get_graph_node();

        // BTreeMaps keep the output sorted by variable name.
        let mut node_map: BTreeMap<String, GraphNode> = BTreeMap::new();
        let mut list_map: BTreeMap<String, Vec<GraphNode>> = BTreeMap::new();
        for frame in &self.stack {
            if let Some(edge) = frame.edge_in {
                decode_edge_bindings(&edge, &self.reg, &mut node_map, &mut list_map);
            }
        }

        PathTuple {
            source,
            target,
            node_bindings: node_map.into_iter().collect(),
            list_bindings: list_map.into_iter().collect(),
        }
    }
}

/// Accumulate the variable bindings carried by one edge into `node_map`/`list_map`: for every set
/// bit of `edge.var_set`, resolve the name via [`VariableRegistry::name_of`] and route the bound id
/// (`edge.id`) to the list map (sequence, in call order) or the node map (scalar).
fn decode_edge_bindings(
    edge: &PmrOutEdge,
    reg: &VariableRegistry,
    node_map: &mut BTreeMap<String, GraphNode>,
    list_map: &mut BTreeMap<String, Vec<GraphNode>>,
) {
    let mut bits = edge.var_set;
    while bits != 0 {
        let bit = bits & bits.wrapping_neg(); // lowest set bit
        bits ^= bit;
        let Some(name) = reg.name_of(bit) else {
            continue;
        };
        if reg.is_list(name) == Some(true) {
            list_map.entry(name.to_string()).or_default().push(edge.id);
        } else {
            node_map.insert(name.to_string(), edge.id);
        }
    }
}

impl Iterator for PathEnumerator {
    type Item = PathTuple;

    fn next(&mut self) -> Option<PathTuple> {
        if self.max_results.is_some_and(|cap| self.emitted >= cap) {
            return None;
        }
        // Arc clone (cheap) so PMR reads don't conflict with `&mut self` on stack/constraint sets.
        let pmr = Arc::clone(&self.pmr);

        loop {
            // Seed the next DFS root when the current search is exhausted.
            if self.stack.is_empty() {
                let &init = self.initials.get(self.initial_idx)?;
                self.initial_idx += 1;
                self.seed(init);
                // Entering the root: a zero-length accepting path is a valid result.
                if self.should_emit(&init, &pmr) {
                    self.emitted += 1;
                    return Some(self.materialize());
                }
                continue;
            }

            // Expand the top frame: try its next admissible outgoing edge.
            let top = self.stack.len() - 1;
            let cur = self.stack[top].node;
            let out_edges = &pmr.nodes.get(&cur).unwrap().out_edges;

            let mut descended = false;
            while self.stack[top].next_edge < out_edges.len() {
                let edge = out_edges[self.stack[top].next_edge];
                self.stack[top].next_edge += 1;
                if !self.admissible(cur, &edge) {
                    continue;
                }
                let target = edge.target;
                self.enter(edge);
                // Emit on entering an accepting node; DFS resumes past it on the next call.
                if self.should_emit(&target, &pmr) {
                    self.emitted += 1;
                    return Some(self.materialize());
                }
                descended = true;
                break;
            }
            if descended {
                continue; // descend into the freshly pushed child
            }
            // Top frame exhausted: backtrack.
            self.leave();
        }
    }
}

/// Hard cap on total frontier expansions in [`WalkEnum`], guaranteeing termination even in the
/// degenerate case where accepting nodes stop appearing but the frontier keeps growing on a cyclic
/// PMR. Generous so it never truncates a legitimate finite enumeration.
const WALK_MAX_EXPANSIONS: usize = 50_000_000;

/// One node of the shared, immutable prefix tree used by [`WalkEnum`]: a single step of some
/// partial path. Siblings share their parent via [`Rc`], so no path is ever copied; a result is
/// materialised by walking the parent chain back to the root.
struct PathNode {
    /// The predecessor step, or `None` at a root (an initial PMR node).
    parent: Option<Rc<PathNode>>,
    /// The PMR node reached by this step.
    node: PMRNodeID,
    /// The edge traversed into `node`; `None` at a root.
    edge_in: Option<PmrOutEdge>,
}

/// A lazy enumerator for [`PathMode::Walk`]: **all** paths, ordered by increasing length (shortest
/// paths first; equal-length paths grouped together).
///
/// Unlike the DFS [`PathEnumerator`], `Walk` is infinite on a cyclic PMR, so a depth-first walk
/// would get stuck in one cycle and never emit paths that branch elsewhere. Instead this keeps a
/// **FIFO frontier of partial paths** over a shared [`Rc`] prefix tree: popping the front and
/// appending every one-edge extension to the back enumerates paths breadth-first, i.e. by
/// increasing length — a *fair* enumeration where all length-`k` paths are produced before any
/// length-`k+1` path, so every finite path is eventually reached, with no recomputation (each
/// frontier node is expanded exactly once). Peak memory is the live frontier.
///
/// Termination is bounded two ways: `max_results` caps emitted paths (the common stop, since `*`/
/// `+` patterns keep reaching accepting nodes), and `max_expansions` caps total frontier pops (a
/// guard for the degenerate case where accepting nodes stop appearing but the frontier still grows).
pub(crate) struct WalkEnum {
    /// The PMR being enumerated (shared, read-only).
    pmr: Arc<PMR>,
    /// The variable registry used to decode `var_set` bits into names.
    reg: Arc<VariableRegistry>,
    /// FIFO frontier of live partial paths (breadth-first ⇒ shortest paths first).
    frontier: VecDeque<Rc<PathNode>>,
    /// Number of paths emitted so far (for the `max_results` cap).
    emitted: usize,
    /// Optional hard cap on emitted results.
    max_results: Option<usize>,
    /// Number of frontier nodes expanded so far (for the `max_expansions` guard).
    expansions: usize,
    /// Hard cap on total expansions (termination guard).
    max_expansions: usize,
}

impl WalkEnum {
    /// Creates a Walk enumerator seeded with every initial PMR node (sorted for determinism).
    pub(crate) fn new(pmr: Arc<PMR>, reg: Arc<VariableRegistry>) -> Self {
        let mut initials: Vec<PMRNodeID> = pmr.initial.iter().copied().collect();
        initials.sort_by_key(|id| *id.get_graph_node());
        let frontier: VecDeque<Rc<PathNode>> = initials
            .into_iter()
            .map(|node| {
                Rc::new(PathNode {
                    parent: None,
                    node,
                    edge_in: None,
                })
            })
            .collect();
        WalkEnum {
            pmr,
            reg,
            frontier,
            emitted: 0,
            max_results: None,
            expansions: 0,
            max_expansions: WALK_MAX_EXPANSIONS,
        }
    }

    /// Sets a hard cap on the number of results this enumerator will yield.
    pub(crate) fn with_max_results(mut self, max: usize) -> Self {
        self.max_results = Some(max);
        self
    }
}

impl Iterator for WalkEnum {
    type Item = PathTuple;

    fn next(&mut self) -> Option<PathTuple> {
        if self.max_results.is_some_and(|cap| self.emitted >= cap) {
            return None;
        }
        // Arc clone (cheap) so PMR reads don't conflict with `&mut self` on the frontier.
        let pmr = Arc::clone(&self.pmr);
        while let Some(p) = self.frontier.pop_front() {
            self.expansions += 1;
            if self.expansions > self.max_expansions {
                return None;
            }
            // Append every one-edge extension (parallel edges → distinct children) to the back.
            for edge in &pmr.nodes.get(&p.node).unwrap().out_edges {
                self.frontier.push_back(Rc::new(PathNode {
                    parent: Some(Rc::clone(&p)),
                    node: edge.target,
                    edge_in: Some(*edge),
                }));
            }
            // Emit on reaching an accepting node; extensions past it are already queued.
            if pmr.accepting.contains(&p.node) {
                self.emitted += 1;
                return Some(materialize_walk(&p, &self.reg));
            }
        }
        None
    }
}

/// Materialises a Walk result: walk the [`PathNode`] parent chain from `end` back to the root, then
/// decode the variable bindings along the edges in forward path order.
fn materialize_walk(end: &Rc<PathNode>, reg: &VariableRegistry) -> PathTuple {
    let target = *end.node.get_graph_node();
    // Collect edges from `end` back to the root; the loop breaks with the root's graph node.
    let mut edges: Vec<PmrOutEdge> = Vec::new();
    let mut cur: &Rc<PathNode> = end;
    let source = loop {
        if let Some(edge) = cur.edge_in {
            edges.push(edge);
        }
        match &cur.parent {
            Some(parent) => cur = parent,
            None => break *cur.node.get_graph_node(),
        }
    };
    edges.reverse();

    let mut node_map: BTreeMap<String, GraphNode> = BTreeMap::new();
    let mut list_map: BTreeMap<String, Vec<GraphNode>> = BTreeMap::new();
    for edge in &edges {
        decode_edge_bindings(edge, reg, &mut node_map, &mut list_map);
    }

    PathTuple {
        source,
        target,
        node_bindings: node_map.into_iter().collect(),
        list_bindings: list_map.into_iter().collect(),
    }
}

#[cfg(test)]
mod any_path_tests {
    use super::*;
    use crate::gql::parser::parse_standalone_path_pattern;
    use crate::pmr::ufa::register_gql_path_variables;
    use crate::storage::builder::PropertyGraphBuilder;
    use crate::storage::data_types::DataValue::{WikidataidP, WikidataidQ};
    use crate::storage::node::DataStore;
    use crate::storage::property_graph::PropertyGraph;
    use crate::storage::property_graph::builder::ParallelPropertyGraphBuilder;

    /// Build a full (whole-universe initial + accepting) PMR from a GQL path string.
    fn pmr_for(pg: &PropertyGraph, path_src: &str) -> (PMR, VariableRegistry) {
        let expr = parse_standalone_path_pattern(path_src).unwrap();
        let mut reg = VariableRegistry::new();
        register_gql_path_variables(&expr, &mut reg).unwrap();
        let gdb = pg.graph_view();
        let ufa = UFA::from_gql_path_with_vars(&expr, &gdb, &reg).unwrap();
        let pmr = PMR::build_pmr(&gdb, &ufa, &GraphNodeSet::All, &GraphNodeSet::All, &[]);
        (pmr, reg)
    }

    /// `true` iff some PMR node's outgoing edge multiset satisfies `pred`.
    fn any_node_edges(pmr: &PMR, pred: impl Fn(&[PmrOutEdge]) -> bool) -> bool {
        pmr.nodes.values().any(|node| pred(node.get_out_edges()))
    }

    #[test]
    fn any_path_list_bindings_in_path_order() {
        let dir = tempfile::tempdir().unwrap();
        let par = ParallelPropertyGraphBuilder::new(dir.path());
        // n0 -(P1)-> n1 -(P1)-> n2
        let (n0, n1, n2) = {
            let mut b = par.get_storage_builder();
            let n0 = b.store_data(WikidataidQ(10));
            let n1 = b.store_data(WikidataidQ(11));
            let n2 = b.store_data(WikidataidQ(12));
            let p1 = b.store_data(WikidataidP(1));
            b.insert_edge(n0, p1, n1);
            b.insert_edge(n1, p1, n2);
            (n0, n1, n2)
        };
        let pg = par.finalize();

        // The edge ids as stored in the finalised graph (builder-returned ids are
        // re-assigned on finalize, so read them back from the graph).
        let gdb = pg.graph_view();
        let p1n = gdb.data_value_to_graph_node(&WikidataidP(1));
        let (t01, e01) = gdb.object_edge_by_subject_predicate(n0, p1n);
        let (t12, e12) = gdb.object_edge_by_subject_predicate(n1, p1n);
        assert_eq!(t01, &[n1]);
        assert_eq!(t12, &[n2]);
        let (e10, e11) = (e01[0], e12[0]);

        let (pmr, reg) = pmr_for(&pg, "((a)-[e:P1]->(b))+");
        let tuples = pmr.compute_any_path_tuples(&reg);

        // Three connected (source, target) pairs (`grp_src,tgt`).
        let pairs: HashSet<(GraphNode, GraphNode)> =
            tuples.iter().map(|t| (t.source, t.target)).collect();
        assert_eq!(pairs, HashSet::from([(n0, n1), (n1, n2), (n0, n2)]));

        // The (n0, n2) path binds the list variables in path order: the edge variable
        // e = [e10, e11], and the node variables a = [n0, n1], b = [n1, n2] (the shared
        // interior node n1 is both the `b` of the first iteration and the `a` of the second).
        let t = tuples
            .iter()
            .find(|t| t.source == n0 && t.target == n2)
            .expect("(n0, n2) tuple");
        let list_of = |name: &str| -> Vec<GraphNode> {
            t.list_bindings
                .iter()
                .find(|(n, _)| n == name)
                .unwrap_or_else(|| panic!("{name} binding"))
                .1
                .clone()
        };
        assert_eq!(list_of("e"), vec![e10, e11]);
        assert_eq!(list_of("a"), vec![n0, n1]);
        assert_eq!(list_of("b"), vec![n1, n2]);
    }

    #[test]
    fn any_path_scalar_bindings_for_quantifier_free_pattern() {
        // Same shape as the list test but WITHOUT a quantifier, so every variable is a scalar
        // (node) variable: it must land in `node_bindings` (a single id each), and `list_bindings`
        // must stay empty. Exercises the scalar branch of `materialize_bindings`.
        let dir = tempfile::tempdir().unwrap();
        let par = ParallelPropertyGraphBuilder::new(dir.path());
        // n0 -(P1)-> n1
        let (n0, n1) = {
            let mut b = par.get_storage_builder();
            let n0 = b.store_data(WikidataidQ(130));
            let n1 = b.store_data(WikidataidQ(131));
            let p1 = b.store_data(WikidataidP(1));
            b.insert_edge(n0, p1, n1);
            (n0, n1)
        };
        let pg = par.finalize();

        // The stored edge id (re-assigned on finalize), read via the graph view.
        let gdb = pg.graph_view();
        let p1n = gdb.data_value_to_graph_node(&WikidataidP(1));
        let (t01, e01) = gdb.object_edge_by_subject_predicate(n0, p1n);
        assert_eq!(t01, &[n1]);
        let e01 = e01[0];

        let (pmr, reg) = pmr_for(&pg, "(a)-[e:P1]->(b)");
        // All three variables are scalars, none under a quantifier.
        assert_eq!(reg.is_list("a"), Some(false));
        assert_eq!(reg.is_list("e"), Some(false));
        assert_eq!(reg.is_list("b"), Some(false));

        let tuples = pmr.compute_any_path_tuples(&reg);
        let t = tuples
            .iter()
            .find(|t| t.source == n0 && t.target == n1)
            .expect("(n0, n1) tuple");

        // Scalars go to node_bindings (one id each); no list variable is bound.
        assert!(t.list_bindings.is_empty(), "a quantifier-free pattern binds no list variables");
        let node_of = |name: &str| -> GraphNode {
            t.node_bindings
                .iter()
                .find(|(n, _)| n == name)
                .unwrap_or_else(|| panic!("{name} binding"))
                .1
        };
        assert_eq!(node_of("a"), n0, "endpoint node variable a binds the source node");
        assert_eq!(node_of("e"), e01, "edge variable e binds the traversed edge id");
        assert_eq!(node_of("b"), n1, "endpoint node variable b binds the target node");
        assert_eq!(t.node_bindings.len(), 3, "exactly a, e, b are bound (wildcard wrap binds nothing)");
    }

    #[test]
    fn faithful_pmr_keeps_same_path_variable_variants() {
        // Multiplicity source (i): the same P1 edge matches two alternation branches
        // that bind different variables. Both must survive as parallel PMR edges with
        // the same target but different var_set (a plain HashSet<PMRNodeID> would drop one).
        let dir = tempfile::tempdir().unwrap();
        let par = ParallelPropertyGraphBuilder::new(dir.path());
        let _ids = {
            let mut b = par.get_storage_builder();
            let n0 = b.store_data(WikidataidQ(20));
            let n1 = b.store_data(WikidataidQ(21));
            let p1 = b.store_data(WikidataidP(1));
            b.insert_edge(n0, p1, n1);
            (n0, n1)
        };
        let pg = par.finalize();

        let (pmr, reg) = pmr_for(&pg, "(-[e:P1]->|-[f:P1]->)+");
        let e_mask = reg.mask_of("e").unwrap();
        let f_mask = reg.mask_of("f").unwrap();

        let kept_both = any_node_edges(&pmr, |outs| {
            outs.iter().any(|a| {
                a.var_set & e_mask != 0
                    && outs
                        .iter()
                        .any(|b| b.target == a.target && b.var_set & f_mask != 0)
            })
        });
        assert!(
            kept_both,
            "faithful PMR must keep both variable-binding variants of the same path"
        );
    }

    #[test]
    fn faithful_pmr_keeps_parallel_graph_edges() {
        // Multiplicity source (ii): two parallel P1 edges n0->n1 with distinct edge ids.
        let dir = tempfile::tempdir().unwrap();
        let par = ParallelPropertyGraphBuilder::new(dir.path());
        let n0 = {
            let mut b = par.get_storage_builder();
            let n0 = b.store_data(WikidataidQ(30));
            let n1 = b.store_data(WikidataidQ(31));
            let p1 = b.store_data(WikidataidP(1));
            b.insert_edge(n0, p1, n1);
            b.insert_edge(n0, p1, n1);
            n0
        };
        let pg = par.finalize();

        // Read the two parallel edges' ids back from the finalised graph.
        let gdb = pg.graph_view();
        let p1n = gdb.data_value_to_graph_node(&WikidataidP(1));
        let (_t, eids) = gdb.object_edge_by_subject_predicate(n0, p1n);
        assert_eq!(eids.len(), 2, "graph must keep both parallel edges");
        let (e_a, e_b) = (eids[0], eids[1]);
        assert_ne!(e_a, e_b, "the two parallel edges must have distinct ids");

        let (pmr, reg) = pmr_for(&pg, "((a)-[e:P1]->(b))+");
        let _ = &reg;

        let kept_both = any_node_edges(&pmr, |outs| {
            outs.iter().any(|a| {
                a.id == e_a && outs.iter().any(|b| b.target == a.target && b.id == e_b)
            })
        });
        assert!(
            kept_both,
            "parallel graph edges must both be kept as distinct PMR edges"
        );
    }

    #[test]
    fn any_path_terminates_on_a_cycle() {
        // n0 -P1-> n1 -P1-> n0 (a 2-cycle). Any-Path must terminate (no cycle following)
        // and return exactly the connected (source, target) pairs.
        let dir = tempfile::tempdir().unwrap();
        let par = ParallelPropertyGraphBuilder::new(dir.path());
        let (n0, n1) = {
            let mut b = par.get_storage_builder();
            let n0 = b.store_data(WikidataidQ(40));
            let n1 = b.store_data(WikidataidQ(41));
            let p1 = b.store_data(WikidataidP(1));
            b.insert_edge(n0, p1, n1);
            b.insert_edge(n1, p1, n0);
            (n0, n1)
        };
        let pg = par.finalize();

        let (pmr, reg) = pmr_for(&pg, "((a)-[e:P1]->(b))+");
        let tuples = pmr.compute_any_path_tuples(&reg);

        let pairs: HashSet<(GraphNode, GraphNode)> =
            tuples.iter().map(|t| (t.source, t.target)).collect();
        assert_eq!(
            pairs,
            HashSet::from([(n0, n1), (n1, n0), (n0, n0), (n1, n1)]),
            "every connected pair around the cycle, each exactly once"
        );
    }

    #[test]
    fn trail_enumerates_edge_distinct_paths_on_a_cycle() {
        // Directed 3-cycle n0 -P1-> n1 -P1-> n2 -P1-> n0. A trail may not reuse an edge, so from
        // each node exactly three trails exist (lengths 1..=3, one per target); a fourth turn
        // would reuse the first edge. The enumeration must therefore terminate.
        let dir = tempfile::tempdir().unwrap();
        let par = ParallelPropertyGraphBuilder::new(dir.path());
        let (n0, n1, n2) = {
            let mut b = par.get_storage_builder();
            let n0 = b.store_data(WikidataidQ(50));
            let n1 = b.store_data(WikidataidQ(51));
            let n2 = b.store_data(WikidataidQ(52));
            let p1 = b.store_data(WikidataidP(1));
            b.insert_edge(n0, p1, n1);
            b.insert_edge(n1, p1, n2);
            b.insert_edge(n2, p1, n0);
            (n0, n1, n2)
        };
        let pg = par.finalize();

        let (pmr, reg) = pmr_for(&pg, "((a)-[e:P1]->(b))+");
        let pmr = Arc::new(pmr);
        let reg = Arc::new(reg);
        let tuples: Vec<PathTuple> =
            PathEnumerator::new(Arc::clone(&pmr), Arc::clone(&reg), PathMode::Trail).collect();

        let pairs: HashSet<(GraphNode, GraphNode)> =
            tuples.iter().map(|t| (t.source, t.target)).collect();
        let nodes = [n0, n1, n2];
        let all: HashSet<(GraphNode, GraphNode)> = nodes
            .iter()
            .flat_map(|&s| nodes.iter().map(move |&t| (s, t)))
            .collect();
        assert_eq!(pairs, all, "trail reaches every ordered pair around the cycle");
        assert_eq!(tuples.len(), 9, "exactly one trail per ordered pair (3 sources × 3 lengths)");
    }

    #[test]
    fn trail_keeps_parallel_edges_apart_while_any_path_collapses() {
        // Two parallel P1 edges n0 -> n1 with distinct edge ids.
        let dir = tempfile::tempdir().unwrap();
        let par = ParallelPropertyGraphBuilder::new(dir.path());
        let (n0, n1) = {
            let mut b = par.get_storage_builder();
            let n0 = b.store_data(WikidataidQ(60));
            let n1 = b.store_data(WikidataidQ(61));
            let p1 = b.store_data(WikidataidP(1));
            b.insert_edge(n0, p1, n1);
            b.insert_edge(n0, p1, n1);
            (n0, n1)
        };
        let pg = par.finalize();

        let gdb = pg.graph_view();
        let p1n = gdb.data_value_to_graph_node(&WikidataidP(1));
        let (_t, eids) = gdb.object_edge_by_subject_predicate(n0, p1n);
        assert_eq!(eids.len(), 2);
        let (e_a, e_b) = (eids[0], eids[1]);
        assert_ne!(e_a, e_b);

        let (pmr, reg) = pmr_for(&pg, "((a)-[e:P1]->(b))+");
        let pmr = Arc::new(pmr);
        let reg = Arc::new(reg);

        // Trail sees the two parallel edges as two distinct trails n0 -> n1.
        let trails: Vec<PathTuple> =
            PathEnumerator::new(Arc::clone(&pmr), Arc::clone(&reg), PathMode::Trail).collect();
        assert_eq!(trails.len(), 2, "one trail per parallel edge");
        assert!(trails.iter().all(|t| (t.source, t.target) == (n0, n1)));
        let e_bindings: HashSet<GraphNode> = trails
            .iter()
            .map(|t| {
                let (_, seq) = t.list_bindings.iter().find(|(n, _)| n == "e").unwrap();
                assert_eq!(seq.len(), 1, "each trail binds e to a single edge");
                seq[0]
            })
            .collect();
        assert_eq!(e_bindings, HashSet::from([e_a, e_b]));

        // Any-Path collapses to a single representative for the (n0, n1) pair.
        let any = pmr.compute_any_path_tuples(reg.as_ref());
        assert_eq!(
            any.iter().filter(|t| (t.source, t.target) == (n0, n1)).count(),
            1,
            "Any-Path keeps one representative per (source, target)"
        );
    }

    #[test]
    fn simple_rejects_self_loop_that_trail_takes_once() {
        // Data self-loop n0 -P1-> n0. Fork-D regression: the node-transitions that merely stay at
        // n0 must NOT count as revisiting it — only the real edge step does.
        let dir = tempfile::tempdir().unwrap();
        let par = ParallelPropertyGraphBuilder::new(dir.path());
        let n0 = {
            let mut b = par.get_storage_builder();
            let n0 = b.store_data(WikidataidQ(70));
            let p1 = b.store_data(WikidataidP(1));
            b.insert_edge(n0, p1, n0);
            n0
        };
        let pg = par.finalize();

        let gdb = pg.graph_view();
        let p1n = gdb.data_value_to_graph_node(&WikidataidP(1));
        let (_t, eids) = gdb.object_edge_by_subject_predicate(n0, p1n);
        let e_loop = eids[0];

        let (pmr, reg) = pmr_for(&pg, "((a)-[e:P1]->(b))+");
        let pmr = Arc::new(pmr);
        let reg = Arc::new(reg);

        // Trail traverses the loop exactly once: (n0, n0) with e = [e_loop]; a second turn reuses it.
        let trails: Vec<PathTuple> =
            PathEnumerator::new(Arc::clone(&pmr), Arc::clone(&reg), PathMode::Trail).collect();
        assert_eq!(trails.len(), 1);
        assert_eq!((trails[0].source, trails[0].target), (n0, n0));
        let (_, e_seq) = trails[0].list_bindings.iter().find(|(n, _)| n == "e").unwrap();
        assert_eq!(e_seq, &vec![e_loop]);

        // Simple forbids re-entering n0 across the edge step, so no path completes — but the build
        // and the node-transitions along the way must not panic or wrongly reject earlier.
        let simple: Vec<PathTuple> =
            PathEnumerator::new(Arc::clone(&pmr), Arc::clone(&reg), PathMode::Simple).collect();
        assert!(simple.is_empty(), "simple path cannot revisit n0 via the self-loop");
    }

    /// The intermediate graph node of each `(s, t)` path (first `y` binding), for filtering.
    fn mid_nodes_st(tuples: &[PathTuple], s: GraphNode, t: GraphNode) -> HashSet<GraphNode> {
        tuples
            .iter()
            .filter(|p| (p.source, p.target) == (s, t))
            .map(|p| {
                let (_, y) = p.list_bindings.iter().find(|(n, _)| n == "y").unwrap();
                y[0]
            })
            .collect()
    }

    #[test]
    fn shortest_enumerates_all_shortest_paths_diamond() {
        // Diamond s→a→t, s→b→t: two equal-length (2) shortest paths from s to t.
        let dir = tempfile::tempdir().unwrap();
        let par = ParallelPropertyGraphBuilder::new(dir.path());
        let (s, a, b, t) = {
            let mut bld = par.get_storage_builder();
            let s = bld.store_data(WikidataidQ(80));
            let a = bld.store_data(WikidataidQ(81));
            let b = bld.store_data(WikidataidQ(82));
            let t = bld.store_data(WikidataidQ(83));
            let p1 = bld.store_data(WikidataidP(1));
            bld.insert_edge(s, p1, a);
            bld.insert_edge(s, p1, b);
            bld.insert_edge(a, p1, t);
            bld.insert_edge(b, p1, t);
            (s, a, b, t)
        };
        let pg = par.finalize();

        let (pmr, reg) = pmr_for(&pg, "((x)-[e:P1]->(y))+");
        let pmr = Arc::new(pmr);
        let reg = Arc::new(reg);

        // Shortest yields *both* length-2 paths s→a→t and s→b→t for the (s, t) pair.
        let shortest: Vec<PathTuple> =
            PathEnumerator::new(Arc::clone(&pmr), Arc::clone(&reg), PathMode::Shortest).collect();
        let st: Vec<&PathTuple> = shortest
            .iter()
            .filter(|p| (p.source, p.target) == (s, t))
            .collect();
        assert_eq!(st.len(), 2, "both shortest paths (via a, via b)");
        assert_eq!(
            mid_nodes_st(&shortest, s, t),
            HashSet::from([a, b]),
            "the two shortest paths differ in their intermediate node"
        );

        // Any-Path collapses the (s, t) pair to a single representative.
        let any = pmr.compute_any_path_tuples(reg.as_ref());
        assert_eq!(
            any.iter().filter(|p| (p.source, p.target) == (s, t)).count(),
            1,
            "Any keeps one representative per pair"
        );
    }

    #[test]
    fn shortest_prunes_longer_alternative() {
        // s→a→t, s→b→t (length 2) plus a longer detour s→c→d→t (length 3).
        let dir = tempfile::tempdir().unwrap();
        let par = ParallelPropertyGraphBuilder::new(dir.path());
        let (s, a, b, t) = {
            let mut bld = par.get_storage_builder();
            let s = bld.store_data(WikidataidQ(90));
            let a = bld.store_data(WikidataidQ(91));
            let b = bld.store_data(WikidataidQ(92));
            let t = bld.store_data(WikidataidQ(93));
            let c = bld.store_data(WikidataidQ(94));
            let d = bld.store_data(WikidataidQ(95));
            let p1 = bld.store_data(WikidataidP(1));
            bld.insert_edge(s, p1, a);
            bld.insert_edge(s, p1, b);
            bld.insert_edge(a, p1, t);
            bld.insert_edge(b, p1, t);
            bld.insert_edge(s, p1, c);
            bld.insert_edge(c, p1, d);
            bld.insert_edge(d, p1, t);
            (s, a, b, t)
        };
        let pg = par.finalize();

        let (pmr, reg) = pmr_for(&pg, "((x)-[e:P1]->(y))+");
        let pmr = Arc::new(pmr);
        let reg = Arc::new(reg);

        let shortest: Vec<PathTuple> =
            PathEnumerator::new(Arc::clone(&pmr), Arc::clone(&reg), PathMode::Shortest).collect();
        let st: Vec<&PathTuple> = shortest
            .iter()
            .filter(|p| (p.source, p.target) == (s, t))
            .collect();
        // Only the two length-2 paths; the length-3 detour via c,d is not shortest.
        assert_eq!(st.len(), 2, "only the shortest (length-2) s→t paths");
        assert_eq!(mid_nodes_st(&shortest, s, t), HashSet::from([a, b]));
        for p in &st {
            let (_, e) = p.list_bindings.iter().find(|(n, _)| n == "e").unwrap();
            assert_eq!(e.len(), 2, "a shortest s→t path has exactly two edges");
        }
    }

    /// Path length in graph edges = length of the `e` list binding.
    fn e_len(t: &PathTuple) -> usize {
        t.list_bindings.iter().find(|(n, _)| n == "e").unwrap().1.len()
    }

    #[test]
    fn walk_is_fair_and_length_ordered_on_a_cycle() {
        // Directed 3-cycle n0→n1→n2→n0. Walk is infinite here; take(15) must yield 15 results
        // ordered by increasing length (fair — shortest first, not stuck in one cycle).
        let dir = tempfile::tempdir().unwrap();
        let par = ParallelPropertyGraphBuilder::new(dir.path());
        {
            let mut b = par.get_storage_builder();
            let n0 = b.store_data(WikidataidQ(100));
            let n1 = b.store_data(WikidataidQ(101));
            let n2 = b.store_data(WikidataidQ(102));
            let p1 = b.store_data(WikidataidP(1));
            b.insert_edge(n0, p1, n1);
            b.insert_edge(n1, p1, n2);
            b.insert_edge(n2, p1, n0);
        }
        let pg = par.finalize();

        let (pmr, reg) = pmr_for(&pg, "((x)-[e:P1]->(y))+");
        let pmr = Arc::new(pmr);
        let reg = Arc::new(reg);

        let walk: Vec<PathTuple> = WalkEnum::new(Arc::clone(&pmr), Arc::clone(&reg)).take(15).collect();
        assert_eq!(walk.len(), 15, "Walk keeps enumerating cycle-repeating paths (infinite)");
        let lengths: Vec<usize> = walk.iter().map(e_len).collect();
        // Lengths are sorted ascending (shortest first; equal lengths may repeat, so `<=` not `<`).
        assert!(
            lengths.windows(2).all(|w| w[0] <= w[1]),
            "fair: results sorted by ascending length; got {lengths:?}"
        );
        assert_eq!(lengths[0], 1, "shortest walks come first");
    }

    #[test]
    fn walk_enumerates_all_paths_acyclic() {
        // s→a→t (length 2) and s→c→d→t (length 3): Walk yields *both* s→t paths; Shortest only the
        // length-2 one. Acyclic ⇒ the Walk frontier drains and the enumeration terminates.
        let dir = tempfile::tempdir().unwrap();
        let par = ParallelPropertyGraphBuilder::new(dir.path());
        let (s, t) = {
            let mut b = par.get_storage_builder();
            let s = b.store_data(WikidataidQ(110));
            let a = b.store_data(WikidataidQ(111));
            let t = b.store_data(WikidataidQ(112));
            let c = b.store_data(WikidataidQ(113));
            let d = b.store_data(WikidataidQ(114));
            let p1 = b.store_data(WikidataidP(1));
            b.insert_edge(s, p1, a);
            b.insert_edge(a, p1, t);
            b.insert_edge(s, p1, c);
            b.insert_edge(c, p1, d);
            b.insert_edge(d, p1, t);
            (s, t)
        };
        let pg = par.finalize();

        let (pmr, reg) = pmr_for(&pg, "((x)-[e:P1]->(y))+");
        let pmr = Arc::new(pmr);
        let reg = Arc::new(reg);

        let walk: Vec<PathTuple> = WalkEnum::new(Arc::clone(&pmr), Arc::clone(&reg)).collect();
        let st_lengths: HashSet<usize> = walk
            .iter()
            .filter(|p| (p.source, p.target) == (s, t))
            .map(e_len)
            .collect();
        assert_eq!(
            st_lengths,
            HashSet::from([2, 3]),
            "Walk enumerates both the length-2 and length-3 s→t paths"
        );

        let shortest: Vec<PathTuple> =
            PathEnumerator::new(Arc::clone(&pmr), Arc::clone(&reg), PathMode::Shortest).collect();
        assert_eq!(
            shortest.iter().filter(|p| (p.source, p.target) == (s, t)).count(),
            1,
            "Shortest keeps only the length-2 s→t path"
        );
    }

    #[test]
    fn walk_cap_terminates_on_a_cycle() {
        // The infinite cyclic Walk must stop at the `max_results` cap.
        let dir = tempfile::tempdir().unwrap();
        let par = ParallelPropertyGraphBuilder::new(dir.path());
        {
            let mut b = par.get_storage_builder();
            let n0 = b.store_data(WikidataidQ(120));
            let n1 = b.store_data(WikidataidQ(121));
            let p1 = b.store_data(WikidataidP(1));
            b.insert_edge(n0, p1, n1);
            b.insert_edge(n1, p1, n0);
        }
        let pg = par.finalize();

        let (pmr, reg) = pmr_for(&pg, "((x)-[e:P1]->(y))+");
        let pmr = Arc::new(pmr);
        let reg = Arc::new(reg);

        let walk: Vec<PathTuple> = WalkEnum::new(Arc::clone(&pmr), Arc::clone(&reg))
            .with_max_results(5)
            .collect();
        assert_eq!(walk.len(), 5, "the cap bounds the otherwise-infinite Walk");
    }

    /// The set of `(s, t)` path signatures in `tuples`, each identified by its `y` binding — the
    /// sequence of graph nodes visited after the source (unique per path in a graph without
    /// parallel edges).
    fn st_signatures(
        tuples: &[PathTuple],
        s: GraphNode,
        t: GraphNode,
    ) -> HashSet<Vec<GraphNode>> {
        tuples
            .iter()
            .filter(|p| (p.source, p.target) == (s, t))
            .map(|p| p.list_bindings.iter().find(|(n, _)| n == "y").unwrap().1.clone())
            .collect()
    }

    #[test]
    fn cross_mode_result_sets_are_nested() {
        // One graph that separates all five modes at the (s, t) pair. Besides the two length-2
        // paths s→a→t and s→p→t, there is a longer detour s→c→d→t (length 3) and a 2-cycle a⇄b that
        // lets a *trail* leave and re-enter a (s→a→b→a→t) without repeating an edge.
        //
        //   Shortest ⊂ Simple ⊂ Trail ⊂ Walk,   |Any| = 1  (a shortest representative)
        //      {a,p}     +{c-d}   +{a-b-a}   +edge-repeating walks
        let dir = tempfile::tempdir().unwrap();
        let par = ParallelPropertyGraphBuilder::new(dir.path());
        let (s, a, b, p, c, d, t) = {
            let mut bld = par.get_storage_builder();
            let s = bld.store_data(WikidataidQ(200));
            let a = bld.store_data(WikidataidQ(201));
            let b = bld.store_data(WikidataidQ(202));
            let p = bld.store_data(WikidataidQ(203));
            let c = bld.store_data(WikidataidQ(204));
            let d = bld.store_data(WikidataidQ(205));
            let t = bld.store_data(WikidataidQ(206));
            let p1 = bld.store_data(WikidataidP(1));
            bld.insert_edge(s, p1, a);
            bld.insert_edge(a, p1, t);
            bld.insert_edge(a, p1, b);
            bld.insert_edge(b, p1, a); // a⇄b 2-cycle
            bld.insert_edge(s, p1, p);
            bld.insert_edge(p, p1, t);
            bld.insert_edge(s, p1, c);
            bld.insert_edge(c, p1, d);
            bld.insert_edge(d, p1, t);
            (s, a, b, p, c, d, t)
        };
        let pg = par.finalize();

        let (pmr, reg) = pmr_for(&pg, "((x)-[e:P1]->(y))+");
        let pmr = Arc::new(pmr);
        let reg = Arc::new(reg);

        let enumerate = |mode| -> Vec<PathTuple> {
            PathEnumerator::new(Arc::clone(&pmr), Arc::clone(&reg), mode).collect()
        };
        let sig_shortest = st_signatures(&enumerate(PathMode::Shortest), s, t);
        let sig_simple = st_signatures(&enumerate(PathMode::Simple), s, t);
        let sig_trail = st_signatures(&enumerate(PathMode::Trail), s, t);
        // Walk is infinite (a⇄b); take enough to cover the length-6 path s→a→b→a→b→a→t.
        let walk: Vec<PathTuple> = WalkEnum::new(Arc::clone(&pmr), Arc::clone(&reg))
            .take(200)
            .collect();
        let sig_walk = st_signatures(&walk, s, t);

        // Exact sets, smallest to largest.
        assert_eq!(sig_shortest, HashSet::from([vec![a, t], vec![p, t]]));
        assert_eq!(sig_simple, HashSet::from([vec![a, t], vec![p, t], vec![c, d, t]]));
        assert_eq!(
            sig_trail,
            HashSet::from([vec![a, t], vec![p, t], vec![c, d, t], vec![a, b, a, t]])
        );

        // Strictly nested: each mode is a superset of the previous.
        assert!(sig_shortest.is_subset(&sig_simple));
        assert!(sig_simple.is_subset(&sig_trail));
        assert!(sig_trail.is_subset(&sig_walk));

        // Each step adds exactly the discriminating path.
        assert_eq!(
            &sig_simple - &sig_shortest,
            HashSet::from([vec![c, d, t]]),
            "Simple adds the longer node-distinct path that is not shortest"
        );
        assert_eq!(
            &sig_trail - &sig_simple,
            HashSet::from([vec![a, b, a, t]]),
            "Trail adds the node-revisiting (but edge-distinct) path"
        );
        assert!(
            sig_walk.contains(&vec![a, b, a, b, a, t]),
            "Walk includes an edge-repeating path that Trail forbids"
        );

        // Any picks exactly one representative per pair, and it is a shortest path.
        let any = pmr.compute_any_path_tuples(reg.as_ref());
        let any_st: Vec<&AnyPathTuple> =
            any.iter().filter(|p| (p.source, p.target) == (s, t)).collect();
        assert_eq!(any_st.len(), 1, "Any yields one representative per pair");
        let any_y = &any_st[0].list_bindings.iter().find(|(n, _)| n == "y").unwrap().1;
        assert_eq!(any_y.len(), 2, "Any's representative is a shortest (length-2) path");
    }
}
