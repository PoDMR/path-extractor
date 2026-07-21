//! Builder for [`PropertyGraph`].

use crate::constants::{COLUMN_STORAGE_CAPACITY, PATH_STRING_STORAGE, STRING_STORAGE_CAPACITY};
use crate::ext_string::{ExtStringStorage, StringStorage};
use crate::file_vec::{FileVec, ParallelFileVec, Writer};
use crate::storage::builder::PropertyGraphBuilder;
use crate::storage::columns::Column;
use crate::storage::indexed_relation::IndexedRelation;
use crate::storage::node::{from_wikidata_id, DataStore, Node, NodeType};
use crate::storage::property_graph::PropertyGraph;
use crate::storage::relation_store::RelationStore;
use crate::storage::simple_relation::SimpleRelation;
use rayon::prelude::*;
use std::fs::create_dir_all;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

/// Per-thread builder for a [`PropertyGraph`].
///
/// Obtained from [`ParallelPropertyGraphBuilder::get_storage_builder`]. All
/// insertions are forwarded to the parent's parallel file vectors.
pub struct Builder<'a> {
    /// The owning parallel builder, shared across all threads.
    parent: &'a ParallelPropertyGraphBuilder,
    /// Writer for the `(edge, source, label, target)` relation.
    edge_writer: Writer<'a, [Node; 4]>,
    /// Writer for the `(node, label)` relation.
    node_label_writer: Writer<'a, [Node; 2]>,
    /// Writer for the `(node, key, value)` property relation.
    node_property_writer: Writer<'a, [Node; 3]>,
    /// Writer for the `(edge, key, value)` property relation.
    edge_property_writer: Writer<'a, [Node; 3]>,
}

impl DataStore for Builder<'_> {
    fn get_string_storage(&self) -> &impl StringStorage {
        &self.parent.ext_strings
    }
}

impl PropertyGraphBuilder for Builder<'_> {
    type MyStorageEngine = PropertyGraph;

    fn insert_edge(&mut self, source: Node, label: Node, target: Node) -> Node {
        let edge = self.parent.next_edge_id();
        self.edge_writer.insert([edge, source, label, target]);
        edge
    }

    fn insert_node_label(&mut self, node: Node, label: Node) {
        self.node_label_writer.insert([node, label]);
    }

    fn insert_node_property(&mut self, node: Node, key: Node, value: Node) {
        self.node_property_writer.insert([node, key, value]);
    }

    fn insert_edge_property(&mut self, edge: Node, key: Node, value: Node) {
        self.edge_property_writer.insert([edge, key, value]);
    }

    /// Not supported on a per-thread [`Builder`].
    ///
    /// # Panics
    ///
    /// Always panics. In parallel builds, call
    /// [`ParallelPropertyGraphBuilder::finalize`] instead.
    fn finalize(self) -> PropertyGraph {
        panic!(
            "Called finalize() on a Builder. \
             In parallel builds, finalize() must be called on the ParallelPropertyGraphBuilder."
        )
    }
}

/// Sort `raw` lexicographically by all columns, then split it into an
/// [`Arc<SimpleRelation<M>>`] with one on-disk [`FileVec`] per column.
///
/// Zero-padded trailing slots written by [`ParallelFileVec`] writers are
/// recognised by `entry[0].id == 0` and skipped.
pub(crate) fn sort_into_simple_relation<const M: usize>(
    raw: &mut FileVec<[Node; M]>,
    path: &Path,
    name: &str,
) -> Arc<SimpleRelation<M>> {
    raw.par_sort_unstable_by_key(|arr| arr.map(|n| n.id));
    let mut cols: [FileVec<Node>; M] = std::array::from_fn(|i| unsafe {
        FileVec::<Node>::new_named(&path.join(format!("{name}.{i}")), COLUMN_STORAGE_CAPACITY)
    });
    for entry in raw.iter() {
        if entry[0].id == 0 { continue; }
        for (col, val) in cols.iter_mut().zip(entry.iter()) {
            col.push(*val);
        }
    }
    Arc::new(SimpleRelation {
        columns: cols.map(Column::from),
    })
}

/// Parallel builder for [`PropertyGraph`].
///
/// Accumulates all four relation streams concurrently across threads. Call
/// [`finalize`](Self::finalize) once all threads have finished inserting to
/// sort, index, and produce the final [`PropertyGraph`].
pub struct ParallelPropertyGraphBuilder {
    /// Shared string storage for values that do not fit inline in a [`Node`].
    ext_strings: ExtStringStorage,
    /// Parallel accumulator for `(edge, source, label, target)` 4-tuples.
    edges: ParallelFileVec<[Node; 4]>,
    /// Parallel accumulator for `(node, label)` pairs.
    node_labels: ParallelFileVec<[Node; 2]>,
    /// Parallel accumulator for `(node, key, value)` triples.
    node_properties: ParallelFileVec<[Node; 3]>,
    /// Parallel accumulator for `(edge, key, value)` triples.
    edge_properties: ParallelFileVec<[Node; 3]>,
    /// Monotonically increasing counter used to assign unique edge node IDs.
    edge_counter: AtomicU64,
    /// Root directory for all on-disk files created during the build.
    path: PathBuf,
}

impl ParallelPropertyGraphBuilder {
    /// Creates a new builder rooted at `path`, initialising all parallel file vectors and
    /// the shared string storage under that directory.
    pub fn new(path: &Path) -> Self {
        create_dir_all(path).unwrap();
        Self {
            path: path.to_owned(),
            ext_strings: ExtStringStorage::open(
                &path.join(PATH_STRING_STORAGE),
                STRING_STORAGE_CAPACITY,
            ),
            edges: unsafe {
                ParallelFileVec::new_named(&path.join("edges_parallel"), COLUMN_STORAGE_CAPACITY)
            },
            node_labels: unsafe {
                ParallelFileVec::new_named(
                    &path.join("node_labels_parallel"),
                    COLUMN_STORAGE_CAPACITY,
                )
            },
            node_properties: unsafe {
                ParallelFileVec::new_named(
                    &path.join("node_properties_parallel"),
                    COLUMN_STORAGE_CAPACITY,
                )
            },
            edge_properties: unsafe {
                ParallelFileVec::new_named(
                    &path.join("edge_properties_parallel"),
                    COLUMN_STORAGE_CAPACITY,
                )
            },
            edge_counter: AtomicU64::new(1),
        }
    }

    /// Returns a per-thread [`Builder`]. Call once per thread.
    pub fn get_storage_builder(&self) -> Builder<'_> {
        Builder {
            parent: self,
            edge_writer: self.edges.get_writer(),
            node_label_writer: self.node_labels.get_writer(),
            node_property_writer: self.node_properties.get_writer(),
            edge_property_writer: self.edge_properties.get_writer(),
        }
    }

    /// Generates a unique node ID for a new edge using [`NodeType::AnonymousEdge`].
    fn next_edge_id(&self) -> Node {
        let id = self.edge_counter.fetch_add(1, Ordering::Relaxed);
        from_wikidata_id(id, NodeType::AnonymousEdge)
    }

    /// Sorts and indexes all relations, then produces the final [`PropertyGraph`].
    pub fn finalize(self) -> PropertyGraph {
        let mut raw_edges = self.edges.into_inner();
        let mut raw_node_labels = self.node_labels.into_inner();
        let mut raw_node_properties = self.node_properties.into_inner();
        let raw_edge_properties = self.edge_properties.into_inner();

        // ── edges ─────────────────────────────────────────────────────────────
        // raw 4-tuples: [temp_edge_id, source, label, target]
        //
        // Sort by [source, label, target] for a canonical row order.  Row i then
        // gets the permanent edge ID from_wikidata_id(i, AnonymousEdge), so the
        // lower 56 bits of the ID equal the row index directly.
        //
        // Note: ParallelFileVec writers pre-allocate buffer slots; unfilled trailing
        // slots are zero-initialised.  We skip them by checking entry[0].id == 0
        // (a real temp edge ID is always from_wikidata_id(c≥1, AnonymousEdge) ≠ 0).
        raw_edges.par_sort_unstable_by_key(|arr| [arr[1], arr[2], arr[3]]);

        let mut e_src = unsafe {
            FileVec::<Node>::new_named(&self.path.join("edges.0"), COLUMN_STORAGE_CAPACITY)
        };
        let mut e_lbl = unsafe {
            FileVec::<Node>::new_named(&self.path.join("edges.1"), COLUMN_STORAGE_CAPACITY)
        };
        let mut e_tgt = unsafe {
            FileVec::<Node>::new_named(&self.path.join("edges.2"), COLUMN_STORAGE_CAPACITY)
        };
        let mut remap = unsafe {
            FileVec::<[Node; 2]>::new_named(&self.path.join("edges_remap"), COLUMN_STORAGE_CAPACITY)
        };
        let mut raw_by_src = unsafe {
            FileVec::<[Node; 2]>::new_named(
                &self.path.join("edges_by_source_raw"),
                COLUMN_STORAGE_CAPACITY,
            )
        };
        let mut raw_by_tgt = unsafe {
            FileVec::<[Node; 2]>::new_named(
                &self.path.join("edges_by_target_raw"),
                COLUMN_STORAGE_CAPACITY,
            )
        };
        let mut raw_by_lbl = unsafe {
            FileVec::<[Node; 4]>::new_named(
                &self.path.join("edges_by_label_raw"),
                COLUMN_STORAGE_CAPACITY,
            )
        };

        // Single pass: build SimpleRelation columns, remap (old_temp_id → new row ID),
        // and the three by-* index input files.  All five outputs are filled together
        // so that row_idx stays consistent across them.
        let mut row_idx = 0u64;
        for entry in raw_edges.iter() {
            if entry[0].id == 0 { continue; } // skip zero-padded writer buffer slots
            let new_id = from_wikidata_id(row_idx, NodeType::AnonymousEdge);
            e_src.push(entry[1]);
            e_lbl.push(entry[2]);
            e_tgt.push(entry[3]);
            remap.push([entry[0], new_id]);       // [old_temp_id, new_row_id]
            raw_by_src.push([entry[1], new_id]);  // [source, edge_id]
            raw_by_tgt.push([entry[3], new_id]);  // [target, edge_id]
            raw_by_lbl.push([entry[2], new_id, entry[1], entry[3]]);  // [label, edge_id, src, dst]
            row_idx += 1;
        }

        // The raw edge accumulator (the largest intermediate) is fully consumed;
        // free it before allocating the by-* index files below.
        raw_edges.delete();

        let edges = Arc::new(SimpleRelation {
            columns: [e_src.into(), e_lbl.into(), e_tgt.into()],
        });

        // Sort remap by old_temp_id so that remap[counter_val - 1] gives the new ID
        // for the edge whose build-time counter value was counter_val (1-based).
        remap.par_sort_unstable_by_key(|arr| arr[0]);

        let edges_by_source = sort_into_simple_relation(&mut raw_by_src, &self.path, "edges_by_source");
        raw_by_src.delete();
        let edges_by_target = sort_into_simple_relation(&mut raw_by_tgt, &self.path, "edges_by_target");
        raw_by_tgt.delete();
        // raw_by_lbl layout: [label=0, edge_id=1, src=2, dst=3]
        // edges_by_label: sorted by [label, src], data=[src, edge_id, dst]
        let edges_by_label = IndexedRelation::create_sorted_relation(
            &mut raw_by_lbl,
            0,
            [2, 1, 3],  // data: [src, edge_id, dst]
            &self.path,
            "edges_by_label",
        );
        // edges_by_label_dst: sorted by [label, dst], data=[dst, edge_id, src]
        let edges_by_label_dst = IndexedRelation::create_sorted_relation(
            &mut raw_by_lbl,
            0,
            [3, 1, 2],  // data: [dst, edge_id, src]
            &self.path,
            "edges_by_label_dst",
        );
        raw_by_lbl.delete();

        // Rewrite edge_properties: replace old temp_id with the new row-based ID.
        // The remap is sorted by old_temp_id; counter_value c is at remap[c - 1].
        let mut raw_ep_remapped = unsafe {
            FileVec::<[Node; 3]>::new_named(
                &self.path.join("edge_properties_remapped"),
                COLUMN_STORAGE_CAPACITY,
            )
        };
        for entry in raw_edge_properties.iter() {
            if entry[0].id == 0 { continue; } // skip zero-padded writer buffer slots
            let counter_val = entry[0].id & Node::VALUE_MASK;
            let new_id = remap[(counter_val - 1) as usize][1];
            raw_ep_remapped.push([new_id, entry[1], entry[2]]);
        }

        // Both the raw edge-property accumulator and the remap table are now fully
        // consumed; free them before building the remaining relations.
        raw_edge_properties.delete();
        remap.delete();

        // node_labels: SimpleRelation<2> [node, label] sorted by node first,
        // then rebuild for the label index.
        let node_labels = sort_into_simple_relation(&mut raw_node_labels, &self.path, "node_labels");
        let node_labels_by_label = IndexedRelation::create_sorted_relation(
            &mut raw_node_labels,
            1,
            [0],
            &self.path,
            "node_labels_by_label",
        );
        raw_node_labels.delete();

        let node_properties = sort_into_simple_relation(&mut raw_node_properties, &self.path, "node_properties");
        // Data columns [value, node] (sort key [key, value, node]) so a property-value
        // equality can be served by a binary search on the value column.
        let node_properties_by_key = IndexedRelation::create_sorted_relation(
            &mut raw_node_properties,
            1,
            [2, 0],
            &self.path,
            "node_properties_by_key",
        );
        raw_node_properties.delete();

        let edge_properties = sort_into_simple_relation(&mut raw_ep_remapped, &self.path, "edge_properties");
        // Data columns [value, edge] (sort key [key, value, edge]), mirroring
        // node_properties_by_key, so edge property specs binary-search on value.
        let edge_properties_by_key = IndexedRelation::create_sorted_relation(
            &mut raw_ep_remapped,
            1,
            [2, 0],
            &self.path,
            "edge_properties_by_key",
        );
        raw_ep_remapped.delete();

        self.ext_strings.finalize();

        let mut store = RelationStore::new(Arc::new(self.ext_strings));
        store.insert_simple("edges", edges);
        store.insert_simple("edges_by_source", edges_by_source);
        store.insert_simple("edges_by_target", edges_by_target);
        store.insert_indexed("edges_by_label", edges_by_label);
        store.insert_indexed("edges_by_label_dst", edges_by_label_dst);
        store.insert_simple("node_labels", node_labels);
        store.insert_indexed("node_labels_by_label", node_labels_by_label);
        store.insert_simple("node_properties", node_properties);
        store.insert_indexed("node_properties_by_key", node_properties_by_key);
        store.insert_simple("edge_properties", edge_properties);
        store.insert_indexed("edge_properties_by_key", edge_properties_by_key);
        PropertyGraph::from_store(store)
    }
}
