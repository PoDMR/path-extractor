//! [`RelationStore`] — a general, name-keyed collection of columnar relations.
//!
//! The property graph ([`crate::storage::property_graph::PropertyGraph`]) is a
//! thin wrapper
//! over a single [`RelationStore`]. A store holds an arbitrary number of
//! [`SimpleRelation`]s and [`IndexedRelation`]s of arbitrary arity, each looked
//! up by name, together with the shared [`ExtStringStorage`].
//!
//! Relations are stored type-erased (`Box<dyn Any>`) and retrieved *typed by
//! name* via [`RelationStore::simple`] / [`RelationStore::indexed`], mirroring
//! the downcast-by-name pattern of [`crate::storage::relation::Relation`]. This
//! keeps callers (e.g. the GQL physical operators) working against the concrete
//! [`SimpleRelation<N>`] / [`IndexedRelation<N>`] API unchanged.
//!
//! # Serialization
//!
//! Because the arity `N` is a const generic, (de)serialization dispatches on the
//! stored `(kind, arity)` over a bounded range of arities (see
//! [`MAX_ARITY`]). Extend the `stored_relation_serde!` invocation if a wider
//! relation is ever needed. The heavy column data lives in memory-mapped
//! [`FileVec`](crate::file_vec::FileVec) files referenced from the JSON; the
//! store's `metadata.json` only records the tag, name, and file paths.

use crate::error::PathExtractorError;
use crate::ext_string::ExtStringStorage;
use crate::storage::indexed_relation::IndexedRelation;
use crate::storage::node::Node;
use crate::storage::simple_relation::{ProjectedColumn, SimpleRelation};
use ahash::HashMap;
use arrow::array::{RecordBatch, UInt64Array};
use arrow::datatypes::Schema;
use serde::ser::SerializeStruct;
use serde::{Deserialize, Serialize, Serializer};
use std::any::Any;
use std::fs::{File, OpenOptions};
use std::io::{BufReader, BufWriter};
use std::path::Path;
use std::sync::Arc;

/// Executes `$body` with a compile-time `const $n: usize` bound to the runtime
/// relation arity `$arity`, dispatching over the supported arities (1..=[`MAX_ARITY`]).
///
/// This is the access-side counterpart of the `(kind, arity)` dispatch in
/// `stored_relation_serde!`: it lets arity-agnostic methods call the const-generic
/// [`RelationStore::simple`] / [`RelationStore::indexed`] accessors uniformly.
macro_rules! with_arity {
    ($arity:expr, $n:ident => $body:expr) => {
        match $arity {
            1 => { const $n: usize = 1; $body }
            2 => { const $n: usize = 2; $body }
            3 => { const $n: usize = 3; $body }
            4 => { const $n: usize = 4; $body }
            5 => { const $n: usize = 5; $body }
            6 => { const $n: usize = 6; $body }
            7 => { const $n: usize = 7; $body }
            8 => { const $n: usize = 8; $body }
            other => panic!(
                "unsupported relation arity {other}; extend with_arity! (MAX_ARITY = {MAX_ARITY})"
            ),
        }
    };
}

/// The largest relation arity supported by (de)serialization.
///
/// In-memory storage is arity-agnostic, but the serde bridge must enumerate the
/// concrete monomorphizations; this is the upper bound of that enumeration.
pub const MAX_ARITY: usize = 8;

/// Whether a stored relation is a plain [`SimpleRelation`] or an
/// [`IndexedRelation`] (which carries a hash index over its first column).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RelKind {
    /// A plain [`SimpleRelation<N>`], stored as `Arc<SimpleRelation<N>>`.
    Simple,
    /// An [`IndexedRelation<N>`], stored by value.
    Indexed,
}

/// A single type-erased relation together with the metadata needed to recover
/// its concrete type for typed access and serialization.
struct StoredRelation {
    /// Simple vs. indexed — selects the concrete container type.
    kind: RelKind,
    /// For `Simple`, the number of columns `N`; for `Indexed`, the number of
    /// data columns `N` (logical arity `N + 1`).
    arity: usize,
    /// `Arc<SimpleRelation<N>>` (when `kind == Simple`) or `IndexedRelation<N>`
    /// (when `kind == Indexed`); downcast via [`RelationStore::simple`] /
    /// [`RelationStore::indexed`].
    value: Box<dyn Any + Send + Sync>,
}

/// A general relational store: named relations plus the shared string storage.
///
/// Construct with [`new`](Self::new), fill via
/// [`insert_simple`](Self::insert_simple) / [`insert_indexed`](Self::insert_indexed),
/// and read back typed relations with [`simple`](Self::simple) /
/// [`indexed`](Self::indexed).
pub struct RelationStore {
    /// Relations keyed by name (e.g. `"edges_PSO"`, `"node_labels"`).
    relations: HashMap<String, StoredRelation>,
    /// Shared string storage for values that do not fit inline in a `Node`.
    string_storage: Arc<ExtStringStorage>,
}

impl std::fmt::Debug for RelationStore {
    /// Summarizes the store by its relation names; the type-erased column data is
    /// not `Debug` and is elided.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RelationStore")
            .field("relations", &self.relations.keys().collect::<Vec<_>>())
            .finish_non_exhaustive()
    }
}

impl RelationStore {
    /// Creates an empty store sharing `string_storage`.
    pub fn new(string_storage: Arc<ExtStringStorage>) -> Self {
        Self {
            relations: HashMap::default(),
            string_storage,
        }
    }

    /// Inserts a [`SimpleRelation<N>`] under `name`, replacing any existing
    /// relation with the same name.
    ///
    /// # Invariant
    /// `relation`'s rows must be sorted lexicographically by all of its columns, in column
    /// order. Every reader assumes it: [`simple_probe`](Self::simple_probe) and
    /// [`simple_singleton`](Self::simple_singleton) binary-search the first column,
    /// [`SimpleRelation::binary_search`](crate::storage::simple_relation::SimpleRelation::binary_search)
    /// chains searches across columns, and
    /// [`SimpleScanExec`](crate::datafusion::operator_relation) advertises the resulting
    /// ordering to DataFusion. Build relations with
    /// `sort_into_simple_relation` (see [`crate::storage::property_graph::builder`]) to get
    /// this for free.
    pub fn insert_simple<const N: usize>(
        &mut self,
        name: impl Into<String>,
        relation: Arc<SimpleRelation<N>>,
    ) {
        self.relations.insert(
            name.into(),
            StoredRelation {
                kind: RelKind::Simple,
                arity: N,
                value: Box::new(relation),
            },
        );
    }

    /// Inserts an [`IndexedRelation<N>`] under `name`, replacing any existing
    /// relation with the same name.
    pub fn insert_indexed<const N: usize>(
        &mut self,
        name: impl Into<String>,
        relation: IndexedRelation<N>,
    ) {
        self.relations.insert(
            name.into(),
            StoredRelation {
                kind: RelKind::Indexed,
                arity: N,
                value: Box::new(relation),
            },
        );
    }

    /// Returns the [`SimpleRelation<N>`] stored under `name`.
    ///
    /// # Panics
    /// Panics if no relation named `name` exists, or if it is not a
    /// `SimpleRelation<N>` for the requested `N` (an internal invariant
    /// violation, equivalent to a wrong field access in the old structs).
    pub fn simple<const N: usize>(&self, name: &str) -> &Arc<SimpleRelation<N>> {
        self.relations
            .get(name)
            .unwrap_or_else(|| panic!("relation '{name}' not found in store"))
            .value
            .downcast_ref()
            .unwrap_or_else(|| panic!("relation '{name}' is not a SimpleRelation<{N}>"))
    }

    /// Returns the [`IndexedRelation<N>`] stored under `name`.
    ///
    /// # Panics
    /// Panics if no relation named `name` exists, or if it is not an
    /// `IndexedRelation<N>` for the requested `N`.
    pub fn indexed<const N: usize>(&self, name: &str) -> &IndexedRelation<N> {
        self.relations
            .get(name)
            .unwrap_or_else(|| panic!("relation '{name}' not found in store"))
            .value
            .downcast_ref()
            .unwrap_or_else(|| panic!("relation '{name}' is not an IndexedRelation<{N}>"))
    }

    /// Mutable counterpart of [`indexed`](Self::indexed), for relations that are extended
    /// after the initial build (see
    /// [`IndexedRelation::append_group`](crate::storage::indexed_relation::IndexedRelation::append_group)).
    ///
    /// # Panics
    /// Panics if no relation named `name` exists, or if it is not an
    /// `IndexedRelation<N>` for the requested `N`.
    pub fn indexed_mut<const N: usize>(&mut self, name: &str) -> &mut IndexedRelation<N> {
        self.relations
            .get_mut(name)
            .unwrap_or_else(|| panic!("relation '{name}' not found in store"))
            .value
            .downcast_mut()
            .unwrap_or_else(|| panic!("relation '{name}' is not an IndexedRelation<{N}>"))
    }

    /// The shared persistent string store.
    pub fn string_storage(&self) -> &Arc<ExtStringStorage> {
        &self.string_storage
    }

    /// Returns `true` if a relation named `name` is present.
    pub fn contains(&self, name: &str) -> bool {
        self.relations.contains_key(name)
    }

    /// Number of relations in the store.
    pub fn len(&self) -> usize {
        self.relations.len()
    }

    /// Returns `true` if the store holds no relations.
    pub fn is_empty(&self) -> bool {
        self.relations.is_empty()
    }

    /// The `(name, arity)` of every [`SimpleRelation`] in the store.
    ///
    /// Used to expose the store's plain relational tables as base relations (e.g.
    /// to the rel engine). [`IndexedRelation`]s — derived hash-indexed relations —
    /// are deliberately omitted; exposing them as full scans is future work.
    pub fn simple_relation_names(&self) -> Vec<(String, usize)> {
        self.relations
            .iter()
            .filter(|(_, stored)| stored.kind == RelKind::Simple)
            .map(|(name, stored)| (name.clone(), stored.arity))
            .collect()
    }

    /// Opens a standalone relational database from `path`.
    ///
    /// Reads `path/metadata.json` and deserializes the store; each column
    /// [`FileVec`](crate::file_vec::FileVec) and string-storage shard re-mmaps
    /// itself from the file path recorded in the metadata. Mirrors
    /// [`PropertyGraph::load_database`](crate::storage::property_graph::PropertyGraph::load_database).
    pub fn load_database(path: &Path) -> RelationStore {
        let file = OpenOptions::new()
            .read(true)
            .open(path.join("metadata.json"))
            .unwrap();
        serde_json::from_reader(BufReader::new(file)).unwrap()
    }

    /// Writes this store's `metadata.json` into `path`.
    ///
    /// Only the relation tags, column-file paths and string-storage shard paths are
    /// recorded; the heavy column data already lives in its own memory-mapped files.
    /// Those files (and the [`ExtStringStorage`] shards) must therefore already
    /// exist under `path` — i.e. the relations were built with column files rooted
    /// at `path`, exactly as the RDF / property-graph builders do. A store assembled
    /// from anonymous [`FileVec`](crate::file_vec::FileVec)s (path `None`) will
    /// serialize but panic on reload.
    pub fn save(&self, path: &Path) {
        std::fs::create_dir_all(path).unwrap();
        let file = File::create(path.join("metadata.json")).unwrap();
        serde_json::to_writer(BufWriter::new(file), self).unwrap();
    }

    /// The stored arity of the relation named `name`.
    ///
    /// # Panics
    /// Panics if no relation named `name` exists (an internal invariant
    /// violation, matching [`simple`](Self::simple) / [`indexed`](Self::indexed)).
    fn arity(&self, name: &str) -> usize {
        self.relations
            .get(name)
            .unwrap_or_else(|| panic!("relation '{name}' not found in store"))
            .arity
    }

    /// Arity-erased form of [`indexed`](Self::indexed)`(name).record_batch(...)`:
    /// probes the [`IndexedRelation`] named `name` with `keys` (hash-indexed first
    /// key, binary-searched remainder) and projects `column_indices` of its data
    /// columns, selecting the concrete arity from the stored metadata.
    ///
    /// # Panics
    /// Panics if `name` is absent or is not an `IndexedRelation` of a supported arity.
    pub fn indexed_record_batch(
        &self,
        name: &str,
        schema: Arc<Schema>,
        keys: &[Node],
        column_indices: &[usize],
    ) -> Result<RecordBatch, PathExtractorError> {
        with_arity!(self.arity(name), N => self
            .indexed::<N>(name)
            .record_batch(schema, keys, column_indices))
    }

    /// Arity-erased projection of the [`SimpleRelation`] named `name` over the
    /// half-open row range `start..end`, emitting the columns in `projection`
    /// (stored or synthesized; see [`ProjectedColumn`]).
    ///
    /// # Panics
    /// Panics if `name` is absent or is not a `SimpleRelation` of a supported arity.
    pub fn simple_record_batch(
        &self,
        name: &str,
        schema: Arc<Schema>,
        projection: &[ProjectedColumn],
        start: usize,
        end: usize,
    ) -> Result<RecordBatch, PathExtractorError> {
        with_arity!(self.arity(name), N => Arc::clone(self.simple::<N>(name))
            .to_record_batch_projected(schema, projection, start, end))
    }

    /// Gathers the edges incident to node id `key`, in O(degree).
    ///
    /// `anchor` (`edges_by_source` / `edges_by_target`, a `SimpleRelation<2>` laid
    /// out `[key, edge_id]`) is binary-searched on its key column for `key`; each
    /// matched `edge_id` is dereferenced into its row of `edges` (a
    /// `SimpleRelation<3>` laid out `[source, label, target]`, row index = edge id).
    /// Produces a 3-column `(graph_source, edge_id, graph_target)` batch matching
    /// `schema`. Direction / endpoint selection is left to a caller-side projection.
    ///
    /// # Panics
    /// Panics if the relations are absent or of the wrong arity.
    pub fn incident_edges(
        &self,
        anchor: &str,
        edges: &str,
        key: Node,
        schema: Arc<Schema>,
    ) -> Result<RecordBatch, PathExtractorError> {
        let anchor_rel = self.simple::<2>(anchor);
        let edges_rel = self.simple::<3>(edges);
        let (start, end) = anchor_rel.columns[0].binary_search(0, anchor_rel.len(), key);

        let n = end - start;
        let mut src = Vec::with_capacity(n);
        let mut edge = Vec::with_capacity(n);
        let mut dst = Vec::with_capacity(n);
        for i in start..end {
            let edge_node = anchor_rel.columns[1].values[i];
            let row = (edge_node.id & Node::VALUE_MASK) as usize;
            src.push(edges_rel.columns[0].values[row].id);
            edge.push(edge_node.id);
            dst.push(edges_rel.columns[2].values[row].id);
        }
        Ok(RecordBatch::try_new(
            schema,
            vec![
                Arc::new(UInt64Array::from(src)),
                Arc::new(UInt64Array::from(edge)),
                Arc::new(UInt64Array::from(dst)),
            ],
        )?)
    }

    /// Number of rows in the [`SimpleRelation`] named `name`.
    ///
    /// # Panics
    /// Panics if `name` is absent or is not a `SimpleRelation` of a supported arity.
    pub fn simple_len(&self, name: &str) -> usize {
        with_arity!(self.arity(name), N => self.simple::<N>(name).len())
    }

    // ── Arity-erased borrowed-slice accessors (graph-query primitives) ────────
    //
    // These return zero-copy `&[Node]` slices borrowed from the store's columns,
    // dispatching the concrete arity from the stored metadata. They back the
    // shared [`RelationGraphDb`](crate::storage::relation_graph_db::RelationGraphDb)
    // implementation of `GraphDB`. The `Option` return distinguishes an absent
    // hash-index key (`None`) from a present-but-empty binary-search range
    // (`Some(&[])`) — the two lead to different fallbacks (e.g. identity
    // self-loops) in the caller.

    /// Whole-group projection of an [`IndexedRelation`]: looks up `key` in the
    /// hash index and returns the `col_a` / `col_b` data-column slices over the
    /// matched group, or `None` if `key` is absent.
    ///
    /// # Panics
    /// Panics if `name` is absent or is not an `IndexedRelation` of a supported arity.
    pub fn indexed_group_pair(
        &self,
        name: &str,
        key: Node,
        col_a: usize,
        col_b: usize,
    ) -> Option<(&[Node], &[Node])> {
        with_arity!(self.arity(name), N => {
            let rel = self.indexed::<N>(name);
            let &(s, e) = rel.index.get(&key)?;
            Some((&rel.data.columns[col_a].values[s..e], &rel.data.columns[col_b].values[s..e]))
        })
    }

    /// Whole-group projection of an [`IndexedRelation`] over a single data column:
    /// looks up `key` in the hash index and returns the `col` data-column slice
    /// over the matched group, or `None` if `key` is absent.
    ///
    /// # Panics
    /// Panics if `name` is absent or is not an `IndexedRelation` of a supported arity.
    pub fn indexed_group(&self, name: &str, key: Node, col: usize) -> Option<&[Node]> {
        with_arity!(self.arity(name), N => {
            let rel = self.indexed::<N>(name);
            let &(s, e) = rel.index.get(&key)?;
            Some(&rel.data.columns[col].values[s..e])
        })
    }

    /// Point probe of an [`IndexedRelation`]: within `key`'s group, binary-search
    /// the sorted `search_col` for `search` and return the parallel `out_col`
    /// slice. `None` if `key` is absent; `Some(&[])` if the group exists but
    /// `search` is not found.
    ///
    /// # Panics
    /// Panics if `name` is absent or is not an `IndexedRelation` of a supported arity.
    pub fn indexed_probe(
        &self,
        name: &str,
        key: Node,
        search_col: usize,
        search: Node,
        out_col: usize,
    ) -> Option<&[Node]> {
        with_arity!(self.arity(name), N => {
            let rel = self.indexed::<N>(name);
            let &(s, e) = rel.index.get(&key)?;
            let (s, e) = rel.data.columns[search_col].binary_search(s, e, search);
            Some(&rel.data.columns[out_col].values[s..e])
        })
    }

    /// Like [`indexed_probe`](Self::indexed_probe) but returns two parallel
    /// out-column slices (e.g. neighbour ids + edge ids).
    ///
    /// # Panics
    /// Panics if `name` is absent or is not an `IndexedRelation` of a supported arity.
    pub fn indexed_probe_pair(
        &self,
        name: &str,
        key: Node,
        search_col: usize,
        search: Node,
        out_a: usize,
        out_b: usize,
    ) -> Option<(&[Node], &[Node])> {
        with_arity!(self.arity(name), N => {
            let rel = self.indexed::<N>(name);
            let &(s, e) = rel.index.get(&key)?;
            let (s, e) = rel.data.columns[search_col].binary_search(s, e, search);
            Some((&rel.data.columns[out_a].values[s..e], &rel.data.columns[out_b].values[s..e]))
        })
    }

    /// All hash-index keys of the [`IndexedRelation`] named `name`.
    ///
    /// # Panics
    /// Panics if `name` is absent or is not an `IndexedRelation` of a supported arity.
    pub fn indexed_keys(&self, name: &str) -> Vec<Node> {
        with_arity!(self.arity(name), N => self.indexed::<N>(name).index.keys().copied().collect())
    }

    /// One-element slice `[val]` borrowed from the sorted column `col` of a
    /// [`SimpleRelation`] if `val` is present, else `None`. Used to materialise
    /// an identity self-loop without allocating.
    ///
    /// # Panics
    /// Panics if `name` is absent or is not a `SimpleRelation` of a supported arity.
    pub fn simple_singleton(&self, name: &str, col: usize, val: Node) -> Option<&[Node]> {
        with_arity!(self.arity(name), N => {
            let rel = self.simple::<N>(name);
            let c = &rel.columns[col];
            let (s, e) = c.binary_search(0, c.len(), val);
            (s < e).then(|| &c.values[s..s + 1])
        })
    }

    /// Within the sorted `key_col` of a [`SimpleRelation`], binary-search for
    /// `key` and return the parallel `out_col` slice (empty if `key` is absent).
    ///
    /// # Panics
    /// Panics if `name` is absent or is not a `SimpleRelation` of a supported arity.
    pub fn simple_probe(&self, name: &str, key_col: usize, key: Node, out_col: usize) -> &[Node] {
        with_arity!(self.arity(name), N => {
            let rel = self.simple::<N>(name);
            let (s, e) = rel.columns[key_col].binary_search(0, rel.columns[key_col].len(), key);
            &rel.columns[out_col].values[s..e]
        })
    }
}

/// Generates the serde bridge for [`StoredRelation`] over a fixed set of arities.
///
/// For each arity `N` it emits `SimpleN` / `IndexedN` variants in an owned
/// deserialization enum and a borrowing serialization enum, plus the
/// `(kind, arity)` → variant dispatch used on each side.
macro_rules! stored_relation_serde {
    ($($n:literal => $simple:ident, $indexed:ident);* $(;)?) => {
        /// Owned, self-describing form of a [`StoredRelation`] used for
        /// deserialization. The variant name encodes both kind and arity.
        #[derive(Deserialize)]
        enum StoredRelationSer {
            $( $simple(Arc<SimpleRelation<$n>>), $indexed(IndexedRelation<$n>), )*
        }

        /// Borrowing counterpart of [`StoredRelationSer`] used for
        /// serialization, avoiding a deep clone of the relation data.
        #[derive(Serialize)]
        enum StoredRelationSerRef<'a> {
            $( $simple(&'a Arc<SimpleRelation<$n>>), $indexed(&'a IndexedRelation<$n>), )*
        }

        impl StoredRelation {
            /// Borrows this relation as a serializable enum, dispatching on the
            /// stored `(kind, arity)`.
            fn as_ser(&self) -> StoredRelationSerRef<'_> {
                match (self.kind, self.arity) {
                    $(
                        (RelKind::Simple, $n) => StoredRelationSerRef::$simple(
                            self.value.downcast_ref().expect("kind/arity mismatch"),
                        ),
                        (RelKind::Indexed, $n) => StoredRelationSerRef::$indexed(
                            self.value.downcast_ref().expect("kind/arity mismatch"),
                        ),
                    )*
                    (kind, arity) => panic!(
                        "unsupported relation for serialization: ({kind:?}, arity {arity}); \
                         extend stored_relation_serde! (MAX_ARITY = {MAX_ARITY})"
                    ),
                }
            }
        }

        impl From<StoredRelationSer> for StoredRelation {
            fn from(ser: StoredRelationSer) -> Self {
                match ser {
                    $(
                        StoredRelationSer::$simple(r) => StoredRelation {
                            kind: RelKind::Simple, arity: $n, value: Box::new(r),
                        },
                        StoredRelationSer::$indexed(r) => StoredRelation {
                            kind: RelKind::Indexed, arity: $n, value: Box::new(r),
                        },
                    )*
                }
            }
        }
    };
}

stored_relation_serde! {
    1 => Simple1, Indexed1;
    2 => Simple2, Indexed2;
    3 => Simple3, Indexed3;
    4 => Simple4, Indexed4;
    5 => Simple5, Indexed5;
    6 => Simple6, Indexed6;
    7 => Simple7, Indexed7;
    8 => Simple8, Indexed8;
}

impl Serialize for RelationStore {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        // Serialize as an array of (name, tagged-relation) pairs plus the shared
        // string storage. Borrowing (`as_ser`) avoids cloning the column data.
        let relations: Vec<(&str, StoredRelationSerRef<'_>)> = self
            .relations
            .iter()
            .map(|(name, stored)| (name.as_str(), stored.as_ser()))
            .collect();
        let mut state = serializer.serialize_struct("RelationStore", 2)?;
        state.serialize_field("relations", &relations)?;
        state.serialize_field("string_storage", &self.string_storage)?;
        state.end()
    }
}

/// Owned deserialization shadow mirroring the [`Serialize`] impl above.
#[derive(Deserialize)]
struct RelationStoreShadow {
    /// The stored relations as (name, tagged-relation) pairs.
    relations: Vec<(String, StoredRelationSer)>,
    /// The shared string storage.
    string_storage: Arc<ExtStringStorage>,
}

impl<'de> Deserialize<'de> for RelationStore {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let shadow = RelationStoreShadow::deserialize(deserializer)?;
        let relations = shadow
            .relations
            .into_iter()
            .map(|(name, ser)| (name, ser.into()))
            .collect();
        Ok(RelationStore {
            relations,
            string_storage: shadow.string_storage,
        })
    }
}
