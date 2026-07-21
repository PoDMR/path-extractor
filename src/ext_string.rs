//! Module to store data that does not fit into a 64-bit node id. Right now, all data must be
//! utf8 strings.

use crate::file_vec::FileVec;
use crate::storage::node::NodeConverter;
use arr_macro::arr;
use core::hash::Hash;
use hashbrown::HashTable;
use rayon::prelude::{IntoParallelRefIterator, ParallelIterator, ParallelSliceMut};
use serde::{Deserialize, Serialize};
use std::ops::Range;
use std::path::Path;
use std::str;
use std::sync::{Arc, RwLock};

/// Number of hash tables. This reduces lock contention.
const NUM_TABLES: usize = 32;

/// Default hasher for `ExtStringStorage`.
///
/// This is a *fixed-seed* [`ahash::RandomState`], not `BuildHasherDefault<AHasher>`:
/// with ahash's default `runtime-rng` feature (kept on via feature unification through
/// `arrow-select`), `AHasher::default()` seeds itself randomly *once per process*. The
/// shard a long string lives in is chosen by this hash at build time and recomputed at
/// query time, so a differing seed sends reloaded-database lookups to the wrong shard
/// and they silently return nothing. Always construct via [`fixed_hash_builder`].
pub type DefaultHashBuilder = ahash::RandomState;

/// Fixed hash seeds for the external-string store. **These constants must never
/// change:** the on-disk shard assignment is derived from this hash, so altering them
/// invalidates every previously built database. [`ahash::RandomState::with_seeds`] is a
/// `const fn` that only mixes these keys with fixed constants, so it is deterministic
/// across processes regardless of ahash's feature flags.
const HASH_SEEDS: [u64; 4] = [
    0x243f_6a88_85a3_08d3,
    0x1319_8a2e_0370_7344,
    0xa409_3822_299f_31d0,
    0x082e_fa98_ec4e_6c89,
];

/// Deterministic [`DefaultHashBuilder`] used everywhere a hasher for the string store
/// is created (including serde `#[serde(skip)]` defaults on the load path).
pub(crate) fn fixed_hash_builder() -> DefaultHashBuilder {
    ahash::RandomState::with_seeds(HASH_SEEDS[0], HASH_SEEDS[1], HASH_SEEDS[2], HASH_SEEDS[3])
}

/// A storage for strings that are to long to inline in node ids.
///
/// The external string storage consists of two parts:
/// - A `FileVec<u8>` that contains the concatenation all stores strings; and
/// - A hashmap that contains the ids of the strings.
///
/// String ids are u64 where the topmost 8 bits are reserved for the storage engine and the lower 56 bits are either
/// - a valid utf-8 string, that is 0-terminated if shorter than 7 bytes; or
/// - 0xff in bits 48-55 and an offset in the lower 48 bits pointing at a 0-terminated utf-8 string in the FileVec.
///
/// The hashtable stores only the file offset of each string (`u64`). The hash and equality of
/// those offsets are derived from the referenced string in the `FileVec`, so we use
/// `hashbrown::HashTable` whose `find` / `insert_unique` API takes caller-supplied closures.
pub trait StringStorage: Send + Sync {
    /// Returns the string corresponding to some id, or `None` if the id does not
    /// reference a decodable string (out-of-range offset, missing terminator,
    /// invalid UTF-8). Never panics.
    fn try_get_string(&self, id: u64) -> Option<String>;

    /// Inserts a new string into the storage and returns its id.
    /// For short strings, the string is simply inlined into the id.
    /// If the string is already in storage, the id of the existing string is returned.
    fn insert_string(&self, string: &str) -> u64;

    /// Returns the id corresponding to some string or 0 if the string does not exist.
    /// Strings up to length 7 are stored directly inside the id
    fn get_id(&self, string: &str) -> Option<u64>;
}

/// Allow some code sharing for both implementations
trait HashBasedStorage: Send + Sync {
    /// Return the string stored at `id`, or `None` if `id` is out of range, has
    /// no null terminator, or does not delimit valid UTF-8. Never panics.
    fn try_get_long_string(&self, id: u64) -> Option<String>;
    /// Add a string and return the id.
    fn add_long_string(&self, string: &str) -> u64;
    /// return the id of a string if it already exists
    fn get_id_for_long_string(&self, string: &str) -> Option<u64>;
}

impl<T> StringStorage for T
where
    T: HashBasedStorage,
{
    fn try_get_string(&self, id: u64) -> Option<String> {
        if (id & EXT_STRING_MARKER) == EXT_STRING_MARKER {
            // string is stored in external storage
            let id = id & 0x0000_FFFF_FFFF_FFFF;
            self.try_get_long_string(id)
        } else {
            // string is inlined
            String::from_utf8(id.to_le_bytes().split(|x| *x == 0).next().unwrap().to_vec()).ok()
        }
    }

    fn insert_string(&self, string: &str) -> u64 {
        if string.len() < 8 {
            str_to_inline(string)
        } else {
            self.add_long_string(string)
        }
    }

    fn get_id(&self, string: &str) -> Option<u64> {
        if string.len() < 8 {
            Some(str_to_inline(string))
        } else {
            self.get_id_for_long_string(string)
        }
    }
}

/// Stores the strings on disk an uses memory maps
#[derive(Serialize, Deserialize)]
pub struct ExtStringStorage {
    #[serde(skip, default = "fixed_hash_builder")]
    /// Hash builder. Rebuilt from a fixed seed on load so shard assignment matches
    /// the build process (see [`fixed_hash_builder`]).
    hash_builder: DefaultHashBuilder,
    /// several tables to reduce lock contention
    subtables: [RwLock<SubTable>; NUM_TABLES],
}

impl std::fmt::Debug for ExtStringStorage {
    /// The mmap-backed shard data is not meaningfully printable; this exists so
    /// that `OverlayStringStorage<ExtStringStorage>` can satisfy the `Debug` bound
    /// on `NodeConverterExt`.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ExtStringStorage").finish_non_exhaustive()
    }
}

/// An actual storage for external strings. The strings are stored in a file.
/// A `FileVec<u64>` of offsets, sorted by the strings they reference, serves
/// as the lookup index after [`SubTable::finalize`] is called. During the
/// build phase, the `table` hashmap is used for insertion-time dedup; after
/// finalize it is empty and lookups fall through to binary search on
/// `sorted_offsets`.
#[derive(Serialize, Deserialize)]
struct SubTable {
    #[serde(skip)]
    /// Hashtable. Populated only during the build phase; empty after finalize
    /// or after deserialization on the query path.
    table: HashTable<u64>,
    /// FileVec with strings.
    external_strings: FileVec<u8>,
    /// Sorted (by referenced string) offsets into `external_strings`. Empty
    /// until [`SubTable::finalize`] is called.
    sorted_offsets: FileVec<u64>,
}

impl SubTable {
    /// Create a new Subtable.
    pub fn new(path: &Path, num: &mut usize, capacity: usize) -> Self {
        let strings_path = path.with_extension(format!("{num:03}"));
        let idx_path = path.with_extension(format!("{num:03}.idx"));
        *num += 1;
        let mut filevec = unsafe { FileVec::open_or_create(&strings_path, capacity) };

        if filevec.is_empty() {
            filevec.push(0);
        }

        // Cap of `capacity / 8` u64 entries: each long string occupies at
        // least 8 bytes (incl. null), so this is an upper bound on the entry
        // count for this shard.
        let sorted_offsets = unsafe { FileVec::<u64>::open_or_create(&idx_path, capacity / 8) };

        SubTable {
            table: HashTable::with_capacity(8 * 1024 * 1024),
            external_strings: filevec,
            sorted_offsets,
        }
    }

    /// Freeze the subtable: dump every offset held in `table` into
    /// `sorted_offsets`, sort by the referenced string content, then drop the
    /// hashtable to release its RAM.
    fn finalize(&mut self) {
        let table = std::mem::replace(&mut self.table, HashTable::new());
        self.sorted_offsets.reserve(table.len());
        for &offset in table.iter() {
            self.sorted_offsets.push(offset);
        }
        drop(table);

        let strings: &[u8] = &self.external_strings;
        self.sorted_offsets.par_sort_unstable_by(|&a, &b| {
            let ra = id_to_range(a, strings);
            let rb = id_to_range(b, strings);
            strings[ra].cmp(&strings[rb])
        });
    }
}

/// rebuilds the hashmap. This is used on loading, as the hashmap is not stored
fn init_ids(strings: &[u8], hash_builder: &DefaultHashBuilder) -> HashTable<u64> {
    // reserve enough room for all strings. Rehashing is much more expensive than counting.
    let count = strings.iter().filter(|&&x| x == 0).count();
    let mut table = HashTable::with_capacity(count);

    let start_ptr = &strings[0] as *const u8 as u64;
    let len = strings.len();

    if len < 2 {
        return table;
    }

    //ignore null bytes at start and end
    strings[1..len - 1]
        .split(|x| *x == 0)
        .filter(|bytes| !bytes.is_empty())
        .for_each(|bytes| {
            let index = bytes.as_ptr() as u64 - start_ptr;
            let hash = make_hash(hash_builder, &bytes);
            table.insert_unique(hash, index, make_hasher(hash_builder, strings));
        });

    table
}

/// All data is stored in ram. Otherwise works identical to the ExtStringStorage.
#[derive(Debug, Serialize, Deserialize)]
#[serde(from = "ShadowStringStorage")]
pub struct RamStorage {
    #[serde(skip, default = "fixed_hash_builder")]
    /// Hash builder. Uses the fixed seed (see [`fixed_hash_builder`]) so the rebuilt
    /// index is consistent across processes.
    hash_builder: DefaultHashBuilder,
    #[serde(skip)]
    /// Hashtable
    table: RwLock<HashTable<u64>>,
    /// Vector with strings.
    external_strings: RwLock<Vec<u8>>,
}

impl Default for RamStorage {
    fn default() -> Self {
        RamStorage {
            hash_builder: fixed_hash_builder(),
            table: RwLock::default(),
            external_strings: RwLock::default(),
        }
    }
}

/// This struct is only used for serde
#[derive(Deserialize)]
struct ShadowStringStorage {
    /// vector with strings
    external_strings: RwLock<Vec<u8>>,
}

impl From<ShadowStringStorage> for RamStorage {
    fn from(value: ShadowStringStorage) -> Self {
        let mut storage = RamStorage::new();
        storage.external_strings = value.external_strings;
        storage.init_ids(&storage.hash_builder.clone());
        storage
    }
}

impl RamStorage {
    /// create a new `RamStorage`
    pub fn new() -> Self {
        RamStorage::default()
    }

    /// create hashtable. This is used by serde, as the hashtable is not serialized.
    fn init_ids(&mut self, hash_builder: &DefaultHashBuilder) {
        self.table = RwLock::new(init_ids(
            &self.external_strings.read().unwrap(),
            hash_builder,
        ));
    }
}

impl HashBasedStorage for RamStorage {
    fn try_get_long_string(&self, id: u64) -> Option<String> {
        let strings = self.external_strings.read().unwrap();
        let len = strings.len();
        let start = id as usize;
        if start >= len {
            return None;
        }
        let mut end = start;
        while end < len && strings[end] != 0 {
            end += 1
        }
        if end == len {
            // no null terminator: the offset does not delimit a stored string
            return None;
        }
        str::from_utf8(&strings[start..end]).ok().map(str::to_owned)
    }

    fn add_long_string(&self, string: &str) -> u64 {
        let bytes = string.as_bytes();
        let mut strings = self.external_strings.write().unwrap();

        let hash = make_hash(&self.hash_builder, &bytes);
        let mut table = self.table.write().unwrap();
        let id = table
            .find(hash, equivalent_key(bytes, &strings))
            .copied()
            .map(|idx| idx | EXT_STRING_MARKER);

        if let Some(id) = id {
            return id;
        }

        let index = strings.len() as u64;
        let id = index | EXT_STRING_MARKER;

        strings.extend(bytes);
        strings.push(0);

        table.insert_unique(hash, index, make_hasher(&self.hash_builder, &strings));

        id
    }

    fn get_id_for_long_string(&self, string: &str) -> Option<u64> {
        let bytes = string.as_bytes();
        let hash = make_hash(&self.hash_builder, &bytes);

        self.table
            .read()
            .unwrap()
            .find(
                hash,
                equivalent_key(bytes, &self.external_strings.read().unwrap()),
            )
            .copied()
            .map(|idx| idx | EXT_STRING_MARKER)
    }
}

/// A per-query [`StringStorage`] that layers a temporary in-memory store on top of
/// a persistent store. Created once per query and dropped (freeing the temporary
/// strings) when the query's plan, stream and result formatter are dropped.
///
/// - Reads (`try_get_string`) route temp-tagged ids to `temp` and everything else
///   (inline ids and persistent external ids) to `persistent`.
/// - `insert_string` reuses an existing persistent id when one exists (so a temp
///   string equal to a stored one compares equal to stored data), and otherwise
///   mints into `temp`. **It never writes to the persistent store.**
/// - `get_id` interns: it is just `Some(self.insert_string(s))`. This is what makes
///   a plain `NodeConverter` materialise unseen strings when its string storage is
///   an overlay, with no special-casing in the converter itself.
#[derive(Debug)]
pub struct OverlayStringStorage<P> {
    /// The shared persistent store this overlay layers over.
    persistent: Arc<P>,
    /// Per-query temporary store for strings absent from `persistent`.
    temp: Arc<RamStorage>,
}

/// A type-erased [`StringStorage`], forwarding to a shared `dyn` inner store.
///
/// Lets a caller hold heterogeneous persistent stores behind one concrete type —
/// e.g. an [`OverlayStringStorage<DynStringStorage>`] whose base is chosen at
/// runtime (a fresh [`RamStorage`] or a loaded store's persistent strings).
pub struct DynStringStorage(Arc<dyn StringStorage>);

impl std::fmt::Debug for DynStringStorage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DynStringStorage").finish_non_exhaustive()
    }
}

impl DynStringStorage {
    /// Wraps a shared, type-erased string store.
    pub fn new(inner: Arc<dyn StringStorage>) -> Self {
        Self(inner)
    }
}

impl StringStorage for DynStringStorage {
    fn try_get_string(&self, id: u64) -> Option<String> {
        self.0.try_get_string(id)
    }

    fn insert_string(&self, string: &str) -> u64 {
        self.0.insert_string(string)
    }

    fn get_id(&self, string: &str) -> Option<u64> {
        self.0.get_id(string)
    }
}

impl<P: StringStorage> OverlayStringStorage<P> {
    /// Build an overlay that mints unseen strings into `temp`.
    pub fn new(persistent: Arc<P>, temp: Arc<RamStorage>) -> Self {
        Self { persistent, temp }
    }
}

impl<P: StringStorage> StringStorage for OverlayStringStorage<P> {
    fn try_get_string(&self, id: u64) -> Option<String> {
        // The temp bit is only meaningful for *external* ids; an inline id may carry
        // bit 47 as real UTF-8 data, so the external marker must be checked first.
        if (id & EXT_STRING_MARKER) == EXT_STRING_MARKER && (id & TEMP_STRING_MARKER) != 0 {
            self.temp.try_get_string(id & !TEMP_STRING_MARKER)
        } else {
            self.persistent.try_get_string(id)
        }
    }

    fn insert_string(&self, string: &str) -> u64 {
        // Short strings inline and long strings already in the persistent store reuse
        // their canonical id (so equality with stored data holds). Only a long string
        // absent from the persistent store is minted into the temp store.
        match self.persistent.get_id(string) {
            Some(id) => id,
            None => self.temp.insert_string(string) | TEMP_STRING_MARKER,
        }
    }

    fn get_id(&self, string: &str) -> Option<u64> {
        Some(self.insert_string(string))
    }
}

/// An [`OverlayStringStorage`] is its own [`NodeConverter`]: it *is* a
/// [`StringStorage`], so `get_string_storage` returns itself. No method overrides
/// are needed — `node_to_datavalue` decodes temp-tagged ids through the overlay's
/// `try_get_string`, and `datavalue_to_node` materialises unseen strings because
/// the overlay's `get_id` interns. Construct one per query
/// ([`OverlayStringStorage::new`]) and drop it (freeing the temporary strings) when
/// the query's plan, stream and result formatter are dropped.
impl<P: StringStorage> NodeConverter for OverlayStringStorage<P> {
    fn get_string_storage(&self) -> &impl StringStorage {
        self
    }
}

/// convert an offset to a range by searching for the trailing zero.
fn id_to_range(id: u64, bytes: &[u8]) -> Range<usize> {
    let start = id as usize;

    let mut end = start;
    while bytes[end] != 0 {
        end += 1
    }

    Range { start, end }
}

/// used to convert short strings to an id.
#[inline]
fn str_to_inline(string: &str) -> u64 {
    let bytes = string.as_bytes();
    let mut id_lower: u64 = 0x0;
    for byte in bytes.iter().rev() {
        id_lower <<= 8;
        id_lower |= (*byte) as u64;
    }

    id_lower
}

/// Strings stored in external storage are marked by a 0xFF byte.
/// The most significant byte is reserved to mark the type of database object,
/// so we use the next lower byte. All other bytes can be used for index (up to 256 TiB).
///
/// This cannot interfere with inline storage, as a 0xFF byte cannot be valid UTF8.
const EXT_STRING_MARKER: u64 = 0x00FF_0000_0000_0000;

/// Marks an external string id as belonging to a *per-query temporary* store
/// (see [`OverlayStringStorage`]) rather than the persistent on-disk store.
///
/// This is the high bit (bit 47) of the shard byte. Persistent external ids encode
/// a shard number in `0..32` (`shard << 40`), so bit 47 is always 0 for them, and
/// it can therefore distinguish temp ids without colliding with persistent ones.
///
/// IMPORTANT: this bit is only meaningful *after* an id has been confirmed external
/// via [`EXT_STRING_MARKER`]. In an *inline* id the low 56 bits are raw UTF-8, so
/// bit 47 may be live string data — testing it on a raw id would corrupt inline
/// strings. Always check the external marker first.
const TEMP_STRING_MARKER: u64 = 0x0000_8000_0000_0000;

/// compute the table number where the data is stored
#[inline]
fn get_table_no(hash: u64) -> usize {
    ((hash.wrapping_mul(23)) % NUM_TABLES as u64) as usize
}

impl HashBasedStorage for ExtStringStorage {
    fn add_long_string(&self, string: &str) -> u64 {
        let bytes = string.as_bytes();
        let hash = make_hash(&self.hash_builder, &bytes);
        let table_no = get_table_no(hash);
        let mut subtable = self.subtables[table_no].write().unwrap();
        let id = subtable
            .table
            .find(hash, equivalent_key(bytes, &subtable.external_strings))
            .copied()
            .map(|idx| idx | EXT_STRING_MARKER | ((table_no as u64) << 40));

        if let Some(id) = id {
            return id;
        }

        let index = subtable.external_strings.len() as u64;
        let id = index | EXT_STRING_MARKER | ((table_no as u64) << 40);
        subtable.external_strings.extend_from_slice(bytes);
        subtable.external_strings.push(0);

        let SubTable {
            table,
            external_strings,
            ..
        } = &mut *subtable;
        table.insert_unique(
            hash,
            index,
            make_hasher(&self.hash_builder, external_strings),
        );

        id
    }

    fn try_get_long_string(&self, id: u64) -> Option<String> {
        let table_no = (id as usize & 0x0000_FF00_0000_0000) >> 40;
        let id = id & 0x0000_00FF_FFFF_FFFF;

        let subtable = self.subtables.get(table_no)?.read().unwrap();
        let ext_strings = &subtable.external_strings;

        let len = ext_strings.len();
        let start = id as usize;
        if start >= len {
            return None;
        }
        let mut end = start;
        while end < len && ext_strings[end] != 0 {
            end += 1
        }
        if end == len {
            // no null terminator: the offset does not delimit a stored string
            return None;
        }
        str::from_utf8(&ext_strings[start..end])
            .ok()
            .map(str::to_owned)
    }

    fn get_id_for_long_string(&self, string: &str) -> Option<u64> {
        let bytes = string.as_bytes();
        let hash = make_hash(&self.hash_builder, &bytes);

        let table_no = get_table_no(hash);
        let subtable = self.subtables[table_no].read().unwrap();

        let offset = if subtable.sorted_offsets.is_empty() {
            // Mid-build (or shard never received a long string): consult the
            // in-RAM hashtable.
            subtable
                .table
                .find(hash, equivalent_key(bytes, &subtable.external_strings))
                .copied()
        } else {
            // Finalized: binary-search the sorted offsets, dereferencing into
            // the strings blob for each comparison.
            let strings: &[u8] = &subtable.external_strings;
            subtable
                .sorted_offsets
                .binary_search_by(|&off| {
                    let range = id_to_range(off, strings);
                    strings[range].cmp(bytes)
                })
                .ok()
                .map(|idx| subtable.sorted_offsets[idx])
        };

        offset.map(|idx| idx | EXT_STRING_MARKER | (table_no as u64) << 40)
    }
}

impl ExtStringStorage {
    /// opens the external string array stored in `file`.
    pub fn open(path: &Path, capacity: usize) -> Self {
        let mut num = 0;

        assert_eq!(NUM_TABLES, 32);
        ExtStringStorage {
            hash_builder: fixed_hash_builder(),
            subtables: arr![RwLock::new(SubTable::new(path, &mut num, capacity/NUM_TABLES)); 32],
        }
    }

    /// Freeze every shard's in-RAM hashtable into a sorted `FileVec<u64>` of
    /// offsets and drop the hash tables. Must be called by the builder before
    /// the surrounding storage is serialized; once finalized, query-side
    /// lookups go through binary search on the mmaped index.
    pub fn finalize(&self) {
        self.subtables
            .par_iter()
            .for_each(|subtable| subtable.write().unwrap().finalize());
    }
}

/// Hasher closure passed to `HashTable::insert_unique`. The slot value is a file
/// offset; the hash is computed from the string it points to.
pub(crate) fn make_hasher<'a>(
    hash_builder: &'a DefaultHashBuilder,
    ext_strings: &'a [u8],
) -> impl Fn(&u64) -> u64 + 'a {
    move |val| make_hash(hash_builder, &ext_strings[id_to_range(*val, ext_strings)])
}

/// Equality closure passed to `HashTable::find`. Compares the candidate offset's
/// referenced bytes to the lookup key.
fn equivalent_key<'a>(k: &'a [u8], ext_strings: &'a [u8]) -> impl Fn(&u64) -> bool + 'a {
    move |x| ext_strings[id_to_range(*x, ext_strings)] == *k
}

/// Compute a hash
pub(crate) fn make_hash<Q>(hash_builder: &DefaultHashBuilder, val: &Q) -> u64
where
    Q: Hash + ?Sized,
{
    hash_builder.hash_one(val)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finalize_roundtrip_keeps_long_string_ids() {
        let dir = tempfile::tempdir().unwrap();
        let storage = ExtStringStorage::open(&dir.path().join("strings"), 1024 * NUM_TABLES);

        let long_strings = [
            "https://example.org/entity/Q42",
            "https://example.org/entity/Q1337",
            "a fairly long literal string with spaces",
            "another one, also long enough to spill into ext storage",
            "yet another long string for good measure",
        ];
        let short_strings = ["foo", "bar", "baz"];

        let mut long_ids: Vec<(String, u64)> = Vec::new();
        for s in long_strings {
            long_ids.push((s.to_string(), storage.insert_string(s)));
        }
        for s in short_strings {
            // Short strings are inlined; insert_string must still return the
            // canonical inline ID both before and after finalize.
            let id = storage.insert_string(s);
            assert_eq!(storage.get_id(s), Some(id));
        }

        // Pre-finalize: lookups go through the in-RAM hashtable.
        for (s, id) in &long_ids {
            assert_eq!(storage.get_id(s), Some(*id), "pre-finalize: {s}");
        }

        storage.finalize();

        // Post-finalize: lookups go through binary search on the sorted index.
        for (s, id) in &long_ids {
            assert_eq!(storage.get_id(s), Some(*id), "post-finalize: {s}");
        }
        for s in short_strings {
            assert!(storage.get_id(s).is_some(), "post-finalize short: {s}");
        }

        // Unknown long string must miss.
        assert_eq!(
            storage.get_id("https://example.org/entity/Q-not-stored-anywhere"),
            None,
        );

        // try_get_string must still resolve every previously inserted ID.
        for (s, id) in &long_ids {
            assert_eq!(
                storage.try_get_string(*id).as_deref(),
                Some(s.as_str()),
                "try_get_string after finalize: {s}"
            );
        }

        // Hashtables must be fully drained — zero capacity, no slack RAM.
        for subtable in storage.subtables.iter() {
            let guard = subtable.read().unwrap();
            assert_eq!(guard.table.len(), 0);
            assert_eq!(guard.table.capacity(), 0);
        }
    }

    /// A long string already present in the persistent store keeps its canonical
    /// (non-temp) id through the overlay, so it still compares equal to stored data.
    #[test]
    fn overlay_reuses_persistent_id_for_known_string() {
        let persistent = Arc::new(RamStorage::new());
        let known = "https://example.org/already-stored-long-string";
        let persistent_id = persistent.insert_string(known);

        let overlay =
            OverlayStringStorage::new(Arc::clone(&persistent), Arc::new(RamStorage::new()));

        let id = overlay.get_id(known).expect("get_id interns/looks up");
        // The persistent id is reused unchanged — no temp bit.
        assert_eq!(id & TEMP_STRING_MARKER, 0);
        assert_eq!(id, persistent_id);
        assert_eq!(overlay.try_get_string(id).as_deref(), Some(known));
    }

    /// A long string absent from the persistent store is interned into the temp
    /// store (tagged with the temp bit), round-trips through the overlay, and is
    /// NOT written back to the persistent store.
    #[test]
    fn overlay_interns_unseen_string_without_writing_persistent() {
        let persistent = Arc::new(RamStorage::new());
        let absent = "https://example.org/not-stored-anywhere-long-string";

        let overlay =
            OverlayStringStorage::new(Arc::clone(&persistent), Arc::new(RamStorage::new()));

        let id = overlay.insert_string(absent);
        // External, temp-tagged id...
        assert_eq!(id & EXT_STRING_MARKER, EXT_STRING_MARKER);
        assert_ne!(id & TEMP_STRING_MARKER, 0);
        // ...that round-trips through the overlay...
        assert_eq!(overlay.try_get_string(id).as_deref(), Some(absent));
        // ...while the persistent store remains untouched.
        assert_eq!(persistent.get_id(absent), None);
    }

    /// Regression: an inline string whose bytes happen to set bit 47 (the temp
    /// marker bit) must still decode as itself. The overlay must check the external
    /// marker before testing the temp bit, or it would corrupt the id.
    #[test]
    fn overlay_does_not_mistake_inline_string_for_temp() {
        // "abcdé" is 6 bytes (a,b,c,d,0xC3,0xA9); byte index 5 (0xC3) lands in bits
        // 40-47, so bit 47 is set — yet it is an inline id (no 0xFF marker).
        let s = "abcdé";
        assert!(s.len() < 8);

        let overlay =
            OverlayStringStorage::new(Arc::new(RamStorage::new()), Arc::new(RamStorage::new()));

        let id = overlay.insert_string(s);
        // The payload really does set bit 47 (otherwise the test proves nothing)...
        assert_ne!(id & TEMP_STRING_MARKER, 0);
        // ...but it is an inline id (no 0xFF external marker), so it must decode as
        // itself rather than being mistaken for a temp-store reference.
        assert_ne!(id & EXT_STRING_MARKER, EXT_STRING_MARKER);
        assert_eq!(overlay.try_get_string(id).as_deref(), Some(s));
    }
}
