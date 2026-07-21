//! Constants that are used by path-extractor

/// Maximal capacity of a string data storage in bytes
///
/// This is the capacity of the memory mapping and thus the amount of virtual memory. The amount
///of physical memory is bounded by the actual file size. The physical memory can be reclaimed
/// by the operating system at any time, as the storage is backed by the file.
#[cfg(not(test))]
pub const STRING_STORAGE_CAPACITY: usize = 128 * 1024 * 1024 * 1024; // 128 GiB
#[cfg(test)]
#[allow(missing_docs)]
pub const STRING_STORAGE_CAPACITY: usize = 16 * 1024 * 1024; // 16 MiB

/// Number of string storages. The strings are distributed randomly over the string storages.
pub const NUMBER_OF_STRING_STORAGES: usize = 32;

/// Maximal capacity of an external column in number of rows
///
/// This is the capacity of the memory mapping and thus the amount of virtual memory. The amount
///of physical memory is bounded by the actual file size. The physical memory can be reclaimed
/// by the operating system at any time, as the storage is backed by the file.
#[cfg(not(test))]
pub const COLUMN_STORAGE_CAPACITY: usize = 32 * 1024 * 1024 * 1024;
#[cfg(test)]
#[allow(missing_docs)]
pub const COLUMN_STORAGE_CAPACITY: usize = 128 * 1024 * 1024;

// filenames in the database directory

/// Path for the string storage
pub const PATH_STRING_STORAGE: &str = "strings";

// Paths for the columns
/// name for the edge relation lexicographically ordered by predicate, subject, object
pub const PATH_RELATION_PSO: &str = "edges_PSO";
/// name for the edge relation lexicographically ordered by predicate, object, subject
pub const PATH_RELATION_POS: &str = "edges_POS";

/// name for the two-hop cover relation lexicographically ordered by predicate, subject, object
pub const TWOHOP_RELATION_PSO: &str = "twohops_PSO";
/// name for the two-hop cover relation lexicographically ordered by predicate, object, subject
pub const TWOHOP_RELATION_POS: &str = "twohops_POS";

/// Path for the geo-spatial data
pub const PATH_GEODATA_STORAGE: &str = "geodata";

/// Type used to index into relations
pub type IndexType = u64;

/// The number of entries reserved in a parallel [`FileVec`](crate::file_vec::FileVec) for every writer.
pub const FILEVEC_BUFFER_LEN: usize = 1024 * 1024;

/// Maximum number of distinct acyclic paths to enumerate before falling back to
/// the PMR path scan (see [`UFA::analyze`](crate::pmr::UFA::analyze)).
pub const UFA_LOWER_MAX_PATHS: usize = 4;
