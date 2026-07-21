//! Query-variable registry: a deterministic mapping from variable names to bits of a `u64`
//! variable set, shared globally across a CRPQ.
//!
//! Every UFA transition (and later every PMR edge) carries a `var_set: u64` whose set bits mark the
//! query variables bound when the transition is traversed. The low 32 bits index **list** variables
//! (those under a star/counter, binding a *sequence* of matches), the high 32 bits index **node**
//! (scalar) variables (binding a single match). The registry assigns each variable name a stable
//! single-bit mask and can map a bit back to its name for later path materialisation.

use std::collections::HashMap;

use crate::error::PathExtractorError;

/// Whether a variable sits under a star/counter (`List`, binds a sequence) or not (`Node`, scalar,
/// binds one match). Decides which 32-bit half of the variable set the bit falls into.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum VarKind {
    /// Under a repeating quantifier — binds a sequence; bit in the low 32 bits.
    List,
    /// Not under a repeating quantifier — binds a single match; bit in the high 32 bits.
    Node,
}

/// Number of bits available per kind (per 32-bit half of the `u64` variable set).
const BITS_PER_KIND: usize = 32;

/// Maps query-variable names deterministically onto bits of a `u64` variable set.
///
/// Low 32 bits: list variables; high 32 bits: node variables. Built once per CRPQ so that a name
/// used across several RPQs maps to the same bit.
pub(crate) struct VariableRegistry {
    /// Name → (kind, index within its half, `0..32`).
    assigned: HashMap<String, (VarKind, u8)>,
    /// List-variable names indexed by their bit position (`low` half).
    list_names: Vec<String>,
    /// Node-variable names indexed by their bit position (`high` half).
    node_names: Vec<String>,
}

impl VariableRegistry {
    /// Creates an empty registry.
    pub(crate) fn new() -> Self {
        VariableRegistry {
            assigned: HashMap::new(),
            list_names: Vec::new(),
            node_names: Vec::new(),
        }
    }

    /// Returns the single-bit mask of the variable `name`, assigning the next free bit in `kind`'s
    /// half on first encounter and returning the existing mask afterwards ("re-find").
    ///
    /// A list binding dominates a scalar one: once a name is known to be a list variable, a later
    /// scalar (`Node`) use reuses the same list bit. The reverse — a name first seen as a scalar
    /// `Node` and then needed as a `List` — cannot be honoured in place (its bit lives in the wrong
    /// half and may already be OR-ed into earlier `var_set`s), so the caller must classify list
    /// variables up front (`List` iff the name occurs anywhere under a repeating quantifier).
    ///
    /// Errors with [`PathExtractorError::BadQuery`] when a kind's half is exhausted (>32 variables) or
    /// when `name` was already registered as a scalar `Node` and is now requested as a `List`.
    pub(crate) fn get_or_assign(
        &mut self,
        name: &str,
        kind: VarKind,
    ) -> Result<u64, PathExtractorError> {
        if let Some(&(existing_kind, index)) = self.assigned.get(name) {
            return match (existing_kind, kind) {
                // Same kind, or a scalar use of a name already known to be a list: the list
                // binding dominates, so hand back the existing mask.
                (VarKind::List, _) | (VarKind::Node, VarKind::Node) => {
                    Ok(mask(existing_kind, index))
                }
                // Already committed as a scalar Node bit, now needed as a list: its bit is in the
                // wrong half and may already be baked into earlier var_sets — cannot upgrade here.
                (VarKind::Node, VarKind::List) => Err(PathExtractorError::BadQuery(format!(
                    "variable `{name}` is used as a scalar before its list use; \
                     list variables must be classified up front"
                ))),
            };
        }

        let names = match kind {
            VarKind::List => &mut self.list_names,
            VarKind::Node => &mut self.node_names,
        };
        if names.len() >= BITS_PER_KIND {
            let which = match kind {
                VarKind::List => "list",
                VarKind::Node => "node",
            };
            return Err(PathExtractorError::BadQuery(format!(
                "too many {which} variables (max {BITS_PER_KIND})"
            )));
        }

        let index = names.len() as u8;
        names.push(name.to_string());
        self.assigned.insert(name.to_string(), (kind, index));
        Ok(mask(kind, index))
    }

    /// Returns the single-bit mask of an already-registered variable, without assigning.
    pub(crate) fn mask_of(&self, name: &str) -> Option<u64> {
        self.assigned
            .get(name)
            .map(|&(kind, index)| mask(kind, index))
    }

    /// Returns `true` if `name` is registered as a list variable (under a quantifier), `false` if it
    /// is a node (scalar) variable, and `None` if it is not registered.
    pub(crate) fn is_list(&self, name: &str) -> Option<bool> {
        self.assigned
            .get(name)
            .map(|&(kind, _)| kind == VarKind::List)
    }

    /// Returns the names bound by `var_set`, sorted, with list variables (low 32 bits) marked by a
    /// trailing `*`. Bits with no registered name are skipped. Intended for human-readable rendering
    /// such as the UFA dot dump.
    pub(crate) fn names_of(&self, var_set: u64) -> Vec<String> {
        let mut names = Vec::new();
        let mut bits = var_set;
        while bits != 0 {
            let bit = bits & bits.wrapping_neg(); // lowest set bit
            bits ^= bit;
            if let Some(name) = self.name_of(bit) {
                if (bit.trailing_zeros() as usize) < BITS_PER_KIND {
                    names.push(format!("{name}*")); // list variable
                } else {
                    names.push(name.to_string()); // node variable
                }
            }
        }
        names.sort();
        names
    }

    /// Returns the name bound to a single-bit `mask`, or `None` if `mask` does not have exactly one
    /// bit set or the bit is unassigned. Intended for path materialisation, where iterating the set
    /// bits of a `var_set` naturally yields single-bit masks.
    pub(crate) fn name_of(&self, mask: u64) -> Option<&str> {
        if mask.count_ones() != 1 {
            return None;
        }
        let bit = mask.trailing_zeros() as usize;
        let (names, index) = if bit < BITS_PER_KIND {
            (&self.list_names, bit)
        } else {
            (&self.node_names, bit - BITS_PER_KIND)
        };
        names.get(index).map(String::as_str)
    }
}

/// Builds the single-bit mask for a `kind`/`index` pair (`index` in `0..32`).
fn mask(kind: VarKind, index: u8) -> u64 {
    let shift = match kind {
        VarKind::List => index as u32,
        VarKind::Node => BITS_PER_KIND as u32 + index as u32,
    };
    1u64 << shift
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn distinct_names_get_distinct_masks_in_correct_half() {
        let mut reg = VariableRegistry::new();
        let l0 = reg.get_or_assign("a", VarKind::List).unwrap();
        let l1 = reg.get_or_assign("b", VarKind::List).unwrap();
        let n0 = reg.get_or_assign("c", VarKind::Node).unwrap();
        let n1 = reg.get_or_assign("d", VarKind::Node).unwrap();

        assert_eq!(l0, 1 << 0);
        assert_eq!(l1, 1 << 1);
        assert_eq!(n0, 1 << 32);
        assert_eq!(n1, 1 << 33);

        // List bits live in the low half, node bits in the high half.
        assert_eq!((l0 | l1) & 0xFFFF_FFFF_0000_0000, 0);
        assert_eq!((n0 | n1) & 0x0000_0000_FFFF_FFFF, 0);
    }

    #[test]
    fn get_or_assign_is_idempotent() {
        let mut reg = VariableRegistry::new();
        let first = reg.get_or_assign("a", VarKind::List).unwrap();
        let again = reg.get_or_assign("a", VarKind::List).unwrap();
        assert_eq!(first, again);
        // No second bit was consumed: a fresh name still gets bit 1.
        assert_eq!(reg.get_or_assign("b", VarKind::List).unwrap(), 1 << 1);
    }

    #[test]
    fn mask_of_and_name_of_round_trip() {
        let mut reg = VariableRegistry::new();
        let la = reg.get_or_assign("a", VarKind::List).unwrap();
        let nc = reg.get_or_assign("c", VarKind::Node).unwrap();

        assert_eq!(reg.mask_of("a"), Some(la));
        assert_eq!(reg.mask_of("c"), Some(nc));
        assert_eq!(reg.mask_of("missing"), None);

        assert_eq!(reg.name_of(la), Some("a"));
        assert_eq!(reg.name_of(nc), Some("c"));
    }

    #[test]
    fn name_of_rejects_non_single_bit_or_unassigned() {
        let mut reg = VariableRegistry::new();
        let la = reg.get_or_assign("a", VarKind::List).unwrap();
        let nc = reg.get_or_assign("c", VarKind::Node).unwrap();

        assert_eq!(reg.name_of(0), None); // no bit set
        assert_eq!(reg.name_of(la | nc), None); // two bits set
        assert_eq!(reg.name_of(1 << 5), None); // single bit, but unassigned
        assert_eq!(reg.name_of(1 << 40), None); // unassigned node bit
    }

    #[test]
    fn names_of_sorts_and_marks_list_variables() {
        let mut reg = VariableRegistry::new();
        let la = reg.get_or_assign("a", VarKind::List).unwrap();
        let nx = reg.get_or_assign("x", VarKind::Node).unwrap();
        let ny = reg.get_or_assign("y", VarKind::Node).unwrap();

        // Empty set yields no names.
        assert_eq!(reg.names_of(0), Vec::<String>::new());

        // Mixed set: list variable marked with `*`, node variables plain, all sorted.
        assert_eq!(reg.names_of(la | nx | ny), vec!["a*", "x", "y"]);

        // Unassigned bits are skipped.
        assert_eq!(reg.names_of(nx | (1 << 5)), vec!["x"]);
    }

    #[test]
    fn overflow_per_kind_errors_but_thirty_two_each_is_ok() {
        let mut reg = VariableRegistry::new();
        for i in 0..BITS_PER_KIND {
            reg.get_or_assign(&format!("l{i}"), VarKind::List).unwrap();
            reg.get_or_assign(&format!("n{i}"), VarKind::Node).unwrap();
        }
        // 32 of each is fine; the 33rd of either kind overflows.
        assert!(matches!(
            reg.get_or_assign("l_overflow", VarKind::List),
            Err(PathExtractorError::BadQuery(_))
        ));
        assert!(matches!(
            reg.get_or_assign("n_overflow", VarKind::Node),
            Err(PathExtractorError::BadQuery(_))
        ));
    }

    #[test]
    fn list_dominates_a_later_scalar_use() {
        let mut reg = VariableRegistry::new();
        let list_mask = reg.get_or_assign("a", VarKind::List).unwrap();
        // A later scalar (Node) use of the same name reuses the list bit; no new bit, no error.
        assert_eq!(reg.get_or_assign("a", VarKind::Node).unwrap(), list_mask);
        assert_eq!(reg.mask_of("a"), Some(list_mask));
    }

    #[test]
    fn scalar_before_list_use_is_a_bad_query() {
        let mut reg = VariableRegistry::new();
        reg.get_or_assign("a", VarKind::Node).unwrap();
        assert!(matches!(
            reg.get_or_assign("a", VarKind::List),
            Err(PathExtractorError::BadQuery(_))
        ));
    }
}
