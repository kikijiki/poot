//! A constant table defined outside the IR. The block that binds a table defines it as a [`ConstTable`]:
//! the numerics are that block's, and the IR knows only the table's shape and identity. A graph names it
//! through a [`TableConst`], a handle addressed by content, in
//! [`ComputedConst::Table`](crate::ComputedConst::Table).

use std::any::Any;
use std::collections::HashSet;
use std::fmt;
use std::hash::{Hash, Hasher};
use std::sync::{LazyLock, Mutex, PoisonError};

/// The definition of one constant F32 table. The value is the table's whole identity: two equal definitions
/// must compute the same shape and the same bits, because a graph holds one constant for both. An
/// implementation with float parameters compares and hashes them by bit pattern.
pub trait ConstTable: Any + fmt::Debug + Eq + Hash + Send + Sync {
    /// The table's shape.
    fn shape(&self) -> Vec<usize>;

    /// The table's elements, row-major: as many as [`Self::shape`] holds.
    fn values(&self) -> Vec<f32>;
}

/// [`ConstTable`] without its type: what a [`TableConst`] holds.
trait ErasedTable: fmt::Debug + Send + Sync {
    fn shape(&self) -> Vec<usize>;
    fn values(&self) -> Vec<f32>;
    fn as_any(&self) -> &dyn Any;
    fn same(&self, other: &dyn ErasedTable) -> bool;
    fn hash_content(&self, state: &mut dyn Hasher);
}

impl<T: ConstTable> ErasedTable for T {
    fn shape(&self) -> Vec<usize> {
        ConstTable::shape(self)
    }

    fn values(&self) -> Vec<f32> {
        ConstTable::values(self)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn same(&self, other: &dyn ErasedTable) -> bool {
        other.as_any().downcast_ref::<T>() == Some(self)
    }

    fn hash_content(&self, mut state: &mut dyn Hasher) {
        self.type_id().hash(&mut state);
        self.hash(&mut state);
    }
}

/// The definitions interned so far, one per distinct content.
static TABLES: LazyLock<Mutex<HashSet<TableConst>>> = LazyLock::new(Mutex::default);

/// A [`ConstTable`] as a graph names it: `Copy`, equal and hashing alike exactly when the definitions are of
/// one type and equal.
#[derive(Clone, Copy)]
pub struct TableConst(&'static dyn ErasedTable);

impl TableConst {
    /// The handle of `table`: the one already interned when an equal definition is. A definition is interned
    /// for the life of the process (a graph's storage stays `Copy`); it is the table's parameters, not its
    /// elements, and a process builds one per distinct block configuration and table extent.
    pub fn intern<T: ConstTable>(table: T) -> Self {
        let probe = ProbeKey(&table);
        let mut tables = TABLES.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(found) = tables.get(&probe as &dyn Content) {
            return *found;
        }
        let interned = Self(Box::leak(Box::new(table)));
        tables.insert(interned);
        interned
    }

    /// The table's shape.
    pub fn shape(self) -> Vec<usize> {
        self.0.shape()
    }

    /// The table's elements, row-major.
    pub(crate) fn values(self) -> Vec<f32> {
        self.0.values()
    }
}

/// What the interner looks a definition up by, borrowed from an interned handle or from a candidate.
trait Content {
    fn table(&self) -> &dyn ErasedTable;
}

impl Content for TableConst {
    fn table(&self) -> &dyn ErasedTable {
        self.0
    }
}

struct ProbeKey<'a, T: ConstTable>(&'a T);

impl<T: ConstTable> Content for ProbeKey<'_, T> {
    fn table(&self) -> &dyn ErasedTable {
        self.0
    }
}

impl<'a> std::borrow::Borrow<dyn Content + 'a> for TableConst {
    fn borrow(&self) -> &(dyn Content + 'a) {
        self
    }
}

impl PartialEq for dyn Content + '_ {
    fn eq(&self, other: &Self) -> bool {
        self.table().same(other.table())
    }
}

impl Eq for dyn Content + '_ {}

impl Hash for dyn Content + '_ {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.table().hash_content(state);
    }
}

impl PartialEq for TableConst {
    fn eq(&self, other: &Self) -> bool {
        self.0.same(other.0)
    }
}

impl Eq for TableConst {}

impl Hash for TableConst {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.0.hash_content(state);
    }
}

impl fmt::Debug for TableConst {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Debug, PartialEq, Eq, Hash)]
    struct Ramp(u32);

    #[derive(Debug, PartialEq, Eq, Hash)]
    struct OtherRamp(u32);

    macro_rules! ramp {
        ($name:ident) => {
            impl ConstTable for $name {
                fn shape(&self) -> Vec<usize> {
                    vec![self.0 as usize]
                }

                fn values(&self) -> Vec<f32> {
                    (0..self.0).map(|i| i as f32).collect()
                }
            }
        };
    }
    ramp!(Ramp);
    ramp!(OtherRamp);

    /// A handle is addressed by content: equal definitions are one table, a different parameter is another,
    /// and so is an equal parameter of another definition type. Mutation: make `ErasedTable::same` compare the
    /// `Debug` text without the type; the last row goes red (or make it return `true`; the second does).
    #[test]
    fn a_table_is_addressed_by_its_type_and_content() {
        let a = TableConst::intern(Ramp(3));
        let again = TableConst::intern(Ramp(3));
        assert_eq!(a, again);
        assert!(std::ptr::addr_eq(a.0, again.0), "one interned definition");
        assert_ne!(a, TableConst::intern(Ramp(4)));
        assert_ne!(a, TableConst::intern(OtherRamp(3)));
        assert_eq!(a.shape(), [3]);
        assert_eq!(a.values(), [0.0, 1.0, 2.0]);
    }
}
