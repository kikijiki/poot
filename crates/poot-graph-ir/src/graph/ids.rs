//! Value ids and the id-indexed value table.

use super::fmt;

/// An SSA value: an index into [`Graph::values`](crate::Graph::values) (the jaxpr `Var`, an arena index not object identity).
///
/// A newtype over `u32`, so an arbitrary `usize` (an equation index, a dimension, an element count)
/// cannot be passed where a value is meant, and a value cannot be used to index anything but a
/// [`ValueTable`].
///
/// ```compile_fail,E0308
/// use poot_graph_ir::ValueId;
///
/// fn takes_value(_: ValueId) {}
/// takes_value(3usize);
/// ```
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ValueId(u32);

impl ValueId {
    /// The value at table position `index`.
    pub const fn new(index: u32) -> ValueId {
        ValueId(index)
    }

    /// The position of this value in [`Graph::values`](crate::Graph::values).
    pub const fn index(self) -> usize {
        self.0 as usize
    }

    /// The value at table position `index`, or `None` when `index` is past the `u32` id space.
    pub fn from_index(index: usize) -> Option<ValueId> {
        u32::try_from(index).ok().map(ValueId)
    }
}

impl fmt::Display for ValueId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "v{}", self.0)
    }
}

impl fmt::Debug for ValueId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(self, f)
    }
}

/// A table indexed by [`ValueId`]: the value table of a [`Graph`](crate::Graph), and every per-value side table a
/// pass keeps beside it. The only way to index it is with a `ValueId`, and the only way to grow it
/// is [`ValueTable::push`], which mints the id of the new entry.
#[derive(Clone, PartialEq, Eq)]
pub struct ValueTable<T> {
    entries: Vec<T>,
}

impl<T> ValueTable<T> {
    /// An empty table.
    pub const fn new() -> Self {
        ValueTable {
            entries: Vec::new(),
        }
    }

    /// An empty table with room for `capacity` entries, so a known-size fill does not reallocate.
    pub fn with_capacity(capacity: usize) -> Self {
        ValueTable {
            entries: Vec::with_capacity(capacity),
        }
    }

    /// A table of `len` copies of `fill`, one per value id `0..len`.
    pub fn filled(len: usize, fill: T) -> Self
    where
        T: Clone,
    {
        ValueTable {
            entries: vec![fill; len],
        }
    }

    /// The number of entries, which is also the next id's index.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether the table holds no entries.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// The id the next [`ValueTable::push`] mints, or `None` when the `u32` id space is full.
    pub fn next_id(&self) -> Option<ValueId> {
        ValueId::from_index(self.entries.len())
    }

    /// Append `entry` and return the id it is addressed by.
    ///
    /// # Panics
    /// When the table already holds `2^32` entries: callers that stage ids from outside check
    /// [`ValueTable::next_id`] first.
    pub fn push(&mut self, entry: T) -> ValueId {
        let id = self
            .next_id()
            .expect("a value table holds at most 2^32 entries");
        self.entries.push(entry);
        id
    }

    /// [`ValueTable::push`] that hands `entry` back when the `u32` id space is full.
    pub(crate) fn try_push(&mut self, entry: T) -> Result<ValueId, T> {
        match self.next_id() {
            Some(id) => {
                self.entries.push(entry);
                Ok(id)
            }
            None => Err(entry),
        }
    }

    /// The entry `id` addresses, or `None` when `id` is past the end.
    pub fn get(&self, id: ValueId) -> Option<&T> {
        self.entries.get(id.index())
    }

    /// The entry `id` addresses, mutably, or `None` when `id` is past the end.
    pub fn get_mut(&mut self, id: ValueId) -> Option<&mut T> {
        self.entries.get_mut(id.index())
    }

    /// Whether `id` addresses an entry of this table.
    pub fn contains(&self, id: ValueId) -> bool {
        id.index() < self.entries.len()
    }

    /// Every entry, in id order.
    pub fn iter(&self) -> std::slice::Iter<'_, T> {
        self.entries.iter()
    }

    /// Every entry, mutably, in id order.
    pub fn iter_mut(&mut self) -> std::slice::IterMut<'_, T> {
        self.entries.iter_mut()
    }

    /// Every entry with the id it is addressed by, in id order.
    pub fn iter_enumerated(&self) -> impl ExactSizeIterator<Item = (ValueId, &T)> + '_ {
        self.entries
            .iter()
            .enumerate()
            .map(|(index, entry)| (ValueId(index as u32), entry))
    }

    /// Every id of this table, in order.
    pub fn ids(&self) -> impl ExactSizeIterator<Item = ValueId> + use<T> {
        (0..self.entries.len() as u32).map(ValueId)
    }

    /// Drop every entry from index `len` on; ids at or past `len` stop addressing anything.
    pub fn truncate(&mut self, len: usize) {
        self.entries.truncate(len);
    }

    /// Reserve room for `additional` more entries, reporting allocation failure instead of aborting.
    pub fn try_reserve(
        &mut self,
        additional: usize,
    ) -> Result<(), std::collections::TryReserveError> {
        self.entries.try_reserve(additional)
    }
}

impl<T> Default for ValueTable<T> {
    fn default() -> Self {
        ValueTable::new()
    }
}

impl<T: fmt::Debug> fmt::Debug for ValueTable<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list().entries(&self.entries).finish()
    }
}

impl<T> std::ops::Index<ValueId> for ValueTable<T> {
    type Output = T;

    fn index(&self, id: ValueId) -> &T {
        &self.entries[id.index()]
    }
}

impl<T> std::ops::IndexMut<ValueId> for ValueTable<T> {
    fn index_mut(&mut self, id: ValueId) -> &mut T {
        &mut self.entries[id.index()]
    }
}

impl<T> FromIterator<T> for ValueTable<T> {
    fn from_iter<I: IntoIterator<Item = T>>(iter: I) -> Self {
        ValueTable {
            entries: iter.into_iter().collect(),
        }
    }
}

impl<T> IntoIterator for ValueTable<T> {
    type Item = T;
    type IntoIter = std::vec::IntoIter<T>;

    fn into_iter(self) -> Self::IntoIter {
        self.entries.into_iter()
    }
}

impl<'a, T> IntoIterator for &'a ValueTable<T> {
    type Item = &'a T;
    type IntoIter = std::slice::Iter<'a, T>;

    fn into_iter(self) -> Self::IntoIter {
        self.entries.iter()
    }
}
