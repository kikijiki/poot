use super::*;

mod core;
mod pods;
mod spend;

impl Db {
    /// The strictest halt in force, if any (test helper; production reads [`Self::spend_halts`] so every
    /// active halt is named).
    pub(crate) fn spend_halt(&self) -> Result<Option<Halt>> {
        Ok(self.spend_halts()?.into_iter().next())
    }
}
