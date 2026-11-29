//! The textual form of a graph.

use super::{Atom, Graph, InputKey, SlotKey, fmt};

impl fmt::Display for Graph {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "graph {{")?;
        writeln!(f, "  // slots (per-token-varying inputs):")?;
        for (id, slot) in &self.slots {
            // The structured key (role + tag), not `{slot:?}` alone: two `slot_named` occurrences of
            // one kind (spec 266's per-layer expert pool table) would otherwise print identically.
            let key = match self.input_key(*id) {
                Some(InputKey::Slot(key)) => key,
                _ => SlotKey::new(*slot, None),
            };
            writeln!(f, "    {id} : {} = slot {key}", self.values[*id].aval)?;
        }
        writeln!(
            f,
            "  // consts: {} weight/table binders (elided)",
            self.consts.len()
        )?;
        writeln!(f, "  // body ({} eqns):", self.eqns.len())?;
        for eqn in &self.eqns {
            let outm = &self.values[eqn.out];
            write!(f, "    {} : {} = {} (", eqn.out, outm.aval, eqn.op.name())?;
            for (i, inp) in eqn.inputs.iter().enumerate() {
                if i > 0 {
                    write!(f, ", ")?;
                }
                match inp {
                    Atom::Value(id) => write!(f, "{id}")?,
                    Atom::Lit(s) => write!(f, "{s}")?,
                }
            }
            match outm.name() {
                Some(name) => writeln!(f, ")   // {name}")?,
                None => writeln!(f, ")")?,
            }
        }
        writeln!(
            f,
            "  output: {} : {}",
            self.result(),
            self.aval(self.result())
        )?;
        let mut validations = self.witnesses().peekable();
        if validations.peek().is_some() {
            writeln!(f, "  // validations (in declaration order):")?;
            for validation in validations {
                writeln!(
                    f,
                    "  validation {:?} {:?}: {} : {}",
                    validation.id,
                    validation.name,
                    validation.value,
                    self.aval(validation.value)
                )?;
            }
        }
        if self.state().next().is_some() {
            writeln!(f, "  // state (carried cache, in -> out):")?;
            for pair in self.state_pairs() {
                writeln!(
                    f,
                    "    {} : {} <- {}  [{:?}]",
                    pair.input, self.values[pair.input].aval, pair.output, pair.role
                )?;
            }
        }
        write!(f, "}}")
    }
}
