//! Carried-state roles and policies.

use super::{NonZeroU32, ValueId};

/// The write pattern of one state pair's per-step overwrite (plan-562-565.md section 3).
///
/// Declared once, on the state input's [`ValueMeta`](crate::ValueMeta), at [`crate::builder::Builder::state_input`]. The
/// graph identity does not include it: it changes no kernel, buffer, or binding, so `poot-wgpu-device`'s cache
/// key (hashed from `Graph::state` and the storage tag) is untouched by a role change.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StateRole {
    /// Written at the live position along `axis`; a stale write past the committed length is
    /// harmless. The `[1, Hkv, cap, D]` architecture KV caches carry the position on axis 2.
    Positional {
        /// The axis along which the live position indexes the buffer.
        axis: u8,
    },
    /// Written per block of `ratio` consecutive positions along `axis`: position `p` lives at index
    /// `p / ratio`, so the axis holds `capacity / ratio` entries.
    /// Like [`StateRole::Positional`] an entry past the committed length is harmless, because a
    /// reader hides it by position. The QSA block-key cache is the one user.
    Blocked {
        /// The axis along which a position's block indexes the buffer.
        axis: u8,
        /// The positions each entry along `axis` covers.
        ratio: NonZeroU32,
    },
    /// Folds every token into its value: conv windows, GDN/KDA/SSM matrices, ring buffers written at
    /// `pos % w`, and the pooled `[pool_slots, hkv, d]` caches (position on axis 0). The safe default
    /// every existing state pair is traced with; `Positional` is declared only by `components::attention`
    /// and later family cards.
    Recurrent,
    /// A value one program writes and a later program of the same driver step reads (the hidden-state
    /// carry of POOT-1109): never rolled back, so a snapshot skips it and a restore leaves it alone,
    /// and it leaves a graph's residency `KvOnly` when nothing else is `Recurrent`. A writer
    /// overwrites only the rows its step carries (the first `tokens` of the carry's position axis);
    /// the rest keep what earlier steps wrote, so a reader must know how many rows the last writer
    /// covered and read no more.
    Handoff,
    /// A device-resident per-sequence sampler history (POOT-1268): the token counts the penalties read and
    /// the logit bias, one row per sequence, which the sampler suffix updates with the token it draws.
    /// The host seeds a sequence's row once and the device keeps it from there, so it is neither rolled
    /// back (a discarded draw makes the host reseed the row) nor a hand-off, and it leaves a graph's
    /// residency `KvOnly`.
    Sampler,
    /// A paged layout's block table (POOT-1240): one row per sequence naming the pool block of each of its
    /// logical blocks, `[seqs, blocks]` I32. The host writes only the entries that changed since it last wrote
    /// the row and the device never writes it, so an entry past the committed length is stale and every reader
    /// hides it by position; it is neither rolled back (the host rewrites a truncated tail) nor a hand-off,
    /// and it leaves a graph's residency `KvOnly`. A host write is checked against the value's declared
    /// range, which is what the attention kernel's unchecked pool read stands on.
    BlockTable,
}

/// Which extent a state value's leading axis has in a step.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StateRows {
    /// The step's rows: a private cache, one row per step row.
    StepRows,
    /// The sequences a paged layout's state pool serves, one row each (the step's rows under a
    /// contiguous layout): recurrent and block-indexed per-sequence states, the hidden-state carry,
    /// the sampler history and the block table.
    PoolSeqs,
    /// The slots of a paged layout's KV pool, addressed through the step's slot maps (the step's rows
    /// under a contiguous layout).
    PoolSlots,
}

/// What a driver may assume about a state value from its role alone: which extent its leading axis has,
/// whether a rejected token's write must be rolled back, and whether it is the hand-off one program
/// writes for another. The driver reads this and never matches a role, so a new role is an edit here
/// and none in the driver.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct StatePolicy {
    /// The extent of the value's leading axis.
    pub rows: StateRows,
    /// Whether a rejected token folded into the value must be undone by restoring a snapshot.
    pub rollback: bool,
    /// Whether one program writes the value for a later program of the same driver step to read.
    pub handoff: bool,
    /// Whether every reader hides an entry past the committed length by position, so a new sequence
    /// reuses the value's row without clearing it: clearing is work proportional to the capacity
    /// where the sequence needs only its own positions.
    pub stale_hidden: bool,
    /// Whether only the host writes the value, never a program. Where two devices each hold a copy, the host
    /// writes both, so no program ever moves the value from one to the other.
    pub host_written: bool,
    /// Whether a program writes the sequence's tokens into a per-sequence row rather than the paged
    /// KV block pool, so skipping cached prefix blocks would leave the row unpopulated and
    /// left-padding a step would feed padding columns into it.
    pub seq_tokens: bool,
}

impl StateRole {
    /// The policy a driver applies to a state value of this role.
    pub const fn policy(self) -> StatePolicy {
        match self {
            StateRole::Positional { axis: 0 } => StatePolicy {
                rows: StateRows::PoolSlots,
                rollback: false,
                handoff: false,
                stale_hidden: true,
                host_written: false,
                seq_tokens: false,
            },
            StateRole::Positional { .. } => StatePolicy {
                rows: StateRows::StepRows,
                rollback: false,
                handoff: false,
                stale_hidden: true,
                host_written: false,
                seq_tokens: false,
            },
            StateRole::Blocked { .. } => StatePolicy {
                rows: StateRows::PoolSeqs,
                rollback: false,
                handoff: false,
                stale_hidden: true,
                host_written: false,
                seq_tokens: true,
            },
            StateRole::Recurrent => StatePolicy {
                rows: StateRows::PoolSeqs,
                rollback: true,
                handoff: false,
                stale_hidden: false,
                host_written: false,
                seq_tokens: true,
            },
            StateRole::Handoff => StatePolicy {
                rows: StateRows::PoolSeqs,
                rollback: false,
                handoff: true,
                stale_hidden: false,
                host_written: false,
                seq_tokens: false,
            },
            StateRole::Sampler => StatePolicy {
                rows: StateRows::PoolSeqs,
                rollback: false,
                handoff: false,
                stale_hidden: false,
                host_written: false,
                seq_tokens: false,
            },
            StateRole::BlockTable => StatePolicy {
                rows: StateRows::PoolSeqs,
                rollback: false,
                handoff: false,
                stale_hidden: true,
                host_written: true,
                seq_tokens: false,
            },
        }
    }
}

/// One `(state_in, state_out)` pair from [`Graph::state`](crate::Graph::state), with the input's declared [`StateRole`] read
/// alongside it. Built by [`Graph::state_pairs`](crate::Graph::state_pairs).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StatePair {
    /// The `State` input binder the step reads.
    pub input: ValueId,
    /// The value the step overwrites the state with.
    pub output: ValueId,
    /// The role declared on `input`.
    pub role: StateRole,
}
