//! Buffer-plan lifetimes and arena slots (Card 547b, amends R14/E6).
//!
//! `plan_buffers` gives every locally-computed value of a compiled graph a lifetime (the span of
//! equation indices it must stay valid for) and colors disjoint lifetimes onto the same [`ArenaSlotId`],
//! so the engine allocates one device buffer per slot instead of one per value (R471-005: no backend
//! plans buffer lifetimes until this card). A slot's buffer is sized to the largest value ever assigned
//! to it; a smaller value sharing it must never let a kernel see the slot's capacity as its own length
//! - that half of the fix is [`crate::Program::planned`]'s callers reading each
//! argument's own element count instead of the bound buffer's, never this module's concern.
//!
//! A slot shared by values is an untyped slot of bytes ([`poot_target::BufferStorage::untyped`],
//! POOT-1450): values of any storage (f32, a narrowed bf16 activation, i32 indices, packed words) share
//! it over disjoint lifetimes, and the executor binds each through a typed view of the slot whose storage
//! is the value's own ([`poot_target::BufferStorage::view_elems`]), so the storage contract of R484-001
//! is checked per binding, not per allocation. A slot's size is its largest occupant's bytes, in whole
//! words ([`poot_target::BufferStorage::UNTYPED_ALIGN`]). The one coloring class this gives every
//! non-export value is what lets a narrowed value give its slot back to the f32 values around it.
//!
//! A value the engine commits in the stage epilogue with a whole-buffer `Device::copy`, reads back
//! with a whole-buffer `Device::read`, or hands to a later stage (the primary output, an epilogue
//! state-commit source, a validation witness or a stage export, whose consumers bind its buffer with
//! no copy) needs its buffer's capacity to equal its own logical size exactly: a whole-buffer read or
//! whole-buffer copy carries no per-call length, unlike a kernel dispatch's [`crate::Plan`]-carried
//! argument. Such a value always gets a freshly allocated, never-reused slot (see `is_export` below),
//! so nothing it was never sized for can ever widen it, and that slot is typed with the value's own
//! storage. An inline state-commit copy ([`crate::StateCommitCopy::after_eqn`]) instead copies into its
//! exact-sized state buffer immediately after its last-needed equation on GPU targets, so its source
//! root dies there and shares the untyped arena across later layers and stages.
//!
//! A plan-local scratch buffer ([`crate::ScratchDecl`], POOT-1113) is a second kind of buffer in the same
//! plan, keyed by [`BufferKey::Scratch`]: its lifetime is exactly its equation's index (it is written
//! and read by that equation's dispatches and nothing else), it is never an export, and it is colored
//! in the same untyped class as the values. The equation's operands and output are alive at that same
//! index, so a scratch never shares a slot with them; it does share with any earlier or later
//! equation's scratch or temporary.

use crate::compile::Region;
use crate::graph_validation::ValidationPacketPlan;
use crate::state_commit::StateCommitPlan;
use crate::types::GraphStorage;
use std::cmp::Reverse;
use std::collections::{HashMap, HashSet};

use poot_graph_ir::{Graph, ValueId, ValueTable};
use poot_target::BufferStorage;

use crate::{Plan, ScratchId, value_ids};

/// One arena slot: a device buffer reused by every locally-computed value assigned to it (never two
/// at once - their lifetimes are disjoint by construction), sized to the largest.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ArenaSlotId(u32);

impl ArenaSlotId {
    fn new(index: usize) -> Self {
        Self(index as u32)
    }

    /// This slot's index into [`BufferPlan::slot_elems`], for a caller
    /// that holds one device buffer per slot in a plain `Vec` (the engine's own arena).
    pub fn index(self) -> usize {
        self.0 as usize
    }
}

/// A buffer the plan assigns a slot: one scratch buffer of the equation at `eqn` (the index into the
/// graph's equations), or a locally computed value. The derived order is the deterministic tie-break of
/// equal births, and it colors an equation's scratch *before* that equation's output: the lifetime rule
/// (the scratch is alive through its equation, so the output born there cannot take its slot), not the
/// processing order, is what keeps them apart.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) enum BufferKey {
    Scratch { eqn: usize, id: ScratchId },
    Value(ValueId),
}

#[derive(Clone, Copy, Debug)]
struct SlotInfo {
    /// [`BufferStorage::untyped`] for a shared slot; an export's own storage for its own slot.
    storage: BufferStorage,
    /// The native device-element count of `storage` the slot is allocated with (the unit
    /// `Device::allocate` takes): bytes for an untyped slot (its largest occupant's, in whole words), an
    /// export's own lane-encoded element count otherwise.
    elems: usize,
    /// Whether the slot's one occupant outlives the program's dispatch loop (an export, see the module
    /// doc): a staged entry keeps the slot's buffer past its stage.
    outlives_stage: bool,
}

/// Lifetimes and arena-slot assignment for one compiled graph's locally-computed values (Card 547b).
/// Built once by `plan_buffers` and carried on [`crate::Program`]; a graph input (state, const, or
/// slot), a value donated in place into state and a value that never leaves its region have no slot - the
/// engine resolves none of them here. Every other computed value that owns its bytes has one: `compile`
/// refuses a value with no element lane.
#[derive(Clone, Debug, Default)]
pub struct BufferPlan {
    slots: Vec<SlotInfo>,
    assignment: HashMap<BufferKey, ArenaSlotId>,
    #[cfg(any(test, feature = "test-support"))]
    live_peak_bytes: usize,
}

impl BufferPlan {
    /// Every arena slot this program needs, in slot-index order.
    pub fn slot_count(&self) -> usize {
        self.slots.len()
    }

    /// Every arena slot this program needs, with the one storage and native device-element count the
    /// engine allocates its one buffer with (Card 547b): the id this iterator hands out is the only
    /// way to construct an [`ArenaSlotId`] outside [`BufferPlan::slot`] itself, so a caller can never
    /// name a slot this plan never assigned.
    pub fn slots(&self) -> impl Iterator<Item = (ArenaSlotId, BufferStorage, usize)> + '_ {
        self.slots
            .iter()
            .enumerate()
            .map(|(index, info)| (ArenaSlotId::new(index), info.storage, info.elems))
    }

    /// `slot`'s native device-element count: the largest its occupants ever needed, what the engine
    /// passes to `Device::allocate` for this slot's one buffer.
    pub fn slot_elems(&self, slot: ArenaSlotId) -> usize {
        self.slots[slot.index()].elems
    }

    /// Whether `slot` holds a value that outlives this program's own run: the primary output, an export,
    /// an epilogue state-commit source or a validation witness. Every other slot is dead once the program has run.
    pub fn slot_outlives_stage(&self, slot: ArenaSlotId) -> bool {
        self.slots[slot.index()].outlives_stage
    }

    /// `slot`'s byte size (SC-001/SC-003): `slot_elems` native elements at the slot's own
    /// element width.
    #[cfg(any(test, feature = "test-support"))]
    pub fn slot_bytes(&self, slot: ArenaSlotId) -> usize {
        self.slots[slot.index()].byte_size()
    }

    /// The arena slot backing `value`'s own buffer, or `None` when `value` has no local allocation at
    /// all (a graph input, a state-donated output, or a value that never leaves its region). An `Alias`/`View` output is never a key here: it shares its root's `Loc` directly, so
    /// a caller that already resolves aliases before asking (as `crate::compile`'s one production
    /// consumer, `EntryLoader::load_entry`, does) never needs this module to resolve them
    /// again.
    pub fn slot(&self, value: ValueId) -> Option<ArenaSlotId> {
        self.assignment.get(&BufferKey::Value(value)).copied()
    }

    /// The arena slot backing scratch `id` of the equation at index `eqn`. Every scratch a validated
    /// [`crate::DispatchPlan`] declares has one, so `None` names a scratch of an equation this plan was
    /// not built for.
    pub fn scratch_slot(&self, eqn: usize, id: ScratchId) -> Option<ArenaSlotId> {
        self.assignment
            .get(&BufferKey::Scratch { eqn, id })
            .copied()
    }

    /// Sum of every arena slot's bytes (SC-001, SC-003, SC-004): this program's peak locally-computed-
    /// value memory, distinct from the weight, state, and slot-input buffers the engine allocates
    /// separately and never arena-shares.
    #[cfg(any(test, feature = "test-support"))]
    pub fn arena_bytes(&self) -> usize {
        self.slots.iter().map(SlotInfo::byte_size).sum()
    }

    /// The most bytes of locally-computed values alive at one equation index, each at its own size: the
    /// lower bound any arena of this program can reach, against which [`BufferPlan::arena_bytes`] (every
    /// slot at its largest occupant) is measured.
    #[cfg(any(test, feature = "test-support"))]
    pub fn live_peak_bytes(&self) -> usize {
        self.live_peak_bytes
    }
}

impl SlotInfo {
    #[cfg(any(test, feature = "test-support"))]
    fn byte_size(&self) -> usize {
        self.elems * self.storage.element().byte_width()
    }
}

/// Lifetime and arena-slot assignment for every locally-computed value of `g` under `plans` (Card
/// 547b). `storage` is the program's own per-value storage ([`crate::value_storage_of_plans`]'s
/// result); `state_commit` and `validation` are the program's already-derived plans, read only to find
/// the values this program's epilogue exports by a whole-buffer `copy`/`read` (see the module doc).
///
/// A value's lifetime spans the equation index that materializes it (`Plan::Dispatches`;
/// `Alias`/`View` never materialize - a read of them extends their
/// root's lifetime instead, the same alias resolution [`crate::state_commit::state_commit_from_aliases`]
/// already runs) to the last equation that reads it, inclusive: an equation that both reads a value
/// last and produces a new one is one dispatch with distinct input/output buffers, so the two are
/// always treated as live at once and never share a slot.
///
/// A [`Region`] runs as one invocation, at the position of its last equation: its reads are all alive until
/// then and its returned values are born then, so no slot is shared between a region's reads and its
/// writes. A value an equation of a region produces that only the region itself reads lives in the artifact
/// (tile to tile) and has no slot.
pub(crate) fn plan_buffers(
    g: &Graph,
    plans: &[Plan],
    storage: &GraphStorage,
    state_commit: &StateCommitPlan,
    validation: &ValidationPacketPlan,
    regions: &[Region],
) -> BufferPlan {
    let n = g.eqns().len();
    // The equation index at which each equation's reads and writes happen: its own, or its region's last.
    let mut at: Vec<usize> = (0..n).collect();
    let mut inside_region: HashSet<ValueId> = HashSet::new();
    for region in regions {
        let members = region.members();
        for eqn_idx in members.clone() {
            at[eqn_idx] = members.end - 1;
            let out = g.eqns()[eqn_idx].out;
            if !region.writes().contains(&out) {
                inside_region.insert(out);
            }
        }
    }
    // A side output is written by its region's dispatch (POOT-1456), so its buffer is born where that equation
    // runs, with the region's own output, never at the projection after it: a slot freed by the region's operands
    // is not free while the region still reads them.
    let defined_at: HashMap<ValueId, usize> = g
        .eqns()
        .iter()
        .enumerate()
        .map(|(eqn_idx, eqn)| (eqn.out, eqn_idx))
        .collect();
    let mut roots: ValueTable<ValueId> = g.values().ids().collect();
    let mut birth: HashMap<BufferKey, usize> = HashMap::new();
    let mut death: HashMap<BufferKey, usize> = HashMap::new();
    let mut elems: HashMap<BufferKey, usize> = HashMap::new();
    let mut store_of: HashMap<BufferKey, BufferStorage> = HashMap::new();

    for (eqn_idx, (eqn, plan)) in g.eqns().iter().zip(plans).enumerate() {
        match plan {
            Plan::Alias(source) => {
                roots[eqn.out] = roots[*source];
                continue;
            }
            Plan::View { src, .. } => {
                roots[eqn.out] = roots[*src];
                continue;
            }
            _ => {}
        }
        roots[eqn.out] = eqn.out;
        // A scratch lives for exactly this equation, whether or not its output is donated in place.
        if let Plan::Dispatches(dispatches) = plan {
            for (index, decl) in dispatches.scratch().iter().enumerate() {
                let key = BufferKey::Scratch {
                    eqn: eqn_idx,
                    id: ScratchId::new(index as u32),
                };
                birth.insert(key, at[eqn_idx]);
                death.insert(key, at[eqn_idx]);
                elems.insert(key, decl.elems());
                store_of.insert(key, decl.storage());
            }
        }
        // Donated in place: `EntryLoader::load_entry`'s `out_loc` writes this output
        // straight into the paired state buffer, never a local allocation - no slot to assign.
        if state_commit.inplace.contains_key(&eqn.out) {
            continue;
        }
        // Read only by the equations of its own region: it moves tile to tile and never reaches memory.
        if inside_region.contains(&eqn.out) {
            continue;
        }
        let value_storage = storage.storage(eqn.out).buffer_storage();
        let value_elems = match plan {
            Plan::Dispatches(_) | Plan::Graph | Plan::SideOutput { .. } => value_storage
                .device_elems(&g.aval(eqn.out).shape)
                .expect("the storage analysis refuses a computed value with no element lane"),
            Plan::Alias(_) | Plan::View { .. } => unreachable!("an alias or view continued above"),
        };
        let key = BufferKey::Value(eqn.out);
        let born = match plan {
            Plan::SideOutput { region } => at[defined_at[region]],
            Plan::Dispatches(_) | Plan::Graph | Plan::Alias(_) | Plan::View { .. } => at[eqn_idx],
        };
        birth.insert(key, born);
        death.insert(key, at[eqn_idx]);
        elems.insert(key, value_elems);
        store_of.insert(key, value_storage);
    }

    // Every operand read extends its root's death to the reading equation's index (inputs feeding the
    // eqn that also reads them keep `death == birth`, i.e. alive for only their own dispatch).
    for (eqn_idx, eqn) in g.eqns().iter().enumerate() {
        for value in value_ids(eqn) {
            let root = roots[value];
            if let Some(d) = death.get_mut(&BufferKey::Value(root)) {
                *d = (*d).max(at[eqn_idx]);
            }
        }
    }

    // Exports (SC-004's "logical extent" guarantee, module doc): alive past the dispatch loop, into
    // the epilogue's whole-buffer `copy`/`read` - forced past every eqn index so nothing reuses the
    // slot afterward, and (`is_export`, below) never handed a slot anything else ever occupied first.
    // An inline state-commit copy (`copy.after_eqn == Some(commit_eqn)`) executes immediately after
    // `commit_eqn` instead of in the epilogue, so its source root need only stay alive through
    // `at[commit_eqn]` and shares the untyped arena across later equations and stages.
    let mut is_export: HashSet<BufferKey> = HashSet::new();
    let mut export = |value: ValueId| {
        let key = BufferKey::Value(roots[value]);
        if let Some(d) = death.get_mut(&key) {
            *d = n;
            is_export.insert(key);
        }
    };
    export(g.result());
    for exported in g.exports() {
        export(exported.value);
    }
    for copy in &state_commit.copies {
        if copy.after_eqn.is_none() {
            export(copy.state_output);
        }
    }
    for source in &validation.sources {
        export(source.value);
    }
    for copy in &state_commit.copies {
        if let Some(commit_eqn) = copy.after_eqn {
            let key = BufferKey::Value(roots[copy.state_output]);
            if let Some(d) = death.get_mut(&key) {
                *d = (*d).max(at[commit_eqn]);
            }
        }
    }

    // What each buffer's slot is allocated as (module doc): an export its own storage at exactly its own
    // native element count; every other buffer an untyped slot of bytes, in whole words.
    let mut need: HashMap<BufferKey, (BufferStorage, usize)> = HashMap::new();
    for (&key, &value_elems) in &elems {
        let storage = store_of[&key];
        let slot = if is_export.contains(&key) {
            (storage, value_elems)
        } else {
            let bytes = value_elems * storage.element().byte_width();
            (
                BufferStorage::untyped(),
                bytes.next_multiple_of(BufferStorage::UNTYPED_ALIGN),
            )
        };
        need.insert(key, slot);
    }

    // Linear-scan arena coloring (Card 547b) per slot class: the one untyped class every non-export shares
    // (POOT-1450), and the exports' typed classes, whose members never share. Birth order within a class,
    // ties by [`BufferKey`] for a deterministic plan.
    let mut groups: HashMap<BufferStorage, Vec<BufferKey>> = HashMap::new();
    for &value in birth.keys() {
        groups.entry(need[&value].0).or_default().push(value);
    }
    let mut group_keys: Vec<BufferStorage> = groups.keys().copied().collect();
    group_keys.sort_by_key(|key| {
        groups[key]
            .iter()
            .map(|&v| (birth[&v], v))
            .min()
            .expect("every group has at least the member that created it")
    });

    let mut slots: Vec<SlotInfo> = Vec::new();
    let mut assignment: HashMap<BufferKey, ArenaSlotId> = HashMap::new();

    for key in group_keys {
        let mut members = groups.remove(&key).expect("key came from this map");
        // Largest first (best-fit decreasing, ggml-alloc / XLA's heap simulator): a big value claims a slot
        // while no smaller occupant has stretched another, so a slot only grows to a size some value needs.
        members.sort_by_key(|&v| (Reverse(need[&v].1), birth[&v], v));

        // The slots of this class and the lifetimes of their occupants.
        let mut class: Vec<(ArenaSlotId, Vec<(usize, usize)>)> = Vec::new();
        for value in members {
            let (b, d, needed) = (birth[&value], death[&value], need[&value].1);
            // A slot whose occupants all end before `b` or start after `d`; the one that grows least, and
            // among those that need no growth the tightest. An export takes none: its slot is its own.
            let fit = if is_export.contains(&value) {
                None
            } else {
                class
                    .iter()
                    .enumerate()
                    .filter(|(_, (_, lives))| lives.iter().all(|&(lb, ld)| ld < b || d < lb))
                    .min_by_key(|(index, (slot, _))| {
                        let have = slots[slot.index()].elems;
                        (needed.saturating_sub(have), have, *index)
                    })
                    .map(|(index, _)| index)
            };
            let index = match fit {
                Some(index) => index,
                None => {
                    class.push((ArenaSlotId::new(slots.len()), Vec::new()));
                    slots.push(SlotInfo {
                        storage: key,
                        elems: 0,
                        outlives_stage: is_export.contains(&value),
                    });
                    class.len() - 1
                }
            };
            let (slot, lives) = &mut class[index];
            lives.push((b, d));
            let info = &mut slots[slot.index()];
            info.elems = info.elems.max(needed);
            assignment.insert(value, *slot);
        }
    }

    #[cfg(any(test, feature = "test-support"))]
    let live_peak_bytes = live_peak_bytes(&birth, &death, &elems, &store_of);

    BufferPlan {
        slots,
        assignment,
        #[cfg(any(test, feature = "test-support"))]
        live_peak_bytes,
    }
}

/// The most bytes alive at one equation index over `birth`/`death` (inclusive spans), each buffer at its own
/// size: the floor under any slot arena of the plan.
#[cfg(any(test, feature = "test-support"))]
fn live_peak_bytes(
    birth: &HashMap<BufferKey, usize>,
    death: &HashMap<BufferKey, usize>,
    elems: &HashMap<BufferKey, usize>,
    store_of: &HashMap<BufferKey, BufferStorage>,
) -> usize {
    let mut edges: Vec<(usize, isize)> = Vec::with_capacity(birth.len() * 2);
    for (key, &b) in birth {
        let bytes = (elems[key] * store_of[key].element().byte_width()) as isize;
        edges.push((b, bytes));
        edges.push((death[key] + 1, -bytes));
    }
    // A value dying at index `d` frees its bytes at `d + 1`; sorting by `(index, delta)` applies the frees
    // of an index before its births.
    edges.sort_unstable();
    let mut live = 0isize;
    let mut peak = 0isize;
    for (_, delta) in edges {
        live += delta;
        peak = peak.max(live);
    }
    peak as usize
}
