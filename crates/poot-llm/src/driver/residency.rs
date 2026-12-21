//! The residency directory of a width split: which of its two devices holds the current contents of each row
//! and each block of the carried state, and the handoff entries that bring them to the device about to read
//! (ADR-0118 decisions 1 and 7).
//!
//! Under [`Placement::ByStepWidth`](super::Placement) the two devices each hold every carried state, in homes
//! the plan ([`poot_graph_plan::multi_device::plan_residency`]) made once. A step on one device writes the
//! rows and blocks of its sequences there, so the other device's copies of them go stale. The directory
//! records, per row-owned state row and per paged block, the devices whose copy is current, and the driver
//! runs a handoff entry ([`poot_graph_plan::handoff::compile_handoff`]) before a step reads what its device
//! does not hold. Nothing here names a device kind, a phase or a model family: a device is one of the two ends
//! of the split.
//!
//! - **Rows** are the leading-axis rows a sequence owns in a state with one row per sequence: a contiguous
//!   KV cache, a recurrent state, a sampler history. They are keyed by the sequence's slot.
//! - **Blocks** are the blocks of a paged KV pool. The prefix cache shares them between sequences, so each
//!   has its own entry: a sequence that reuses a block another sequence wrote on the other device reads it
//!   stale, whatever it wrote itself.
//! - A row or block with no entry is current on both devices: an admission, a reset and a block no sequence
//!   has written start there.
//! - A homes that two devices share (one allocation) has no handoff, and so no directory: nothing is ever
//!   stale and nothing runs.

use std::collections::HashMap;
use std::num::NonZeroUsize;
use std::sync::Arc;

use poot_blocks::sampling::{Adjust, SampleSpec};
use poot_executor::{EntryId, ExecutableId, NoSync, StepInputs};
use poot_graph_ir::SampleRule;
use poot_graph_plan::handoff::{HandoffCapacity, HandoffIndex, HandoffRows, compile_handoff};
use poot_graph_plan::multi_device::{
    DeviceId, ExchangeReason, ResidencyPlan, Route, plan_residency,
};
use poot_graph_plan::staged::StagedProgram;
use poot_graph_plan::{CompileOptions, staged::TargetSet};
use poot_models::model::StepSpec;

use super::block_table::BLOCK_SIZE;
use super::error::{DriverError, InvalidOptions, Unsupported};
use super::ledger;
use super::placement::{Split, runs_wide};
use super::step::{Lane, RowPlan};
use super::suffix::{self, EntrySuffix};
use super::{AdmittedKvLayout, Driver, Serving};
use poot_models::model::{KvLayout, LogitRows};

/// Which of the split's two devices hold the current contents of one row or block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Sides(u8);

impl Sides {
    const BOTH: Sides = Sides(0b11);

    fn only(side: Side) -> Self {
        Sides(side.bit())
    }

    fn with(self, side: Side) -> Self {
        Sides(self.0 | side.bit())
    }

    fn holds(self, side: Side) -> bool {
        self.0 & side.bit() != 0
    }
}

/// One end of the split.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Side {
    Wide,
    Narrow,
}

impl Side {
    const fn bit(self) -> u8 {
        match self {
            Side::Wide => 0b01,
            Side::Narrow => 0b10,
        }
    }

    fn other(self) -> Self {
        match self {
            Side::Wide => Side::Narrow,
            Side::Narrow => Side::Wide,
        }
    }
}

/// The rows and blocks one lane reads that a device does not hold.
#[derive(Debug, Default, PartialEq, Eq)]
pub(super) struct Stale {
    /// Whether the sequence's slot is stale: the row of every row-owned state.
    pub(super) row: bool,
    /// The physical blocks stale.
    pub(super) blocks: Vec<u32>,
}

impl Stale {
    fn is_empty(&self) -> bool {
        !self.row && self.blocks.is_empty()
    }
}

/// Which devices hold the current contents of each row and block; absent means both.
#[derive(Debug, Default)]
pub(super) struct Directory {
    rows: HashMap<usize, Sides>,
    blocks: HashMap<u32, Sides>,
}

impl Directory {
    /// Everything current on both devices: every home was just zeroed.
    pub(super) fn reset_all(&mut self) {
        self.rows.clear();
        self.blocks.clear();
    }

    /// The row of `slot` current on both devices: its sequence was admitted, or its row zeroed.
    pub(super) fn reset_row(&mut self, slot: usize) {
        self.rows.remove(&slot);
    }

    /// `blocks` current on both devices: they were just allocated to a sequence that writes them before it
    /// reads them, so what either device holds of an earlier owner is dead.
    pub(super) fn fresh_blocks(&mut self, blocks: &[u32]) {
        for block in blocks {
            self.blocks.remove(block);
        }
    }

    /// What of `slot`'s row, when the program moves rows, and of `blocks`, when it moves blocks, `side` does
    /// not hold.
    pub(super) fn stale(&self, side: Side, (rows, slot): (bool, usize), blocks: &[u32]) -> Stale {
        let row = rows && self.rows.get(&slot).is_some_and(|valid| !valid.holds(side));
        let blocks = blocks
            .iter()
            .copied()
            .filter(|block| {
                self.blocks
                    .get(block)
                    .is_some_and(|valid| !valid.holds(side))
            })
            .collect();
        Stale { row, blocks }
    }

    /// A step on `side` wrote the row of `slot` (when `rows`) and the `blocks`: only `side` holds them now.
    pub(super) fn written(
        &mut self,
        side: Side,
        (rows, slot): (bool, usize),
        blocks: impl IntoIterator<Item = u32>,
    ) {
        if rows {
            self.rows.insert(slot, Sides::only(side));
        }
        for block in blocks {
            self.blocks.insert(block, Sides::only(side));
        }
    }

    /// A handoff brought `stale` to `side`: both devices hold it.
    fn copied(&mut self, side: Side, slot: usize, stale: &Stale) {
        if stale.row {
            self.rows.insert(slot, Sides::BOTH);
        }
        for block in &stale.blocks {
            let valid = self.blocks.get(block).copied().unwrap_or(Sides::BOTH);
            self.blocks.insert(*block, valid.with(side));
        }
    }
}

/// What the driver has handed off.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HandoffStats {
    /// Runs of a handoff entry.
    pub runs: u64,
    /// Rows of row-owned state brought to a device that did not hold them.
    pub rows: u64,
    /// Paged blocks brought to a device that did not hold them.
    pub blocks: u64,
    /// Bytes the runs' transfers carried, padding included: what a run moves is the entry's whole capacity.
    pub bytes: u64,
}

/// One handoff entry: the program that moves rows and blocks from one device of the split to the other.
struct HandoffEntry {
    entry: EntryId,
    /// What a run moves, per its transfers' exact planned bytes.
    bytes: u64,
    /// What the transfers cost between the two devices that run the program, summed; `None` where a link
    /// is not measured.
    seconds: Option<f64>,
    route: Route,
}

/// The homes of a width split's carried state and what the driver keeps of them: the plan, the directory and
/// the handoff entries of both directions.
pub(super) struct Homes {
    pub(super) split: Split,
    plan: Arc<ResidencyPlan>,
    /// The KV layout the homes were planned for: a driver serves one layout for life, and the homes' avals
    /// pin it.
    layout: AdmittedKvLayout,
    directory: Directory,
    /// The entry that hands off from the key's device to the other one.
    entries: HashMap<DeviceId, HandoffEntry>,
    /// Whether the handoff program moves rows of a row-owned state, and blocks of a paged pool.
    moves: Moves,
    capacity: HandoffCapacity,
    stats: HandoffStats,
}

/// Which indices a handoff program binds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Moves {
    pub(super) rows: bool,
    pub(super) slots: bool,
}

impl Homes {
    /// The homes of `plan` over `split` for `layout`, with no entry prepared yet.
    pub(super) fn new(
        split: Split,
        plan: Arc<ResidencyPlan>,
        layout: AdmittedKvLayout,
        capacity: HandoffCapacity,
    ) -> Self {
        Self {
            split,
            plan,
            layout,
            directory: Directory::default(),
            entries: HashMap::new(),
            moves: Moves {
                rows: false,
                slots: false,
            },
            capacity,
            stats: HandoffStats::default(),
        }
    }

    pub(super) fn side_of(&self, device: DeviceId) -> Side {
        if device == self.split.wide {
            Side::Wide
        } else {
            Side::Narrow
        }
    }

    fn device_of(&self, side: Side) -> DeviceId {
        match side {
            Side::Wide => self.split.wide,
            Side::Narrow => self.split.narrow,
        }
    }

    /// Whether any state is held in two homes, so a device can read what the other wrote. When every home is
    /// shared there is nothing to track and nothing to run.
    pub(super) fn tracks(&self) -> bool {
        !self.plan.handoffs().is_empty()
    }

    pub(super) fn directory(&mut self) -> &mut Directory {
        &mut self.directory
    }

    pub(super) fn plan(&self) -> &Arc<ResidencyPlan> {
        &self.plan
    }

    pub(super) fn moves(&self) -> Moves {
        self.moves
    }

    pub(super) fn stats(&self) -> HandoffStats {
        self.stats
    }

    /// The report of the plan and of what one run of each handoff entry carries and costs.
    pub(super) fn report(&self) -> ResidencyReport {
        let states = self
            .plan
            .states()
            .iter()
            .map(|state| {
                let reason = self.plan.handoffs().iter().find_map(|handoff| {
                    state
                        .homes
                        .iter()
                        .any(|home| home.id == handoff.from)
                        .then(|| handoff.reason.clone())
                });
                StateReport {
                    name: state.name.clone(),
                    homes: state.homes.len(),
                    staged_because: reason,
                }
            })
            .collect();
        let mut handoffs: Vec<HandoffReport> = self
            .entries
            .iter()
            .map(|(&from, entry)| HandoffReport {
                from,
                to: self.device_of(self.side_of(from).other()),
                route: entry.route,
                bytes_per_run: entry.bytes,
                seconds_per_run: entry.seconds,
            })
            .collect();
        handoffs.sort_by_key(|handoff| handoff.from);
        let shared = self
            .plan
            .exchanges()
            .iter()
            .map(|exchange| SharedReport {
                from: exchange.writer,
                to: exchange.reader,
                seconds_per_exchange: exchange.cost.seconds().ok(),
            })
            .collect();
        ResidencyReport {
            states,
            handoffs,
            shared,
        }
    }
}

/// How one carried state is homed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StateReport {
    /// The state's name.
    pub name: String,
    /// Its homes: one when both devices address one allocation.
    pub homes: usize,
    /// Why the state has two homes, when it does.
    pub staged_because: Option<ExchangeReason>,
}

/// What one run of a handoff entry carries and costs, between the two devices that run it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HandoffReport {
    /// The device the rows are read on.
    pub from: DeviceId,
    /// The device they are written on.
    pub to: DeviceId,
    /// The way the bytes travel.
    pub route: Route,
    /// The bytes the run's transfers carry, padding included.
    pub bytes_per_run: u64,
    /// Seconds the transfers take over every hop of the route; `None` where a link's cost is not measured.
    pub seconds_per_run: Option<f64>,
}

/// What reading the other device's writes to a shared home costs: no byte moves.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SharedReport {
    /// The device that writes.
    pub from: DeviceId,
    /// The device that reads.
    pub to: DeviceId,
    /// Seconds one exchange takes: both devices' visibility and the host's wait for the writer; `None` where
    /// one of them is not measured.
    pub seconds_per_exchange: Option<f64>,
}

/// How the driver homes the carried state of a width split, and what bringing what one device wrote to the
/// other costs. The handoff figures are the compiled programs' own: the [`StagedProgram::transfers`] each states
/// its route and cost between the two devices that run it. The shared figures are the plan's of the homes.
#[derive(Clone, Debug, PartialEq)]
pub struct ResidencyReport {
    /// Every carried state.
    pub states: Vec<StateReport>,
    /// One entry per direction a handoff runs in; none when every home is shared.
    pub handoffs: Vec<HandoffReport>,
    /// One entry per direction between two devices of a shared home; none when no home is shared.
    pub shared: Vec<SharedReport>,
}

impl<S: super::State> Driver<S> {
    /// The executable the model's entries run on, loaded now when it has not been: a width split plans the
    /// homes of the carried state for the admitted KV layout and loads the executable with them, so the
    /// executable waits for the layout.
    pub(super) fn base_exe(&mut self) -> Result<ExecutableId, DriverError> {
        if let Some(exe) = self.runtime.exe {
            // The homes are planned for one layout and a refused `prepare` leaves them loaded, so a second
            // `prepare` over another layout is refused here: a split serves one KV layout.
            let planned = self.runtime.homes.as_ref().map(|homes| homes.layout);
            if planned.is_some_and(|planned| Some(planned) != self.state.admitted_layout()) {
                return Err(InvalidOptions::LayoutChanged.into());
            }
            return Ok(exe);
        }
        let split = self
            .runtime
            .placed
            .split()
            .expect("only a width split loads its executable late");
        let layout = self
            .state
            .admitted_layout()
            .ok_or(Unsupported::NoLayoutForHomes)?;
        let kv = match layout {
            super::AdmittedKvLayout::Contiguous => KvLayout::Contiguous,
            super::AdmittedKvLayout::Paged(pool) => pool.kv(),
        };
        let plan = Arc::new(self.plan_homes(split, kv)?);
        let exe = self.runtime.executor.load_weights(
            self.handle.shared_store().clone(),
            Arc::clone(&self.runtime.weights),
            Some(Arc::clone(&plan)),
        )?;
        self.runtime.exe = Some(exe);
        let placed = self
            .runtime
            .placed
            .clone()
            .with_residency(Arc::clone(&plan));
        self.runtime.placed = placed;
        let capacity = self.handoff_capacity(layout);
        self.runtime.homes = Some(Homes::new(split, plan, layout, capacity));
        if let Err(error) = self.prepare_handoffs(exe, capacity) {
            // Nothing of the split is left half made: unload what was loaded and plan again next time.
            self.runtime.homes = None;
            self.runtime.exe = None;
            self.runtime.placed = self.runtime.placed.clone().without_residency();
            let _ = self.runtime.executor.unload(exe);
            return Err(error);
        }
        Ok(exe)
    }

    /// The homes of the carried state over the two devices of `split`, planned from one traced decode step
    /// of the admitted layout. The step carries the sampling head that keeps a history, which declares the
    /// one state a plainer head lacks, so every head's entry finds its states among the plan's.
    fn plan_homes(&self, split: Split, kv: KvLayout) -> Result<ResidencyPlan, DriverError> {
        let recurrent = self
            .target_has_recurrent_state()
            .then(|| self.speculation.policy.caps())
            .flatten()
            .map(|caps| poot_models::model::RecurrentCarry { positions: caps.k });
        let shape = self
            .settings
            .step_shape(NonZeroUsize::MIN, NonZeroUsize::MIN)
            .with_kv(kv)
            .with_hidden(self.hidden_of(super::ModelRole::Target))
            .with_recurrent(recurrent);
        let graph = self
            .handle
            .model()
            .trace(&StepSpec::step(shape), self.settings.options.trace)
            .map_err(Unsupported::Trace)?;
        let head = EntrySuffix::Sample(SampleSpec {
            rule: SampleRule::Greedy,
            adjust: Adjust::History,
            logprobs: None,
        });
        let graph = suffix::with_head(graph, head, shape, self.settings.options.trace)
            .map_err(|error| Unsupported::Graph(Box::new(error)))?
            .graph;
        let graph = super::bound(&graph, &self.runtime.formats)?;
        let options = self.handoff_options();
        let plan = plan_residency(
            &graph,
            self.runtime.placed.targets(),
            &[split.wide, split.narrow],
            &options,
        )
        .map_err(|error| Unsupported::Residency(Box::new(error)))?;
        Ok(plan)
    }

    /// How many rows and slots a run of a handoff entry moves: one sequence's row, and its blocks at the
    /// driver's capacity.
    fn handoff_capacity(&self, layout: super::AdmittedKvLayout) -> HandoffCapacity {
        let blocks = self.settings.options.capacity.get().div_ceil(BLOCK_SIZE);
        HandoffCapacity {
            rows: NonZeroUsize::MIN,
            pool_slots: match layout {
                super::AdmittedKvLayout::Contiguous => None,
                super::AdmittedKvLayout::Paged(_) => NonZeroUsize::new(blocks * BLOCK_SIZE),
            },
        }
    }

    /// Compile and add the handoff entry of each direction, when the plan holds any state in two homes.
    fn prepare_handoffs(
        &mut self,
        exe: ExecutableId,
        capacity: HandoffCapacity,
    ) -> Result<(), DriverError> {
        let homes = self
            .runtime
            .homes
            .as_ref()
            .expect("the homes were made just before");
        if !homes.tracks() {
            return Ok(());
        }
        let (split, plan) = (homes.split, Arc::clone(homes.plan()));
        let options = self.handoff_options();
        let targets: TargetSet = self.runtime.placed.targets().clone();
        let mut entries = HashMap::new();
        let mut held: Vec<ledger::Held> = Vec::new();
        let mut moves: Option<Moves> = None;
        let added = [(split.wide, split.narrow), (split.narrow, split.wide)]
            .into_iter()
            .try_for_each(|(from, to)| -> Result<(), DriverError> {
                let program = compile_handoff(&plan, from, to, capacity, &targets, &options)
                    .map_err(Unsupported::Compile)?;
                // The two directions move the same states, which `handoff.rs` fixes: one answer.
                let found = Moves {
                    rows: program.takes_input(&HandoffIndex::Rows.read_key()),
                    slots: program.takes_input(&HandoffIndex::PoolSlots.read_key()),
                };
                assert_eq!(
                    *moves.get_or_insert(found),
                    found,
                    "the two directions of a handoff move the same indices"
                );
                let reservation = self.admit(&program)?;
                let entry = self.runtime.executor.add_entry(exe, &program)?;
                self.ledger.hold(&reservation);
                held.push(reservation.held);
                entries.insert(from, handoff_entry(entry, &program));
                Ok(())
            });
        if let Err(error) = added {
            // What the first direction held is released with the executable its entry went with.
            for held in &held {
                self.ledger.drop_holds(held);
            }
            return Err(error);
        }
        let homes = self.runtime.homes.as_mut().expect("the homes exist");
        homes.entries = entries;
        homes.moves = moves.expect("a handoff has two directions");
        Ok(())
    }

    /// The compile options a handoff compiles under: the decode step's, as the plan of the homes was made
    /// under, with the devices' own facts.
    fn handoff_options(&self) -> CompileOptions {
        let shape = self
            .settings
            .step_shape(NonZeroUsize::MIN, NonZeroUsize::MIN);
        self.compile_options_for(
            &self.runtime.formats,
            &self.options_for(super::ProgramRole::Step, shape),
        )
    }
}

/// The report entry of a handoff program: its transfers' planned bytes, and their cost over every hop.
fn handoff_entry(entry: EntryId, program: &StagedProgram) -> HandoffEntry {
    let bytes = program.transfers().iter().map(|t| t.bytes).sum();
    let seconds = program
        .transfers()
        .iter()
        .map(|t| t.cost.seconds(t.bytes).ok())
        .sum::<Option<f64>>();
    let route = program
        .transfers()
        .first()
        .map_or(Route::HostStaged, |t| t.route);
    HandoffEntry {
        entry,
        bytes,
        seconds,
        route,
    }
}

impl<S: super::State> Driver<S> {
    /// Whether a step of `tokens` tokens per row read at `logits` runs on a width split's wide device
    /// ([`runs_wide`]); always false for any other placement.
    pub(super) fn step_runs_wide(&self, tokens: usize, logits: LogitRows) -> bool {
        self.runtime
            .placed
            .split()
            .is_some_and(|split| runs_wide(split.wide_from, tokens, logits))
    }

    /// Whether the row `plan` feeds runs on a width split's wide device.
    pub(super) fn row_runs_wide(&self, plan: &RowPlan) -> bool {
        self.step_runs_wide(plan.feed.len(), plan.logits())
    }

    /// The head the entry of `tokens` tokens per row read at `logits` carries when `head` is asked for. A
    /// width split's wide device never picks, so every entry it runs carries the greedy head, whose output no
    /// step reads: the cheapest head, which every wide device lowers. Every other entry carries `head`.
    pub(super) fn entry_head(
        &self,
        (tokens, logits): (usize, LogitRows),
        head: EntrySuffix,
    ) -> EntrySuffix {
        if self.step_runs_wide(tokens, logits) {
            EntrySuffix::GREEDY
        } else {
            head
        }
    }
}

impl Driver<Serving> {
    /// An admission into `slot` that reused `reused` leading tokens of its prompt (whole cached blocks): the
    /// sequence's row is current on both devices, and so is every block it allocated fresh, whose earlier
    /// contents either device may hold. The blocks it reused keep their own entry.
    pub(super) fn admitted_to_homes(&mut self, slot: usize, reused: usize) {
        let Some(homes) = &mut self.runtime.homes else {
            return;
        };
        homes.directory().reset_row(slot);
        if let super::sequences::KvStore::Paged { cache, .. } = &self.state.kv {
            let blocks = cache.blocks(slot);
            let kept = (reused / BLOCK_SIZE).min(blocks.len());
            homes.directory().fresh_blocks(&blocks[kept..]);
        }
    }

    /// Before a step of the entry `key` over `lanes`, on a width split: bring to the entry's device what the
    /// other device wrote and its sequences read, then note that the step writes its sequences' rows and
    /// blocks there. Nothing for any other placement.
    ///
    /// The step is noted written before it runs. A step that fails leaves its executable needing a reset,
    /// which makes every home current again; a step that fails before it runs has changed nothing, and
    /// the device it names already held what it reads, so the note only makes the other device's copy
    /// the one to refresh.
    pub(super) fn hand_off_for(
        &mut self,
        key: super::EntryKey,
        lanes: &[Lane<'_>],
        plans: &[RowPlan],
        steps: usize,
    ) -> Result<(), DriverError> {
        let Some(split) = self.runtime.placed.split() else {
            return Ok(());
        };
        let device = split.device_for(key.shape);
        self.hand_off_to(device, lanes, plans, steps)?;
        self.written_on(device, lanes, plans, steps);
        Ok(())
    }

    /// Before a step of `device` over `lanes`: bring to `device` what its sequences read and the other device
    /// wrote. One handoff run per sequence with anything stale, reading the other device's homes and writing
    /// this one's.
    pub(super) fn hand_off_to(
        &mut self,
        device: DeviceId,
        lanes: &[Lane<'_>],
        plans: &[RowPlan],
        steps: usize,
    ) -> Result<(), DriverError> {
        let Some(homes) = self.runtime.homes.as_ref().filter(|homes| homes.tracks()) else {
            return Ok(());
        };
        let side = homes.side_of(device);
        let moves = homes.moves();
        for (lane, plan) in lanes.iter().zip(plans) {
            let seq = &self.state.seqs[&lane.seq];
            let slot = seq.slot;
            let blocks = self.blocks_read(slot, plan, steps);
            let homes = self.runtime.homes.as_mut().expect("checked above");
            let stale = homes.directory.stale(
                side,
                (moves.rows, slot),
                if moves.slots { &blocks } else { &[] },
            );
            if stale.is_empty() {
                continue;
            }
            self.run_handoff(side.other(), slot, &stale)?;
            let homes = self.runtime.homes.as_mut().expect("checked above");
            homes.directory.copied(side, slot, &stale);
        }
        Ok(())
    }

    /// After a step of `device` over `lanes` that ran: its sequences' rows, and the blocks it wrote, are
    /// current on `device` alone.
    pub(super) fn written_on(
        &mut self,
        device: DeviceId,
        lanes: &[Lane<'_>],
        plans: &[RowPlan],
        steps: usize,
    ) {
        let Some(homes) = self.runtime.homes.as_ref().filter(|homes| homes.tracks()) else {
            return;
        };
        let side = homes.side_of(device);
        let moves = homes.moves();
        for (lane, plan) in lanes.iter().zip(plans) {
            let slot = self.state.seqs[&lane.seq].slot;
            let written = if moves.slots {
                self.blocks_written(slot, plan, steps)
            } else {
                Vec::new()
            };
            let homes = self.runtime.homes.as_mut().expect("checked above");
            homes.directory.written(side, (moves.rows, slot), written);
        }
    }

    /// The physical blocks of `slot` a step of `plan` reads: every block up to the last position the step
    /// attends.
    fn blocks_read(&self, slot: usize, plan: &RowPlan, steps: usize) -> Vec<u32> {
        let super::sequences::KvStore::Paged { cache, .. } = &self.state.kv else {
            return Vec::new();
        };
        let end = plan.start + plan.feed.len() + steps.saturating_sub(1);
        let blocks = cache.blocks(slot);
        blocks[..end.div_ceil(BLOCK_SIZE).min(blocks.len())].to_vec()
    }

    /// The physical blocks of `slot` a step of `plan` writes: those holding the positions it feeds.
    fn blocks_written(&self, slot: usize, plan: &RowPlan, steps: usize) -> Vec<u32> {
        let super::sequences::KvStore::Paged { cache, .. } = &self.state.kv else {
            return Vec::new();
        };
        let (first, end) = (
            plan.start,
            plan.start + plan.feed.len() + steps.saturating_sub(1),
        );
        let blocks = cache.blocks(slot);
        let from = (first / BLOCK_SIZE).min(blocks.len());
        let to = end.div_ceil(BLOCK_SIZE).min(blocks.len());
        blocks[from..to].to_vec()
    }

    /// One run of the handoff entry that reads `from`'s homes: the row of `slot` when stale, and the slots of
    /// the stale blocks.
    fn run_handoff(&mut self, from: Side, slot: usize, stale: &Stale) -> Result<(), DriverError> {
        let exe = self
            .runtime
            .exe
            .expect("a handoff runs on a loaded executable");
        let homes = self.runtime.homes.as_ref().expect("a handoff has homes");
        let (device, capacity) = (homes.device_of(from), homes.capacity);
        let entry = homes.entries[&device].entry;
        let bytes = homes.entries[&device].bytes;
        let kv = self.state.kv();
        let (row_extent, slots) = match kv {
            KvLayout::Contiguous => (1, 0),
            KvLayout::Paged { seqs, pool_slots } => (seqs.get(), pool_slots.get()),
        };
        let mut words: Vec<HandoffRows> = Vec::new();
        let row_ids = if stale.row { vec![slot] } else { Vec::new() };
        if homes.moves().rows {
            words.push(
                HandoffRows::new(HandoffIndex::Rows, capacity.rows, row_extent, &row_ids)
                    .map_err(handoff_rows_error)?,
            );
        }
        if let (true, Some(count)) = (homes.moves().slots, capacity.pool_slots) {
            let slot_ids: Vec<usize> = stale
                .blocks
                .iter()
                .flat_map(|&block| {
                    let first = block as usize * BLOCK_SIZE;
                    first..first + BLOCK_SIZE
                })
                .collect();
            words.push(
                HandoffRows::new(HandoffIndex::PoolSlots, count, slots, &slot_ids)
                    .map_err(handoff_rows_error)?,
            );
        }
        let mut inputs = StepInputs::new();
        for rows in &words {
            let index = rows.index();
            inputs.push(index.read_key(), rows.read().shape(), rows.read().view());
            inputs.push_write_map(index.write_key(), rows.write());
        }
        self.runtime
            .executor
            .step(exe, entry, &inputs, &mut NoSync)?;
        let homes = self.runtime.homes.as_mut().expect("a handoff has homes");
        homes.stats.runs += 1;
        homes.stats.rows += u64::from(stale.row);
        homes.stats.blocks += stale.blocks.len() as u64;
        homes.stats.bytes += bytes;
        Ok(())
    }
}

/// A run named rows its program cannot move: the driver built the ids from its own tables, so this is the
/// driver's defect and not a request's.
fn handoff_rows_error(error: poot_graph_plan::handoff::HandoffRowsError) -> DriverError {
    DriverError::Handoff(error)
}

impl<S: super::State> Driver<S> {
    /// What the driver has handed between the two devices of a width split; all zero for any other placement.
    pub fn handoff_stats(&self) -> HandoffStats {
        self.runtime
            .homes
            .as_ref()
            .map_or_else(HandoffStats::default, Homes::stats)
    }

    /// How a width split homes the carried state and what a handoff run carries and costs; `None` before
    /// the first entry is prepared (the homes wait for the KV layout) and for any other placement.
    pub fn residency_report(&self) -> Option<ResidencyReport> {
        self.runtime.homes.as_ref().map(Homes::report)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const WIDE: Side = Side::Wide;
    const NARROW: Side = Side::Narrow;

    /// Rows and blocks start current on both devices; a write leaves them on the writer alone, and a handoff
    /// brings them to the reader without taking them from the writer. A row and a block are separate: a block
    /// the prefix cache shares is stale for every sequence that reads it, whoever wrote it.
    /// Mutation: key a block by the slot that wrote it (`written` records the block under `slot`'s row); the
    /// block stays current for the other sequence and the row goes red.
    #[test]
    fn a_write_leaves_a_row_and_a_block_on_the_writer_and_a_handoff_brings_them_over() {
        let mut directory = Directory::default();
        assert_eq!(
            directory.stale(NARROW, (true, 0), &[4, 5]),
            Stale::default()
        );

        directory.written(WIDE, (true, 0), [4, 5]);
        let stale = directory.stale(NARROW, (true, 0), &[4, 5, 6]);
        assert_eq!(
            stale,
            Stale {
                row: true,
                blocks: vec![4, 5]
            },
            "block 6 was never written"
        );
        assert_eq!(directory.stale(WIDE, (true, 0), &[4, 5]), Stale::default());
        // Another sequence reading a block the first wrote finds it stale: validity is per block.
        assert_eq!(
            directory.stale(NARROW, (true, 1), &[4]),
            Stale {
                row: false,
                blocks: vec![4]
            }
        );

        directory.copied(NARROW, 0, &stale);
        assert_eq!(
            directory.stale(NARROW, (true, 0), &[4, 5]),
            Stale::default()
        );
        assert_eq!(directory.stale(WIDE, (true, 0), &[4, 5]), Stale::default());

        // The narrow device writes the row: now the wide one is stale.
        directory.written(NARROW, (true, 0), [5]);
        assert_eq!(
            directory.stale(WIDE, (true, 0), &[4, 5]),
            Stale {
                row: true,
                blocks: vec![5]
            }
        );
    }

    /// A program that moves no rows or no blocks never finds them stale, and an admission, a reset and a
    /// fresh block make what they name current again. Mutation: leave `reset_row` empty; the row stays stale
    /// after an admission and the row goes red.
    #[test]
    fn an_index_the_program_does_not_move_is_never_stale_and_a_reset_makes_a_row_current() {
        let mut directory = Directory::default();
        directory.written(WIDE, (true, 2), [9]);
        assert_eq!(
            directory.stale(NARROW, (false, 2), &[]),
            Stale::default(),
            "no row state to move"
        );
        assert!(directory.stale(NARROW, (true, 2), &[]).row);
        directory.reset_row(2);
        assert!(!directory.stale(NARROW, (true, 2), &[]).row);
        assert_eq!(directory.stale(NARROW, (false, 2), &[9]).blocks, [9]);
        directory.fresh_blocks(&[9]);
        assert_eq!(directory.stale(NARROW, (false, 2), &[9]), Stale::default());
        directory.written(WIDE, (true, 2), [9]);
        directory.reset_all();
        assert_eq!(directory.stale(NARROW, (true, 2), &[9]), Stale::default());
    }
}
