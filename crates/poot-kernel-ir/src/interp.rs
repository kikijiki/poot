//! The reference interpreter for a kernel-IR [`Body`]: the one CPU definition of what a body means, so a test
//! that checks a generated or imported body against an oracle does not carry a private interpreter that covers
//! only the ops of one kernel.
//!
//! [`run`] verifies the body ([`Body::verify`]), then executes every workgroup of a launch in order. Inside a
//! workgroup all lanes run in lockstep between barriers: each lane advances to its next `Barrier` (or `Return`),
//! then every lane moves past the barrier together, so a workgroup-local (LDS) write before a barrier is visible
//! to every lane's read after it. A lane that returns while another waits at a barrier, or lanes that park at
//! different barriers, is an error: the interpreter refuses it as a possible deadlock.
//!
//! A collective op is a lockstep point of its own: a [`Rvalue::SubgroupShuffleXor`], or a `Wmma*` statement
//! over a subgroup-held fragment. Each lane runs to its next collective op or barrier, the lanes of one aligned
//! run of [`COLLECTIVE_LANES`] `LocalX` parked at one op run it together (a shuffle exchanges their values; a
//! fragment op's lanes name one tile), and each then runs on. A run whose lanes park at different ops, at a
//! barrier, or after a return, is [`Fault::DivergentCollective`].
//!
//! Semantics, chosen to match what the codegen backends emit:
//!
//! - Integer arithmetic wraps; division by zero and a shift amount at or past the bit width are errors. `Shr`
//!   is arithmetic on `I32` and logical on `U32` and `Usize`.
//! - `F16` and `BF16` compute in `f32` and round to the narrow format after every operation (ties to even).
//! - Float math (`Exp`, `Sin`, ...) is the exact host function, not a device approximation.
//! - Buffers, private arrays and LDS are bounds-checked, and reading an element that was never written is an
//!   error, so a kernel that relies on uninitialised memory fails here instead of on a device.
//! - Atomics and compare-exchange are sequentially consistent and return the old value. Workgroups run one at a
//!   time, so a kernel that waits on another workgroup does not terminate: it hits the step limit.
//! - A matrix fragment is its whole logical tile, and `WmmaZero`, `WmmaLoad`, `WmmaMma` and `WmmaStore` are the
//!   serial matmul over it (see the `fragment` submodule). The statements that expose a fragment's layout, the
//!   element access and the LDS forms, are refused by name: a layout is per target, not part of the
//!   backend-neutral IR.

mod fragment;

use poot_tensor::float::{
    f16_to_f32, f32_to_bf16, f32_to_e4m3fn, f32_to_f16, round_to_bf16, round_to_f16,
};

#[cfg(any(test, feature = "test-support"))]
pub mod buffer_access;

use crate::verify::is_collective_op;
use crate::{
    AtomicOp, BinOp, Body, COLLECTIVE_LANES, Constant, Fp8Format, IndexAxis, LaneMap, Local,
    MathOp, Operand, Place, ProjectionElem, Rvalue, Site, Statement, Terminator, Ty, UnOp,
    VerifyError,
};

/// Basic blocks a run may execute, summed over every lane, before it is abandoned as non-terminating.
const STEP_LIMIT: u64 = 1 << 26;

// --- values -------------------------------------------------------------------------------------

/// One scalar of the IR's type lattice. `F16` and `BF16` hold an `f32` that is exactly representable in the
/// narrow format.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Scalar {
    Bool(bool),
    Usize(u64),
    F16(f32),
    BF16(f32),
    F32(f32),
    F64(f64),
    I32(i32),
    U32(u32),
}

impl Scalar {
    fn ty(self) -> Ty {
        match self {
            Scalar::Bool(_) => Ty::Bool,
            Scalar::Usize(_) => Ty::Usize,
            Scalar::F16(_) => Ty::F16,
            Scalar::BF16(_) => Ty::BF16,
            Scalar::F32(_) => Ty::F32,
            Scalar::F64(_) => Ty::F64,
            Scalar::I32(_) => Ty::I32,
            Scalar::U32(_) => Ty::U32,
        }
    }

    fn constant(c: &Constant) -> Scalar {
        match *c {
            Constant::Bool(v) => Scalar::Bool(v),
            Constant::Usize(v) => Scalar::Usize(v),
            Constant::I32(v) => Scalar::I32(v),
            Constant::U32(v) => Scalar::U32(v),
            Constant::F32(v) => Scalar::F32(v),
            Constant::F64(v) => Scalar::F64(v),
        }
    }

    /// The index an integer scalar denotes.
    fn index(self) -> Result<usize, Fault> {
        match self {
            Scalar::Usize(v) => Ok(v as usize),
            Scalar::U32(v) => Ok(v as usize),
            _ => Err(Fault::IllTyped {
                invariant: "an index must be an unsigned integer",
            }),
        }
    }
}

/// A register value: a scalar, the lanes of a `Ty::Vec`, or the tile of a matrix fragment.
#[derive(Clone, Debug)]
enum Value {
    Scalar(Scalar),
    Vector(Vec<Scalar>),
    Fragment(fragment::Tile),
}

impl Value {
    fn scalar(self) -> Result<Scalar, Fault> {
        match self {
            Value::Scalar(s) => Ok(s),
            Value::Vector(_) => Err(Fault::IllTyped {
                invariant: "expected a scalar, found a vector",
            }),
            Value::Fragment(_) => Err(Fault::IllTyped {
                invariant: "expected a scalar, found a fragment",
            }),
        }
    }

    fn map(self, f: impl Fn(Scalar) -> Result<Scalar, Fault>) -> Result<Value, Fault> {
        match self {
            Value::Scalar(s) => f(s).map(Value::Scalar),
            Value::Vector(lanes) => lanes
                .into_iter()
                .map(f)
                .collect::<Result<_, _>>()
                .map(Value::Vector),
            Value::Fragment(_) => Err(Fault::IllTyped {
                invariant: "a lanewise op takes no fragment",
            }),
        }
    }

    fn zip(
        self,
        other: Value,
        f: impl Fn(Scalar, Scalar) -> Result<Scalar, Fault>,
    ) -> Result<Value, Fault> {
        match (self, other) {
            (Value::Scalar(a), Value::Scalar(b)) => f(a, b).map(Value::Scalar),
            (Value::Vector(a), Value::Vector(b)) if a.len() == b.len() => a
                .into_iter()
                .zip(b)
                .map(|(a, b)| f(a, b))
                .collect::<Result<_, _>>()
                .map(Value::Vector),
            _ => Err(Fault::IllTyped {
                invariant: "operand shapes differ",
            }),
        }
    }
}

/// A kernel parameter's storage: a typed, bounds-checked array of scalars.
#[derive(Clone, Debug, PartialEq)]
pub struct Buffer {
    elem: Ty,
    data: Vec<Scalar>,
    /// How many times a run read each element of `data`.
    reads: Vec<std::cell::Cell<u32>>,
}

impl Buffer {
    fn count_reads(&self, range: std::ops::Range<usize>) {
        for reads in &self.reads[range] {
            reads.set(reads.get().saturating_add(1));
        }
    }
}

// --- errors -------------------------------------------------------------------------------------

/// Why one lane could not continue.
#[derive(Clone, PartialEq, Debug, thiserror::Error)]
pub enum Fault {
    #[error("{what} index {index} is out of bounds for length {len}")]
    /// A buffer, private array or LDS access past the end.
    OutOfBounds {
        /// Which storage was indexed.
        what: &'static str,
        /// The index used.
        index: usize,
        /// The storage's length.
        len: usize,
    },
    /// A [`Rvalue::VectorLoad`] whose element index is not a multiple of the alignment it claims: the emitter's
    /// alignment proof is wrong.
    #[error(
        "vector load at element {index} ({elem_bytes}-byte lanes) breaks its claimed {align_bytes}-byte alignment"
    )]
    MisalignedVectorLoad {
        /// The element index of the first lane.
        index: usize,
        /// The bytes of one lane.
        elem_bytes: u32,
        /// The alignment the load claims.
        align_bytes: u32,
    },
    /// A [`Statement::AsyncCopyGlobalToLds`] whose source or destination byte offset is not aligned to `copy_bytes`.
    #[error(
        "async copy {what} index {index} ({elem_bytes}-byte elements) is not {copy_bytes}-byte aligned"
    )]
    MisalignedAsyncCopy {
        /// Which storage was misaligned.
        what: &'static str,
        /// The starting element index.
        index: usize,
        /// The element width in bytes.
        elem_bytes: u32,
        /// The async copy width in bytes.
        copy_bytes: u8,
    },
    #[error("{what} element {index} is read before it is written")]
    /// An element was read before any write to it.
    Uninitialized {
        /// Which storage was read.
        what: &'static str,
        /// The element's index.
        index: usize,
    },
    /// An integer division or remainder by zero.
    #[error("integer division by zero")]
    DivideByZero,
    #[error("shift amount {amount} is outside 0..{bits}")]
    /// A shift amount at or past the operand's bit width.
    ShiftOutOfRange {
        /// The shift amount.
        amount: i128,
        /// The operand's bit width.
        bits: u32,
    },
    #[error("cannot reinterpret {from:?} as {to:?}")]
    /// A bitcast between types of different widths or classes.
    InvalidBitcast {
        /// The operand's type.
        from: Ty,
        /// The requested type.
        to: Ty,
    },
    #[error("{statement}: the reference interpreter does not model it")]
    /// An operation the interpreter does not model, by name.
    Unsupported {
        /// The statement the interpreter does not model.
        statement: &'static str,
    },
    /// A soundness backstop, not a live path: [`Body::verify`]'s static divergence analysis (card 618, a
    /// must-reach post-dominator check, hardened by its review) rejects every body that could produce
    /// this before [`run`] ever executes a lane, so this only fires if that analysis is ever wrong. Kept
    /// as a second, independent check on the interpreter's own lockstep model, the same way a type
    /// checker's callers still get a runtime panic on a real mismatch.
    #[error("a lane returned while another waits at a barrier: the body would deadlock")]
    BarrierDeadlock,
    /// See [`Fault::BarrierDeadlock`]: reachable only if [`Body::verify`]'s static check is unsound.
    #[error("lanes parked at different barriers in one round: bb{}, bb{}", .0, .1)]
    DivergentBarrier(u32, u32),
    /// The lanes executed more basic blocks than the step limit allows.
    #[error("more than {STEP_LIMIT} basic blocks executed: the body does not terminate")]
    StepLimit,
    #[error("ill-typed operation that the verifier accepts: {invariant}")]
    /// An operation whose operand types the verifier accepted but the interpreter cannot evaluate.
    IllTyped {
        /// The invariant the body broke.
        invariant: &'static str,
    },
    #[error("narrowing {value:?} to {to:?} would round it: it is not a value of {to:?}")]
    /// An [`Rvalue::Narrow`] of an f32 that is not a value of the narrow type.
    InexactNarrow {
        /// The narrow type.
        to: Ty,
        /// The f32 operand.
        value: f32,
    },
    /// The lanes of one aligned run of [`COLLECTIVE_LANES`] `LocalX` did not take part in one collective op
    /// together. Like [`Fault::DivergentBarrier`], [`Body::verify`]'s divergence analysis rejects the bodies
    /// whose lanes can split, so those fire only if that analysis is unsound; a shuffle partner outside the
    /// workgroup, a workgroup too small for a collective and lanes naming different fragment tiles are found
    /// here alone.
    #[error(
        "lanes of one subgroup run did not take part in one collective op together: {invariant}"
    )]
    DivergentCollective {
        /// The invariant the lanes broke.
        invariant: &'static str,
    },
    #[error("kernel trap: a failed Assert or a reached Unreachable terminator ran (code {0})")]
    /// A lane reached a [`Terminator::Trap`] with this code.
    Trap(u32),
}

/// Why [`run`] did not complete.
#[derive(Clone, PartialEq, Debug, thiserror::Error)]
pub enum InterpError {
    /// The body failed [`Body::verify`].
    #[error(transparent)]
    Invalid(#[from] VerifyError),
    #[error("the body has {params} buffer params, {buffers} buffers were given")]
    /// The launch gave a different number of buffers than the body has buffer parameters.
    BufferCount {
        /// Buffer parameters the body declares.
        params: usize,
        /// Buffers the launch gave.
        buffers: usize,
    },
    #[error("buffer for param _{param} holds {found:?}, the body declares {expected:?}")]
    /// A buffer's element type differs from its parameter's.
    BufferType {
        /// The parameter's position.
        param: usize,
        /// The element type the body declares.
        expected: Ty,
        /// The element type of the buffer given.
        found: Ty,
    },
    #[error("workgroup {workgroup:?} lane {lane} at {site}: {fault}")]
    /// A lane faulted.
    Fault {
        /// The workgroup the lane belongs to.
        workgroup: [u32; 3],
        /// The lane's index within its workgroup.
        lane: u32,
        /// Where in the body the lane faulted.
        site: Site,
        /// What went wrong.
        fault: Fault,
    },
}

// --- launch -------------------------------------------------------------------------------------

/// Run `body` over a grid of `workgroups` (x, y, z). `buffers[i]` is param `_{i+1}`; stores land in place.
pub fn run(body: &Body, workgroups: [u32; 3], buffers: &mut [Buffer]) -> Result<(), InterpError> {
    run_inner(body, workgroups, buffers, None)
}

/// Like [`run`], additionally interpreting target-layout [`Statement::WmmaElemRead`] statements using
/// `lane_map` so CPU-only tests can verify declared-layout matrix-fragment bodies end-to-end.
pub fn run_with_lane_map(
    body: &Body,
    workgroups: [u32; 3],
    buffers: &mut [Buffer],
    lane_map: LaneMap,
) -> Result<(), InterpError> {
    run_inner(body, workgroups, buffers, Some(lane_map))
}

fn run_inner(
    body: &Body,
    workgroups: [u32; 3],
    buffers: &mut [Buffer],
    lane_map: Option<LaneMap>,
) -> Result<(), InterpError> {
    body.verify()?;
    check_buffers(body, buffers)?;
    let mut steps = 0u64;
    for gz in 0..workgroups[2] {
        for gy in 0..workgroups[1] {
            for gx in 0..workgroups[0] {
                let group = [gx, gy, gz];
                let mut wg = Workgroup {
                    body,
                    buffers: &mut *buffers,
                    lds: body
                        .workgroup_locals
                        .iter()
                        .map(|decl| vec![None; decl.len as usize])
                        .collect(),
                    group,
                    steps: &mut steps,
                    lane_map,
                };
                wg.run().map_err(|(lane, site, fault)| InterpError::Fault {
                    workgroup: group,
                    lane,
                    site,
                    fault,
                })?;
            }
        }
    }
    Ok(())
}

fn check_buffers(body: &Body, buffers: &[Buffer]) -> Result<(), InterpError> {
    if buffers.len() != body.param_count as usize {
        return Err(InterpError::BufferCount {
            params: body.param_count as usize,
            buffers: buffers.len(),
        });
    }
    for (buffer, param) in buffers.iter().zip(body.params()) {
        let expected = match body.local_ty(param) {
            Ty::Ref { pointee, .. } => match &**pointee {
                Ty::Slice(elem) => (**elem).clone(),
                _ => unreachable!("verify accepts only slice params"),
            },
            _ => unreachable!("verify accepts only buffer params"),
        };
        if buffer.elem != expected {
            return Err(InterpError::BufferType {
                param: param.index as usize,
                expected,
                found: buffer.elem.clone(),
            });
        }
    }
    Ok(())
}

// --- execution ----------------------------------------------------------------------------------

/// One lane's registers and position.
struct Lane {
    block: usize,
    /// The next statement of `block` to run: nonzero only while the lane waits at a shuffle.
    statement: usize,
    /// Indexed by local; `None` until assigned.
    locals: Vec<Option<Value>>,
    /// Private arrays, indexed by local; elements are `None` until stored.
    arrays: Vec<Option<Vec<Option<Scalar>>>>,
    local_id: [u32; 3],
}

/// Where a lane stopped.
enum Stop {
    /// Waiting at a barrier whose successor is this block.
    Barrier(usize),
    /// Waiting at the collective statement `lane.statement` of `lane.block`.
    Collective(Pending),
    Return,
}

/// What a lane parked at a collective statement brings to it.
#[derive(Clone, Copy)]
enum Pending {
    /// A shuffle: the lane contributes `value` and exchanges with the lane `LocalX ^ mask`.
    Shuffle { value: Scalar, mask: u32 },
    /// A subgroup-held fragment op, which reads the lane's own registers when the collective runs it.
    Fragment,
}

/// What a lane of a workgroup is doing between two rounds.
enum LaneState {
    Running,
    Barrier(usize),
    Collective(Pending),
    Returned,
}

/// The storage a place addresses.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Cell {
    Local(usize),
    Private { local: usize, index: usize },
    Buffer { param: usize, index: usize },
}

type Located<T> = Result<T, (Site, Fault)>;

/// The site of the statement `lane` is parked at.
fn statement_site(lane: &Lane) -> Site {
    Site::Statement {
        block: crate::BlockId {
            index: lane.block as u32,
        },
        index: lane.statement,
    }
}

/// The fault of a collective op lane `id` cannot take part in, at the statement it is parked at.
fn divergent(id: usize, lane: &Lane, why: &'static str) -> (u32, Site, Fault) {
    (
        id as u32,
        statement_site(lane),
        Fault::DivergentCollective { invariant: why },
    )
}

struct Workgroup<'a> {
    body: &'a Body,
    buffers: &'a mut [Buffer],
    lds: Vec<Vec<Option<Scalar>>>,
    group: [u32; 3],
    steps: &'a mut u64,
    lane_map: Option<LaneMap>,
}

impl Workgroup<'_> {
    fn lane_count(&self) -> u32 {
        self.body.workgroup_size.iter().product()
    }

    fn new_lane(&self, id: u32) -> Lane {
        let [wx, wy, _] = self.body.workgroup_size;
        Lane {
            block: 0,
            statement: 0,
            locals: vec![None; self.body.locals.len()],
            arrays: self
                .body
                .locals
                .iter()
                .map(|decl| match &decl.ty {
                    Ty::Array { len, .. } => Some(vec![None; *len as usize]),
                    _ => None,
                })
                .collect(),
            local_id: [id % wx, (id / wx) % wy, id / (wx * wy)],
        }
    }

    /// Run every lane to completion, in lockstep between collective ops and barriers.
    fn run(&mut self) -> Result<(), (u32, Site, Fault)> {
        let count = self.lane_count();
        let mut lanes: Vec<Lane> = (0..count).map(|id| self.new_lane(id)).collect();
        let mut states: Vec<LaneState> = (0..count).map(|_| LaneState::Running).collect();
        loop {
            for (id, lane) in lanes.iter_mut().enumerate() {
                if !matches!(states[id], LaneState::Running) {
                    continue;
                }
                states[id] = match self
                    .step_lane(lane)
                    .map_err(|(site, f)| (id as u32, site, f))?
                {
                    Stop::Barrier(target) => LaneState::Barrier(target),
                    Stop::Collective(pending) => LaneState::Collective(pending),
                    Stop::Return => LaneState::Returned,
                };
            }
            if states.iter().any(|s| matches!(s, LaneState::Collective(_))) {
                self.exchange(&mut lanes, &mut states)?;
                continue;
            }
            let mut targets = states.iter().filter_map(|s| match s {
                LaneState::Barrier(target) => Some(*target),
                _ => None,
            });
            let Some(first) = targets.next() else {
                return Ok(());
            };
            // The barrier a waiting lane sits at: the block it has not left yet.
            let barrier_site = |lane: usize| {
                let block = crate::BlockId {
                    index: lanes[lane].block as u32,
                };
                Site::Terminator { block }
            };
            let waiting_at =
                |wanted: &dyn Fn(&LaneState) -> bool| states.iter().position(wanted).unwrap_or(0);
            // A lane that already returned can never reach this barrier.
            if states.iter().any(|s| matches!(s, LaneState::Returned)) {
                let waiting = waiting_at(&|s| matches!(s, LaneState::Barrier(_)));
                return Err((
                    waiting as u32,
                    barrier_site(waiting),
                    Fault::BarrierDeadlock,
                ));
            }
            if let Some(other) = targets.find(|&t| t != first) {
                let waiting = waiting_at(&|s| matches!(s, LaneState::Barrier(t) if *t == other));
                return Err((
                    waiting as u32,
                    barrier_site(waiting),
                    Fault::DivergentBarrier(first as u32, other as u32),
                ));
            }
            for (lane, state) in lanes.iter_mut().zip(&mut states) {
                if let LaneState::Barrier(target) = *state {
                    lane.block = target;
                    lane.statement = 0;
                    *state = LaneState::Running;
                }
            }
        }
    }

    /// Run every collective op some lane waits at: each aligned run of [`COLLECTIVE_LANES`] `LocalX` (within one
    /// `LocalY`/`LocalZ` row) that has a lane at one must have all of its lanes at that same statement. A
    /// shuffle then gives each lane the value its `LocalX ^ mask` partner contributed, a fragment op runs on the
    /// tile the lanes name together, and each lane runs on.
    fn exchange(
        &mut self,
        lanes: &mut [Lane],
        states: &mut [LaneState],
    ) -> Result<(), (u32, Site, Fault)> {
        let [wx, ..] = self.body.workgroup_size;
        let run_of = |id: usize, width: usize| (id / wx as usize, (id % wx as usize) / width);
        let mut resolved = vec![false; states.len()];
        for first in 0..states.len() {
            if resolved[first] {
                continue;
            }
            let LaneState::Collective(pending) = states[first] else {
                continue;
            };
            let stmt_here =
                &self.body.blocks[lanes[first].block].statements[lanes[first].statement];
            let width = match pending {
                Pending::Shuffle { .. } => COLLECTIVE_LANES as usize,
                Pending::Fragment => match stmt_here {
                    Statement::WmmaPackS8 { layout, .. } => layout.subgroup_lanes() as usize,
                    _ => self
                        .lane_map
                        .map_or(COLLECTIVE_LANES, LaneMap::subgroup_lanes)
                        as usize,
                },
            };
            let at = |lane: &Lane| (lane.block, lane.statement);
            let run: Vec<usize> = (0..states.len())
                .filter(|&id| run_of(id, width) == run_of(first, width))
                .collect();
            for &id in &run {
                let why = match states[id] {
                    LaneState::Collective(_) if at(&lanes[id]) == at(&lanes[first]) => continue,
                    LaneState::Collective(_) => "the lanes wait at different collective ops",
                    LaneState::Barrier(_) => "a lane waits at a barrier",
                    LaneState::Returned => "a lane has returned",
                    LaneState::Running => unreachable!("every running lane has stopped"),
                };
                return Err(divergent(id, &lanes[id], why));
            }
            // One statement, so one kind of op, and for a shuffle one mask.
            match pending {
                Pending::Shuffle { mask, .. } => self.shuffle_run(lanes, states, &run, mask)?,
                Pending::Fragment => self.fragment_run(lanes, &run)?,
            }
            for &id in &run {
                lanes[id].statement += 1;
                states[id] = LaneState::Running;
                resolved[id] = true;
            }
        }
        Ok(())
    }

    /// The shuffle `run`'s lanes wait at: each takes the value its `LocalX ^ mask` partner contributed.
    fn shuffle_run(
        &mut self,
        lanes: &mut [Lane],
        states: &[LaneState],
        run: &[usize],
        mask: u32,
    ) -> Result<(), (u32, Site, Fault)> {
        let [wx, ..] = self.body.workgroup_size;
        let own = |id: usize| (id % wx as usize) % COLLECTIVE_LANES as usize;
        let mut contributed = vec![None; COLLECTIVE_LANES as usize];
        for &id in run {
            if let LaneState::Collective(Pending::Shuffle { value, .. }) = states[id] {
                contributed[own(id)] = Some(value);
            }
        }
        for &id in run {
            let received = contributed
                .get(own(id) ^ mask as usize)
                .copied()
                .flatten()
                .ok_or_else(|| {
                    divergent(id, &lanes[id], "the partner lane is outside the workgroup")
                })?;
            let block = &self.body.blocks[lanes[id].block];
            let Statement::Assign(place, _) = &block.statements[lanes[id].statement] else {
                unreachable!("a lane parks at a shuffle only on a shuffle assignment");
            };
            let here = statement_site(&lanes[id]);
            let lane = &mut lanes[id];
            self.cell(lane, place)
                .and_then(|cell| self.store(lane, &cell, Value::Scalar(received)))
                .map_err(|f| (id as u32, here, f))?;
        }
        Ok(())
    }

    /// The subgroup-held fragment op `run`'s lanes wait at. Every lane of the collective takes part, and a load
    /// or a store names one tile. Each lane holds the same tile of every fragment, so each runs the op on its
    /// own copy; a load reads its tile once, for the whole collective, and the stores of one tile write one
    /// value.
    fn fragment_run(
        &mut self,
        lanes: &mut [Lane],
        run: &[usize],
    ) -> Result<(), (u32, Site, Fault)> {
        let first = run[0];
        let body = self.body;
        let statement = &body.blocks[lanes[first].block].statements[lanes[first].statement];
        let expected_lanes = match statement {
            Statement::WmmaPackS8 { layout, .. } => layout.subgroup_lanes() as usize,
            _ => self
                .lane_map
                .map_or(COLLECTIVE_LANES, LaneMap::subgroup_lanes) as usize,
        };
        if run.len() != expected_lanes {
            return Err(divergent(
                first,
                &lanes[first],
                "the workgroup does not hold the whole collective",
            ));
        }
        if let Statement::WmmaLoad { tile, .. } | Statement::WmmaStore { tile, .. } = statement {
            let mut named = None;
            for &id in run {
                let here = statement_site(&lanes[id]);
                let start = self
                    .tile_start(&lanes[id], tile)
                    .map_err(|f| (id as u32, here, f))?;
                if *named.get_or_insert(start) != start {
                    return Err(divergent(id, &lanes[id], "the lanes name different tiles"));
                }
            }
        }
        if let Statement::WmmaLoadLds { array, base, .. }
        | Statement::WmmaStoreLds { array, base, .. } = statement
        {
            let mut named = None;
            for &id in run {
                let here = statement_site(&lanes[id]);
                let start = self
                    .index_operand(&lanes[id], base)
                    .map_err(|f| (id as u32, here, f))?;
                if *named.get_or_insert((*array, start)) != (*array, start) {
                    return Err(divergent(id, &lanes[id], "the lanes name different tiles"));
                }
            }
        }
        if let Statement::WmmaLoad { dst, .. } | Statement::WmmaLoadLds { dst, .. } = statement {
            // One load fills the whole fragment, so the memory sees each element read once.
            let here = statement_site(&lanes[first]);
            self.statement(&mut lanes[first], statement)
                .map_err(|f| (first as u32, here, f))?;
            let loaded = lanes[first].locals[dst.index as usize].clone();
            for &id in &run[1..] {
                lanes[id].locals[dst.index as usize] = loaded.clone();
            }
            return Ok(());
        }
        if let Statement::WmmaStoreLds { .. } = statement {
            let here = statement_site(&lanes[first]);
            return self
                .statement(&mut lanes[first], statement)
                .map_err(|f| (first as u32, here, f));
        }
        if let Statement::WmmaPackS8 {
            which,
            layout,
            words,
            dst,
        } = statement
        {
            self.wmma_pack_s8(lanes, run, *which, *layout, words, *dst)?;
            return Ok(());
        }
        for &id in run {
            let here = statement_site(&lanes[id]);
            self.statement(&mut lanes[id], statement)
                .map_err(|f| (id as u32, here, f))?;
        }
        Ok(())
    }

    /// Execute one lane until it parks at a barrier or a collective op, or returns.
    fn step_lane(&mut self, lane: &mut Lane) -> Located<Stop> {
        let body = self.body;
        loop {
            let block_id = crate::BlockId {
                index: lane.block as u32,
            };
            *self.steps += 1;
            if *self.steps > STEP_LIMIT {
                return Err((Site::Terminator { block: block_id }, Fault::StepLimit));
            }
            let block = &body.blocks[lane.block];
            for (index, statement) in block.statements.iter().enumerate().skip(lane.statement) {
                let site = Site::Statement {
                    block: block_id,
                    index,
                };
                if is_collective_op(statement) {
                    let pending = match statement {
                        Statement::Assign(_, Rvalue::SubgroupShuffleXor { value, mask }) => {
                            Pending::Shuffle {
                                value: self.scalar_operand(lane, value).map_err(|f| (site, f))?,
                                mask: *mask,
                            }
                        }
                        _ => Pending::Fragment,
                    };
                    lane.statement = index;
                    return Ok(Stop::Collective(pending));
                }
                self.statement(lane, statement)
                    .map_err(|fault| (site, fault))?;
            }
            let flow = self
                .terminator(lane, &block.terminator)
                .map_err(|fault| (Site::Terminator { block: block_id }, fault))?;
            if let Some(stop) = flow {
                return Ok(stop);
            }
            lane.statement = 0;
        }
    }

    // --- places -----------------------------------------------------------------------------

    fn cell(&self, lane: &Lane, place: &Place) -> Result<Cell, Fault> {
        let index_of = |local: Local| -> Result<usize, Fault> {
            match &lane.locals[local.index as usize] {
                Some(Value::Scalar(s)) => s.index(),
                Some(Value::Vector(_) | Value::Fragment(_)) => Err(Fault::IllTyped {
                    invariant: "an index must be a scalar",
                }),
                None => Err(Fault::Uninitialized {
                    what: "index local",
                    index: local.index as usize,
                }),
            }
        };
        match place.projection.as_slice() {
            [] => Ok(Cell::Local(place.local.index as usize)),
            [ProjectionElem::Index(i)] => Ok(Cell::Private {
                local: place.local.index as usize,
                index: index_of(*i)?,
            }),
            [ProjectionElem::Deref, ProjectionElem::Index(i)] => Ok(Cell::Buffer {
                param: place.local.index as usize - 1,
                index: index_of(*i)?,
            }),
            _ => Err(Fault::IllTyped {
                invariant: "a place is [], [Index] or [Deref, Index]",
            }),
        }
    }

    fn load(&self, lane: &Lane, cell: &Cell) -> Result<Value, Fault> {
        match *cell {
            Cell::Local(local) => lane.locals[local].clone().ok_or(Fault::Uninitialized {
                what: "local",
                index: local,
            }),
            Cell::Private { local, index } => {
                let array = lane.arrays[local].as_ref().ok_or(Fault::IllTyped {
                    invariant: "indexing a local that is not an array",
                })?;
                element(array, "private array", index).map(Value::Scalar)
            }
            Cell::Buffer { param, index } => {
                let buffer = &self.buffers[param];
                let value = buffer.data.get(index).copied().map(Value::Scalar).ok_or(
                    Fault::OutOfBounds {
                        what: "buffer",
                        index,
                        len: buffer.data.len(),
                    },
                )?;
                buffer.count_reads(index..index + 1);
                Ok(value)
            }
        }
    }

    fn store(&mut self, lane: &mut Lane, cell: &Cell, value: Value) -> Result<(), Fault> {
        match *cell {
            Cell::Local(local) => {
                lane.locals[local] = Some(value);
                Ok(())
            }
            Cell::Private { local, index } => {
                let array = lane.arrays[local].as_mut().ok_or(Fault::IllTyped {
                    invariant: "indexing a local that is not an array",
                })?;
                put(array, "private array", index, value.scalar()?)
            }
            Cell::Buffer { param, index } => {
                let data = &mut self.buffers[param].data;
                let len = data.len();
                *data.get_mut(index).ok_or(Fault::OutOfBounds {
                    what: "buffer",
                    index,
                    len,
                })? = value.scalar()?;
                Ok(())
            }
        }
    }

    fn operand(&self, lane: &Lane, operand: &Operand) -> Result<Value, Fault> {
        match operand {
            Operand::Const(c) => Ok(Value::Scalar(Scalar::constant(c))),
            Operand::Copy(place) | Operand::Move(place) => {
                self.load(lane, &self.cell(lane, place)?)
            }
        }
    }

    fn scalar_operand(&self, lane: &Lane, operand: &Operand) -> Result<Scalar, Fault> {
        self.operand(lane, operand)?.scalar()
    }

    fn index_operand(&self, lane: &Lane, operand: &Operand) -> Result<usize, Fault> {
        self.scalar_operand(lane, operand)?.index()
    }

    fn async_copy_global_to_lds(
        &mut self,
        lane: &Lane,
        dst_array: u8,
        dst_idx: &Operand,
        src: &Place,
        bytes: u8,
        predicate: Option<&Operand>,
    ) -> Result<(), Fault> {
        let copy_bytes = usize::from(bytes);
        let dst_index = self.index_operand(lane, dst_idx)?;
        let active = match predicate {
            Some(pred) => match self.scalar_operand(lane, pred)? {
                Scalar::Bool(v) => v,
                _ => {
                    return Err(Fault::IllTyped {
                        invariant: "an async copy predicate is a bool",
                    });
                }
            },
            None => true,
        };
        let dst_elem = self.body.workgroup_locals[dst_array as usize]
            .elem_ty
            .clone();
        let dst_elem_bytes = dst_elem.buffer_element_bytes().ok_or(Fault::IllTyped {
            invariant: "async copy destination element has a static byte width",
        })? as usize;
        if !(dst_index.saturating_mul(dst_elem_bytes)).is_multiple_of(copy_bytes) {
            return Err(Fault::MisalignedAsyncCopy {
                what: "workgroup array",
                index: dst_index,
                elem_bytes: dst_elem_bytes as u32,
                copy_bytes: bytes,
            });
        }
        let dst_elems = copy_bytes / dst_elem_bytes;
        let lds_len = self.lds[dst_array as usize].len();
        if dst_index
            .checked_add(dst_elems)
            .is_none_or(|end| end > lds_len)
        {
            return Err(Fault::OutOfBounds {
                what: "workgroup array",
                index: dst_index.saturating_add(dst_elems - 1),
                len: lds_len,
            });
        }
        // Check predicate BEFORE indexing `src`: a false-predicated OOB tail index zero-fills LDS without faulting.
        if !active {
            let zero = zero_scalar(&dst_elem)?;
            for i in 0..dst_elems {
                self.lds[dst_array as usize][dst_index + i] = Some(zero);
            }
            return Ok(());
        }
        let Cell::Buffer {
            param,
            index: src_index,
        } = self.cell(lane, src)?
        else {
            return Err(Fault::IllTyped {
                invariant: "async copy source must be a buffer element",
            });
        };
        let src_elem = self.buffers[param].elem.clone();
        let src_elem_bytes = src_elem.buffer_element_bytes().ok_or(Fault::IllTyped {
            invariant: "async copy source element has a static byte width",
        })? as usize;
        if !(src_index.saturating_mul(src_elem_bytes)).is_multiple_of(copy_bytes) {
            return Err(Fault::MisalignedAsyncCopy {
                what: "buffer",
                index: src_index,
                elem_bytes: src_elem_bytes as u32,
                copy_bytes: bytes,
            });
        }
        let src_elems = copy_bytes / src_elem_bytes;
        let range = lane_run(src_index, src_elems, self.buffers[param].data.len())?;
        self.buffers[param].count_reads(range);
        if dst_elem == src_elem {
            for i in 0..dst_elems {
                let value = self.buffers[param].data[src_index + i];
                self.lds[dst_array as usize][dst_index + i] = Some(value);
            }
            Ok(())
        } else if dst_elem == Ty::U32 && matches!(src_elem, Ty::F16 | Ty::BF16) {
            for i in 0..dst_elems {
                let lo = self.buffers[param].data[src_index + 2 * i];
                let hi = self.buffers[param].data[src_index + 2 * i + 1];
                let packed = pack_halves(lo, hi)?;
                self.lds[dst_array as usize][dst_index + i] = Some(packed);
            }
            Ok(())
        } else {
            Err(Fault::IllTyped {
                invariant: "incompatible async copy element types",
            })
        }
    }

    // --- statements -------------------------------------------------------------------------

    fn statement(&mut self, lane: &mut Lane, statement: &Statement) -> Result<(), Fault> {
        match statement {
            Statement::Assign(place, rvalue) => {
                let dest_ty = place
                    .projection
                    .is_empty()
                    .then(|| self.body.local_ty(place.local));
                let value = self.rvalue(lane, rvalue, dest_ty)?;
                let cell = self.cell(lane, place)?;
                self.store(lane, &cell, value)
            }
            Statement::StorageLive(_) | Statement::StorageDead(_) => Ok(()),
            // Lockstep execution is sequentially consistent: there is nothing to order, and no instruction
            // schedule to bound.
            Statement::Fence { .. }
            | Statement::SchedulingBoundary
            | Statement::AsyncCommitGroup
            | Statement::AsyncWaitGroup { .. } => Ok(()),
            Statement::AsyncCopyGlobalToLds {
                dst_array,
                dst_idx,
                src,
                bytes,
                predicate,
                ..
            } => self.async_copy_global_to_lds(
                lane,
                *dst_array,
                dst_idx,
                src,
                *bytes,
                predicate.as_ref(),
            ),
            Statement::WorkgroupLocalWrite { idx, value, array } => {
                let index = self.index_operand(lane, idx)?;
                let value = self.scalar_operand(lane, value)?;
                put(
                    &mut self.lds[*array as usize],
                    "workgroup array",
                    index,
                    value,
                )
            }
            Statement::VectorStore { place, value } => {
                let Value::Vector(lanes) = self.operand(lane, value)? else {
                    return Err(Fault::IllTyped {
                        invariant: "a vector store needs a vector",
                    });
                };
                let Cell::Buffer { param, index } = self.cell(lane, place)? else {
                    return Err(Fault::IllTyped {
                        invariant: "a vector store targets a buffer",
                    });
                };
                let data = &mut self.buffers[param].data;
                let range = vector_range(index, lanes.len(), data.len())?;
                let target = &mut data[range];
                target.copy_from_slice(&lanes);
                Ok(())
            }
            Statement::WmmaLoad {
                role,
                tile,
                stride,
                dst,
                ..
            } => self.wmma_load(lane, *role, tile, *stride, *dst),
            Statement::WmmaMma { a, b, c, dst, .. } => self.wmma_mma(lane, [*a, *b, *c], *dst),
            Statement::WmmaStore {
                tile, stride, src, ..
            } => self.wmma_store(lane, tile, *stride, *src),
            Statement::WmmaZero { dst, .. } => self.wmma_zero(lane, *dst),
            Statement::WmmaLoadLds {
                role,
                array,
                base,
                major,
                stride,
                dst,
                ..
            } => self.wmma_load_lds(
                lane,
                *role,
                fragment::LdsTile {
                    array: *array,
                    base,
                    major: *major,
                    stride: *stride,
                },
                *dst,
            ),
            Statement::WmmaStoreLds {
                array,
                base,
                major,
                stride,
                src,
                ..
            } => self.wmma_store_lds(
                lane,
                fragment::LdsTile {
                    array: *array,
                    base,
                    major: *major,
                    stride: *stride,
                },
                *src,
            ),
            Statement::WmmaPackS8 { .. } => Err(Fault::IllTyped {
                invariant: "WmmaPackS8 completes at its collective exchange",
            }),
            // These expose a fragment's layout, which is per target.
            Statement::WmmaElemRead { src, idx, dst } => match self.lane_map {
                Some(lane_map) => self.wmma_elem_read(lane, *src, *idx, *dst, lane_map),
                None => Err(Fault::Unsupported {
                    statement: "WmmaElemRead",
                }),
            },
            Statement::WmmaElemWrite { dst, idx, value } => match self.lane_map {
                Some(lane_map) => self.wmma_elem_write(lane, *dst, *idx, value, lane_map),
                None => Err(Fault::Unsupported {
                    statement: "WmmaElemWrite",
                }),
            },
        }
    }

    fn rvalue(
        &mut self,
        lane: &mut Lane,
        rvalue: &Rvalue,
        dest: Option<&Ty>,
    ) -> Result<Value, Fault> {
        let lanes_of = |dest: Option<&Ty>| match dest {
            Some(Ty::Vec { lanes, .. }) => Ok(*lanes as usize),
            _ => Err(Fault::IllTyped {
                invariant: "a vector rvalue assigns a Ty::Vec local",
            }),
        };
        match rvalue {
            Rvalue::Use(operand) => self.operand(lane, operand),
            Rvalue::BinaryOp(op, a, b) | Rvalue::BinaryOpNoContract(op, a, b) => {
                // The interpreter evaluates plain Rust f32/f64 arithmetic, which never auto-fuses into an
                // FMA (that needs an explicit `mul_add` call this crate never makes), so the no-contraction
                // marker needs no special handling here: both variants are already unfused.
                let (a, b) = (self.operand(lane, a)?, self.operand(lane, b)?);
                a.zip(b, |a, b| binary(*op, a, b))
            }
            Rvalue::UnaryOp(op, a) => self.operand(lane, a)?.map(|a| unary(*op, a)),
            Rvalue::MathUnary(op, a) => self.operand(lane, a)?.map(|a| math(*op, a)),
            Rvalue::Len(place) => {
                let buffer = &self.buffers[place.local.index as usize - 1];
                Ok(Value::Scalar(Scalar::Usize(buffer.data.len() as u64)))
            }
            Rvalue::Cast { to, operand } => {
                let a = self.scalar_operand(lane, operand)?;
                cast(to, a).map(Value::Scalar)
            }
            Rvalue::Narrow { to, operand } => {
                let Scalar::F32(value) = self.scalar_operand(lane, operand)? else {
                    return Err(Fault::IllTyped {
                        invariant: "a narrowing reads an f32",
                    });
                };
                narrow(to, value).map(Value::Scalar)
            }
            Rvalue::FromLowBits { to, operand } => {
                let Scalar::U32(word) = self.scalar_operand(lane, operand)? else {
                    return Err(Fault::IllTyped {
                        invariant: "a low-bits reinterpretation reads a u32",
                    });
                };
                from_low_bits(to, word).map(Value::Scalar)
            }
            Rvalue::PackHalves { low, high } => {
                let lo = self.scalar_operand(lane, low)?;
                let hi = self.scalar_operand(lane, high)?;
                pack_halves(lo, hi).map(Value::Scalar)
            }
            Rvalue::Bitcast { to, operand } => {
                let a = self.scalar_operand(lane, operand)?;
                bitcast(to, a).map(Value::Scalar)
            }
            Rvalue::MulAdd(a, b, c) => {
                let (Scalar::F32(a), Scalar::F32(b), Scalar::F32(c)) = (
                    self.scalar_operand(lane, a)?,
                    self.scalar_operand(lane, b)?,
                    self.scalar_operand(lane, c)?,
                ) else {
                    return Err(Fault::IllTyped {
                        invariant: "a multiply-add reads three f32 operands",
                    });
                };
                Ok(Value::Scalar(Scalar::F32(a.mul_add(b, c))))
            }
            Rvalue::Dot4I8Signed { a, b, acc } => {
                let (Scalar::U32(a), Scalar::U32(b), Scalar::I32(acc)) = (
                    self.scalar_operand(lane, a)?,
                    self.scalar_operand(lane, b)?,
                    self.scalar_operand(lane, acc)?,
                ) else {
                    return Err(Fault::IllTyped {
                        invariant: "dot4_i8_signed reads (u32, u32, i32)",
                    });
                };
                let mut sum = acc;
                for i in 0..4 {
                    let ab = ((a >> (i * 8)) & 0xff) as i8;
                    let bb = ((b >> (i * 8)) & 0xff) as i8;
                    sum = sum.wrapping_add(i32::from(ab) * i32::from(bb));
                }
                Ok(Value::Scalar(Scalar::I32(sum)))
            }
            Rvalue::Select {
                condition,
                if_true,
                if_false,
            } => {
                let Scalar::Bool(chosen) = self.scalar_operand(lane, condition)? else {
                    return Err(Fault::IllTyped {
                        invariant: "a select condition is a bool",
                    });
                };
                // Only the chosen branch is read: the other never reaches the result.
                let branch = if chosen { if_true } else { if_false };
                self.scalar_operand(lane, branch).map(Value::Scalar)
            }
            Rvalue::Fp8Encode { format, operand } => {
                let Scalar::F32(value) = self.scalar_operand(lane, operand)? else {
                    return Err(Fault::IllTyped {
                        invariant: "fp8 encode reads an f32",
                    });
                };
                let code = match format {
                    Fp8Format::E4M3Fn => f32_to_e4m3fn(value),
                };
                Ok(Value::Scalar(Scalar::U32(u32::from(code))))
            }
            Rvalue::WorkgroupLocalRead { idx, array } => {
                let index = self.index_operand(lane, idx)?;
                element(&self.lds[*array as usize], "workgroup array", index).map(Value::Scalar)
            }
            Rvalue::ConstantTableRead { idx, table } => {
                let index = self.index_operand(lane, idx)?;
                let words = &self.body.constant_tables[*table as usize].words;
                words
                    .get(index)
                    .map(|&word| Value::Scalar(Scalar::U32(word)))
                    .ok_or(Fault::OutOfBounds {
                        what: "constant table",
                        index,
                        len: words.len(),
                    })
            }
            Rvalue::WorkgroupLocalAtomic {
                idx,
                value,
                op,
                array,
            } => {
                let index = self.index_operand(lane, idx)?;
                let operand = self.scalar_operand(lane, value)?;
                let cell = &mut self.lds[*array as usize];
                let old = element(cell, "workgroup array", index)?;
                put(cell, "workgroup array", index, atomic(*op, old, operand)?)?;
                Ok(Value::Scalar(old))
            }
            Rvalue::GlobalAtomic { place, value, op } => {
                let operand = self.scalar_operand(lane, value)?;
                let cell = self.cell(lane, place)?;
                let old = self.load(lane, &cell)?.scalar()?;
                self.store(lane, &cell, Value::Scalar(atomic(*op, old, operand)?))?;
                Ok(Value::Scalar(old))
            }
            Rvalue::WorkgroupLocalCompareExchange {
                idx,
                expected,
                desired,
                array,
            } => {
                let index = self.index_operand(lane, idx)?;
                let expected = self.scalar_operand(lane, expected)?;
                let desired = self.scalar_operand(lane, desired)?;
                let cell = &mut self.lds[*array as usize];
                let old = element(cell, "workgroup array", index)?;
                if compare_exchange_matches(old, expected)? {
                    put(cell, "workgroup array", index, desired)?;
                }
                Ok(Value::Scalar(old))
            }
            Rvalue::GlobalCompareExchange {
                place,
                expected,
                desired,
            } => {
                let expected = self.scalar_operand(lane, expected)?;
                let desired = self.scalar_operand(lane, desired)?;
                let cell = self.cell(lane, place)?;
                let old = self.load(lane, &cell)?.scalar()?;
                if compare_exchange_matches(old, expected)? {
                    self.store(lane, &cell, Value::Scalar(desired))?;
                }
                Ok(Value::Scalar(old))
            }
            Rvalue::VectorLoad { place, align_bytes } => {
                let lanes = lanes_of(dest)?;
                let Some(Ty::Vec { elem, .. }) = dest else {
                    return Err(Fault::IllTyped {
                        invariant: "a vector rvalue assigns a Ty::Vec local",
                    });
                };
                let elem_bytes = elem.buffer_element_bytes().ok_or(Fault::IllTyped {
                    invariant: "a vector load lane is a buffer element",
                })?;
                let Cell::Buffer { param, index } = self.cell(lane, place)? else {
                    return Err(Fault::IllTyped {
                        invariant: "a vector load reads a buffer",
                    });
                };
                let buffer = &self.buffers[param];
                let range = lane_run(index, lanes, buffer.data.len())?;
                if !(index as u128 * u128::from(elem_bytes))
                    .is_multiple_of(u128::from(*align_bytes))
                {
                    return Err(Fault::MisalignedVectorLoad {
                        index,
                        elem_bytes,
                        align_bytes: *align_bytes,
                    });
                }
                buffer.count_reads(range.clone());
                Ok(Value::Vector(buffer.data[range].to_vec()))
            }
            Rvalue::VectorSplat(operand) => {
                let lanes = lanes_of(dest)?;
                let value = self.scalar_operand(lane, operand)?;
                Ok(Value::Vector(vec![value; lanes]))
            }
            // `step_lane` parks a lane at the shuffle statement and `exchange` completes it, so no rvalue
            // evaluation reaches here.
            Rvalue::SubgroupShuffleXor { .. } => Err(Fault::IllTyped {
                invariant: "a subgroup shuffle completes at its exchange, not as an expression",
            }),
            Rvalue::VectorExtract { vector, lane: at } => {
                let Value::Vector(lanes) = self.operand(lane, vector)? else {
                    return Err(Fault::IllTyped {
                        invariant: "a vector extract reads a vector",
                    });
                };
                lanes
                    .get(*at as usize)
                    .copied()
                    .map(Value::Scalar)
                    .ok_or(Fault::IllTyped {
                        invariant: "a vector extract lane past the vector",
                    })
            }
        }
    }

    // --- terminators ------------------------------------------------------------------------

    /// Advance the lane; `Some` when it stops (a barrier or a return).
    fn terminator(
        &mut self,
        lane: &mut Lane,
        terminator: &Terminator,
    ) -> Result<Option<Stop>, Fault> {
        match terminator {
            Terminator::Goto { target } => lane.block = target.index as usize,
            Terminator::SwitchInt { discr, targets } => {
                let key = switch_key(self.scalar_operand(lane, discr)?)?;
                lane.block = targets
                    .branches
                    .iter()
                    .find(|(value, _)| *value == key)
                    .map_or(targets.otherwise, |(_, target)| *target)
                    .index as usize;
            }
            Terminator::ThreadIndexCall {
                destination,
                dim,
                target,
            } => {
                let id = self.thread_index(lane, *dim);
                let cell = self.cell(lane, destination)?;
                self.store(lane, &cell, Value::Scalar(Scalar::Usize(id)))?;
                lane.block = target.index as usize;
            }
            Terminator::Barrier { target } => {
                return Ok(Some(Stop::Barrier(target.index as usize)));
            }
            Terminator::Return => return Ok(Some(Stop::Return)),
            Terminator::Trap { code } => return Err(Fault::Trap(*code)),
        }
        Ok(None)
    }

    fn thread_index(&self, lane: &Lane, axis: IndexAxis) -> u64 {
        let size = self.body.workgroup_size;
        let global =
            |d: usize| u64::from(self.group[d]) * u64::from(size[d]) + u64::from(lane.local_id[d]);
        match axis {
            IndexAxis::X => global(0),
            IndexAxis::Y => global(1),
            IndexAxis::Z => global(2),
            IndexAxis::LocalX => u64::from(lane.local_id[0]),
            IndexAxis::LocalY => u64::from(lane.local_id[1]),
            IndexAxis::LocalZ => u64::from(lane.local_id[2]),
            IndexAxis::GroupX => u64::from(self.group[0]),
            IndexAxis::GroupY => u64::from(self.group[1]),
            IndexAxis::GroupZ => u64::from(self.group[2]),
        }
    }
}

/// The element range of `lanes` elements starting at element `index` in a buffer of `len` elements.
fn lane_run(index: usize, lanes: usize, len: usize) -> Result<std::ops::Range<usize>, Fault> {
    match index.checked_add(lanes) {
        Some(end) if end <= len => Ok(index..end),
        _ => Err(Fault::OutOfBounds {
            what: "buffer",
            index: index.saturating_add(lanes - 1),
            len,
        }),
    }
}

/// The element range of vector group `index` (`lanes` elements each) in a buffer of `len` elements.
fn vector_range(index: usize, lanes: usize, len: usize) -> Result<std::ops::Range<usize>, Fault> {
    let start = index.checked_mul(lanes);
    match start.and_then(|start| Some(start..start.checked_add(lanes)?)) {
        Some(range) if range.end <= len => Ok(range),
        _ => Err(Fault::OutOfBounds {
            what: "buffer",
            index: index.saturating_mul(lanes).saturating_add(lanes - 1),
            len,
        }),
    }
}

fn element(array: &[Option<Scalar>], what: &'static str, index: usize) -> Result<Scalar, Fault> {
    match array.get(index) {
        Some(Some(value)) => Ok(*value),
        Some(None) => Err(Fault::Uninitialized { what, index }),
        None => Err(Fault::OutOfBounds {
            what,
            index,
            len: array.len(),
        }),
    }
}

fn put(
    array: &mut [Option<Scalar>],
    what: &'static str,
    index: usize,
    value: Scalar,
) -> Result<(), Fault> {
    let len = array.len();
    *array
        .get_mut(index)
        .ok_or(Fault::OutOfBounds { what, index, len })? = Some(value);
    Ok(())
}

/// The value a `SwitchInt` compares: the operand's bit pattern at its own width, as MIR spells it.
fn switch_key(discr: Scalar) -> Result<u128, Fault> {
    match discr {
        Scalar::Bool(v) => Ok(u128::from(v)),
        Scalar::Usize(v) => Ok(u128::from(v)),
        Scalar::U32(v) => Ok(u128::from(v)),
        Scalar::I32(v) => Ok(u128::from(v as u32)),
        _ => Err(Fault::IllTyped {
            invariant: "a switch discriminant is a bool or an integer",
        }),
    }
}

// --- scalar operations --------------------------------------------------------------------------

macro_rules! int_binary {
    ($variant:ident, $op:expr, $x:expr, $y:expr) => {{
        let (x, y) = ($x, $y);
        Ok(match $op {
            BinOp::Add => Scalar::$variant(x.wrapping_add(y)),
            BinOp::Sub => Scalar::$variant(x.wrapping_sub(y)),
            BinOp::Mul => Scalar::$variant(x.wrapping_mul(y)),
            BinOp::Div if y == 0 => return Err(Fault::DivideByZero),
            BinOp::Div => Scalar::$variant(x.wrapping_div(y)),
            BinOp::Rem if y == 0 => return Err(Fault::DivideByZero),
            BinOp::Rem => Scalar::$variant(x.wrapping_rem(y)),
            BinOp::BitAnd => Scalar::$variant(x & y),
            BinOp::BitOr => Scalar::$variant(x | y),
            BinOp::BitXor => Scalar::$variant(x ^ y),
            BinOp::Min => Scalar::$variant(x.min(y)),
            BinOp::Max => Scalar::$variant(x.max(y)),
            BinOp::Lt => Scalar::Bool(x < y),
            BinOp::Le => Scalar::Bool(x <= y),
            BinOp::Gt => Scalar::Bool(x > y),
            BinOp::Ge => Scalar::Bool(x >= y),
            BinOp::Eq => Scalar::Bool(x == y),
            BinOp::Ne => Scalar::Bool(x != y),
            BinOp::Shl | BinOp::Shr => {
                unreachable!("shifts are handled before the same-type dispatch")
            }
        })
    }};
}

macro_rules! float_binary {
    ($op:expr, $x:expr, $y:expr, $make:expr) => {{
        let (x, y) = ($x, $y);
        Ok(match $op {
            BinOp::Add => $make(x + y),
            BinOp::Sub => $make(x - y),
            BinOp::Mul => $make(x * y),
            BinOp::Div => $make(x / y),
            BinOp::Rem => $make(x % y),
            BinOp::Min => $make(x.min(y)),
            BinOp::Max => $make(x.max(y)),
            BinOp::Lt => Scalar::Bool(x < y),
            BinOp::Le => Scalar::Bool(x <= y),
            BinOp::Gt => Scalar::Bool(x > y),
            BinOp::Ge => Scalar::Bool(x >= y),
            BinOp::Eq => Scalar::Bool(x == y),
            BinOp::Ne => Scalar::Bool(x != y),
            BinOp::BitAnd | BinOp::BitOr | BinOp::BitXor | BinOp::Shl | BinOp::Shr => {
                return Err(Fault::IllTyped {
                    invariant: "a bit operation on floats",
                });
            }
        })
    }};
}

fn binary(op: BinOp, a: Scalar, b: Scalar) -> Result<Scalar, Fault> {
    if matches!(op, BinOp::Shl | BinOp::Shr) {
        return shift(op, a, b);
    }
    match (a, b) {
        (Scalar::I32(x), Scalar::I32(y)) => int_binary!(I32, op, x, y),
        (Scalar::U32(x), Scalar::U32(y)) => int_binary!(U32, op, x, y),
        (Scalar::Usize(x), Scalar::Usize(y)) => int_binary!(Usize, op, x, y),
        (Scalar::F32(x), Scalar::F32(y)) => float_binary!(op, x, y, Scalar::F32),
        (Scalar::F64(x), Scalar::F64(y)) => float_binary!(op, x, y, Scalar::F64),
        (Scalar::F16(x), Scalar::F16(y)) => {
            float_binary!(op, x, y, |v| Scalar::F16(round_to_f16(v)))
        }
        (Scalar::BF16(x), Scalar::BF16(y)) => {
            float_binary!(op, x, y, |v| Scalar::BF16(round_to_bf16(v)))
        }
        (Scalar::Bool(x), Scalar::Bool(y)) => Ok(Scalar::Bool(match op {
            BinOp::BitAnd => x & y,
            BinOp::BitOr => x | y,
            BinOp::BitXor | BinOp::Ne => x ^ y,
            BinOp::Eq => x == y,
            _ => {
                return Err(Fault::IllTyped {
                    invariant: "arithmetic on bools",
                });
            }
        })),
        _ => Err(Fault::IllTyped {
            invariant: "binary operands have different types",
        }),
    }
}

fn shift(op: BinOp, value: Scalar, amount: Scalar) -> Result<Scalar, Fault> {
    let amount: i128 = match amount {
        Scalar::I32(v) => i128::from(v),
        Scalar::U32(v) => i128::from(v),
        Scalar::Usize(v) => i128::from(v),
        _ => {
            return Err(Fault::IllTyped {
                invariant: "a shift amount is an integer",
            });
        }
    };
    // The amount as a shift count for a value of `bits` bits.
    let count = |bits: u32| {
        u32::try_from(amount)
            .ok()
            .filter(|n| *n < bits)
            .ok_or(Fault::ShiftOutOfRange { amount, bits })
    };
    let left = op == BinOp::Shl;
    match value {
        Scalar::I32(v) => count(32).map(|n| Scalar::I32(if left { v << n } else { v >> n })),
        Scalar::U32(v) => count(32).map(|n| Scalar::U32(if left { v << n } else { v >> n })),
        Scalar::Usize(v) => count(64).map(|n| Scalar::Usize(if left { v << n } else { v >> n })),
        _ => Err(Fault::IllTyped {
            invariant: "a shifted value is an integer",
        }),
    }
}

fn unary(op: UnOp, a: Scalar) -> Result<Scalar, Fault> {
    Ok(match (op, a) {
        (UnOp::Neg, Scalar::I32(v)) => Scalar::I32(v.wrapping_neg()),
        (UnOp::Neg, Scalar::U32(v)) => Scalar::U32(v.wrapping_neg()),
        (UnOp::Neg, Scalar::Usize(v)) => Scalar::Usize(v.wrapping_neg()),
        (UnOp::Neg, Scalar::F16(v)) => Scalar::F16(-v),
        (UnOp::Neg, Scalar::BF16(v)) => Scalar::BF16(-v),
        (UnOp::Neg, Scalar::F32(v)) => Scalar::F32(-v),
        (UnOp::Neg, Scalar::F64(v)) => Scalar::F64(-v),
        (UnOp::Not, Scalar::Bool(v)) => Scalar::Bool(!v),
        (UnOp::Not, Scalar::I32(v)) => Scalar::I32(!v),
        (UnOp::Not, Scalar::U32(v)) => Scalar::U32(!v),
        (UnOp::Not, Scalar::Usize(v)) => Scalar::Usize(!v),
        _ => {
            return Err(Fault::IllTyped {
                invariant: "unary operator on an unsupported type",
            });
        }
    })
}

fn math_f32(op: MathOp, x: f32) -> f32 {
    match op {
        MathOp::Sqrt => x.sqrt(),
        MathOp::Abs => x.abs(),
        MathOp::Floor => x.floor(),
        MathOp::Ceil => x.ceil(),
        MathOp::Trunc => x.trunc(),
        MathOp::Round => x.round(),
        MathOp::Exp => x.exp(),
        MathOp::Log => x.ln(),
        MathOp::Sin => x.sin(),
        MathOp::Cos => x.cos(),
    }
}

fn math_f64(op: MathOp, x: f64) -> f64 {
    match op {
        MathOp::Sqrt => x.sqrt(),
        MathOp::Abs => x.abs(),
        MathOp::Floor => x.floor(),
        MathOp::Ceil => x.ceil(),
        MathOp::Trunc => x.trunc(),
        MathOp::Round => x.round(),
        MathOp::Exp => x.exp(),
        MathOp::Log => x.ln(),
        MathOp::Sin => x.sin(),
        MathOp::Cos => x.cos(),
    }
}

fn math(op: MathOp, a: Scalar) -> Result<Scalar, Fault> {
    Ok(match a {
        Scalar::F32(v) => Scalar::F32(math_f32(op, v)),
        Scalar::F64(v) => Scalar::F64(math_f64(op, v)),
        Scalar::F16(v) => Scalar::F16(round_to_f16(math_f32(op, v))),
        Scalar::BF16(v) => Scalar::BF16(round_to_bf16(math_f32(op, v))),
        _ => {
            return Err(Fault::IllTyped {
                invariant: "float math on a non-float",
            });
        }
    })
}

/// A numeric scalar widened to the value it denotes, for casting.
enum Numeric {
    Int(i128),
    Float(f64),
}

fn cast(to: &Ty, a: Scalar) -> Result<Scalar, Fault> {
    let source = match a {
        Scalar::Bool(v) => Numeric::Int(i128::from(v)),
        Scalar::Usize(v) => Numeric::Int(i128::from(v)),
        Scalar::I32(v) => Numeric::Int(i128::from(v)),
        Scalar::U32(v) => Numeric::Int(i128::from(v)),
        Scalar::F16(v) | Scalar::BF16(v) | Scalar::F32(v) => Numeric::Float(f64::from(v)),
        Scalar::F64(v) => Numeric::Float(v),
    };
    // Rust `as` semantics: integers wrap, float to integer saturates and maps NaN to zero.
    Ok(match (to, source) {
        (Ty::I32, Numeric::Int(v)) => Scalar::I32(v as i32),
        (Ty::I32, Numeric::Float(v)) => Scalar::I32(v as i32),
        (Ty::U32, Numeric::Int(v)) => Scalar::U32(v as u32),
        (Ty::U32, Numeric::Float(v)) => Scalar::U32(v as u32),
        (Ty::Usize, Numeric::Int(v)) => Scalar::Usize(v as u64),
        (Ty::Usize, Numeric::Float(v)) => Scalar::Usize(v as u64),
        (Ty::F32, Numeric::Int(v)) => Scalar::F32(v as f32),
        (Ty::F32, Numeric::Float(v)) => Scalar::F32(v as f32),
        (Ty::F64, Numeric::Int(v)) => Scalar::F64(v as f64),
        (Ty::F64, Numeric::Float(v)) => Scalar::F64(v),
        (Ty::F16, Numeric::Int(v)) => Scalar::F16(round_to_f16(v as f32)),
        (Ty::F16, Numeric::Float(v)) => Scalar::F16(round_to_f16(v as f32)),
        (Ty::BF16, Numeric::Int(v)) => Scalar::BF16(round_to_bf16(v as f32)),
        (Ty::BF16, Numeric::Float(v)) => Scalar::BF16(round_to_bf16(v as f32)),
        _ => {
            return Err(Fault::IllTyped {
                invariant: "a cast targets a numeric scalar",
            });
        }
    })
}

fn bitcast(to: &Ty, a: Scalar) -> Result<Scalar, Fault> {
    let bits = match a {
        Scalar::I32(v) => v as u32,
        Scalar::U32(v) => v,
        Scalar::F32(v) => v.to_bits(),
        other => {
            return Err(Fault::InvalidBitcast {
                from: other.ty(),
                to: to.clone(),
            });
        }
    };
    match to {
        Ty::I32 => Ok(Scalar::I32(bits as i32)),
        Ty::U32 => Ok(Scalar::U32(bits)),
        Ty::F32 => Ok(Scalar::F32(f32::from_bits(bits))),
        other => Err(Fault::InvalidBitcast {
            from: a.ty(),
            to: other.clone(),
        }),
    }
}

fn atomic(op: AtomicOp, old: Scalar, operand: Scalar) -> Result<Scalar, Fault> {
    match op {
        AtomicOp::Add => binary(BinOp::Add, old, operand),
    }
}

/// Whether a compare-exchange replaces the cell. Integer-only, like the codegen lowering.
fn compare_exchange_matches(old: Scalar, expected: Scalar) -> Result<bool, Fault> {
    match old {
        Scalar::I32(_) | Scalar::U32(_) | Scalar::Usize(_) => Ok(old == expected),
        _ => Err(Fault::IllTyped {
            invariant: "compare-exchange is integer-only",
        }),
    }
}

// --- narrow floats and FP8 ----------------------------------------------------------------------

/// `value` as a value of the two-byte float `to`, when it is one: the f32 bits `to` drops are zero (for a NaN, so
/// that the payload `to` keeps is still a NaN) and, for any other value, rounding to `to` leaves it unchanged.
fn narrow(to: &Ty, value: f32) -> Result<Scalar, Fault> {
    // The f32 bits the narrow type drops, and the value rounded to it.
    let (dropped, rounded) = match to {
        Ty::BF16 => (0xffff, round_to_bf16(value)),
        Ty::F16 => (0x1fff, round_to_f16(value)),
        _ => {
            return Err(Fault::IllTyped {
                invariant: "a narrowing targets f16 or bf16",
            });
        }
    };
    let exact = if value.is_nan() {
        value.to_bits() & dropped == 0
    } else {
        rounded.to_bits() == value.to_bits()
    };
    if exact {
        Ok(match to {
            Ty::BF16 => Scalar::BF16(value),
            _ => Scalar::F16(value),
        })
    } else {
        Err(Fault::InexactNarrow {
            to: to.clone(),
            value,
        })
    }
}

/// The two-byte float `to` whose bits are the low half of `word` (the high half must be zero): f16 decoded exactly
/// (subnormals, infinities and NaN payloads included), bf16 as the high half of an f32.
fn from_low_bits(to: &Ty, word: u32) -> Result<Scalar, Fault> {
    if word >> 16 != 0 {
        return Err(Fault::IllTyped {
            invariant: "a low-bits reinterpretation reads a word whose high half is zero",
        });
    }
    match to {
        Ty::BF16 => Ok(Scalar::BF16(f32::from_bits(word << 16))),
        // The high half is zero, checked above: the cast keeps the whole word.
        Ty::F16 => Ok(Scalar::F16(f16_to_f32(word as u16))),
        _ => Err(Fault::IllTyped {
            invariant: "a low-bits reinterpretation targets f16 or bf16",
        }),
    }
}

/// Pack two two-byte floats of one type (`F16` or `BF16`) into one `U32` word (`low` in bits `0..16`, `high`
/// in bits `16..32`).
fn pack_halves(low: Scalar, high: Scalar) -> Result<Scalar, Fault> {
    match (low, high) {
        (Scalar::F16(a), Scalar::F16(b)) => Ok(Scalar::U32(
            u32::from(f32_to_f16(a)) | (u32::from(f32_to_f16(b)) << 16),
        )),
        (Scalar::BF16(a), Scalar::BF16(b)) => Ok(Scalar::U32(
            u32::from(f32_to_bf16(a)) | (u32::from(f32_to_bf16(b)) << 16),
        )),
        _ => Err(Fault::IllTyped {
            invariant: "pack halves takes two F16 or two BF16 scalars",
        }),
    }
}

fn zero_scalar(ty: &Ty) -> Result<Scalar, Fault> {
    match ty {
        Ty::F16 => Ok(Scalar::F16(0.0)),
        Ty::BF16 => Ok(Scalar::BF16(0.0)),
        Ty::F32 => Ok(Scalar::F32(0.0)),
        Ty::F64 => Ok(Scalar::F64(0.0)),
        Ty::I32 => Ok(Scalar::I32(0)),
        Ty::U32 => Ok(Scalar::U32(0)),
        _ => Err(Fault::IllTyped {
            invariant: "async copy destination element has a zero scalar",
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        BasicBlock, BlockId, ConstantTableDecl, LocalDecl, SwitchTargets, VerifyErrorKind,
        WorkgroupLocalDecl,
    };

    fn l(index: u32) -> Local {
        Local { index }
    }

    fn buffer_ty(elem: Ty) -> Ty {
        Ty::Ref {
            mutable: true,
            pointee: Box::new(Ty::Slice(Box::new(elem))),
        }
    }

    fn copy(local: u32) -> Operand {
        Operand::Copy(Place::local(l(local)))
    }

    fn copy_place(place: Place) -> Operand {
        Operand::Copy(place)
    }

    fn cusize(v: u64) -> Operand {
        Operand::Const(Constant::Usize(v))
    }

    fn cu32(v: u32) -> Operand {
        Operand::Const(Constant::U32(v))
    }

    fn element_of(param: u32, index: u32) -> Place {
        Place {
            local: l(param),
            projection: vec![ProjectionElem::Deref, ProjectionElem::Index(l(index))],
        }
    }

    fn assign(local: u32, rvalue: Rvalue) -> Statement {
        Statement::Assign(Place::local(l(local)), rvalue)
    }

    fn goto(index: u32) -> Terminator {
        Terminator::Goto {
            target: BlockId { index },
        }
    }

    fn thread_index(dest: u32, dim: IndexAxis, target: u32) -> Terminator {
        Terminator::ThreadIndexCall {
            destination: Place::local(l(dest)),
            dim,
            target: BlockId { index: target },
        }
    }

    fn block(statements: Vec<Statement>, terminator: Terminator) -> BasicBlock {
        BasicBlock {
            statements,
            terminator,
        }
    }

    /// `_0: ()`, then the local types (`_1..=param_count` are the params).
    fn body_of(param_count: u32, tys: Vec<Ty>, blocks: Vec<BasicBlock>, wg: [u32; 3]) -> Body {
        let locals = std::iter::once(Ty::Unit)
            .chain(tys)
            .map(|ty| LocalDecl { ty, mutable: true })
            .collect();
        let mut body = Body::new("k", param_count, locals, blocks);
        body.workgroup_size = wg;
        body
    }

    fn u32s(buffer: &Buffer) -> Vec<u32> {
        buffer
            .data
            .iter()
            .map(|v| match v {
                Scalar::U32(v) => *v,
                other => panic!("expected u32, found {other:?}"),
            })
            .collect()
    }

    /// Every lane of `groups` workgroups of `wg` lanes atomically adds 1 to `counter[0]` and records the
    /// value it saw in `seen[global id]`.
    fn atomic_counter_body(wg: u32, op: AtomicOp) -> Body {
        // _1 counter, _2 seen, _3 gid, _4 zero, _5 old
        body_of(
            2,
            vec![
                buffer_ty(Ty::U32),
                buffer_ty(Ty::U32),
                Ty::Usize,
                Ty::Usize,
                Ty::U32,
            ],
            vec![
                block(vec![], thread_index(3, IndexAxis::X, 1)),
                block(
                    vec![
                        assign(4, Rvalue::Use(cusize(0))),
                        assign(
                            5,
                            Rvalue::GlobalAtomic {
                                place: element_of(1, 4),
                                value: cu32(1),
                                op,
                            },
                        ),
                        Statement::Assign(element_of(2, 3), Rvalue::Use(copy(5))),
                    ],
                    Terminator::Return,
                ),
            ],
            [wg, 1, 1],
        )
    }

    #[test]
    fn atomic_add_across_workgroups_counts_every_lane_and_returns_old_values() {
        let (groups, wg) = (3u32, 4u32);
        let body = atomic_counter_body(wg, AtomicOp::Add);
        let mut buffers = [Buffer::from_u32s(&[0]), Buffer::from_u32s(&[u32::MAX; 12])];
        run(&body, [groups, 1, 1], &mut buffers).unwrap();
        assert_eq!(
            u32s(&buffers[0]),
            vec![groups * wg],
            "every lane of every workgroup must land its add"
        );
        // Sequential consistency: the old values seen are exactly 0..lanes, each once.
        let mut seen = u32s(&buffers[1]);
        seen.sort_unstable();
        assert_eq!(seen, (0..groups * wg).collect::<Vec<_>>());
    }

    #[test]
    fn compare_exchange_replaces_only_on_a_match() {
        // Lane 0 CASes 5 -> 9 on cell 0 (matches), lane 1 CASes 5 -> 7 (cell now 9, no match).
        // _1 cell, _2 zero, _3 lane, _4 old
        let body = body_of(
            1,
            vec![buffer_ty(Ty::U32), Ty::Usize, Ty::Usize, Ty::U32],
            vec![
                block(vec![], thread_index(3, IndexAxis::LocalX, 1)),
                block(
                    vec![assign(2, Rvalue::Use(cusize(0)))],
                    Terminator::SwitchInt {
                        discr: copy(3),
                        targets: SwitchTargets {
                            branches: vec![(0, BlockId { index: 2 })],
                            otherwise: BlockId { index: 3 },
                        },
                    },
                ),
                block(
                    vec![assign(
                        4,
                        Rvalue::GlobalCompareExchange {
                            place: element_of(1, 2),
                            expected: cu32(5),
                            desired: cu32(9),
                        },
                    )],
                    Terminator::Return,
                ),
                block(
                    vec![assign(
                        4,
                        Rvalue::GlobalCompareExchange {
                            place: element_of(1, 2),
                            expected: cu32(5),
                            desired: cu32(7),
                        },
                    )],
                    Terminator::Return,
                ),
            ],
            [2, 1, 1],
        );
        let mut buffers = [Buffer::from_u32s(&[5])];
        run(&body, [1, 1, 1], &mut buffers).unwrap();
        assert_eq!(u32s(&buffers[0]), vec![9]);
    }

    /// Each lane writes its global id to LDS, barriers, then reads its neighbour's slot and stores it at its
    /// own global id.
    fn neighbour_body(wg: u32) -> Body {
        // _1 out, _2 gid, _3 lid, _4 next, _5 gid as u32, _6 read
        let mut body = body_of(
            1,
            vec![
                buffer_ty(Ty::U32),
                Ty::Usize,
                Ty::Usize,
                Ty::Usize,
                Ty::U32,
                Ty::U32,
            ],
            vec![
                block(vec![], thread_index(2, IndexAxis::X, 1)),
                block(vec![], thread_index(3, IndexAxis::LocalX, 2)),
                block(
                    vec![
                        assign(
                            5,
                            Rvalue::Cast {
                                to: Ty::U32,
                                operand: copy(2),
                            },
                        ),
                        Statement::WorkgroupLocalWrite {
                            idx: copy(3),
                            value: copy(5),
                            array: 0,
                        },
                    ],
                    Terminator::Barrier {
                        target: BlockId { index: 3 },
                    },
                ),
                block(
                    vec![
                        assign(4, Rvalue::BinaryOp(BinOp::Add, copy(3), cusize(1))),
                        assign(
                            4,
                            Rvalue::BinaryOp(BinOp::Rem, copy(4), cusize(u64::from(wg))),
                        ),
                        assign(
                            6,
                            Rvalue::WorkgroupLocalRead {
                                idx: copy(4),
                                array: 0,
                            },
                        ),
                        Statement::Assign(element_of(1, 2), Rvalue::Use(copy(6))),
                    ],
                    Terminator::Return,
                ),
            ],
            [wg, 1, 1],
        );
        body.workgroup_locals = vec![WorkgroupLocalDecl {
            elem_ty: Ty::U32,
            len: wg,
        }];
        body
    }

    /// `out[lane] = table[lane]`: each lane reads its own word of a three-word constant table.
    fn table_body(wg: u32) -> Body {
        // _1 out, _2 lane, _3 word
        let mut body = body_of(
            1,
            vec![buffer_ty(Ty::U32), Ty::Usize, Ty::U32],
            vec![
                block(vec![], thread_index(2, IndexAxis::X, 1)),
                block(
                    vec![
                        assign(
                            3,
                            Rvalue::ConstantTableRead {
                                idx: copy(2),
                                table: 0,
                            },
                        ),
                        Statement::Assign(element_of(1, 2), Rvalue::Use(copy(3))),
                    ],
                    Terminator::Return,
                ),
            ],
            [wg, 1, 1],
        );
        body.constant_tables = vec![ConstantTableDecl {
            words: vec![0xdead_beef, 7, 0x8000_0001],
        }];
        body
    }

    #[test]
    fn a_constant_table_read_returns_the_declared_word() {
        let body = table_body(3);
        let mut buffers = [Buffer::from_u32s(&[0; 3])];
        run(&body, [1, 1, 1], &mut buffers).unwrap();
        assert_eq!(u32s(&buffers[0]), vec![0xdead_beef, 7, 0x8000_0001]);
    }

    /// A dynamic index past the table is a fault, never a wrapped or zero word.
    #[test]
    fn a_constant_table_read_past_the_end_is_a_fault() {
        let body = table_body(4);
        let mut buffers = [Buffer::from_u32s(&[0; 4])];
        let err = run(&body, [1, 1, 1], &mut buffers).unwrap_err();
        assert!(
            matches!(
                &err,
                InterpError::Fault {
                    fault: Fault::OutOfBounds {
                        what: "constant table",
                        index: 3,
                        len: 3,
                    },
                    ..
                }
            ),
            "{err:?}"
        );
    }

    #[test]
    fn a_barrier_makes_every_lanes_lds_write_visible() {
        let body = neighbour_body(4);
        let mut buffers = [Buffer::from_u32s(&[u32::MAX; 8])];
        run(&body, [2, 1, 1], &mut buffers).unwrap();
        // Global id g reads the value written by the next lane of its own workgroup.
        assert_eq!(u32s(&buffers[0]), vec![1, 2, 3, 0, 5, 6, 7, 4]);
    }

    /// `run` calls `Body::verify` first (card 618): a body where a lane returns while another waits at a
    /// barrier is rejected statically by `DivergentBarrierReachability`, before the interpreter sees a lane.
    /// `Fault::BarrierDeadlock` stays as a documented soundness backstop (see its doc comment).
    #[test]
    fn a_lane_that_returns_before_a_barrier_deadlocks_the_workgroup() {
        // Lane 0 returns; lane 1 waits at a barrier.
        // _1 out, _2 lane
        let body = body_of(
            1,
            vec![buffer_ty(Ty::U32), Ty::Usize],
            vec![
                block(vec![], thread_index(2, IndexAxis::LocalX, 1)),
                block(
                    vec![],
                    Terminator::SwitchInt {
                        discr: copy(2),
                        targets: SwitchTargets {
                            branches: vec![(0, BlockId { index: 3 })],
                            otherwise: BlockId { index: 2 },
                        },
                    },
                ),
                block(
                    vec![],
                    Terminator::Barrier {
                        target: BlockId { index: 3 },
                    },
                ),
                block(vec![], Terminator::Return),
            ],
            [2, 1, 1],
        );
        let mut buffers = [Buffer::from_u32s(&[0])];
        let err = run(&body, [1, 1, 1], &mut buffers).unwrap_err();
        assert!(
            matches!(
                &err,
                InterpError::Invalid(VerifyError {
                    site: Site::Terminator { block },
                    kind: VerifyErrorKind::DivergentBarrierReachability {
                        branch,
                        barrier,
                        reconverge: Some(reconverge),
                    },
                }) if *block == BlockId { index: 1 }
                    && *branch == BlockId { index: 1 }
                    && *barrier == BlockId { index: 2 }
                    && *reconverge == BlockId { index: 3 }
            ),
            "{err}"
        );
    }

    /// `run` calls `Body::verify` first (card 618): lanes parking at different barriers are rejected
    /// statically, before the interpreter runs a lane. `Fault::DivergentBarrier` stays as a documented
    /// soundness backstop (see its doc comment).
    #[test]
    fn lanes_parked_at_different_barriers_diverge() {
        // Lane 0 would park at the barrier into bb4 (via bb2), lane 1 at the one into bb5 (via bb3).
        let body = body_of(
            1,
            vec![buffer_ty(Ty::U32), Ty::Usize],
            vec![
                block(vec![], thread_index(2, IndexAxis::LocalX, 1)),
                block(
                    vec![],
                    Terminator::SwitchInt {
                        discr: copy(2),
                        targets: SwitchTargets {
                            branches: vec![(0, BlockId { index: 2 })],
                            otherwise: BlockId { index: 3 },
                        },
                    },
                ),
                block(
                    vec![],
                    Terminator::Barrier {
                        target: BlockId { index: 4 },
                    },
                ),
                block(
                    vec![],
                    Terminator::Barrier {
                        target: BlockId { index: 5 },
                    },
                ),
                block(vec![], Terminator::Return),
                block(vec![], Terminator::Return),
            ],
            [2, 1, 1],
        );
        let mut buffers = [Buffer::from_u32s(&[0])];
        let err = run(&body, [1, 1, 1], &mut buffers).unwrap_err();
        assert!(
            matches!(
                &err,
                InterpError::Invalid(VerifyError {
                    site: Site::Terminator { block },
                    kind: VerifyErrorKind::DivergentBarrierReachability {
                        branch,
                        barrier,
                        reconverge: None,
                    },
                }) if *block == BlockId { index: 1 }
                    && *branch == BlockId { index: 1 }
                    && *barrier == BlockId { index: 3 }
            ),
            "{err}"
        );
    }

    /// One lane: `out[0] = lhs <op> rhs`, typed `ty`.
    fn eval_binary(op: BinOp, lhs: Constant, rhs: Constant, ty: Ty) -> Result<Scalar, InterpError> {
        let result_ty = if matches!(
            op,
            BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge | BinOp::Eq | BinOp::Ne
        ) {
            Ty::Bool
        } else {
            ty
        };
        let elem = result_ty.clone();
        // _1 out, _2 zero, _3 result
        let body = body_of(
            1,
            vec![buffer_ty(elem), Ty::Usize, result_ty.clone()],
            vec![block(
                vec![
                    assign(2, Rvalue::Use(cusize(0))),
                    assign(
                        3,
                        Rvalue::BinaryOp(op, Operand::Const(lhs), Operand::Const(rhs)),
                    ),
                    Statement::Assign(element_of(1, 2), Rvalue::Use(copy(3))),
                ],
                Terminator::Return,
            )],
            [1, 1, 1],
        );
        let seed = match result_ty {
            Ty::Bool => Scalar::Bool(false),
            Ty::I32 => Scalar::I32(0),
            Ty::U32 => Scalar::U32(0),
            Ty::F32 => Scalar::F32(0.0),
            other => panic!("unsupported test type {other:?}"),
        };
        let mut buffers = [Buffer::new(result_ty, vec![seed])];
        run(&body, [1, 1, 1], &mut buffers)?;
        Ok(buffers[0].data[0])
    }

    #[test]
    fn shifts_are_arithmetic_on_i32_and_logical_on_u32() {
        let shr_i32 = eval_binary(BinOp::Shr, Constant::I32(-16), Constant::I32(2), Ty::I32);
        assert_eq!(shr_i32.unwrap(), Scalar::I32(-4));
        let shr_u32 = eval_binary(
            BinOp::Shr,
            Constant::U32(0xffff_fff0),
            Constant::U32(2),
            Ty::U32,
        );
        assert_eq!(shr_u32.unwrap(), Scalar::U32(0x3fff_fffc));
        let shl = eval_binary(
            BinOp::Shl,
            Constant::I32(0x4000_0000),
            Constant::I32(1),
            Ty::I32,
        );
        assert_eq!(
            shl.unwrap(),
            Scalar::I32(i32::MIN),
            "shl wraps into the sign bit"
        );
    }

    #[test]
    fn integer_arithmetic_wraps_and_division_by_zero_is_an_error() {
        let add = eval_binary(
            BinOp::Add,
            Constant::I32(i32::MAX),
            Constant::I32(1),
            Ty::I32,
        );
        assert_eq!(add.unwrap(), Scalar::I32(i32::MIN));
        let div = eval_binary(BinOp::Div, Constant::U32(7), Constant::U32(0), Ty::U32).unwrap_err();
        assert!(
            matches!(
                div,
                InterpError::Fault {
                    fault: Fault::DivideByZero,
                    ..
                }
            ),
            "{div}"
        );
        let shift =
            eval_binary(BinOp::Shl, Constant::U32(1), Constant::U32(32), Ty::U32).unwrap_err();
        assert!(
            matches!(
                shift,
                InterpError::Fault {
                    fault: Fault::ShiftOutOfRange {
                        amount: 32,
                        bits: 32
                    },
                    ..
                }
            ),
            "{shift}"
        );
    }

    #[test]
    fn float_comparisons_follow_ieee_for_nan() {
        let nan = Constant::F32(f32::NAN);
        let one = Constant::F32(1.0);
        for (op, want) in [
            (BinOp::Lt, false),
            (BinOp::Ge, false),
            (BinOp::Eq, false),
            (BinOp::Ne, true),
        ] {
            let got = eval_binary(op, nan.clone(), one.clone(), Ty::F32).unwrap();
            assert_eq!(got, Scalar::Bool(want), "NaN {op:?} 1.0");
        }
    }

    /// A cast to a two-byte float holds the value the format's codec rounds to. Mutation: make the `F16`
    /// arm of `cast` keep the f32 value; the first row goes red.
    #[test]
    fn narrow_floats_round_to_nearest_even() {
        let to = |ty: Ty, x: f32| match cast(&ty, Scalar::F32(x)) {
            Ok(Scalar::F16(v) | Scalar::BF16(v)) => v,
            other => panic!("an f32 casts to {ty:?}, got {other:?}"),
        };
        // f16: 1 + 3 * 2^-11 is a tie; it goes to the even mantissa above it.
        assert_eq!(
            to(Ty::F16, 1.0 + 3.0 * 2.0f32.powi(-11)),
            1.0 + 2.0f32.powi(-9)
        );
        assert_eq!(to(Ty::F16, 65520.0), f32::INFINITY);
        // bf16: 1 + 3 * 2^-8 is a tie; it goes to the even mantissa above it.
        assert_eq!(
            to(Ty::BF16, 1.0 + 3.0 * 2.0f32.powi(-8)),
            1.0 + 2.0f32.powi(-6)
        );
    }

    /// POOT-1458: a cast to a two-byte float of a NaN holds only what the type can: the sign and the payload bits
    /// it keeps, quiet. Widened back, the value is a NaN the exact `Narrow` accepts. Mutation: return `x` from
    /// `poot_tensor::float::f32_to_f16`'s NaN branch; the cast keeps the low payload bit and this row goes red.
    #[test]
    fn a_two_byte_cast_of_a_nan_keeps_only_the_bits_the_type_holds() {
        let signalling = f32::from_bits(0xff80_0001);
        let Ok(Scalar::F16(half)) = cast(&Ty::F16, Scalar::F32(signalling)) else {
            panic!("an f32 casts to f16");
        };
        assert_eq!(half.to_bits(), 0xffc0_0000);
        assert!(narrow(&Ty::F16, half).is_ok());
        let Ok(Scalar::BF16(brain)) = cast(&Ty::BF16, Scalar::F32(f32::from_bits(0x7fa1_2345)))
        else {
            panic!("an f32 casts to bf16");
        };
        assert_eq!(brain.to_bits(), 0x7fe1_0000);
        assert!(narrow(&Ty::BF16, brain).is_ok());
    }

    /// `out[i] = Narrow(to, input[i])` for one lane per element, a scheduling boundary between the read and the
    /// narrowing: `_1` input (f32), `_2` out (`to`), `_3` lane, `_4` value, `_5` narrowed.
    fn narrow_body(to: Ty, lanes: u32) -> Body {
        body_of(
            2,
            vec![
                buffer_ty(Ty::F32),
                buffer_ty(to.clone()),
                Ty::Usize,
                Ty::F32,
                to.clone(),
            ],
            vec![
                block(vec![], thread_index(3, IndexAxis::X, 1)),
                block(
                    vec![
                        assign(4, Rvalue::Use(Operand::Copy(element_of(1, 3)))),
                        Statement::SchedulingBoundary,
                        assign(
                            5,
                            Rvalue::Narrow {
                                to,
                                operand: copy(4),
                            },
                        ),
                        Statement::Assign(element_of(2, 3), Rvalue::Use(copy(5))),
                    ],
                    Terminator::Return,
                ),
            ],
            [lanes, 1, 1],
        )
    }

    /// An exact narrowing keeps every value of the narrow type bit for bit (a subnormal, the largest finite
    /// value, an infinity, the canonical quiet NaN) and faults on a value the narrowing would have to round,
    /// naming it; a scheduling boundary changes nothing. Mutation: make `narrow` skip its exactness test (accept
    /// any value); the inexact rows run to completion and this test goes red.
    #[test]
    fn an_exact_narrowing_keeps_narrow_values_and_faults_on_any_other() {
        let quiet_nan = f32::from_bits(0x7fc0_0000);
        for (to, exact, inexact) in [
            (
                Ty::BF16,
                vec![
                    1.0,
                    -3.140625,
                    f32::from_bits(0x0001_0000),
                    f32::INFINITY,
                    quiet_nan,
                ],
                [1.0 + 2.0f32.powi(-9), f32::from_bits(0x7f80_0001)],
            ),
            (
                Ty::F16,
                vec![1.0, 65504.0, 2.0f32.powi(-24), f32::NEG_INFINITY, quiet_nan],
                [65519.0, 2.0f32.powi(-25)],
            ),
        ] {
            let lanes = exact.len() as u32;
            let mut buffers = [
                Buffer::from_f32s(&exact),
                Buffer::from_halves(to.clone(), &vec![0.0; exact.len()]),
            ];
            run(&narrow_body(to.clone(), lanes), [1, 1, 1], &mut buffers).unwrap();
            let got = buffers[1].to_halves().unwrap();
            for (want, got) in exact.iter().zip(&got) {
                assert_eq!(
                    want.to_bits(),
                    got.to_bits(),
                    "{to:?}: {want:e} narrowed to {got:e}"
                );
            }
            for value in inexact {
                let mut buffers = [
                    Buffer::from_f32s(&[value]),
                    Buffer::from_halves(to.clone(), &[0.0]),
                ];
                let err = run(&narrow_body(to.clone(), 1), [1, 1, 1], &mut buffers).unwrap_err();
                assert!(
                    matches!(&err, InterpError::Fault { fault: Fault::InexactNarrow { to: t, value: v }, .. }
                        if *t == to && v.to_bits() == value.to_bits()),
                    "{to:?} {value:e}: {err}"
                );
            }
        }
    }

    #[test]
    fn casts_follow_rust_as_semantics() {
        assert_eq!(
            cast(&Ty::U32, Scalar::I32(-1)).unwrap(),
            Scalar::U32(u32::MAX)
        );
        assert_eq!(
            cast(&Ty::Usize, Scalar::I32(-1)).unwrap(),
            Scalar::Usize(u64::MAX)
        );
        assert_eq!(cast(&Ty::I32, Scalar::F32(-3.9)).unwrap(), Scalar::I32(-3));
        assert_eq!(
            cast(&Ty::I32, Scalar::F32(f32::NAN)).unwrap(),
            Scalar::I32(0)
        );
        assert_eq!(cast(&Ty::U32, Scalar::F32(-5.0)).unwrap(), Scalar::U32(0));
        assert_eq!(cast(&Ty::F32, Scalar::U32(7)).unwrap(), Scalar::F32(7.0));
        assert_eq!(
            cast(&Ty::F16, Scalar::F32(1.0 / 3.0)).unwrap(),
            Scalar::F16(0.33325195)
        );
        assert_eq!(
            bitcast(&Ty::F32, Scalar::U32(0x3f80_0000)).unwrap(),
            Scalar::F32(1.0)
        );
    }

    /// POOT-1041: a `Select` evaluates only the branch its condition picks. The unpicked branch here reads far
    /// past the end of the buffer, which would fault if it were evaluated; the picked one comes out whole, a
    /// NaN payload included.
    #[test]
    fn a_select_reads_only_the_picked_branch() {
        // _1 out, _2 element 0, _3 element 99 (past the end), _4 condition, _5 result
        let nan = f32::from_bits(0x7FC0_1234);
        let body = |condition: bool, picked: Operand, other: Operand| {
            body_of(
                1,
                vec![buffer_ty(Ty::F32), Ty::Usize, Ty::Usize, Ty::Bool, Ty::F32],
                vec![block(
                    vec![
                        assign(2, Rvalue::Use(cusize(0))),
                        assign(3, Rvalue::Use(cusize(99))),
                        assign(4, Rvalue::Use(Operand::Const(Constant::Bool(condition)))),
                        assign(
                            5,
                            Rvalue::Select {
                                condition: copy(4),
                                if_true: picked,
                                if_false: other,
                            },
                        ),
                        Statement::Assign(element_of(1, 2), Rvalue::Use(copy(5))),
                    ],
                    Terminator::Return,
                )],
                [1, 1, 1],
            )
        };
        let past_the_end = || Operand::Copy(element_of(1, 3));
        let mut buffers = [Buffer::from_f32s(&[0.0])];
        run(
            &body(true, Operand::Const(Constant::F32(nan)), past_the_end()),
            [1, 1, 1],
            &mut buffers,
        )
        .expect("only the true branch is read");
        assert_eq!(buffers[0].to_f32s().unwrap()[0].to_bits(), nan.to_bits());
        let mut buffers = [Buffer::from_f32s(&[0.0])];
        assert!(
            run(
                &body(false, Operand::Const(Constant::F32(nan)), past_the_end()),
                [1, 1, 1],
                &mut buffers,
            )
            .is_err(),
            "the false branch is read, and it is out of bounds"
        );
    }

    #[test]
    fn out_of_bounds_and_uninitialised_reads_are_errors() {
        // _1 out, _2 index, _3 value
        let body = |index: u64| {
            body_of(
                1,
                vec![buffer_ty(Ty::U32), Ty::Usize, Ty::U32],
                vec![block(
                    vec![
                        assign(2, Rvalue::Use(cusize(index))),
                        assign(3, Rvalue::Use(Operand::Copy(element_of(1, 2)))),
                    ],
                    Terminator::Return,
                )],
                [1, 1, 1],
            )
        };
        let mut buffers = [Buffer::from_u32s(&[1, 2])];
        run(&body(1), [1, 1, 1], &mut buffers).unwrap();
        let err = run(&body(2), [1, 1, 1], &mut buffers).unwrap_err();
        assert!(
            matches!(
                err,
                InterpError::Fault {
                    fault: Fault::OutOfBounds {
                        what: "buffer",
                        index: 2,
                        len: 2
                    },
                    ..
                }
            ),
            "{err}"
        );

        // A private array element read before any store.
        // _1 out, _2 zero, _3 array, _4 value
        let unread = body_of(
            1,
            vec![
                buffer_ty(Ty::U32),
                Ty::Usize,
                Ty::Array {
                    elem: Box::new(Ty::U32),
                    len: 2,
                },
                Ty::U32,
            ],
            vec![block(
                vec![
                    assign(2, Rvalue::Use(cusize(0))),
                    assign(
                        4,
                        Rvalue::Use(Operand::Copy(Place {
                            local: l(3),
                            projection: vec![ProjectionElem::Index(l(2))],
                        })),
                    ),
                ],
                Terminator::Return,
            )],
            [1, 1, 1],
        );
        let err = run(&unread, [1, 1, 1], &mut buffers).unwrap_err();
        assert!(
            matches!(
                err,
                InterpError::Fault {
                    fault: Fault::Uninitialized {
                        what: "private array",
                        index: 0
                    },
                    ..
                }
            ),
            "{err}"
        );
    }

    #[test]
    fn a_body_that_never_terminates_hits_the_step_limit() {
        let body = body_of(
            1,
            vec![buffer_ty(Ty::U32)],
            vec![block(vec![], goto(0))],
            [1, 1, 1],
        );
        let mut buffers = [Buffer::from_u32s(&[0])];
        let err = run(&body, [1, 1, 1], &mut buffers).unwrap_err();
        assert!(
            matches!(
                err,
                InterpError::Fault {
                    fault: Fault::StepLimit,
                    ..
                }
            ),
            "{err}"
        );
    }

    #[test]
    fn an_invalid_body_or_wrong_buffers_are_refused_before_running() {
        let body = atomic_counter_body(1, AtomicOp::Add);
        let err = run(&body, [1, 1, 1], &mut [Buffer::from_u32s(&[0])]).unwrap_err();
        assert_eq!(
            err,
            InterpError::BufferCount {
                params: 2,
                buffers: 1
            }
        );
        let err = run(
            &body,
            [1, 1, 1],
            &mut [Buffer::from_u32s(&[0]), Buffer::from_f32s(&[0.0])],
        )
        .unwrap_err();
        assert_eq!(
            err,
            InterpError::BufferType {
                param: 2,
                expected: Ty::U32,
                found: Ty::F32
            }
        );
        let mut invalid = atomic_counter_body(1, AtomicOp::Add);
        invalid.blocks.clear();
        let err = run(&invalid, [1, 1, 1], &mut []).unwrap_err();
        assert!(matches!(err, InterpError::Invalid(_)), "{err}");
    }

    fn shuffle(local: u32, value: u32, mask: u32) -> Statement {
        assign(
            local,
            Rvalue::SubgroupShuffleXor {
                value: copy(value),
                mask,
            },
        )
    }

    /// `out[lane] = shuffle_xor(lane as u32, mask)` over `wg` lanes.
    fn lane_shuffle_body(wg: u32, mask: u32) -> Body {
        // _1 out, _2 lane, _3 lane as u32, _4 received
        body_of(
            1,
            vec![buffer_ty(Ty::U32), Ty::Usize, Ty::U32, Ty::U32],
            vec![
                block(vec![], thread_index(2, IndexAxis::LocalX, 1)),
                block(
                    vec![
                        assign(
                            3,
                            Rvalue::Cast {
                                to: Ty::U32,
                                operand: copy(2),
                            },
                        ),
                        shuffle(4, 3, mask),
                        Statement::Assign(element_of(1, 2), Rvalue::Use(copy(4))),
                    ],
                    Terminator::Return,
                ),
            ],
            [wg, 1, 1],
        )
    }

    #[test]
    fn a_shuffle_returns_the_value_of_the_lane_xor_mask() {
        for mask in [1u32, 2, 4, 8, 16] {
            let mut buffers = [Buffer::from_u32s(&[0; 64])];
            run(&lane_shuffle_body(64, mask), [1, 1, 1], &mut buffers).unwrap();
            let expected: Vec<u32> = (0..64).map(|lane| lane ^ mask).collect();
            assert_eq!(u32s(&buffers[0]), expected, "mask {mask}");
        }
    }

    /// The exchange is between lanes of one aligned 32-run, and it carries the partner's own data: a
    /// five-round xor butterfly leaves every lane of a run holding the sum of that run's inputs.
    #[test]
    fn a_butterfly_of_shuffles_sums_each_run_of_32_lanes() {
        // _1 in, _2 out, _3 lane, _4 acc (f32), _5 received
        let mut statements = vec![Statement::Assign(
            Place::local(l(4)),
            Rvalue::Use(copy_place(element_of(1, 3))),
        )];
        for mask in [16, 8, 4, 2, 1] {
            statements.push(shuffle(5, 4, mask));
            statements.push(assign(4, Rvalue::BinaryOp(BinOp::Add, copy(4), copy(5))));
        }
        statements.push(Statement::Assign(element_of(2, 3), Rvalue::Use(copy(4))));
        let body = body_of(
            2,
            vec![
                buffer_ty(Ty::F32),
                buffer_ty(Ty::F32),
                Ty::Usize,
                Ty::F32,
                Ty::F32,
            ],
            vec![
                block(vec![], thread_index(3, IndexAxis::LocalX, 1)),
                block(statements, Terminator::Return),
            ],
            [96, 1, 1],
        );
        let input: Vec<f32> = (0..96).map(|lane| (lane * lane % 7) as f32).collect();
        let mut buffers = [Buffer::from_f32s(&input), Buffer::from_f32s(&[0.0; 96])];
        run(&body, [1, 1, 1], &mut buffers).unwrap();
        let expected: Vec<f32> = (0..96)
            .map(|lane| input[lane / 32 * 32..][..32].iter().sum())
            .collect();
        assert_eq!(buffers[1].to_f32s().unwrap(), expected);
    }

    /// A shuffle between two barriers resumes at the statement after it, and a barrier still synchronizes
    /// the whole workgroup around it.
    #[test]
    fn a_shuffle_between_barriers_resumes_after_itself() {
        // _1 out, _2 lane, _3 lane as u32, _4 first, _5 partner index, _6 read, _7 second;
        // LDS[lane] = shuffle(lane, 1) before the barrier, out[lane] = shuffle(LDS[lane ^ 32], 2) after it.
        let body = {
            let mut body = body_of(
                1,
                vec![
                    buffer_ty(Ty::U32),
                    Ty::Usize,
                    Ty::U32,
                    Ty::U32,
                    Ty::Usize,
                    Ty::U32,
                    Ty::U32,
                ],
                vec![
                    block(vec![], thread_index(2, IndexAxis::LocalX, 1)),
                    block(
                        vec![
                            assign(
                                3,
                                Rvalue::Cast {
                                    to: Ty::U32,
                                    operand: copy(2),
                                },
                            ),
                            shuffle(4, 3, 1),
                            Statement::WorkgroupLocalWrite {
                                idx: copy(2),
                                value: copy(4),
                                array: 0,
                            },
                        ],
                        Terminator::Barrier {
                            target: BlockId { index: 2 },
                        },
                    ),
                    block(
                        vec![
                            assign(5, Rvalue::BinaryOp(BinOp::BitXor, copy(2), cusize(32))),
                            assign(
                                6,
                                Rvalue::WorkgroupLocalRead {
                                    idx: copy(5),
                                    array: 0,
                                },
                            ),
                            shuffle(7, 6, 2),
                            Statement::Assign(element_of(1, 2), Rvalue::Use(copy(7))),
                        ],
                        Terminator::Return,
                    ),
                ],
                [64, 1, 1],
            );
            body.workgroup_locals.push(WorkgroupLocalDecl {
                elem_ty: Ty::U32,
                len: 64,
            });
            body
        };
        let mut buffers = [Buffer::from_u32s(&[0; 64])];
        run(&body, [1, 1, 1], &mut buffers).unwrap();
        // LDS[i] = i ^ 1; lane reads LDS[lane ^ 32] = lane ^ 32 ^ 1, then takes its xor-2 partner's read.
        let expected: Vec<u32> = (0..64).map(|lane| (lane ^ 2) ^ 32 ^ 1).collect();
        assert_eq!(u32s(&buffers[0]), expected);
    }

    #[test]
    fn a_shuffle_partner_outside_the_workgroup_is_a_divergent_collective_fault() {
        // 48 lanes: the second run holds lanes 32..48, so lane 32 ^ 16 = 48 does not exist.
        let mut buffers = [Buffer::from_u32s(&[0; 48])];
        let err = run(&lane_shuffle_body(48, 16), [1, 1, 1], &mut buffers).unwrap_err();
        assert!(
            matches!(
                err,
                InterpError::Fault {
                    fault: Fault::DivergentCollective { .. },
                    ..
                }
            ),
            "{err}"
        );
    }

    #[test]
    fn the_buffer_counts_every_element_read() {
        // out[0] = in[1] + in[1] + in[3]; the vector load of in[4..8] counts each element once.
        // _1 in, _2 out, _3 i, _4 a, _5 b, _6 c, _7 v
        let body = body_of(
            2,
            vec![
                buffer_ty(Ty::F32),
                buffer_ty(Ty::F32),
                Ty::Usize,
                Ty::F32,
                Ty::F32,
                Ty::F32,
                Ty::Vec {
                    elem: Box::new(Ty::F32),
                    lanes: 4,
                },
            ],
            vec![block(
                vec![
                    assign(3, Rvalue::Use(cusize(1))),
                    Statement::Assign(
                        Place::local(l(4)),
                        Rvalue::Use(copy_place(element_of(1, 3))),
                    ),
                    Statement::Assign(
                        Place::local(l(5)),
                        Rvalue::Use(copy_place(element_of(1, 3))),
                    ),
                    assign(3, Rvalue::Use(cusize(3))),
                    Statement::Assign(
                        Place::local(l(6)),
                        Rvalue::Use(copy_place(element_of(1, 3))),
                    ),
                    assign(3, Rvalue::Use(cusize(4))),
                    assign(
                        7,
                        Rvalue::VectorLoad {
                            place: element_of(1, 3),
                            align_bytes: 16,
                        },
                    ),
                    assign(3, Rvalue::Use(cusize(0))),
                    Statement::Assign(element_of(2, 3), Rvalue::Use(copy(4))),
                ],
                Terminator::Return,
            )],
            [1, 1, 1],
        );
        let mut buffers = [Buffer::from_f32s(&[0.0; 8]), Buffer::from_f32s(&[0.0; 1])];
        run(&body, [1, 1, 1], &mut buffers).unwrap();
        // The vector load at element 4 covers elements 4..8.
        assert_eq!(buffers[0].read_counts(), vec![0, 2, 0, 1, 1, 1, 1, 1]);
        assert_eq!(buffers[1].read_counts(), vec![0]);
    }

    #[test]
    fn vector_load_splat_and_store_are_lanewise() {
        // out[0..4] = load4(input, 0) * splat(2.0)
        // _1 input, _2 out, _3 zero, _4 v, _5 two, _6 r
        let vec4 = Ty::Vec {
            elem: Box::new(Ty::F32),
            lanes: 4,
        };
        let body = body_of(
            2,
            vec![
                buffer_ty(Ty::F32),
                buffer_ty(Ty::F32),
                Ty::Usize,
                vec4.clone(),
                vec4.clone(),
                vec4,
            ],
            vec![block(
                vec![
                    assign(3, Rvalue::Use(cusize(0))),
                    assign(
                        4,
                        Rvalue::VectorLoad {
                            place: element_of(1, 3),
                            align_bytes: 16,
                        },
                    ),
                    assign(5, Rvalue::VectorSplat(Operand::Const(Constant::F32(2.0)))),
                    assign(6, Rvalue::BinaryOp(BinOp::Mul, copy(4), copy(5))),
                    Statement::VectorStore {
                        place: element_of(2, 3),
                        value: copy(6),
                    },
                ],
                Terminator::Return,
            )],
            [1, 1, 1],
        );
        let mut buffers = [
            Buffer::from_f32s(&[1.0, 2.0, 3.0, 4.0]),
            Buffer::from_f32s(&[0.0; 4]),
        ];
        run(&body, [1, 1, 1], &mut buffers).unwrap();
        assert_eq!(buffers[1].to_f32s().unwrap(), vec![2.0, 4.0, 6.0, 8.0]);
    }

    #[test]
    fn a_vector_group_index_that_overflows_is_an_out_of_bounds_fault() {
        assert_eq!(vector_range(1, 4, 8), Ok(4..8));
        for index in [2, usize::MAX / 2, usize::MAX] {
            assert!(
                matches!(
                    vector_range(index, 4, 8),
                    Err(Fault::OutOfBounds {
                        what: "buffer",
                        len: 8,
                        ..
                    })
                ),
                "group index {index}"
            );
        }
    }

    #[test]
    fn a_vector_load_at_a_near_usize_max_element_index_is_a_typed_fault() {
        // _1 input, _2 group index, _3 v
        let vec4 = Ty::Vec {
            elem: Box::new(Ty::F32),
            lanes: 4,
        };
        let body = body_of(
            1,
            vec![buffer_ty(Ty::F32), Ty::Usize, vec4],
            vec![block(
                vec![
                    assign(2, Rvalue::Use(cusize(u64::MAX / 2))),
                    assign(
                        3,
                        Rvalue::VectorLoad {
                            place: element_of(1, 2),
                            align_bytes: 16,
                        },
                    ),
                ],
                Terminator::Return,
            )],
            [1, 1, 1],
        );
        let err = run(&body, [1, 1, 1], &mut [Buffer::from_f32s(&[0.0; 8])]).unwrap_err();
        assert!(
            matches!(
                err,
                InterpError::Fault {
                    fault: Fault::OutOfBounds {
                        what: "buffer",
                        len: 8,
                        ..
                    },
                    ..
                }
            ),
            "{err}"
        );
    }

    /// `u32` buffer of 16 words, one `lanes`-wide integer vector load at element `index` claiming `align_bytes`.
    fn u32_vector_load(index: u64, lanes: u32, align_bytes: u32) -> Body {
        // _1 input, _2 element index, _3 loaded vector
        body_of(
            1,
            vec![
                buffer_ty(Ty::U32),
                Ty::Usize,
                Ty::Vec {
                    elem: Box::new(Ty::U32),
                    lanes,
                },
            ],
            vec![block(
                vec![
                    assign(2, Rvalue::Use(cusize(index))),
                    assign(
                        3,
                        Rvalue::VectorLoad {
                            place: element_of(1, 2),
                            align_bytes,
                        },
                    ),
                ],
                Terminator::Return,
            )],
            [1, 1, 1],
        )
    }

    fn run_u32_vector_load(index: u64, lanes: u32, align_bytes: u32) -> Result<(), InterpError> {
        let words: Vec<u32> = (0..16).collect();
        run(
            &u32_vector_load(index, lanes, align_bytes),
            [1, 1, 1],
            &mut [Buffer::from_u32s(&words)],
        )
    }

    /// A vector load whose element index is not a multiple of the alignment it claims is a typed interpreter
    /// fault, so a wrong alignment proof fails a tier-1 test instead of a device. The same loads at an index that
    /// keeps the claim, and a load that claims only what it has, run.
    /// Mutation: drop the alignment check in the `Rvalue::VectorLoad` arm of `Interp::rvalue`; the refused loads
    /// below run to completion and this row goes red.
    #[test]
    fn vector_load_refuses_a_misaligned_index() {
        for (index, lanes, align_bytes) in [(2, 4, 16), (1, 2, 8), (6, 4, 16), (3, 4, 8)] {
            let error = run_u32_vector_load(index as u64, lanes, align_bytes)
                .expect_err("the claimed alignment does not hold");
            assert!(
                matches!(
                    &error,
                    InterpError::Fault {
                        fault: Fault::MisalignedVectorLoad { index: i, elem_bytes: 4, align_bytes: a },
                        ..
                    } if (*i, *a) == (index, align_bytes)
                ),
                "u32x{lanes} at element {index} claiming {align_bytes}: {error}"
            );
        }
        for (index, lanes, align_bytes) in
            [(4, 4, 16), (12, 4, 16), (2, 2, 8), (0, 4, 16), (1, 4, 4)]
        {
            run_u32_vector_load(index, lanes, align_bytes).unwrap_or_else(|e| {
                panic!("u32x{lanes} at element {index} claiming {align_bytes}: {e}")
            });
        }
    }

    /// The load reads the `lanes` words from the element index, whatever the alignment it proved: the lane values are
    /// the words, not the words of a group.
    #[test]
    fn an_integer_vector_load_reads_the_lanes_from_its_element_index() {
        // _1 input, _2 out, _3 index, _4 loaded, _5.._8 lanes
        let vec = Ty::Vec {
            elem: Box::new(Ty::U32),
            lanes: 2,
        };
        let body = body_of(
            2,
            vec![
                buffer_ty(Ty::U32),
                buffer_ty(Ty::U32),
                Ty::Usize,
                vec,
                Ty::U32,
                Ty::U32,
                Ty::Usize,
            ],
            vec![block(
                vec![
                    assign(3, Rvalue::Use(cusize(6))),
                    assign(
                        4,
                        Rvalue::VectorLoad {
                            place: element_of(1, 3),
                            align_bytes: 8,
                        },
                    ),
                    assign(
                        5,
                        Rvalue::VectorExtract {
                            vector: copy(4),
                            lane: 0,
                        },
                    ),
                    assign(
                        6,
                        Rvalue::VectorExtract {
                            vector: copy(4),
                            lane: 1,
                        },
                    ),
                    assign(7, Rvalue::Use(cusize(0))),
                    Statement::Assign(element_of(2, 7), Rvalue::Use(copy(5))),
                    assign(7, Rvalue::Use(cusize(1))),
                    Statement::Assign(element_of(2, 7), Rvalue::Use(copy(6))),
                ],
                Terminator::Return,
            )],
            [1, 1, 1],
        );
        let words: Vec<u32> = (100..116).collect();
        let mut buffers = [Buffer::from_u32s(&words), Buffer::from_u32s(&[0; 2])];
        run(&body, [1, 1, 1], &mut buffers).unwrap();
        assert_eq!(buffers[1].to_u32s().unwrap(), vec![106, 107]);
    }

    /// An alignment that no buffer binding can back is rejected by the verifier: not a power of two, below the
    /// element size, or above the binding alignment.
    /// Mutation: drop the `BUFFER_PARAM_ALIGN` bound in the verifier; the 32-byte claim verifies and this row goes red.
    #[test]
    fn a_vector_load_alignment_no_binding_can_back_is_rejected() {
        for align_bytes in [0, 2, 3, 12, 32, 64] {
            let error = u32_vector_load(0, 4, align_bytes)
                .verify()
                .expect_err("no binding backs this alignment");
            assert_eq!(
                error.kind,
                crate::VerifyErrorKind::VectorLoadAlignment {
                    align_bytes,
                    elem_bytes: 4
                },
                "{align_bytes}"
            );
        }
        for align_bytes in [4, 8, 16] {
            u32_vector_load(0, 4, align_bytes).verify().unwrap();
        }
    }

    /// Both integer vector-load fixtures the device rows dispatch compute what the scalar loads of the same words
    /// do, on the interpreter.
    #[test]
    fn the_integer_vector_load_fixtures_copy_their_words() {
        for case in crate::test_support::vector_load_cases() {
            let mut buffers = [
                Buffer::from_u32s(&case.input),
                Buffer::from_u32s(&vec![0; case.want.len()]),
            ];
            run(&case.body, [1, 1, 1], &mut buffers).unwrap();
            assert_eq!(
                buffers[1].to_u32s().unwrap(),
                case.want,
                "{}",
                case.body.name
            );
        }
    }

    /// `Rvalue::MulAdd` rounds once: on operands where `a * b` is inexact in f32, the fused probe stores
    /// `a.mul_add(b, c)` bit for bit and the unfused one `(a * b) + c`, and the two differ. Mutation: compute the
    /// interpreter's `MulAdd` as `a * b + c`; the fused probe reads the unfused value and this row goes red.
    #[test]
    fn a_mul_add_rounds_once() {
        let a = [1.0 + f32::EPSILON, 3.0, 0.1];
        let b = [1.0 - f32::EPSILON, 1.0 / 3.0, 10.0];
        let c = [-1.0, -1.0, -1.0];
        let run_probe = |fused: bool| {
            let body = crate::test_support::mul_add_probe_kernel(fused);
            let mut buffers = [
                Buffer::from_f32s(&a),
                Buffer::from_f32s(&b),
                Buffer::from_f32s(&c),
                Buffer::from_f32s(&[0.0; 3]),
            ];
            run(&body, [3, 1, 1], &mut buffers).expect("the probe runs");
            buffers[3].to_f32s().unwrap()
        };
        let bits = |values: &[f32]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        let fused: Vec<f32> = (0..3).map(|i| a[i].mul_add(b[i], c[i])).collect();
        let unfused: Vec<f32> = (0..3).map(|i| a[i] * b[i] + c[i]).collect();
        assert_ne!(
            bits(&fused),
            bits(&unfused),
            "the fixture separates the two"
        );
        assert_eq!(bits(&run_probe(true)), bits(&fused));
        assert_eq!(bits(&run_probe(false)), bits(&unfused));
    }

    /// Aligned 4, 8, and 16-byte async copies transfer contiguous global slice elements into LDS.
    #[test]
    fn async_copy_aligned_4_8_16_bytes() {
        use crate::AsyncCopyCache;

        for (bytes, cache) in [
            (4u8, AsyncCopyCache::CacheAll),
            (8u8, AsyncCopyCache::CacheAll),
            (16u8, AsyncCopyCache::CacheAll),
            (16u8, AsyncCopyCache::BypassL1),
        ] {
            let count = (bytes / 4) as usize;
            // _1: &[u32], _2: &mut [u32], _3: src_idx, _4: val, _5: out_idx
            let mut stmts = vec![
                assign(3, Rvalue::Use(cusize(count as u64))),
                Statement::AsyncCopyGlobalToLds {
                    dst_array: 0,
                    dst_idx: cusize(count as u64),
                    src: element_of(1, 3),
                    bytes,
                    cache,
                    predicate: None,
                },
                Statement::AsyncCommitGroup,
                Statement::AsyncWaitGroup { max_pending: 0 },
            ];
            for k in 0..count {
                stmts.push(assign(5, Rvalue::Use(cusize(k as u64))));
                stmts.push(assign(
                    4,
                    Rvalue::WorkgroupLocalRead {
                        array: 0,
                        idx: cusize((count + k) as u64),
                    },
                ));
                stmts.push(Statement::Assign(element_of(2, 5), Rvalue::Use(copy(4))));
            }
            let mut body = body_of(
                2,
                vec![
                    buffer_ty(Ty::U32),
                    buffer_ty(Ty::U32),
                    Ty::Usize,
                    Ty::U32,
                    Ty::Usize,
                ],
                vec![block(stmts, Terminator::Return)],
                [1, 1, 1],
            );
            body.workgroup_locals.push(WorkgroupLocalDecl {
                elem_ty: Ty::U32,
                len: 16,
            });
            let input: Vec<u32> = (10..26).collect();
            let mut buffers = [
                Buffer::from_u32s(&input),
                Buffer::from_u32s(&vec![0; count]),
            ];
            run(&body, [1, 1, 1], &mut buffers).expect("aligned async copy runs");
            assert_eq!(
                buffers[1].to_u32s().unwrap(),
                input[count..2 * count],
                "{bytes}B {cache:?}"
            );
        }
    }

    /// Packed `F16 -> U32` and `BF16 -> U32` async copies preserve exact 16-bit bit patterns.
    #[test]
    fn async_copy_packed_f16_and_bf16_into_u32_preserves_bits() {
        use crate::AsyncCopyCache;

        let values = [1.0f32, -2.5, 0.25, 3.5, -0.5, 4.0, 7.0, -8.25];
        for (src_ty, buf, expected) in [
            (
                Ty::F16,
                Buffer::from_halves(Ty::F16, &values),
                (0..4)
                    .map(|i| {
                        u32::from(f32_to_f16(values[2 * i]))
                            | (u32::from(f32_to_f16(values[2 * i + 1])) << 16)
                    })
                    .collect::<Vec<u32>>(),
            ),
            (
                Ty::BF16,
                Buffer::from_halves(Ty::BF16, &values),
                (0..4)
                    .map(|i| {
                        u32::from(f32_to_bf16(values[2 * i]))
                            | (u32::from(f32_to_bf16(values[2 * i + 1])) << 16)
                    })
                    .collect::<Vec<u32>>(),
            ),
        ] {
            let mut stmts = vec![
                assign(3, Rvalue::Use(cusize(0))),
                Statement::AsyncCopyGlobalToLds {
                    dst_array: 0,
                    dst_idx: cusize(0),
                    src: element_of(1, 3),
                    bytes: 16,
                    cache: AsyncCopyCache::BypassL1,
                    predicate: None,
                },
                Statement::AsyncCommitGroup,
                Statement::AsyncWaitGroup { max_pending: 0 },
            ];
            for k in 0..4u64 {
                stmts.push(assign(5, Rvalue::Use(cusize(k))));
                stmts.push(assign(
                    4,
                    Rvalue::WorkgroupLocalRead {
                        array: 0,
                        idx: cusize(k),
                    },
                ));
                stmts.push(Statement::Assign(element_of(2, 5), Rvalue::Use(copy(4))));
            }
            let mut body = body_of(
                2,
                vec![
                    buffer_ty(src_ty.clone()),
                    buffer_ty(Ty::U32),
                    Ty::Usize,
                    Ty::U32,
                    Ty::Usize,
                ],
                vec![block(stmts, Terminator::Return)],
                [1, 1, 1],
            );
            body.workgroup_locals.push(WorkgroupLocalDecl {
                elem_ty: Ty::U32,
                len: 8,
            });
            let mut buffers = [buf, Buffer::from_u32s(&[0; 4])];
            run(&body, [1, 1, 1], &mut buffers).expect("packed async copy runs");
            assert_eq!(buffers[1].to_u32s().unwrap(), expected, "{src_ty:?}");
        }
    }

    /// A false-predicated async copy with an OOB source index zero-fills LDS without faulting, and misaligned
    /// active copies raise `Fault::MisalignedAsyncCopy`.
    #[test]
    fn async_copy_false_predicate_oob_zero_fills_and_misaligned_faults() {
        use crate::AsyncCopyCache;

        // Pre-fill LDS with sentinel 0xCAFE_BABE, then run false-predicated OOB copy at src_idx = 100.
        let mut stmts = vec![];
        for k in 0..4u64 {
            stmts.push(Statement::WorkgroupLocalWrite {
                array: 0,
                idx: cusize(k),
                value: cu32(0xCAFE_BABE),
            });
        }
        stmts.extend([
            assign(3, Rvalue::Use(cusize(100))),
            Statement::AsyncCopyGlobalToLds {
                dst_array: 0,
                dst_idx: cusize(0),
                src: element_of(1, 3),
                bytes: 16,
                cache: AsyncCopyCache::BypassL1,
                predicate: Some(Operand::Const(Constant::Bool(false))),
            },
            Statement::AsyncCommitGroup,
            Statement::AsyncWaitGroup { max_pending: 0 },
        ]);
        for k in 0..4u64 {
            stmts.push(assign(5, Rvalue::Use(cusize(k))));
            stmts.push(assign(
                4,
                Rvalue::WorkgroupLocalRead {
                    array: 0,
                    idx: cusize(k),
                },
            ));
            stmts.push(Statement::Assign(element_of(2, 5), Rvalue::Use(copy(4))));
        }
        let mut body = body_of(
            2,
            vec![
                buffer_ty(Ty::U32),
                buffer_ty(Ty::U32),
                Ty::Usize,
                Ty::U32,
                Ty::Usize,
            ],
            vec![block(stmts, Terminator::Return)],
            [1, 1, 1],
        );
        body.workgroup_locals.push(WorkgroupLocalDecl {
            elem_ty: Ty::U32,
            len: 4,
        });
        let mut buffers = [Buffer::from_u32s(&[1, 2, 3, 4]), Buffer::from_u32s(&[9; 4])];
        run(&body, [1, 1, 1], &mut buffers).expect("false-predicated OOB copy zero-fills");
        assert_eq!(buffers[1].to_u32s().unwrap(), vec![0, 0, 0, 0]);

        // Misaligned active source index (`src_idx = 1` of u32 for 16-byte copy) faults.
        let mut mis_src = body_of(
            1,
            vec![buffer_ty(Ty::U32), Ty::Usize],
            vec![block(
                vec![
                    assign(2, Rvalue::Use(cusize(1))),
                    Statement::AsyncCopyGlobalToLds {
                        dst_array: 0,
                        dst_idx: cusize(0),
                        src: element_of(1, 2),
                        bytes: 16,
                        cache: AsyncCopyCache::BypassL1,
                        predicate: None,
                    },
                    Statement::AsyncCommitGroup,
                    Statement::AsyncWaitGroup { max_pending: 0 },
                ],
                Terminator::Return,
            )],
            [1, 1, 1],
        );
        mis_src.workgroup_locals.push(WorkgroupLocalDecl {
            elem_ty: Ty::U32,
            len: 8,
        });
        let err = run(&mis_src, [1, 1, 1], &mut [Buffer::from_u32s(&[0; 8])]).unwrap_err();
        assert!(
            matches!(
                err,
                InterpError::Fault {
                    fault: Fault::MisalignedAsyncCopy {
                        what: "buffer",
                        index: 1,
                        elem_bytes: 4,
                        copy_bytes: 16,
                    },
                    ..
                }
            ),
            "{err}"
        );
    }
}
