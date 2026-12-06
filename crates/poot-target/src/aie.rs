//! The AMD XDNA (AIE) compilation target: its typed identity and the limits a plan is admitted
//! against (POOT-664, spec 1002).
//!
//! An AIE target is not a GPU: one core runs a sequential loop, the IRON harness moves data between host
//! buffers and tile memory, and there is no thread grid, workgroup memory, barrier or subgroup. So it
//! has its own descriptor instead of borrowing the GPU-shaped [`crate::DeviceCaps`] fields, and a limit
//! nobody measured is [`Queried::Unknown`], never a plausible number.

use crate::{BufferStorage, ElementKind, MatrixUnits, Queried};

/// The AIE core instruction set a core object is compiled for (`llc --march=`).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum AieIsa {
    /// XDNA2 (Strix Point/Halo): the `aie2p` core.
    Aie2p,
}

impl AieIsa {
    /// The Peano `--march` value.
    pub const fn march(self) -> &'static str {
        match self {
            AieIsa::Aie2p => "aie2p",
        }
    }
}

/// The platform a linked artifact is built for and loaded on: the shim/array geometry the IRON link
/// recipe targets. A linked artifact for one platform does not load on another.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum AiePlatform {
    /// The XDNA2 NPU (IRON's `npu2` device).
    Npu2,
}

impl AiePlatform {
    /// The platform's name inside link-recipe and cache identities.
    pub const fn name(self) -> &'static str {
        match self {
            AiePlatform::Npu2 => "npu2",
        }
    }
}

/// The unit an AIE data mover transfers: a FIFO buffer, and every run of consecutive elements a shim
/// transfer moves, is a whole number of these.
pub const AIE_TRANSFER_BYTES: usize = 4;

/// An element kind the AIE core ABI moves, each as stored: a value is never widened to cross the ABI. A
/// closed enum, so a binding, a host arena or a FIFO of any other kind cannot be written down.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub enum AieElement {
    /// 32-bit IEEE float.
    F32,
    /// 32-bit signed integer.
    I32,
    /// bfloat16, two to a transfer unit.
    Bf16,
}

impl AieElement {
    /// The element kind a core's buffer parameter has.
    pub const fn kind(self) -> ElementKind {
        match self {
            AieElement::F32 => ElementKind::F32,
            AieElement::I32 => ElementKind::I32,
            AieElement::Bf16 => ElementKind::Bf16,
        }
    }

    /// The element of `kind`; `None` for a kind the core ABI does not move.
    pub const fn from_kind(kind: ElementKind) -> Option<Self> {
        match kind {
            ElementKind::F32 => Some(AieElement::F32),
            ElementKind::I32 => Some(AieElement::I32),
            ElementKind::Bf16 => Some(AieElement::Bf16),
            ElementKind::F16 | ElementKind::RawBytes => None,
        }
    }

    /// The storage of a bound buffer of this element: dense, its logical dtype the element's own.
    pub const fn storage(self) -> BufferStorage {
        match self {
            AieElement::F32 => BufferStorage::f32(),
            AieElement::I32 => BufferStorage::i32(),
            AieElement::Bf16 => BufferStorage::bf16(),
        }
    }

    /// The element whose [`AieElement::storage`] is exactly `storage`: a packed, widened or reinterpreted
    /// buffer is none, although its words are as wide.
    pub fn from_storage(storage: BufferStorage) -> Option<Self> {
        Self::from_kind(storage.element()).filter(|element| element.storage() == storage)
    }

    /// Bytes of one element.
    pub const fn byte_width(self) -> usize {
        self.kind().byte_width()
    }

    /// The fewest elements a data mover transfers: those of one [`AIE_TRANSFER_BYTES`] unit.
    pub const fn transfer_elements(self) -> u64 {
        (AIE_TRANSFER_BYTES / self.byte_width()) as u64
    }
}

/// An AIE compilation target's identity. A closed enum: each variant fixes the ISA, the platform/link
/// ABI and its revision, so every id names a target the compiler emits for (adding one forces every
/// match on it). A product or model name never chooses a lowering; this does. A runtime device
/// instance's identity is separate.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum AieTargetId {
    /// XDNA2: `aie2p` cores on the `npu2` platform.
    Xdna2,
}

impl AieTargetId {
    /// The core instruction set this target's kernels are compiled for.
    pub const fn isa(self) -> AieIsa {
        match self {
            AieTargetId::Xdna2 => AieIsa::Aie2p,
        }
    }

    /// The platform whose link ABI this target's artifacts use.
    pub const fn platform(self) -> AiePlatform {
        match self {
            AieTargetId::Xdna2 => AiePlatform::Npu2,
        }
    }

    /// The matrix units of this target's cores ([`MatrixUnits::aie`]).
    pub fn matrix_units(self) -> MatrixUnits {
        MatrixUnits::aie(self.isa())
    }

    /// Revision of the host/core binding and link-recipe ABI poot lowers to for this target. A loader
    /// refuses an artifact whose revision it does not implement.
    pub const fn abi_revision(self) -> u32 {
        match self {
            AieTargetId::Xdna2 => 2,
        }
    }

    /// The identity's canonical text, as it enters cache keys.
    pub fn canonical(&self) -> String {
        format!(
            "aie:isa={}:platform={}:abi={}",
            self.isa().march(),
            self.platform().name(),
            self.abi_revision()
        )
    }
}

/// What an AIE target offers a plan. Every bound is [`Queried`]: measured by the XDNA runtime, or
/// `Unknown`. Admission refuses a plan whose requirement it cannot bound (a limit is never guessed).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct AieCaps {
    /// The target these limits describe.
    pub target: AieTargetId,
    /// Bytes of tile-local data memory one core may reserve for its FIFO buffers and scratch. Not GPU
    /// LDS: it is a different resource with a different owner.
    pub tile_local_bytes: Queried<u32>,
    /// How many host buffer objects one kernel invocation may bind.
    pub host_bindings: Queried<u32>,
    /// The largest instruction (transfer-descriptor) stream a loaded kernel may carry, in bytes.
    pub instruction_bytes: Queried<u64>,
    /// Bytes of device-visible host memory the program's buffer objects may total.
    pub memory_budget_bytes: Queried<u64>,
    /// What one region artifact (one xclbin, one hardware context) may hold.
    pub region: RegionLimits,
    /// The widths of a model step (rows times tokens) the device was configured to prepare: one set of region
    /// artifacts per width. A step of another width is refused before any lowering. The operator states them when
    /// it opens the device; none is the empty set.
    pub step_widths: crate::StepWidths,
    /// The matrix units of the target's cores ([`AieTargetId::matrix_units`]): what the planner's operand
    /// precision pass narrows a matmul into, as it reads [`crate::DeviceCaps::matrix_units`] on a GPU. It is
    /// the core ISA's, so nothing is queried.
    pub matrix_units: MatrixUnits,
}

/// The bounds of one region artifact: how many planned equations a partition can run at once and how many
/// streams its array and each tile can open. A region holds one equation per compute tile, so these decide
/// where `package` closes a region. Every bound is [`Queried`]: a bound nobody measured refuses a region
/// that needs it, never a plausible number.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct RegionLimits {
    /// Compute tiles of the partition a region links into: one planned equation runs on each.
    pub compute_tiles: Queried<u32>,
    /// DMA input channels of one compute tile: the most streams one equation may read.
    pub tile_input_channels: Queried<u32>,
    /// DMA output channels of one compute tile: the most streams one equation may write.
    pub tile_output_channels: Queried<u32>,
    /// Host-to-array streams the shim tiles open for one region: every distinct value it reads from outside
    /// is one, however many equations read it.
    pub host_input_streams: Queried<u32>,
    /// Array-to-host streams the shim tiles open for one region: every value the region returns is one.
    pub host_output_streams: Queried<u32>,
    /// The most loops of more than one element a shim transfer may have.
    pub shim_transfer_loops: Queried<u32>,
    /// The most times the outermost loop of a four-loop shim transfer may run. The shim repeats the three
    /// loops inside it, and past this many repeats a transfer can deliver wrong elements without a fault.
    pub shim_four_loop_repeats: Queried<u32>,
    /// The longest a loop inside the outermost one of a shim transfer may be, and a single strided loop, when
    /// the transfer is not one run of consecutive elements (one that is may be any length). The loops are the
    /// ones the toolchain is given, whether or not two of them continue one another.
    pub shim_loop_elements: Queried<u32>,
    /// The largest element stride of a loop of a shim transfer.
    pub shim_stride_elements: Queried<u32>,
    /// The most work one compute tile is given in one invocation, so that the run ends before it is cut off
    /// as hung: the multiply-adds of a contraction core, plus two for each output element in each of its
    /// runs of the contracted extent.
    pub core_work_per_run: Queried<u64>,
}
