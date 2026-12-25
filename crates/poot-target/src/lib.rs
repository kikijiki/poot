//! [`DeviceCaps`]: the device-capability descriptor the runtime measures once and the planner and
//! codegen read (target-architecture.md section 2, card 522). A leaf crate: nothing here depends on a
//! compiler or runtime crate; every other poot crate may depend on it, never the reverse
//! ([[sound-architecture-over-convenience]]).
//!
//! [`Backend`] is the one lowering-backend enum every crate reads (moved here from `poot-graph-plan`,
//! card 522 review): most of the planner is backend-neutral; the NVPTX-only kernels (tensor-core gemm,
//! spec 025) and the AMD `AmdArch`-carrying arm are gated on it. [`AmdArch`] is the AMD GPU codegen
//! target (gfx code, wavefront, tensor-core family), derived at runtime from the HSA-reported ISA name.
//! What the planner needs to make a device rule - the buffer limit, LDS size, grid caps, watchdog
//! budget, tensor-core support and known miscompiles - is a [`DeviceCaps`] value, filled once per real
//! device by that device's runtime crate (`device_caps()`) and threaded by the caller to every
//! planner entry point (card 522); a caller with no measured device yet (a test, or the
//! plan-summary corpus) uses a documented fixture default instead.
//!
//! [`BufferStorage`]: a device buffer's storage contract (element kind, logical dtype, layout), shared by
//! every runtime's buffer handle and by the planner's per-value storage record (card 527).

mod access;
mod aie;
pub mod calibration;
pub mod dram_channels;
mod kernel_compiler;
mod matrix;
mod memory;
mod register_file;
mod step_widths;
mod storage;
mod vpu;
use std::num::NonZeroU64;

pub use access::ArgAccess;
pub use aie::{AIE_TRANSFER_BYTES, AieCaps, AieElement, AieTargetId, RegionLimits};
pub use kernel_compiler::KernelCompiler;
pub use matrix::{
    AmdTensorCore, CooperativeMatrixConfig, FragmentConfig, FragmentDtype, FragmentLayout,
    FragmentShape, IntFragmentConfig, LaneMap, MatrixUnits, OperandNarrowing, RoundingConversions,
};
pub use memory::{
    LinkCalibration, LinkCost, MemoryDomain, MemoryTopology, PciAddress, ShareMechanism,
    ShareMechanisms,
};
pub use register_file::{RegisterBudget, RegisterFile};
pub use step_widths::{NotAPowerOfTwo, StepWidths};
pub use storage::{BufferStorage, ElementKind, LogicalDType, StorageLayout, ViewError};
pub use vpu::{NarrowingContract, VendorCompilerId, VpuCaps, VpuTargetId};

/// The GPU lowering backend. Most of `plan_eqn` is backend-neutral; the NVPTX-only kernels (tensor-core
/// gemm, spec 025) are gated on this so the SPIR-V/wgpu path keeps the portable kernel.
///
/// A GPU backend only: an AIE target is not a variant here, so a plan, a capability descriptor and a
/// backend tag can never disagree about which kind of device they describe (POOT-1117). The AIE identity
/// is [`AieTargetId`]; [`TargetId`] names either.
///
/// ```compile_fail,E0599
/// // An AIE target is not a GPU `Backend`: there is no value that pairs one with GPU `DeviceCaps`.
/// let _ = poot_target::Backend::Aie(poot_target::AieTargetId::Xdna2);
/// ```
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Backend {
    /// NVIDIA GPUs, lowered to PTX.
    Nvptx,
    /// Any Vulkan device, lowered to SPIR-V (the wgpu and raw-Vulkan executors).
    SpirvVulkan,
    /// ROCm/AMDGPU executor. Carries the per-device arch (gfx code, wavefront, tensor-core family) so
    /// `plan_eqn` can gate the WMMA path on the arch's [`MatrixUnits`] (spec 130).
    AmdGcn(AmdArch),
}

impl Backend {
    /// The width in bits of the `usize` this backend's generated kernels index with: every element and word
    /// offset a kernel computes is that wide. PTX and AMDGPU kernels index with `i64`; SPIR-V for Vulkan
    /// lowers `usize` to `i32` (`poot-codegen`'s `usize_llty`, which a codegen test keeps equal to this), so
    /// a `u32`-word index past `u32::MAX` (~16 GiB) wraps there.
    pub const fn index_bits(self) -> u32 {
        match self {
            Backend::Nvptx | Backend::AmdGcn(_) => 64,
            Backend::SpirvVulkan => 32,
        }
    }

    /// The largest `u32`-word count a kernel of this backend addresses in its index type
    /// ([`Self::index_bits`]): `2^32 - 1` words (~16 GiB) on Vulkan, the whole `u64` range on PTX and ROCm.
    pub const fn max_word_offset(self) -> u64 {
        match self.index_bits() {
            64 => u64::MAX,
            bits => (1u64 << bits) - 1,
        }
    }
}

/// What a kernel, a plan or a refusal is for, by identity: a GPU lowering backend, an AIE target or a VPU target. The
/// capability descriptor that goes with it is the compiler's `Target`; this is the tag without the limits.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum TargetId {
    /// A GPU lowering backend.
    Gpu(Backend),
    /// An AMD XDNA NPU: one core runs a sequential loop and a typed link recipe moves the data (POOT-664).
    /// Its limits are [`AieCaps`], not [`DeviceCaps`].
    Aie(AieTargetId),
    /// An Intel NPU: the vendor graph compiler compiles the OpenVINO graph poot emits (POOT-1159). Its
    /// capabilities are [`VpuCaps`], not [`DeviceCaps`].
    Vpu(VpuTargetId),
}

impl TargetId {
    /// The stable name a calibration table keys a device class by: `nvptx`, `spirv-vulkan`,
    /// `amdgcn-<gfx code>`. `None` for a target with no memory-bandwidth ceiling to calibrate (an NPU).
    pub fn calibration_label(self) -> Option<String> {
        match self {
            TargetId::Gpu(Backend::Nvptx) => Some("nvptx".to_string()),
            TargetId::Gpu(Backend::SpirvVulkan) => Some("spirv-vulkan".to_string()),
            TargetId::Gpu(Backend::AmdGcn(arch)) => Some(format!("amdgcn-{}", arch.mcpu())),
            TargetId::Aie(_) | TargetId::Vpu(_) => None,
        }
    }
}

impl From<Backend> for TargetId {
    fn from(backend: Backend) -> Self {
        TargetId::Gpu(backend)
    }
}

impl From<AieTargetId> for TargetId {
    fn from(target: AieTargetId) -> Self {
        TargetId::Aie(target)
    }
}

impl From<VpuTargetId> for TargetId {
    fn from(target: VpuTargetId) -> Self {
        TargetId::Vpu(target)
    }
}

/// A short, `Copy` ASCII holder for an AMD gfx code (e.g. `"gfx1151"`); the inline buffer keeps
/// [`AmdArch`] `Copy`.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct GfxCode {
    buf: [u8; 16],
    len: u8,
}

impl GfxCode {
    /// Panics if `s` exceeds the 16-byte inline buffer (no real gfx code is that long).
    pub fn new(s: &str) -> Self {
        let bytes = s.as_bytes();
        assert!(bytes.len() <= 16, "gfx code too long: {s:?}");
        let mut buf = [0u8; 16];
        buf[..bytes.len()].copy_from_slice(bytes);
        GfxCode {
            buf,
            len: bytes.len() as u8,
        }
    }
    /// The gfx code as text, e.g. `gfx1151`.
    pub fn as_str(&self) -> &str {
        std::str::from_utf8(&self.buf[..self.len as usize]).unwrap_or("")
    }
}

impl std::fmt::Debug for GfxCode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.as_str())
    }
}

/// An AMD GPU codegen target: the `-mcpu` gfx code plus wavefront size and matrix-unit family.
/// Derived at runtime from the HSA-reported ISA name and wavefront size ([`AmdArch::from_isa_name`]).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub struct AmdArch {
    gfx: GfxCode,
    /// Wavefront size (32 or 64), from the runtime-detected value.
    pub wave: u32,
    /// Hardware matrix-core family lowered for this `(gfx, wave)` pair.
    pub tensor_core: AmdTensorCore,
}

/// Error classifying a runtime ISA name into an [`AmdArch`].
#[derive(Debug, thiserror::Error)]
pub enum ArchError {
    /// The ISA name carries no `gfx` token to classify.
    #[error("could not find a gfx code in AMD ISA name {isa:?}")]
    NoGfxCode {
        /// The ISA name the runtime reported.
        isa: String,
    },
}

impl AmdArch {
    /// The gfx1151 (Strix Halo, Radeon 8060S) descriptor: RDNA3.5, wave32, WMMA 16x16x16.
    pub fn gfx1151() -> Self {
        Self::new("gfx1151", 32)
    }

    /// The `-mcpu` string, e.g. `"gfx1151"` or `"gfx942"`.
    pub fn mcpu(&self) -> &str {
        self.gfx.as_str()
    }

    /// Build a descriptor from an explicit gfx code and wavefront size.
    pub fn new(gfx: &str, wave: u32) -> Self {
        AmdArch {
            gfx: GfxCode::new(gfx),
            wave,
            tensor_core: AmdTensorCore::from_gfx(gfx, wave),
        }
    }

    /// The matrix units of this gfx code and wavefront size ([`MatrixUnits::amd`]).
    pub fn matrix_units(&self) -> MatrixUnits {
        MatrixUnits::amd(self.mcpu(), self.wave)
    }

    /// The register file of this gfx code and wavefront size ([`RegisterFile::amd`]), `Unknown` for a part it
    /// does not record.
    pub fn register_file(&self) -> Queried<RegisterFile> {
        RegisterFile::amd(self.mcpu(), self.wave).map_or(Queried::Unknown, Queried::Known)
    }

    /// Whether this AMD architecture supports 4-way 8-bit integer dot-accumulate instructions
    /// (`dot7-insts` on `gfx11*`/`gfx12*`, or `dot1-insts` on `gfx906`/`gfx908`/`gfx90a`/`gfx94*`/`gfx103*`).
    pub fn supports_integer_dot_product(&self) -> bool {
        let Some(suffix) = self.mcpu().strip_prefix("gfx") else {
            return false;
        };
        suffix.starts_with("11")
            || suffix.starts_with("12")
            || suffix.starts_with("94")
            || suffix.starts_with("103")
            || matches!(suffix, "906" | "908" | "90a")
    }

    /// Derive a descriptor from an HSA-reported ISA name (`"amdgcn-amd-amdhsa--gfx1151"` or a bare
    /// `"gfx1151"`) plus the wavefront size. Returns [`ArchError::NoGfxCode`] if no `gfx<...>` token is
    /// present.
    pub fn from_isa_name(isa: &str, wave: u32) -> Result<Self, ArchError> {
        let gfx = parse_gfx(isa).ok_or_else(|| ArchError::NoGfxCode {
            isa: isa.to_string(),
        })?;
        Ok(AmdArch::new(gfx, wave))
    }
}

/// Extract the `gfx<digits><suffix>` token from an ISA name (`amdgcn-amd-amdhsa--gfx1151` ->
/// `gfx1151`). The suffix can be a letter (`gfx90a`) or feature flags after a `:` (stripped).
fn parse_gfx(isa: &str) -> Option<&str> {
    let start = isa.find("gfx")?;
    let rest = &isa[start..];
    // `gfx` + alphanumerics; stop at the first non-alphanumeric (`:`, `-`, end).
    let end = rest[3..]
        .find(|c: char| !c.is_ascii_alphanumeric())
        .map(|i| i + 3)
        .unwrap_or(rest.len());
    Some(&rest[..end])
}

/// A device property the runtime either measured (or took from a documented API guarantee) or whose API
/// does not expose it. `Unknown` is never a guess: a validator that needs the property refuses a plan
/// it cannot prove rather than assume a value.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Queried<T> {
    /// The measured (or API-guaranteed) value.
    Known(T),
    /// This API gives no way to read the property on this device.
    Unknown,
}

impl<T> Queried<T> {
    /// The value, or `None` where the device did not report one.
    pub fn known(self) -> Option<T> {
        match self {
            Queried::Known(value) => Some(value),
            Queried::Unknown => None,
        }
    }
}

/// Whether a device runs subgroup (warp/wavefront) collectives, and the lane counts one can have.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SubgroupSupport {
    /// Queried and confirmed absent.
    Absent,
    /// Compute shaders run subgroup shuffles, and a workgroup whose X extent is a multiple of `max_size` runs
    /// as full subgroups of consecutive `LocalX` lanes. A subgroup has between `min_size` and `max_size` lanes
    /// (equal where the size is fixed). Each runtime reports it where its API gives that guarantee: PTX and
    /// ROCm from the fixed warp or wavefront size, raw Vulkan from the compute stage's supported subgroup
    /// operations (a shuffling pipeline requires full subgroups), wgpu from the granted `SUBGROUP` feature.
    Present {
        /// The smallest subgroup the device can run.
        min_size: u32,
        /// The largest subgroup the device can run.
        max_size: u32,
    },
}

/// The iGPU display watchdog can kill a dispatch that runs too long (Strix Halo RADV, card 163); no
/// other backend in this workspace has one. Each field is the per-dispatch work budget (in the unit the
/// op family already chunks on) that family reads to decide whether to split into several dispatches.
/// `None` on [`DeviceCaps::watchdog_budget`] means this device has no such budget.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct WatchdogBudget {
    /// Output elements for an unchunked scatter-update / dynamic-update-slice dispatch (card 159).
    pub scatter_update_work: u64,
    /// Multiply-accumulates (`rows * out * K`) for an unsplit scalar register-tiled packed contraction.
    /// Above it the plan is several dispatches over disjoint tile ranges (POOT-1263).
    pub packed_tiled_work: u64,
    /// Multiply-accumulates (`rows * out * K`) for an unsplit matrix-unit (`Schedule::FragmentTiled`)
    /// contraction. Above it the plan is several dispatches over disjoint tile ranges (POOT-1778).
    pub fragment_tiled_work: u64,
    /// Key-value multiply-accumulates (`rows * keys * (dk + dv)`) for an unsplit streaming attention. Above it
    /// the plan is several dispatches over disjoint runs of rows (POOT-1313).
    pub attention_work: u64,
}

/// Hardware/driver defects the planner must route around by construction. `None` means "not known to be
/// present on this device"; a runtime records only a defect it has confirmed for its device family, and
/// a device that has never been checked keeps `None` rather than guessing.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct KnownMiscompiles {
    /// RADV: the LDS-cooperative tiled GEMM produces wrong, non-deterministic output at or above this
    /// many workgroups in one dispatch (card 095). `None` on a device with no confirmed ceiling.
    pub tiled_gemm_max_workgroups: Option<u32>,
}

impl KnownMiscompiles {
    /// No confirmed defect: the state of a device nobody found one on.
    pub const NONE: Self = Self {
        tiled_gemm_max_workgroups: None,
    };
}

/// The optional shader features a device was opened with: what its runtime requested and the device granted,
/// out of those poot's generated kernels can declare. The planner's resource validation refuses a kernel whose
/// body needs one the device was not opened with; a runtime that compiles without a shader-feature concept
/// (PTX, HSA) reports what its target hardware supports.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct ShaderFeatures {
    /// 64-bit float arithmetic.
    pub float64: bool,
    /// 4-way 8-bit integer dot-accumulate (`dp4a`, `sudot4`/`sdot4`, or `SPV_KHR_integer_dot_product` + `Int8`).
    pub integer_dot_product: bool,
}

impl ShaderFeatures {
    /// Every feature present: a runtime whose target hardware and code generator support every optional shader feature.
    pub const ALL: Self = Self {
        float64: true,
        integer_dot_product: true,
    };
}

/// Native two-byte float storage and lane support per dtype (POOT-1778).
///
/// Raw Vulkan devices with `storageBuffer16BitAccess` and `shaderFloat16` support native `F16` (`half`)
/// storage buffers and elementwise/narrowing lanes (`Self::F16_ONLY`) while `CodegenTarget::SpirvVulkan`
/// refuses `Ty::BF16`. ROCm and PTX support both (`Self::BOTH`); wgpu keeps `Self::NONE`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct TwoByteFloats {
    /// Native `F16` (`half`) storage buffers and lanes.
    pub f16: bool,
    /// Native `BF16` (`bfloat`) storage buffers and lanes.
    pub bf16: bool,
}

impl TwoByteFloats {
    /// Neither `F16` nor `BF16` native two-byte float storage.
    pub const NONE: Self = Self {
        f16: false,
        bf16: false,
    };

    /// Native `F16` storage only (`BF16` remains packed or refused).
    pub const F16_ONLY: Self = Self {
        f16: true,
        bf16: false,
    };

    /// Native `F16` and `BF16` storage.
    pub const BOTH: Self = Self {
        f16: true,
        bf16: true,
    };

    /// Whether this device natively supports two-byte float storage for `dtype`.
    pub const fn supports(self, dtype: FragmentDtype) -> bool {
        match dtype {
            FragmentDtype::F16 => self.f16,
            FragmentDtype::Bf16 => self.bf16,
        }
    }
}

/// How a device holds an E4M3FN tensor.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum E4m3Storage {
    /// No E4M3FN storage: only the packed-lane row gather reads an E4M3FN table (as row-padded `u32` words,
    /// like the BF16 one).
    None,
    /// A native one-byte element.
    Native,
    /// Four elements per `u32` word (SPIR-V has no byte lane).
    PackedLanes,
}

/// Whether a device guarantees that every workgroup of a cooperative grid can run concurrently
/// (co-resident), as reported by its driver at open (POOT-1070, spec POOT-1069, ADR-0034).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum CooperativeLaunch {
    /// The driver offers no cooperative-launch co-residency guarantee (wgpu, raw Vulkan, or a
    /// ROCm/CUDA device whose driver reports cooperative launch unsupported).
    Unsupported,
    /// The driver guarantees co-residency across `compute_units` cooperative compute units (CUDA
    /// SMs when `CU_DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH != 0`, or HSA cooperative CUs from
    /// `HSA_AMD_AGENT_INFO_COOPERATIVE_COMPUTE_UNIT_COUNT` when
    /// `HSA_AMD_AGENT_INFO_COOPERATIVE_QUEUES` is true).
    Supported {
        /// Compute units enabled for cooperative launches (`> 0`).
        compute_units: u32,
    },
}

impl CooperativeLaunch {
    /// The driver-reported cooperative compute-unit count when cooperative launch is supported,
    /// or `None` when unsupported.
    pub const fn compute_units(self) -> Option<u32> {
        match self {
            CooperativeLaunch::Unsupported => None,
            CooperativeLaunch::Supported { compute_units } => Some(compute_units),
        }
    }
}

/// A device-capability descriptor: measured once by the runtime and read by the planner and codegen
/// instead of hard-coded per-backend constants (card 522, R469-006, R468-014).
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct DeviceCaps {
    /// The largest single buffer allocation this device and its driver are safe to use, in bytes. Not
    /// always the raw device maximum: a driver can wedge below its own advertised limit (RADV; see
    /// [`AMD_RADV_SAFE_MAX_BUFFER_BYTES`]).
    pub max_buffer_bytes: u64,
    /// Workgroup-local (LDS/shared-memory) budget, in bytes, one dispatch may use.
    pub lds_bytes: u32,
    /// The largest workgroup extent per dimension (`[x, y, z]`, in invocations).
    pub max_workgroup_size: [u32; 3],
    /// The largest workgroup, in invocations (`x * y * z`), which can be below the product of the
    /// per-dimension limits.
    pub max_workgroup_invocations: u32,
    /// Subgroup (warp/wavefront) support, as the device reports it.
    pub subgroup: Queried<SubgroupSupport>,
    /// The per-dimension dispatch grid ceiling (`gridDim.{x,y,z}` or the HSA/CUDA equivalent).
    pub max_grid: [u32; 3],
    /// The iGPU display-watchdog chunk budgets, or `None` on a device with no such watchdog.
    pub watchdog_budget: Option<WatchdogBudget>,
    /// The matrix units this device exposes to the planner, `Unknown` where the API cannot tell.
    pub matrix_units: Queried<MatrixUnits>,
    /// The registers a lane and a workgroup hold, `Unknown` where the API cannot tell. The planner sizes what a
    /// tiled kernel keeps in registers across its loops against it (POOT-1447).
    pub register_file: Queried<RegisterFile>,
    /// Confirmed hardware/driver defects this device is known to have.
    pub known_miscompiles: KnownMiscompiles,
    /// Compute units (AMD CUs, NVIDIA SMs): how many workgroups the device runs side by side. `Unknown`
    /// where the backend exposes no query; the planner's launch policies size their grids against a known
    /// count and take the schedule that needs none (no split, narrowest Gemv columns) on an unknown one.
    pub compute_units: Queried<u32>,
    /// The device memory a process may allocate, in bytes, as the runtime queried it when the device
    /// opened (`VK_EXT_memory_budget`'s heap budget, the HSA pool size, CUDA's total). An observation
    /// at open, not a reservation: it is the ceiling of a budget, and admission reads the live free memory
    /// from the executor (`Executor::free_memory_bytes`) under it. `None` where the runtime has no
    /// such query or it failed; a consumer treats that as an unknown budget, never as unlimited. What the
    /// figure measures differs by runtime: wgpu reports `VK_EXT_memory_budget`'s heap budget (what the OS
    /// lets this process use), ROCm the coarse pool's size and PTX the device's total memory. The last two
    /// are capacities, not what is free: do not read them as available memory.
    pub memory_budget_bytes: Option<u64>,
    /// The device's DRAM channel map, where it was measured ([`dram_channels::DramChannels::STRIX_HALO`]);
    /// `None` for a device with no channel data, which no layout rule treats as camping. The planner's stored
    /// KV extent reads it (POOT-1229).
    pub dram_channels: Option<dram_channels::DramChannels>,
    /// The optional shader features the device was opened with.
    pub shader_features: ShaderFeatures,
    /// How the device holds E4M3FN tensors. Without storage only the packed-lane row gather reads an E4M3FN
    /// table.
    pub e4m3_storage: E4m3Storage,
    /// Per-dtype native two-byte float storage and lane capability (`F16` and `BF16`, POOT-1778).
    /// ROCm and PTX report `BOTH`, wgpu reports `NONE`, and raw Vulkan reports `F16_ONLY` when the
    /// device enables `storageBuffer16BitAccess` and `shaderFloat16` (`BF16` stays packed/refused on SPIR-V).
    pub two_byte_floats: TwoByteFloats,
    /// The fragment dtypes whose rounding from f32 the device's code generator keeps as a conversion instruction
    /// (POOT-1458): a generated body rounds an operand to such a dtype with two casts, and to any other in integer
    /// arithmetic. None on SPIR-V; f16 on AMDGPU and NVPTX.
    pub rounding_conversions: RoundingConversions,
    /// The multiple, in bytes, a buffer binding's offset must be on this device (POOT-1566): what the runtime
    /// measured of its API (`minStorageBufferOffsetAlignment`, which wgpu raises to its own floor) or, for a
    /// runtime that binds raw pointers, the kernel floor `BUFFER_PARAM_ALIGN`. A power of two. The planner binds
    /// a view at its offset rounded down to the larger of this and the kernel floor, and a device refuses a
    /// binding at any other offset.
    pub storage_offset_align: NonZeroU64,
    /// Whether this device's performance figures were measured on it or are the portable prior, resolved from
    /// the device's identity by its runtime. The launch is derived from it by [`DeviceCaps::gemm_launch`].
    pub perf_calibration: calibration::Calibrated,
    /// Whether this device supports asynchronous global-to-LDS copy (`Statement::AsyncCopyGlobalToLds`,
    /// `cp.async` on NVPTX `sm_80+`). `false` on SPIR-V, AMDGCN, AIE, CPU, and pre-Ampere CUDA.
    pub async_global_to_lds: bool,
    /// Maximum workgroup-local (LDS/shared-memory) bytes per compute unit / SM, as the runtime queried it
    /// (`CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR` on CUDA). `Unknown` where not queried.
    pub lds_bytes_per_compute_unit: Queried<u64>,
    /// Whether this device's driver reports cooperative-launch support (guaranteed workgroup
    /// co-residency for cross-block synchronization), and over how many compute units (POOT-1070,
    /// spec POOT-1069). Always `Unsupported` on wgpu and raw Vulkan; populated from the driver
    /// query on ROCm and PTX, never guessed from constants.
    pub cooperative_launch: CooperativeLaunch,
}

impl DeviceCaps {
    /// The launch figures of the contraction schedules on this device: the lane grids the M>1 register-tiled
    /// contraction launches with, the registers a lane holds across its loops, the Gemv geometry and the packed
    /// decode Gemv's lane run ([`calibration::GemmLaunch::of`]); which lane grid a contraction runs is the cost
    /// model's choice under this device's workgroup and LDS limits.
    pub fn gemm_launch(&self) -> calibration::GemmLaunch {
        calibration::GemmLaunch::of(self)
    }

    /// Last-level cache (L2 / Infinity Cache) capacity of this device in bytes when known from its calibration
    /// entry; `None` when unknown.
    pub const fn llc_bytes(&self) -> Option<u64> {
        self.perf_calibration.figures().llc_bytes
    }

    /// Maximum workgroup-local (LDS/shared-memory) bytes a 2-stage async ring schedule may use while
    /// keeping [`calibration::FILL_WORKGROUPS_PER_UNIT`] workgroups resident per compute unit:
    /// `min(self.lds_bytes, self.lds_bytes_per_compute_unit / FILL_WORKGROUPS_PER_UNIT)`, falling back
    /// to `self.lds_bytes` when `lds_bytes_per_compute_unit` is `Unknown`.
    pub fn two_stage_lds_cap(&self) -> usize {
        let block_cap = u64::from(self.lds_bytes);
        let fill = u64::from(calibration::FILL_WORKGROUPS_PER_UNIT).max(1);
        let cap = match self.lds_bytes_per_compute_unit {
            Queried::Known(per_cu) => block_cap.min(per_cu / fill),
            Queried::Unknown => block_cap,
        };
        cap as usize
    }
}

/// POOT-1263: multiply-accumulates one packed tiled-contraction dispatch may carry on a device with the
/// display watchdog ([`WatchdogBudget::packed_tiled_work`]). A Qwen3.8-27B-FP8 prefill forward of 2048
/// tokens ran one dispatch per projection (up to ~1.8e11 multiply-accumulates) and lost the device.
///
/// Calibration: POOT-1182 measured about 4 tok/s prefill, i.e. ~1e11 multiply-accumulates per second for the
/// E4M3 tiled body, so 8e9 is ~80 ms per dispatch. That is two orders below the ~1.5 s display-watchdog window
/// cards 163/258 measured, and above 4e8 so a 27B prefill is
/// ~25 dispatches per projection rather than thousands. Verified only up to the `[2048,5120]x[17408,5120]^T`
/// projection split on this box (`a_packed_tiled_contraction_over_the_watchdog_budget_matches_the_oracle_on_wgpu`);
/// the full 2048-token forward was not run. It is not tuned: a slower body or device wants a smaller value.
pub const PACKED_TILED_CHUNK_WORK: u64 = 8_000_000_000;

/// POOT-1778: multiply-accumulates one cooperative-matrix (`Schedule::FragmentTiled`) contraction dispatch
/// may carry on a device with the display watchdog ([`WatchdogBudget::fragment_tiled_work`]).
///
/// Calibration, Strix Halo behind RADV: cooperative-matrix `[1024, 2048] x [8192, 2048]^T` (`1.72e10` MACs)
/// runs in `~2.2 ms` (`~7.8e12` MACs/s), so `1.28e11` MACs bounds a single cooperative-matrix dispatch to
/// `~16-25 ms`, at least 60x below the `~1.5 s` RADV display-watchdog window while keeping `M=1024`
/// grouped `Q6_K` and dense `Q8_0` contractions unsplit. Scalar `Schedule::RegisterTiled` contractions keep
/// [`PACKED_TILED_CHUNK_WORK`].
pub const FRAGMENT_TILED_CHUNK_WORK: u64 = 128_000_000_000;

/// POOT-1313: key-value multiply-accumulates (`rows * keys * (dk + dv)`, the keys a row considers bounded by
/// the cache length or its sliding window) one streaming-attention dispatch may carry on a device with the
/// display watchdog ([`WatchdogBudget::attention_work`]).
///
/// Calibration, Strix Halo behind RADV (gemma-3-1b-it, wgpu, 2026-10-23): the global-attention layer of an
/// 8192-token prefill (32768 rows of 8192 keys at `dk + dv` 512, 1.4e11 by this unit) ran as one dispatch
/// that took 2.0 s and lost the device; the same layer at 6144 tokens (7.7e10) completed. The unit counts
/// every key a row could see, so a causal row (about half of them) runs at roughly 7e10 per second here.
/// 1e10 is ~0.15 s per dispatch, an order below the ~1.5 s window cards 163/258 measured. It is not tuned: a
/// slower device wants a smaller value.
pub const ATTENTION_CHUNK_WORK: u64 = 10_000_000_000;

/// The dispatch work one submit may carry on a device with the display watchdog: the executor's flush bound,
/// and the weight a dispatch at its family's budget (for attention, [`WatchdogBudget::attention_work`]) is
/// given, so a submit holds one such dispatch.
pub const SUBMIT_WORK: u64 = 4_000_000;

/// Safe single-buffer cap for AMD RADV (Vulkan), in bytes: 1.25 GiB.
///
/// Observed 2026-09-25 on AMD Radeon 8060S (RADV STRIX_HALO): an lm_head chunk sitting at the device
/// `max_buffer_size` (2,147,483,647) wedged the gfx ring on its first dispatch, even though the driver accepted
/// the allocation. Both Vulkan runtimes therefore report `min(device limit, AMD_RADV_SAFE_MAX_BUFFER_BYTES)` as
/// [`DeviceCaps::max_buffer_bytes`] on an AMD Vulkan device, and the raw device limit elsewhere. `legalize`
/// consumes that figure, hosting or splitting whatever constant does not fit.
pub const AMD_RADV_SAFE_MAX_BUFFER_BYTES: u64 = 1_342_177_280;

/// Strix Halo's (gfx1151, Radeon 8060S) compute units, as HSA reports them: the figure of the test presets
/// `poot_test_util::device_caps::wgpu_rdna3_igpu` and [`DeviceCaps::rocm_default`]. A runtime reports its own device's count
/// or `Unknown`, never this one.
pub const STRIX_HALO_COMPUTE_UNITS: u32 = 40;

/// The AMDGPU backend's flat workgroup ceiling (LLVM `amdgpu-flat-work-group-size` maximum, every gfx9+
/// part): the documented per-dimension and total workgroup limit [`DeviceCaps::rocm_default`] and a live
/// ROCm context report, since HSA's workgroup-size query returns the same value on these parts.
pub const AMDGPU_MAX_WORKGROUP_INVOCATIONS: u32 = 1024;

/// An A100's (sm_80, the NVPTX codegen target) streaming multiprocessors: [`DeviceCaps::ptx_default`]'s
/// test-preset value (a live PTX context reports its own device's count).
pub const SM80_A100_COMPUTE_UNITS: u32 = 108;

/// The binding offset multiple of a runtime that binds raw device pointers (ROCm, PTX): no API rule, so the kernel
/// floor governs (`poot_kernel_ir::BUFFER_PARAM_ALIGN`, 16 bytes; each runtime reports that constant itself).
pub const RAW_POINTER_BINDING_ALIGN: NonZeroU64 = NonZeroU64::new(16).unwrap();

impl DeviceCaps {
    /// A ROCm/HSA device with no confirmed display watchdog or tiled-GEMM ceiling: HSA queues
    /// dispatches on hardware with no host display-refresh TDR, and the RADV miscompile is a wgpu/RADV
    /// codegen-path defect this backend does not share. `matrix_units` and `lds_bytes` should be filled
    /// per device from the HSA agent query where one exists; this is the fallback for what it does not
    /// expose.
    pub fn rocm_default() -> Self {
        DeviceCaps {
            max_buffer_bytes: u64::MAX,
            lds_bytes: 65_536, // 64 KiB LDS per CU, every RDNA/CDNA generation to date
            max_workgroup_size: [AMDGPU_MAX_WORKGROUP_INVOCATIONS; 3],
            max_workgroup_invocations: AMDGPU_MAX_WORKGROUP_INVOCATIONS,
            // The wavefront size is per device (32 or 64): only a live agent query knows it.
            subgroup: Queried::Unknown,
            max_grid: [u32::MAX, u32::MAX, u32::MAX],
            watchdog_budget: None,
            matrix_units: Queried::Known(MatrixUnits::NONE),
            // Like the matrix units, only the agent's gfx code says ([`AmdArch::register_file`]).
            register_file: Queried::Unknown,
            known_miscompiles: KnownMiscompiles::default(),
            compute_units: Queried::Known(STRIX_HALO_COMPUTE_UNITS),
            memory_budget_bytes: None,
            dram_channels: None,
            shader_features: ShaderFeatures::ALL,
            // HSA has no E4M3FN tensor storage: the packed-lane row gather is the only reader.
            e4m3_storage: E4m3Storage::None,
            two_byte_floats: TwoByteFloats::BOTH,
            rounding_conversions: RoundingConversions::F16,
            storage_offset_align: RAW_POINTER_BINDING_ALIGN,
            // The arch is the live agent's to say ([`calibration::Calibrated::of_hsa_arch`]); a device with no
            // arch plans with the portable prior.
            perf_calibration: calibration::Calibrated::Portable,
            async_global_to_lds: false,
            lds_bytes_per_compute_unit: Queried::Unknown,
            // Only a live HSA agent query knows whether cooperative queues are supported.
            cooperative_launch: CooperativeLaunch::Unsupported,
        }
    }

    /// A PTX/CUDA device: no display watchdog, no confirmed miscompile ceiling.
    pub fn ptx_default() -> Self {
        DeviceCaps {
            max_buffer_bytes: u64::MAX,
            lds_bytes: 49_152, // sm_80's default (non-opt-in) shared-memory-per-block ceiling
            // CUDA's documented compute capability 8.0 limits.
            max_workgroup_size: [1024, 1024, 64],
            max_workgroup_invocations: 1024,
            subgroup: Queried::Known(SubgroupSupport::Present {
                min_size: 32,
                max_size: 32,
            }),
            max_grid: [u32::MAX, 65_535, 65_535],
            watchdog_budget: None,
            matrix_units: Queried::Known(MatrixUnits::nvidia((8, 0))),
            register_file: RegisterFile::nvidia(8).map_or(Queried::Unknown, Queried::Known),
            known_miscompiles: KnownMiscompiles::default(),
            compute_units: Queried::Known(SM80_A100_COMPUTE_UNITS),
            memory_budget_bytes: None,
            dram_channels: None,
            shader_features: ShaderFeatures::ALL,
            e4m3_storage: E4m3Storage::Native,
            two_byte_floats: TwoByteFloats::BOTH,
            rounding_conversions: RoundingConversions::F16,
            storage_offset_align: RAW_POINTER_BINDING_ALIGN,
            // sm_80 is not a measured device ([`calibration::Calibrated::of_cuda_compute_capability`]).
            perf_calibration: calibration::Calibrated::Portable,
            async_global_to_lds: true,
            lds_bytes_per_compute_unit: Queried::Unknown,
            // Only a live CUDA driver query knows whether cooperative launch is supported.
            cooperative_launch: CooperativeLaunch::Unsupported,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A device's launch is derived from its own caps: the register file and workgroup limits it reports reach the
    /// budget and the widest tiled attention, and a device that reports no register file plans with the portable
    /// budget and a launch that differs from the known file's (the plan records which). Mutation: build the budget
    /// from `Queried::Unknown` in `gemm_launch`; the known-file launch reads the portable budget on a 1024-lane
    /// workgroup.
    #[test]
    fn a_launch_follows_the_register_file_and_limits_of_its_caps() {
        let caps = DeviceCaps::ptx_default();
        let launch = caps.gemm_launch();
        assert_eq!(launch.register_budget.accumulators(1024), 16);
        assert_eq!(launch.tiled_lanes().collect::<Vec<_>>(), [256, 128, 64]);
        let unknown = DeviceCaps {
            register_file: Queried::Unknown,
            max_workgroup_invocations: 128,
            ..caps
        }
        .gemm_launch();
        assert_eq!(unknown.register_budget.accumulators(1024), 64);
        assert_eq!(unknown.tiled_lanes().collect::<Vec<_>>(), [128, 64]);
        assert_ne!(unknown, launch);
    }

    /// A calibration table keys a device class by this label: each GPU backend has its own, an AMD part
    /// carries its gfx code, and an NPU has none. Mutation: drop the arch from the amdgcn label.
    #[test]
    fn calibration_labels_name_the_backend_and_the_amd_gfx_code() {
        assert_eq!(
            TargetId::from(Backend::AmdGcn(AmdArch::gfx1151())).calibration_label(),
            Some("amdgcn-gfx1151".to_string())
        );
        assert_eq!(
            TargetId::from(Backend::Nvptx).calibration_label(),
            Some("nvptx".to_string())
        );
        assert_eq!(
            TargetId::from(Backend::SpirvVulkan).calibration_label(),
            Some("spirv-vulkan".to_string())
        );
        assert_eq!(TargetId::from(AieTargetId::Xdna2).calibration_label(), None);
    }

    /// A VPU target has no calibration label and its canonical text is the cache-key spelling of its
    /// platform; an F16 part computes in F16. Mutation: change the platform name; the text differs.
    #[test]
    fn a_vpu_target_names_its_platform_and_arithmetic() {
        let target = TargetId::from(VpuTargetId::Npu4);
        assert_eq!(target.calibration_label(), None);
        assert_eq!(VpuTargetId::Npu4.canonical(), "vpu:platform=NPU4000");
        assert_eq!(
            VendorCompilerId { major: 7, minor: 5 }.canonical(),
            "vcl=7.5"
        );
    }

    #[test]
    fn wgpu_default_has_a_watchdog_budget_and_rocm_default_does_not() {
        assert!(
            calibration::Calibration::STRIX_HALO_RADV
                .watchdog_budget
                .is_some()
        );
        assert!(DeviceCaps::rocm_default().watchdog_budget.is_none());
        assert!(DeviceCaps::ptx_default().watchdog_budget.is_none());
    }

    /// `DeviceCaps::llc_bytes` exposes the calibration table's documented LLC/L2 size and `None`
    /// when unmeasured. Mutation: return `None` unconditionally in `DeviceCaps::llc_bytes`; both
    /// calibrated assertions go red.
    #[test]
    fn device_caps_llc_bytes_follows_perf_calibration() {
        assert_eq!(DeviceCaps::rocm_default().llc_bytes(), None);
        assert_eq!(DeviceCaps::ptx_default().llc_bytes(), None);
        let strix_vulkan = DeviceCaps {
            perf_calibration: calibration::Calibrated::STRIX_HALO_VULKAN,
            ..DeviceCaps::rocm_default()
        };
        assert_eq!(
            strix_vulkan.llc_bytes(),
            Some(calibration::STRIX_HALO_LLC_BYTES)
        );
        let sm120 = DeviceCaps {
            perf_calibration: calibration::Calibrated::SM_120,
            ..DeviceCaps::ptx_default()
        };
        assert_eq!(sm120.llc_bytes(), Some(calibration::SM_120_LLC_BYTES));
    }

    /// `two_stage_lds_cap` bounds 2-stage async ring LDS to `min(lds_bytes, lds_per_cu / FILL_WORKGROUPS_PER_UNIT)`,
    /// falling back to `lds_bytes` when per-CU LDS is `Unknown`. Mutation: ignore `lds_bytes_per_compute_unit`;
    /// the sm_120 row reports 101,376 instead of 51,200.
    #[test]
    fn two_stage_lds_cap_respects_per_cu_residency_budget() {
        let sm120 = DeviceCaps {
            lds_bytes: 101_376,
            lds_bytes_per_compute_unit: Queried::Known(102_400),
            ..DeviceCaps::ptx_default()
        };
        assert_eq!(sm120.two_stage_lds_cap(), 51_200);
        let unknown = DeviceCaps {
            lds_bytes: 101_376,
            lds_bytes_per_compute_unit: Queried::Unknown,
            ..DeviceCaps::ptx_default()
        };
        assert_eq!(unknown.two_stage_lds_cap(), 101_376);
        let block_tight = DeviceCaps {
            lds_bytes: 49_152,
            lds_bytes_per_compute_unit: Queried::Known(167_936),
            ..DeviceCaps::ptx_default()
        };
        assert_eq!(block_tight.two_stage_lds_cap(), 49_152);
        assert!(!DeviceCaps::rocm_default().async_global_to_lds);
        assert!(DeviceCaps::ptx_default().async_global_to_lds);
    }
}
