//! The one backend `match` above the executors (Card 734): [`open_executor`] turns a
//! [`BackendChoice`] into a `Box<dyn Executor>`. Nothing below it names a backend and nothing above it
//! branches on one: a caller parses its `--backend` flag into a [`BackendChoice`] and passes it here.
//! [`open_split`] opens two devices, of one backend or two, as the width split over them
//! ([`Placement::ByStepWidth`]).
//!
//! The NPUs are behind their features: `vpu` builds the Intel NPU (Level Zero, `nix develop .#npu-intel`) and
//! `xdna` the AMD XDNA2 NPU (XRT, `nix develop .#npu`). Without the feature their choices parse and are refused
//! when opened ([`InvalidOptions::BackendNotBuilt`]). `Auto` never picks an NPU.

use std::fmt;
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::sync::OnceLock;

use poot_executor::{
    Coordinator, CoordinatorDevice, DetailedTiming, Device, DeviceError, DeviceGroup, Engine,
    ExecError, Executor, HostedResidency, TimingOptions,
};
use poot_graph_plan::Capability;
use poot_graph_plan::multi_device::DomainKey;
use poot_graph_plan::multi_device::topology::DeviceId;
use poot_ptx_device::PtxDevice;
use poot_rocm_device::RocmDevice;
use poot_target::StepWidths;
use poot_vulkan_device::VulkanDevice;
use poot_wgpu_device::WgpuDevice;

use crate::driver::error::{DriverError, InvalidOptions, Unsupported};
use crate::driver::placement::Placement;

/// Which device executes the model.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BackendChoice {
    /// The wgpu backend, on whichever adapter wgpu selects.
    Wgpu,
    /// AMD GPUs through the HSA runtime.
    Rocm,
    /// NVIDIA GPUs: PTX kernels through the CUDA driver.
    Ptx,
    /// Raw Vulkan through `ash`, with no wgpu: the same SPIR-V kernels as [`BackendChoice::Wgpu`] on the
    /// native command-buffer replay of ADR-0043. Never chosen by [`BackendChoice::Auto`]: it is the same
    /// hardware as wgpu's Vulkan adapter, so it is asked for by name.
    Vulkan,
    /// An Intel NPU through Level Zero and the driver's graph compiler, in a build with the `vpu` feature.
    /// Never chosen by [`BackendChoice::Auto`].
    Vpu,
    /// The AMD XDNA2 NPU through XRT, in a build with the `xdna` feature. Never chosen by
    /// [`BackendChoice::Auto`].
    Xdna,
    /// The first device that opens, in one documented order: PTX if a CUDA device opens, else ROCm if
    /// an HSA GPU agent opens, else wgpu. Chosen by device presence only, before any program exists:
    /// a planner refusal on the chosen device is never retried on another. It never picks an NPU.
    Auto,
}

impl BackendChoice {
    /// Every choice, in the order its flag is documented.
    pub const ALL: [BackendChoice; 7] = [
        BackendChoice::Wgpu,
        BackendChoice::Rocm,
        BackendChoice::Ptx,
        BackendChoice::Vulkan,
        BackendChoice::Vpu,
        BackendChoice::Xdna,
        BackendChoice::Auto,
    ];

    /// The flag value that names this choice: what [`FromStr`] parses and [`fmt::Display`] prints.
    pub const fn name(self) -> &'static str {
        match self {
            BackendChoice::Wgpu => "wgpu",
            BackendChoice::Rocm => "rocm",
            BackendChoice::Ptx => "ptx",
            BackendChoice::Vulkan => "vulkan",
            BackendChoice::Vpu => "vpu",
            BackendChoice::Xdna => "xdna",
            BackendChoice::Auto => "auto",
        }
    }
}

impl fmt::Display for BackendChoice {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// A `--backend` value that names no [`BackendChoice`].
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[error("unknown backend {name:?}: expected wgpu, rocm, ptx, vulkan, vpu, xdna or auto")]
pub struct UnknownBackend {
    /// The name the caller asked for.
    pub name: String,
}

/// The one parser of a backend name: every binary and the server take `--backend` through it.
impl FromStr for BackendChoice {
    type Err = UnknownBackend;

    fn from_str(name: &str) -> Result<Self, UnknownBackend> {
        match name {
            "wgpu" => Ok(BackendChoice::Wgpu),
            "rocm" => Ok(BackendChoice::Rocm),
            "ptx" => Ok(BackendChoice::Ptx),
            "vulkan" => Ok(BackendChoice::Vulkan),
            "vpu" => Ok(BackendChoice::Vpu),
            "xdna" => Ok(BackendChoice::Xdna),
            "auto" => Ok(BackendChoice::Auto),
            other => Err(UnknownBackend {
                name: other.to_string(),
            }),
        }
    }
}

/// A device that failed to open, as the contract's one device-fault variant.
fn open_failed(
    backend: &'static str,
    source: impl std::error::Error + Send + Sync + 'static,
) -> DriverError {
    DriverError::Device(ExecError::Device(Box::new(DeviceError {
        backend,
        source: Box::new(source),
    })))
}

/// How the executor is built: counters only, or with device timestamps and the bounded detail
/// [`DetailedTiming`] names.
#[derive(Clone, Copy)]
enum Timing {
    /// Counters only: no device timestamps requested, no per-dispatch detail retained.
    Counters,
    /// Device timing: wgpu and raw Vulkan timestamp queries, PTX CUDA events, ROCm HSA dispatch
    /// timestamps. The device is opened to measure, and the engine refuses one that cannot.
    Detailed(DetailedTiming),
}

impl Timing {
    /// The in-flight timestamp-query bound a wgpu device is built with. [`open_timed_executor`] has
    /// refused a zero bound before any device opens, so a detailed run always has a positive one.
    fn queries(self) -> NonZeroUsize {
        match self {
            Timing::Counters => NonZeroUsize::MIN,
            Timing::Detailed(detail) => NonZeroUsize::new(detail.max_in_flight_queries)
                .expect("a detailed timing's bounds were validated when it was opened"),
        }
    }
}

/// Refuse a detailed timing whose bound is zero: it would disable what it bounds, and an invalid limit is
/// an error, never repaired.
fn check_bounds(detail: &DetailedTiming) -> Result<(), DriverError> {
    let bounds = [
        ("sample_every", detail.sample_every as usize),
        ("max_retained_steps", detail.max_retained_steps),
        (
            "max_retained_dispatch_records",
            detail.max_retained_dispatch_records,
        ),
        ("max_in_flight_queries", detail.max_in_flight_queries),
    ];
    match bounds.into_iter().find(|&(_, value)| value == 0) {
        Some((bound, _)) => Err(InvalidOptions::TimingBoundZero { bound }.into()),
        None => Ok(()),
    }
}

fn engine<D: poot_executor::Device + 'static>(
    device: D,
    timing: Timing,
) -> Result<Box<dyn Executor>, DriverError> {
    Ok(match timing {
        Timing::Counters => {
            Box::new(Engine::new(device).with_hosted_residency(HostedResidency::default()))
        }
        Timing::Detailed(detail) => Box::new(
            Engine::with_timing(device, TimingOptions::Detailed(detail))
                .map_err(InvalidOptions::DeviceTimingUnmeasured)?
                .with_hosted_residency(HostedResidency::default()),
        ),
    })
}

/// Where an opened device goes: its own engine, or a rank of a coordinator.
trait Sink: Copy {
    type Out;
    fn take<D: Device + 'static>(self, device: D) -> Result<Self::Out, DriverError>;
}

/// The one engine over the device, timed as asked.
#[derive(Clone, Copy)]
struct Alone(Timing);

impl Sink for Alone {
    type Out = Box<dyn Executor>;
    fn take<D: Device + 'static>(self, device: D) -> Result<Box<dyn Executor>, DriverError> {
        engine(device, self.0)
    }
}

/// A rank of a coordinator, whatever the device's type.
#[derive(Clone, Copy)]
struct Rank(DeviceId);

impl Sink for Rank {
    type Out = CoordinatorDevice;
    fn take<D: Device + 'static>(self, device: D) -> Result<CoordinatorDevice, DriverError> {
        Ok(CoordinatorDevice::new(self.0, device))
    }
}

fn wgpu(timing: Timing) -> Result<WgpuDevice, DriverError> {
    match timing {
        Timing::Counters => WgpuDevice::new(),
        Timing::Detailed(_) => WgpuDevice::new_with_device_timing(timing.queries()),
    }
    .map_err(|e| open_failed("wgpu", e))
}

fn ptx(timing: Timing) -> Result<PtxDevice, DriverError> {
    match timing {
        Timing::Counters => PtxDevice::new(),
        Timing::Detailed(_) => PtxDevice::new_with_device_timing(),
    }
    .map_err(|e| open_failed("ptx", e))
}

fn vulkan(timing: Timing) -> Result<VulkanDevice, DriverError> {
    match timing {
        Timing::Counters => VulkanDevice::new(),
        Timing::Detailed(_) => VulkanDevice::new_with_device_timing(),
    }
    .map_err(|e| open_failed("vulkan", e))
}

/// What the operator configures an NPU with: step widths for either NPU, and a blob cache for the Intel NPU
/// alone. No other device takes any of it.
#[derive(Clone, Copy)]
struct NpuSettings<'a> {
    /// The step widths it prepares ([`WidthSplit::wide_step_widths`]).
    step_widths: StepWidths,
    /// The directory an Intel NPU keeps its compiled blobs in ([`WidthSplit::wide_blob_cache`]).
    blob_cache: Option<&'a Path>,
}

impl NpuSettings<'_> {
    const NONE: NpuSettings<'static> = NpuSettings {
        step_widths: StepWidths::NONE,
        blob_cache: None,
    };

    /// Refuse a setting given to the device `choice` names: step widths are NPU-only (`vpu` or `xdna`), and
    /// a blob cache is Intel-NPU-only (`vpu`).
    fn check(self, choice: BackendChoice) -> Result<(), InvalidOptions> {
        let backend = choice.name();
        if self.step_widths != StepWidths::NONE
            && !matches!(choice, BackendChoice::Vpu | BackendChoice::Xdna)
        {
            return Err(InvalidOptions::StepWidthsNotConfigurable { backend });
        }
        if self.blob_cache.is_some() && choice != BackendChoice::Vpu {
            return Err(InvalidOptions::BlobCacheNotConfigurable { backend });
        }
        Ok(())
    }
}

/// The Intel NPU, configured as `settings` says. It measures no device time, which a timed engine refuses.
#[cfg(feature = "vpu")]
fn vpu<S: Sink>(settings: NpuSettings, sink: S) -> Result<S::Out, DriverError> {
    let config = poot_npu::VpuConfig {
        step_widths: settings.step_widths,
        cache_dir: settings.blob_cache.map(Path::to_path_buf),
        ..poot_npu::VpuConfig::default()
    };
    sink.take(poot_npu::VpuDevice::open_with(config).map_err(|e| open_failed("vpu", e))?)
}

#[cfg(not(feature = "vpu"))]
fn vpu<S: Sink>(_settings: NpuSettings, _sink: S) -> Result<S::Out, DriverError> {
    Err(InvalidOptions::BackendNotBuilt {
        backend: "vpu",
        feature: "vpu",
    }
    .into())
}

/// The AMD XDNA2 NPU, configured as `settings` says. It measures no device time, which a timed engine refuses.
#[cfg(feature = "xdna")]
fn xdna<S: Sink>(settings: NpuSettings, sink: S) -> Result<S::Out, DriverError> {
    let config = poot_npu::XdnaConfig {
        step_widths: settings.step_widths,
        ..poot_npu::XdnaConfig::default()
    };
    sink.take(poot_npu::XdnaDevice::open_with(config).map_err(|e| open_failed("xdna", e))?)
}

#[cfg(not(feature = "xdna"))]
fn xdna<S: Sink>(_settings: NpuSettings, _sink: S) -> Result<S::Out, DriverError> {
    Err(InvalidOptions::BackendNotBuilt {
        backend: "xdna",
        feature: "xdna",
    }
    .into())
}

/// How the process was launched, as its edge reported it ([`report_launch_environment`]).
static LAUNCH: OnceLock<LaunchEnvironment> = OnceLock::new();

/// The launch facts a device open needs and the library must not read from the environment itself.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct LaunchEnvironment {
    /// `HSA_ALLOCATE_QUEUE_DEV_MEM`: unset, `1`, or another value (ROCr reads it once, at load).
    hsa_allocate_queue_dev_mem: Option<bool>,
}

impl LaunchEnvironment {
    fn from_lookup(lookup: impl Fn(&str) -> Option<String>) -> Self {
        Self {
            hsa_allocate_queue_dev_mem: lookup("HSA_ALLOCATE_QUEUE_DEV_MEM")
                .map(|value| value == "1"),
        }
    }
}

/// Report how this process was launched, from `lookup` over its environment (`|name| std::env::var(name).ok()`).
/// Every process edge that opens an executor (a binary's `main`) calls this once before the first
/// [`open_executor`]; the first report wins. A process that exports `HSA_ALLOCATE_QUEUE_DEV_MEM` is then
/// refused by the ROCm production queue, which assumes a system-memory ring. Library code never reads the
/// environment: a process that does not report is treated as launched without the variable.
pub fn report_launch_environment(lookup: impl Fn(&str) -> Option<String>) {
    let _ = LAUNCH.set(LaunchEnvironment::from_lookup(lookup));
}

fn rocm(timing: Timing) -> Result<RocmDevice, DriverError> {
    let ring = LAUNCH
        .get()
        .copied()
        .unwrap_or_default()
        .hsa_allocate_queue_dev_mem;
    RocmDevice::open(matches!(timing, Timing::Detailed(_)), ring)
        .map_err(|e| open_failed("rocm", e))
}

/// The one backend `match` of a device: open the device `choice` names, configured as `settings` says where it
/// is an NPU, and hand it to `sink`.
fn open_device<S: Sink>(
    choice: BackendChoice,
    timing: Timing,
    settings: NpuSettings,
    sink: S,
) -> Result<S::Out, DriverError> {
    settings.check(choice)?;
    match choice {
        BackendChoice::Wgpu => sink.take(wgpu(timing)?),
        BackendChoice::Rocm => sink.take(rocm(timing)?),
        BackendChoice::Ptx => sink.take(ptx(timing)?),
        BackendChoice::Vulkan => sink.take(vulkan(timing)?),
        BackendChoice::Vpu => vpu(settings, sink),
        BackendChoice::Xdna => xdna(settings, sink),
        BackendChoice::Auto => open_device(BackendChoice::Ptx, timing, settings, sink)
            .or_else(|_| open_device(BackendChoice::Rocm, timing, settings, sink))
            .or_else(|_| open_device(BackendChoice::Wgpu, timing, settings, sink)),
    }
}

fn open(choice: BackendChoice, timing: Timing) -> Result<Box<dyn Executor>, DriverError> {
    open_device(choice, timing, NpuSettings::NONE, Alone(timing))
}

/// A width split as the operator states it: two devices and the step width from which the wide one runs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WidthSplit {
    /// The device of the steps of at least [`Self::wide_from`] tokens per row. Named, never
    /// [`BackendChoice::Auto`].
    pub wide: BackendChoice,
    /// The step widths configured on the wide device, rows times tokens per entry: an Intel or AMD NPU
    /// prepares only these. Empty for a device that takes no configured set.
    pub wide_step_widths: StepWidths,
    /// The directory a wide Intel NPU keeps the graphs its vendor compiler built in, so a later start loads
    /// them without compiling (`VpuConfig::cache_dir`). A wide Intel NPU is not opened without one, since
    /// every start would pay its compiles again; no other device takes one (the AMD XDNA2 NPU uses poot's own
    /// kernel cache).
    pub wide_blob_cache: Option<PathBuf>,
    /// The device of the narrower steps.
    pub narrow: BackendChoice,
    /// The fewest tokens per row of a step the wide device runs, at least two.
    pub wide_from: NonZeroUsize,
}

/// Open the two devices of `split` as ranks 0 (wide) and 1 (narrow) of one coordinator, of one backend or of
/// two, with cumulative counters only, and return them with the placement that runs them so. The wide device
/// opens first; one that fails to open is the error, and nothing else is tried in its place.
///
/// # Errors
///
/// [`InvalidOptions::WideDeviceUnnamed`] for an `auto` wide device, [`InvalidOptions::WideFromOne`] for a
/// [`WidthSplit::wide_from`] of one, and [`InvalidOptions::WideBlobCacheMissing`] for a wide Intel NPU with no
/// [`WidthSplit::wide_blob_cache`], before any device opens; step widths for a device that is not an NPU
/// ([`InvalidOptions::StepWidthsNotConfigurable`]) or a blob cache for a device other than the Intel NPU
/// ([`InvalidOptions::BlobCacheNotConfigurable`]); a device that fails to open, or is not in this build
/// ([`InvalidOptions::BackendNotBuilt`]); two devices that each have memory of their own when at least one
/// reports no physical PCI address ([`InvalidOptions::SplitOverTwoOwnMemories`]).
pub fn open_split(split: &WidthSplit) -> Result<(Box<dyn DeviceGroup>, Placement), DriverError> {
    coordinate(split, Timing::Counters)
}

/// [`open_split`] with the bounded step timing [`open_timed_executor`] gives one device: both devices must
/// measure their own time.
pub fn open_timed_split(
    split: &WidthSplit,
    detail: DetailedTiming,
) -> Result<(Box<dyn DeviceGroup>, Placement), DriverError> {
    check_bounds(&detail)?;
    coordinate(split, Timing::Detailed(detail))
}

/// The ranks of a split's devices in its coordinator.
const WIDE: usize = 0;
const NARROW: usize = 1;

fn coordinate(
    split: &WidthSplit,
    timing: Timing,
) -> Result<(Box<dyn DeviceGroup>, Placement), DriverError> {
    if split.wide == BackendChoice::Auto {
        return Err(InvalidOptions::WideDeviceUnnamed.into());
    }
    if split.wide_from == NonZeroUsize::MIN {
        return Err(InvalidOptions::WideFromOne.into());
    }
    if split.wide == BackendChoice::Vpu && split.wide_blob_cache.is_none() {
        return Err(InvalidOptions::WideBlobCacheMissing.into());
    }
    let rank = |rank: usize| Rank(DeviceId(rank as u32));
    let settings = NpuSettings {
        step_widths: split.wide_step_widths,
        blob_cache: split.wide_blob_cache.as_deref(),
    };
    let wide = open_device(split.wide, timing, settings, rank(WIDE))?;
    let narrow = open_device(split.narrow, timing, NpuSettings::NONE, rank(NARROW))?;
    let options = match timing {
        Timing::Counters => TimingOptions::CountersOnly,
        Timing::Detailed(detail) => TimingOptions::Detailed(detail),
    };
    assemble_split(split, [wide, narrow], options)
}

/// The coordinator over the opened devices of `split`, `[wide, narrow]`, and the placement over it.
///
/// Two devices that each have memory of their own (`MemoryDomain::Local`) are admitted when both report a
/// physical PCI address (`MemoryTopology::pci_address`): distinct addresses are budgeted against their own
/// VRAM pools, and matching addresses are budgeted once against that single physical GPU's pool across
/// residency planning, coordinator admission and capacity budgeting.
///
/// # Errors
///
/// [`InvalidOptions::SplitOverTwoOwnMemories`] where both devices have memory of their own and at least one
/// reports no physical PCI address, so admission cannot tell whether they are two GPUs or one GPU opened
/// twice.
pub(super) fn assemble_split(
    split: &WidthSplit,
    devices: [CoordinatorDevice; 2],
    options: TimingOptions,
) -> Result<(Box<dyn DeviceGroup>, Placement), DriverError> {
    let group = Coordinator::with_timing(devices.into(), options)
        .map_err(|e| DriverError::Device(ExecError::from(e)))?;
    let targets = group.target_set();
    let both_own_memory = targets
        .devices()
        .iter()
        .all(|&(id, _)| targets.domain_key(id) == Some(DomainKey::Device(id)));
    let all_known_pci = targets.devices().iter().all(|&(id, _)| {
        targets
            .topology(id)
            .is_some_and(|topology| topology.pci_address.known().is_some())
    });
    if both_own_memory && !all_known_pci {
        return Err(InvalidOptions::SplitOverTwoOwnMemories {
            wide: split.wide.name(),
            narrow: split.narrow.name(),
        }
        .into());
    }
    let placement = Placement::ByStepWidth {
        wide_from: split.wide_from,
        wide: WIDE,
        narrow: NARROW,
    };
    Ok((Box::new(group), placement))
}

/// Open the executor `choice` names with cumulative counters only: no device timestamps and no
/// per-dispatch detail retained.
pub fn open_executor(choice: BackendChoice) -> Result<Box<dyn Executor>, DriverError> {
    open(choice, Timing::Counters)
}

/// [`open_executor`] with device timing: the device is opened to request timestamps and the engine retains
/// per-dispatch detail inside `detail`'s bounds. Timing perturbs submission grouping, so a timed run is
/// diagnostic, never throughput evidence. A zero bound in `detail` is refused with
/// [`InvalidOptions::TimingBoundZero`] before any device opens. A device that cannot measure (a wgpu adapter
/// without `TIMESTAMP_QUERY`) is refused with [`InvalidOptions::DeviceTimingUnmeasured`]; a raw Vulkan
/// queue without timestamps fails to open.
pub fn open_timed_executor(
    choice: BackendChoice,
    detail: DetailedTiming,
) -> Result<Box<dyn Executor>, DriverError> {
    check_bounds(&detail)?;
    open(choice, Timing::Detailed(detail))
}

/// Open GPU `ordinals[i]` as rank `i` of one group (`DeviceId(i)`), for a multi-device
/// [`Placement`](crate::driver::Placement), with cumulative counters only. A backend is admitted by what
/// its kind of device reports ([`Device::group_support`]), never by its name; one that reports no
/// collectives is refused with [`Capability::PeerCopy`] before any GPU opens. `Auto` is PTX here, the
/// first of [`BackendChoice::Auto`]'s order, without trying another: a group is never split across
/// backends. A GPU that fails to open is the error.
pub fn open_group(
    choice: BackendChoice,
    ordinals: &[usize],
) -> Result<Box<dyn DeviceGroup>, DriverError> {
    group(choice, ordinals, TimingOptions::CountersOnly)
}

/// [`open_group`] with the bounded step timing [`open_timed_executor`] gives one device: each rank is
/// opened with device timing where its backend can, and the group publishes each stage's own device time.
pub fn open_timed_group(
    choice: BackendChoice,
    ordinals: &[usize],
    detail: DetailedTiming,
) -> Result<Box<dyn DeviceGroup>, DriverError> {
    check_bounds(&detail)?;
    group(choice, ordinals, TimingOptions::Detailed(detail))
}

/// The one backend `match` of a group: it names each choice's kind of device and asks nothing else.
fn group(
    choice: BackendChoice,
    ordinals: &[usize],
    timing: TimingOptions,
) -> Result<Box<dyn DeviceGroup>, DriverError> {
    match choice {
        BackendChoice::Ptx | BackendChoice::Auto => group_of::<PtxDevice>("ptx", ordinals, timing),
        BackendChoice::Wgpu => group_of::<WgpuDevice>(choice.name(), ordinals, timing),
        BackendChoice::Rocm => group_of::<RocmDevice>(choice.name(), ordinals, timing),
        BackendChoice::Vulkan => group_of::<VulkanDevice>(choice.name(), ordinals, timing),
        BackendChoice::Vpu => vpu_group(ordinals, timing),
        BackendChoice::Xdna => xdna_group(ordinals, timing),
    }
}

/// A group of Intel NPUs: refused as any kind without collectives is, in a build that has the kind.
#[cfg(feature = "vpu")]
fn vpu_group(
    ordinals: &[usize],
    timing: TimingOptions,
) -> Result<Box<dyn DeviceGroup>, DriverError> {
    group_of::<poot_npu::VpuDevice>("vpu", ordinals, timing)
}

#[cfg(not(feature = "vpu"))]
fn vpu_group(
    _ordinals: &[usize],
    _timing: TimingOptions,
) -> Result<Box<dyn DeviceGroup>, DriverError> {
    Err(InvalidOptions::BackendNotBuilt {
        backend: "vpu",
        feature: "vpu",
    }
    .into())
}

/// [`vpu_group`] for the AMD NPU.
#[cfg(feature = "xdna")]
fn xdna_group(
    ordinals: &[usize],
    timing: TimingOptions,
) -> Result<Box<dyn DeviceGroup>, DriverError> {
    group_of::<poot_npu::XdnaDevice>("xdna", ordinals, timing)
}

#[cfg(not(feature = "xdna"))]
fn xdna_group(
    _ordinals: &[usize],
    _timing: TimingOptions,
) -> Result<Box<dyn DeviceGroup>, DriverError> {
    Err(InvalidOptions::BackendNotBuilt {
        backend: "xdna",
        feature: "xdna",
    }
    .into())
}

/// A group over `ordinals` of devices of kind `D`, admitted by `D`'s own capability. `backend` only
/// labels a refusal or an open failure.
pub(crate) fn group_of<D: Device + 'static>(
    backend: &'static str,
    ordinals: &[usize],
    timing: TimingOptions,
) -> Result<Box<dyn DeviceGroup>, DriverError> {
    let Some(support) = D::group_support() else {
        return Err(Unsupported::MultiDevice {
            backend,
            missing: Capability::PeerCopy,
        }
        .into());
    };
    let devices = ordinals
        .iter()
        .zip(0u32..)
        .map(|(&ordinal, rank)| {
            let device = support
                .open(ordinal, &timing)
                .map_err(|e| open_failed(backend, e))?;
            Ok((DeviceId(rank), device))
        })
        .collect::<Result<Vec<_>, DriverError>>()?;
    support
        .form(devices, timing)
        .map_err(|e| DriverError::Device(ExecError::from(e)))
}

#[cfg(test)]
mod bound_tests {
    use super::*;

    /// A zero timing bound is refused with its name, before a device opens, and is not repaired to one.
    /// Mutation: clamp the bound (`.max(1)`) instead of refusing; the row stops being an error and goes red.
    #[test]
    fn a_zero_timing_bound_is_refused_by_name() {
        for (bound, detail) in [
            ("max_in_flight_queries", DetailedTiming::every_step(8, 8, 0)),
            ("max_retained_steps", DetailedTiming::every_step(0, 8, 8)),
            (
                "max_retained_dispatch_records",
                DetailedTiming::every_step(8, 0, 8),
            ),
            (
                "sample_every",
                DetailedTiming {
                    sample_every: 0,
                    ..DetailedTiming::every_step(8, 8, 8)
                },
            ),
        ] {
            let Err(refused) = open_timed_executor(BackendChoice::Wgpu, detail) else {
                panic!("a zero {bound} opened an executor");
            };
            assert!(
                matches!(
                    refused,
                    DriverError::InvalidOptions(InvalidOptions::TimingBoundZero { bound: named })
                        if named == bound
                ),
                "{bound}: got {refused}"
            );
        }
    }
}

#[cfg(test)]
mod name_tests {
    use super::*;

    /// Every choice round-trips through `Display` and `FromStr`, and the names are distinct.
    /// Mutation: drop a variant's arm from `from_str`; that choice stops parsing and the row goes red.
    #[test]
    fn every_backend_choice_round_trips_through_display_and_from_str() {
        for choice in BackendChoice::ALL {
            let name = choice.to_string();
            assert_eq!(name.parse::<BackendChoice>(), Ok(choice), "{name}");
        }
        let mut names: Vec<_> = BackendChoice::ALL.map(BackendChoice::name).to_vec();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), BackendChoice::ALL.len());
    }

    /// `ALL` lists every variant: the exhaustive match breaks the build when a variant is added, and the
    /// length pins the list to it.
    #[test]
    fn all_lists_every_variant() {
        let count = |choice: BackendChoice| match choice {
            BackendChoice::Wgpu
            | BackendChoice::Rocm
            | BackendChoice::Ptx
            | BackendChoice::Vulkan
            | BackendChoice::Vpu
            | BackendChoice::Xdna
            | BackendChoice::Auto => 1,
        };
        assert_eq!(BackendChoice::ALL.map(count).iter().sum::<usize>(), 7);
    }

    /// An unknown name is refused and reported verbatim, never read as a known backend.
    #[test]
    fn an_unknown_backend_name_is_refused_by_name() {
        let refused = "metal".parse::<BackendChoice>().unwrap_err();
        assert_eq!(
            refused,
            UnknownBackend {
                name: "metal".to_string()
            }
        );
        assert!(refused.to_string().contains("\"metal\""), "{refused}");
    }
}

#[cfg(test)]
mod split_tests {
    use super::*;

    fn split(wide: BackendChoice, widths: &[usize], blob_cache: Option<&str>) -> WidthSplit {
        WidthSplit {
            wide,
            wide_step_widths: StepWidths::new(widths.iter().copied()).expect("powers of two"),
            wide_blob_cache: blob_cache.map(PathBuf::from),
            narrow: BackendChoice::Wgpu,
            wide_from: NonZeroUsize::new(2).expect("two"),
        }
    }

    fn refusal(opened: Result<(Box<dyn DeviceGroup>, Placement), DriverError>) -> InvalidOptions {
        match opened {
            Err(DriverError::InvalidOptions(refused)) => refused,
            Err(other) => panic!("expected a typed option refusal, got {other}"),
            Ok(_) => panic!("the split opened"),
        }
    }

    /// An NPU named as the wide device of a build without its feature is a typed refusal naming it, and no
    /// other device is opened in its place.
    ///
    /// Mutation: open wgpu for `BackendChoice::Vpu` in `open_device`; the refusal is gone and the row goes red.
    #[test]
    #[cfg(not(any(feature = "vpu", feature = "xdna")))]
    fn an_npu_this_build_lacks_is_a_typed_refusal_of_the_split() {
        for (backend, widths, cache) in [
            (BackendChoice::Vpu, &[128][..], Some("npu-blobs")),
            (BackendChoice::Xdna, &[64][..], None),
        ] {
            assert_eq!(
                refusal(open_split(&split(backend, widths, cache))),
                InvalidOptions::BackendNotBuilt {
                    backend: backend.name(),
                    feature: backend.name(),
                }
            );
        }
        assert!(matches!(
            open_executor(BackendChoice::Vpu),
            Err(DriverError::InvalidOptions(
                InvalidOptions::BackendNotBuilt { backend: "vpu", .. }
            ))
        ));
    }

    /// A wide device is named, never `auto`, and only an NPU (`vpu` or `xdna`) takes configured step widths:
    /// both are refused before any device opens.
    ///
    /// Mutations: drop the `auto` check in `coordinate`, or the step-width check in `open_device`; a device is
    /// opened instead and the refusal is another one or none.
    #[test]
    fn an_auto_wide_device_and_widths_on_a_gpu_are_refused_by_name() {
        assert_eq!(
            refusal(open_split(&split(BackendChoice::Auto, &[], None))),
            InvalidOptions::WideDeviceUnnamed
        );
        assert_eq!(
            refusal(open_split(&split(BackendChoice::Wgpu, &[128], None))),
            InvalidOptions::StepWidthsNotConfigurable { backend: "wgpu" }
        );
    }

    /// A wide Intel NPU is not opened without a directory for its compiled graphs, since every start would pay
    /// the vendor compiles again, and only the Intel NPU takes one (not a GPU and not `xdna`, which uses
    /// poot's own kernel cache): all are refused before any device opens, in a build with the NPU or without it.
    ///
    /// Mutations, each red: drop the missing-cache check in `coordinate` (the build's `BackendNotBuilt`, or an
    /// opened NPU, takes its place); drop the cache check in `NpuSettings::check` (the wgpu split opens, or
    /// `xdna` hits `BackendNotBuilt` / opens the NPU).
    #[test]
    fn a_wide_npu_without_a_blob_cache_and_a_cache_on_a_gpu_are_refused_by_name() {
        assert_eq!(
            refusal(open_split(&split(BackendChoice::Vpu, &[128], None))),
            InvalidOptions::WideBlobCacheMissing
        );
        assert_eq!(
            refusal(open_split(&split(
                BackendChoice::Wgpu,
                &[],
                Some("npu-blobs")
            ))),
            InvalidOptions::BlobCacheNotConfigurable { backend: "wgpu" }
        );
        assert_eq!(
            refusal(open_split(&split(
                BackendChoice::Xdna,
                &[64],
                Some("npu-blobs")
            ))),
            InvalidOptions::BlobCacheNotConfigurable { backend: "xdna" }
        );
    }

    /// A split from one token would send every step to the wide device, which never picks: `open_split` and
    /// `open_timed_split` refuse it with `WideFromOne` before opening any hardware device.
    ///
    /// Mutation: drop the `wide_from == NonZeroUsize::MIN` check in `coordinate`; `Vpu` and `Xdna` hit
    /// `BackendNotBuilt` (or open the NPU) instead of `WideFromOne`.
    #[test]
    fn a_split_from_one_token_is_refused_before_any_device_opens() {
        for candidate in [
            WidthSplit {
                wide_from: NonZeroUsize::MIN,
                ..split(BackendChoice::Vpu, &[128], Some("npu-blobs"))
            },
            WidthSplit {
                wide_from: NonZeroUsize::MIN,
                ..split(BackendChoice::Xdna, &[64], None)
            },
            WidthSplit {
                wide_from: NonZeroUsize::MIN,
                ..split(BackendChoice::Wgpu, &[], None)
            },
        ] {
            assert_eq!(refusal(open_split(&candidate)), InvalidOptions::WideFromOne);
            assert_eq!(
                refusal(open_timed_split(
                    &candidate,
                    DetailedTiming::default_diagnostic()
                )),
                InvalidOptions::WideFromOne
            );
        }
    }
}

#[cfg(test)]
mod launch_environment_tests {
    use super::LaunchEnvironment;

    /// The ring variable is reported as unset, set to `1`, or set to something else; nothing else is read.
    #[test]
    fn the_ring_variable_is_reported_as_the_edge_found_it() {
        let launch = |value: Option<&'static str>| {
            LaunchEnvironment::from_lookup(|name| {
                (name == "HSA_ALLOCATE_QUEUE_DEV_MEM")
                    .then_some(value)
                    .flatten()
                    .map(str::to_owned)
            })
            .hsa_allocate_queue_dev_mem
        };
        assert_eq!(launch(None), None);
        assert_eq!(launch(Some("1")), Some(true));
        assert_eq!(launch(Some("0")), Some(false));
    }
}
