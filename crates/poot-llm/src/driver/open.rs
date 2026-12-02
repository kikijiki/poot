//! The one backend `match` above the executors (Card 734): [`open_executor`] turns a
//! [`BackendChoice`] into a `Box<dyn Executor>`. Nothing below it names a backend and nothing above it
//! branches on one: a caller parses its `--backend` flag into a [`BackendChoice`] and passes it here.

use std::fmt;
use std::num::NonZeroUsize;
use std::str::FromStr;
use std::sync::OnceLock;

use poot_executor::{
    DetailedTiming, Device, DeviceError, DeviceGroup, Engine, ExecError, Executor, TimingOptions,
};
use poot_graph_plan::Capability;
use poot_graph_plan::multi_device::topology::DeviceId;
use poot_ptx_device::device::PtxDevice;
use poot_rocm_device::device::RocmDevice;
use poot_vulkan_device::VulkanDevice;
use poot_wgpu_device::device::WgpuDevice;

use crate::driver::error::{DriverError, InvalidOptions, Unsupported};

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
    /// The first device that opens, in one documented order: PTX if a CUDA device opens, else ROCm if
    /// an HSA GPU agent opens, else wgpu. Chosen by device presence only, before any program exists:
    /// a planner refusal on the chosen device is never retried on another.
    Auto,
}

impl BackendChoice {
    /// Every choice, in the order its flag is documented.
    pub const ALL: [BackendChoice; 5] = [
        BackendChoice::Wgpu,
        BackendChoice::Rocm,
        BackendChoice::Ptx,
        BackendChoice::Vulkan,
        BackendChoice::Auto,
    ];

    /// The flag value that names this choice: what [`FromStr`] parses and [`fmt::Display`] prints.
    pub const fn name(self) -> &'static str {
        match self {
            BackendChoice::Wgpu => "wgpu",
            BackendChoice::Rocm => "rocm",
            BackendChoice::Ptx => "ptx",
            BackendChoice::Vulkan => "vulkan",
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
#[error("unknown backend {0:?}: expected wgpu, rocm, ptx, vulkan or auto")]
pub struct UnknownBackend(pub String);

/// The one parser of a backend name: every binary and the server take `--backend` through it.
impl FromStr for BackendChoice {
    type Err = UnknownBackend;

    fn from_str(name: &str) -> Result<Self, UnknownBackend> {
        match name {
            "wgpu" => Ok(BackendChoice::Wgpu),
            "rocm" => Ok(BackendChoice::Rocm),
            "ptx" => Ok(BackendChoice::Ptx),
            "vulkan" => Ok(BackendChoice::Vulkan),
            "auto" => Ok(BackendChoice::Auto),
            other => Err(UnknownBackend(other.to_string())),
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
        Timing::Counters => Box::new(Engine::new(device)),
        Timing::Detailed(detail) => Box::new(
            Engine::with_timing(device, TimingOptions::Detailed(detail))
                .map_err(InvalidOptions::DeviceTimingUnmeasured)?,
        ),
    })
}

fn wgpu(timing: Timing) -> Result<Box<dyn Executor>, DriverError> {
    let device = match timing {
        Timing::Counters => poot_wgpu_device::device::WgpuDevice::new(),
        Timing::Detailed(_) => {
            poot_wgpu_device::device::WgpuDevice::new_with_device_timing(timing.queries())
        }
    }
    .map_err(|e| open_failed("wgpu", e))?;
    engine(device, timing)
}

fn ptx(timing: Timing) -> Result<Box<dyn Executor>, DriverError> {
    let device = match timing {
        Timing::Counters => poot_ptx_device::device::PtxDevice::new(),
        Timing::Detailed(_) => poot_ptx_device::device::PtxDevice::new_with_device_timing(),
    }
    .map_err(|e| open_failed("ptx", e))?;
    engine(device, timing)
}

fn vulkan(timing: Timing) -> Result<Box<dyn Executor>, DriverError> {
    let device = match timing {
        Timing::Counters => VulkanDevice::new(),
        Timing::Detailed(_) => VulkanDevice::new_with_device_timing(),
    }
    .map_err(|e| open_failed("vulkan", e))?;
    engine(device, timing)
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

fn rocm(timing: Timing) -> Result<Box<dyn Executor>, DriverError> {
    let ring = LAUNCH
        .get()
        .copied()
        .unwrap_or_default()
        .hsa_allocate_queue_dev_mem;
    let device =
        poot_rocm_device::device::RocmDevice::open(matches!(timing, Timing::Detailed(_)), ring)
            .map_err(|e| open_failed("rocm", e))?;
    engine(device, timing)
}

fn open(choice: BackendChoice, timing: Timing) -> Result<Box<dyn Executor>, DriverError> {
    match choice {
        BackendChoice::Wgpu => wgpu(timing),
        BackendChoice::Rocm => rocm(timing),
        BackendChoice::Ptx => ptx(timing),
        BackendChoice::Vulkan => vulkan(timing),
        BackendChoice::Auto => ptx(timing)
            .or_else(|_| rocm(timing))
            .or_else(|_| wgpu(timing)),
    }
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
    }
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
            | BackendChoice::Auto => 1,
        };
        assert_eq!(BackendChoice::ALL.map(count).iter().sum::<usize>(), 5);
    }

    /// An unknown name is refused and reported verbatim, never read as a known backend.
    #[test]
    fn an_unknown_backend_name_is_refused_by_name() {
        let refused = "metal".parse::<BackendChoice>().unwrap_err();
        assert_eq!(refused, UnknownBackend("metal".to_string()));
        assert!(refused.to_string().contains("\"metal\""), "{refused}");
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
