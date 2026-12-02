//! The one step lifecycle and the timing it publishes.
//!
//! A step is the same five moves whatever runs it: bind the inputs, record (once) and enqueue every
//! stage, wait once for completion, read what the devices measured, and record the step's host-wall
//! partition beside it. [`run_step`] is that sequence; an executor supplies each move
//! ([`StepLifecycle`]): the engine over its one device, the coordinator over one engine per device.
//! [`StepTimer`] is the one place a step's timing is sampled and folded into the bounded
//! [`poot_profile::TimingSnapshot`] the executor's stats publish.

use std::time::{Duration, Instant};

use poot_profile::{
    DeviceCoverage, DispatchTiming, HostTiming, MeasuredDeviceCoverage, ProfileBuild, ReplayTiming,
    StageTiming, TimingSnapshot,
};
use poot_target::TargetId;

use crate::device::DeviceTime;
use crate::error::ExecError;
use crate::{
    EntryId, ExecutableId, HostSync, LateInputs, OutputSource, StepInputs, StepOutputs,
    TimingOptions,
};
use poot_graph_ir::SlotKey;

/// What the devices measured of one completed step.
pub(crate) struct StepMeasurement {
    /// The step's device time. Its dispatches are numbered in program order, stage after stage.
    pub(crate) time: DeviceTime,
    /// Each stage's own measure, for a step that ran on several devices; empty for one device.
    pub(crate) stages: Vec<StageTiming>,
}

/// What enqueueing one step cost the host.
#[derive(Debug)]
pub(crate) struct Enqueued {
    /// The replay calls.
    pub(crate) replay: ReplayTiming,
    /// How long the host blocked on a device before everything was enqueued, to order what no device
    /// can order itself: a coordinator's wait for the producer of a host-staged transfer. It is part
    /// of the step's wait, not of its encode.
    pub(crate) waited: Duration,
}

/// The moves of one step ([`run_step`]).
pub(crate) trait StepLifecycle: OutputSource + Sized {
    /// Refuse a step this executor or executable cannot take, then validate and write the inputs. The
    /// slots `late` names are bound while the step is enqueued.
    fn bind_step(
        &mut self,
        exe: ExecutableId,
        entry: EntryId,
        inputs: &StepInputs<'_>,
        late: &[SlotKey],
    ) -> Result<(), ExecError>;

    /// Record the entry's stages if they are not recorded, then enqueue every one. Nothing waits for
    /// the step to finish. Returns what that cost the host.
    fn enqueue_step(
        &mut self,
        exe: ExecutableId,
        entry: EntryId,
        sync: &mut dyn HostSync,
        late: &mut dyn LateInputs,
    ) -> Result<Enqueued, ExecError>;

    /// The step's one completion wait, on every device it was enqueued on. Returns the host time spent
    /// waiting.
    fn complete_step(&mut self, exe: ExecutableId, entry: EntryId) -> Result<Duration, ExecError>;

    /// What the devices measured of the step that just completed.
    fn measure_step(
        &mut self,
        exe: ExecutableId,
        entry: EntryId,
    ) -> Result<StepMeasurement, ExecError>;

    /// Record the completed step's timing in this executor's snapshot.
    fn record_step(
        &mut self,
        exe: ExecutableId,
        entry: EntryId,
        host: HostTiming,
        measured: &StepMeasurement,
    ) -> Result<(), ExecError>;
}

/// One step of `entry`, from its inputs to its published timing. The host-wall partition is always
/// measured (never gated by [`TimingOptions`], since `Instant::now()` costs nothing a step does not
/// already pay). `encode` covers binding, recording and enqueueing, less the waits the enqueue reports
/// ([`Enqueued::waited`]); `wait` is those and the completion wait; `other` (never stored, only
/// printed) is what the step's wall holds past those two, never a device-time subtraction.
pub(crate) fn run_step<'a, E: StepLifecycle>(
    executor: &'a mut E,
    exe: ExecutableId,
    entry: EntryId,
    inputs: &StepInputs<'_>,
    late: &mut dyn LateInputs,
    sync: &mut dyn HostSync,
) -> Result<StepOutputs<'a>, ExecError> {
    let started = Instant::now();
    executor.bind_step(exe, entry, inputs, late.keys())?;
    let enqueued = executor.enqueue_step(exe, entry, sync, late)?;
    let encode = started.elapsed().saturating_sub(enqueued.waited);
    let wait = enqueued.waited + executor.complete_step(exe, entry)?;
    let measured = executor.measure_step(exe, entry)?;
    let host = HostTiming {
        encode,
        wait,
        wall: started.elapsed(),
        replay: enqueued.replay,
    };
    executor.record_step(exe, entry, host, &measured)?;
    Ok(StepOutputs::new(executor, exe, entry, measured.time))
}

/// What the cumulative counters take of a device measurement: the two sums, never the per-dispatch
/// list (Card 552: cumulative counts do not depend on timestamp coverage, and cost no allocation).
pub(crate) fn coverage_of(time: &DeviceTime) -> DeviceCoverage {
    match time {
        DeviceTime::Unknown => DeviceCoverage::Unknown,
        DeviceTime::Measured(m) => DeviceCoverage::Measured(MeasuredDeviceCoverage {
            sum_of_dispatch_durations: m.sum_of_dispatch_durations,
            device_span: m.device_span,
        }),
    }
}

/// One executor's step timing: the retention it was asked for, which steps it samples, and the bounded
/// snapshot they are folded into.
pub(crate) struct StepTimer {
    /// Governs only how much detail is retained; whether a device can measure at all is a property of
    /// how it was constructed.
    options: TimingOptions,
    /// Card 552: counts steps recorded under `TimingOptions::Detailed`, for its `sample_every` policy.
    sample_counter: u64,
    snapshot: TimingSnapshot,
}

impl StepTimer {
    pub(crate) fn new(target: TargetId, options: TimingOptions) -> Self {
        let (steps, records) = match &options {
            TimingOptions::CountersOnly => (0, 0),
            TimingOptions::Detailed(d) => (d.max_retained_steps, d.max_retained_dispatch_records),
        };
        Self {
            snapshot: TimingSnapshot::new(target, ProfileBuild::current(), steps, records),
            options,
            sample_counter: 0,
        }
    }

    pub(crate) fn snapshot(&self) -> &TimingSnapshot {
        &self.snapshot
    }

    /// Card 552: of every `sample_every` steps under `TimingOptions::Detailed`, one keeps its detail
    /// (`true`); the rest are counted and recorded with no device detail, the same shape a backend that
    /// cannot measure produces, which `Report::window` reports as `Coverage::Unsampled`.
    /// `CountersOnly` never samples. This does not reduce the *device's* own collection cost (a device
    /// built with timing requests timestamps on every replay): only what is retained and reported. No
    /// `Device` method tells a device per step; this is a known limitation.
    fn consume_sample_decision(&mut self) -> bool {
        match &self.options {
            TimingOptions::CountersOnly => false,
            TimingOptions::Detailed(d) => {
                let n = self.sample_counter;
                self.sample_counter = n.wrapping_add(1);
                n.is_multiple_of(u64::from(d.sample_every.max(1)))
            }
        }
    }

    /// Fold one completed step into the snapshot. `names` yields the `(kind_name, label)` of every
    /// dispatch in program order, which a measurement's dispatches index. It is called only for a step
    /// whose detail is retained (Review F9: counters-only retention is 0-sized, so no per-dispatch
    /// list is built for it).
    pub(crate) fn record(
        &mut self,
        entry: u64,
        host: HostTiming,
        measured: &StepMeasurement,
        names: impl FnOnce() -> Result<Vec<(&'static str, String)>, ExecError>,
    ) -> Result<(), ExecError> {
        let counters_only = matches!(self.options, TimingOptions::CountersOnly);
        let sampled = self.consume_sample_decision();
        // Review F3: a step the sampling policy skips reports `Unknown` whatever the device measured.
        let skipped = !counters_only && !sampled;
        let dispatches = match &measured.time {
            DeviceTime::Measured(m) if !counters_only && sampled => {
                let names = names()?;
                m.dispatches
                    .iter()
                    .map(|d| {
                        let step = names.get(d.index);
                        DispatchTiming {
                            kind_name: step.map_or("unknown", |(kind, _)| kind),
                            plan_label: step.map(|(_, label)| label.clone()),
                            device: Some(d.duration),
                        }
                    })
                    .collect()
            }
            _ => Vec::new(),
        };
        if measured.stages.is_empty() {
            let device = if skipped {
                DeviceCoverage::Unknown
            } else {
                coverage_of(&measured.time)
            };
            self.snapshot.record(entry, host, device, dispatches);
        } else {
            let stages = measured
                .stages
                .iter()
                .map(|&stage| StageTiming {
                    time: if skipped {
                        DeviceCoverage::Unknown
                    } else {
                        stage.time
                    },
                    ..stage
                })
                .collect();
            self.snapshot.record_stages(entry, host, stages, dispatches);
        }
        Ok(())
    }
}
