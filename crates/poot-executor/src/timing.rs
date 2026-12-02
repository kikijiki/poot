//! Timing collection options (Card 552): typed configuration, never an environment switch
//! (`poot/AGENTS.md`'s "execution choices are typed configuration, never env vars in library
//! code").
//!
//! [`TimingOptions`] says how much [`crate::Engine`] retains in its own bounded
//! [`poot_profile::TimingSnapshot`]. Retention is host-side bookkeeping over numbers the step already
//! produces and never perturbs execution. Whether device time is measured is the device's: it is opened
//! with timing or without (a backend's `new_with_device_timing`) and says so
//! ([`crate::Device::measures_device_time`]). The engine takes `Detailed` only over a device that
//! measures, and refuses it otherwise ([`DeviceTimingUnmeasured`]).
//!
//! The default, [`TimingOptions::CountersOnly`], retains no per-dispatch detail and asks nothing
//! extra of the device: cumulative counters (step/dispatch counts, host-wall partitions, the host cost of
//! each replay) are always produced regardless of this setting, since measuring them costs nothing beyond
//! `Instant::now()`.

/// How much bounded per-dispatch detail [`crate::Engine`] retains.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum TimingOptions {
    /// No per-dispatch detail retained. Cumulative step/host/device-sum counters remain exact and
    /// available (Card 552 scope: "cumulative execution counts do not depend on timestamp
    /// coverage").
    #[default]
    CountersOnly,
    /// Bounded per-dispatch device-time detail, over a device that measures
    /// ([`crate::Device::measures_device_time`]). Collecting timestamps on a real device changes how work is
    /// submitted, so a detailed run is diagnostic (Card 552 scope): never unprofiled throughput evidence.
    Detailed(DetailedTiming),
}

impl TimingOptions {
    /// Whether an executor over a device of `backend` that `measures` its device time, or does not,
    /// ([`crate::Device::measures_device_time`]) may retain what these options ask for: detail needs a
    /// device that measures it. The one check every executor makes of each device when it is built.
    pub(crate) fn admit(
        &self,
        measures: bool,
        backend: &'static str,
    ) -> Result<(), DeviceTimingUnmeasured> {
        match self {
            TimingOptions::Detailed(_) if !measures => Err(DeviceTimingUnmeasured { backend }),
            TimingOptions::CountersOnly | TimingOptions::Detailed(_) => Ok(()),
        }
    }
}

/// Bounds and policy for detailed per-dispatch retention.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DetailedTiming {
    /// Collect detail for 1 of every `sample_every` steps (1 = every step). Must be at least 1.
    pub sample_every: u32,
    /// Maximum retained [`poot_profile::StepTiming`] records; older ones evict first.
    pub max_retained_steps: usize,
    /// Maximum retained per-dispatch records across every retained step combined.
    pub max_retained_dispatch_records: usize,
    /// The bound a device that holds a query resource per submission is opened with (wgpu's un-drained
    /// timestamp readbacks): past it, the device waits for the oldest before it issues another, and a
    /// resource is freed only once its completion is proven. The engine does not read it; the code that opens
    /// the device from these options does.
    pub max_in_flight_queries: usize,
}

impl DetailedTiming {
    /// The bounds a diagnostic run uses when its operator names none: every step, 4096 retained steps,
    /// 65536 retained dispatch records and 64 timestamp queries in flight. The one owner of these figures;
    /// the server's flags, the bench runner and the timed-executor rows start from it.
    pub fn default_diagnostic() -> Self {
        Self::every_step(4096, 1 << 16, 64)
    }

    /// Every step, bounded to `max_retained_steps` records and `max_retained_dispatch_records`
    /// dispatch records, at most `max_in_flight_queries` query resources in flight at once.
    pub fn every_step(
        max_retained_steps: usize,
        max_retained_dispatch_records: usize,
        max_in_flight_queries: usize,
    ) -> Self {
        Self {
            sample_every: 1,
            max_retained_steps,
            max_retained_dispatch_records,
            max_in_flight_queries,
        }
    }
}

/// [`TimingOptions::Detailed`] was asked of a device that does not measure device time: it was opened
/// without timing, or its runtime or adapter cannot timestamp.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[error(
    "detailed timing needs a device that measures device time, and this {backend} device does not: open it with device timing, or ask for counters only"
)]
pub struct DeviceTimingUnmeasured {
    /// The device's [`crate::Device::backend_name`].
    pub backend: &'static str,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_is_counters_only() {
        assert_eq!(TimingOptions::default(), TimingOptions::CountersOnly);
    }

    #[test]
    fn default_diagnostic_is_every_step_within_finite_bounds() {
        let d = DetailedTiming::default_diagnostic();
        assert_eq!(d.sample_every, 1);
        assert_eq!(
            (
                d.max_retained_steps,
                d.max_retained_dispatch_records,
                d.max_in_flight_queries
            ),
            (4096, 65_536, 64)
        );
    }

    #[test]
    fn every_step_has_sample_every_one() {
        let d = DetailedTiming::every_step(8, 256, 4);
        assert_eq!(d.sample_every, 1);
        assert_eq!(d.max_retained_steps, 8);
        assert_eq!(d.max_retained_dispatch_records, 256);
        assert_eq!(d.max_in_flight_queries, 4);
    }
}
