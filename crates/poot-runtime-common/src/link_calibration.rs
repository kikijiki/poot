//! Timing what a device's memory costs to use with another device, as its runtime opens it (POOT-1279): the
//! staging hop and the waits a planner adds up ([`poot_target::LinkCalibration`]). The runtime says what a run
//! does; how often it runs and what is kept is here, so every runtime's figures are taken alike.
//!
//! A figure is the median of a few runs on whatever the machine is doing at the open: an estimate to plan
//! with, never a bound.

use std::num::NonZeroU64;
use std::time::{Duration, Instant};

use poot_target::LinkCost;

/// The bytes of the small transfer a staging calibration times: its time is mostly the transfer's latency.
pub const SMALL_TRANSFER_BYTES: usize = 4 << 10;
/// The bytes of the large one: its time is mostly the bytes'.
pub const LARGE_TRANSFER_BYTES: usize = 16 << 20;
/// How long one wait of a calibration may take before the open fails as hung. It is the open's own bound, apart
/// from whatever bound the caller configured for the device's work (a step deadline, a wait bound): a device
/// opens whatever that bound is.
pub const CALIBRATION_TIMEOUT: Duration = Duration::from_secs(10);
/// The timed runs of one measurement, after one that is not timed.
const SAMPLES: usize = 5;

/// The median time of a few runs of `run`, after one untimed run that pays what only a first run pays.
///
/// # Errors
///
/// The first error `run` returns.
pub fn median_time<E>(mut run: impl FnMut() -> Result<(), E>) -> Result<Duration, E> {
    run()?;
    let mut times = [Duration::ZERO; SAMPLES];
    for time in &mut times {
        let began = Instant::now();
        run()?;
        *time = began.elapsed();
    }
    times.sort_unstable();
    Ok(times[SAMPLES / 2])
}

/// The cost of one hop of staging, from `round_trip(bytes)`, which moves `bytes` ([`SMALL_TRANSFER_BYTES`] or
/// [`LARGE_TRANSFER_BYTES`]) from the host to the device and back and returns once they are back.
///
/// # Errors
///
/// The first error `round_trip` returns.
pub fn staging_cost<E>(mut round_trip: impl FnMut(usize) -> Result<(), E>) -> Result<LinkCost, E> {
    let small = median_time(|| round_trip(SMALL_TRANSFER_BYTES))?;
    let large = median_time(|| round_trip(LARGE_TRANSFER_BYTES))?;
    Ok(hop_cost(
        (SMALL_TRANSFER_BYTES, small),
        (LARGE_TRANSFER_BYTES, large),
    ))
}

/// One hop's cost from the round-trip times of a small and a large transfer, each a number of bytes and its
/// time: the rate is the bytes the large one adds over the time it adds, and the latency is what the small one
/// takes beyond its bytes at that rate, never negative.
fn hop_cost(small: (usize, Duration), large: (usize, Duration)) -> LinkCost {
    let one_way = |round: Duration| round.as_secs_f64() / 2.0;
    // A large transfer timed no slower than a small one says only that the rate is beyond what was timed.
    let added = (one_way(large.1) - one_way(small.1)).max(1e-9);
    let rate = (large.0 - small.0) as f64 / added;
    let latency = (one_way(small.1) - small.0 as f64 / rate).max(0.0);
    LinkCost {
        latency_ns: (latency * 1e9).round() as u64,
        bytes_per_second: NonZeroU64::new(rate.round() as u64).unwrap_or(NonZeroU64::MIN),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A link of 10 us and 2 GB/s: the two round trips it would take give both figures back.
    ///
    /// Mutations, each red: take the round trip's time as one hop's; take the small transfer's whole time as
    /// the latency.
    #[test]
    fn a_hop_cost_comes_back_from_the_round_trips_it_would_take() {
        let round = |bytes: usize| Duration::from_secs_f64(2.0 * (10e-6 + bytes as f64 / 2e9));
        let cost = hop_cost((4096, round(4096)), (16 << 20, round(16 << 20)));
        assert_eq!(cost.bytes_per_second.get(), 2_000_000_000);
        assert_eq!(cost.latency_ns, 10_000);
    }

    /// Timings that part latency from bytes badly still give a cost: a large transfer no slower than the small
    /// one has a very high rate and the small one's time as the latency, and a small transfer faster than its
    /// bytes at the rate has no latency, never a negative one.
    ///
    /// Mutations, each red: drop the floor under the added time (the rate is not finite); take the latency's
    /// absolute value instead of flooring it at zero.
    #[test]
    fn timings_that_part_badly_give_a_positive_rate_and_no_negative_latency() {
        let same = Duration::from_nanos(100);
        let cost = hop_cost((4096, same), (16 << 20, same));
        assert_eq!(cost.latency_ns, 50);
        assert!(cost.bytes_per_second.get() > 1_000_000_000_000_000);

        let cost = hop_cost(
            (4096, Duration::from_nanos(1)),
            (16 << 20, Duration::from_secs(2)),
        );
        assert_eq!(cost.latency_ns, 0);
        assert!(cost.bytes_per_second.get() < 20_000_000);
    }

    /// The runs timed are the median's: one that is not timed, then the samples, and a failure stops them.
    #[test]
    fn a_median_runs_once_untimed_and_then_each_sample() {
        let mut runs = 0;
        median_time(|| -> Result<(), ()> {
            runs += 1;
            Ok(())
        })
        .expect("every run succeeds");
        assert_eq!(runs, 1 + SAMPLES);
        let mut runs = 0;
        let failed = median_time(|| {
            runs += 1;
            if runs == 3 { Err("third") } else { Ok(()) }
        });
        assert_eq!((failed, runs), (Err("third"), 3));
    }
}
