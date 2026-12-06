//! Deterministic virtual clock (`SimClock`) and seeded PRNG (`SimRng`) for the simulated world (design 9.1).
//!
//! `SimClock::sleep_until(target)` advances virtual time to `min(target, next_scheduled_event)`, fires world
//! callbacks up to that tick, and asserts that the real wall-clock duration of the call stayed below 50 ms
//! (SC-012). Randomness comes solely from `SimRng`, whose seed is printed on every assertion failure.

use std::collections::BTreeSet;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use crate::clock::{Clock, RealWallStopwatch, Tick, Timestamp};
use crate::runpod::RateClock;

/// Maximum real wall-clock time a single `SimClock::sleep_until` call may consume before failing (SC-012).
pub(crate) const MAX_VIRTUAL_SLEEP_WALL_MS: u64 = 50;

/// Deterministic 64-bit PRNG (SplitMix64) with zero external crate dependencies.
#[derive(Debug, Clone)]
pub(crate) struct SimRng {
    state: u64,
}

impl SimRng {
    pub(crate) const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    pub(crate) fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Uniform integer in `0..upper` (returns 0 when `upper == 0`).
    pub(crate) fn gen_range(&mut self, upper: u64) -> u64 {
        if upper == 0 {
            return 0;
        }
        self.next_u64() % upper
    }
}

type AdvanceHook = Box<dyn FnMut(Tick, Timestamp) + Send>;

struct SimClockInner {
    seed: u64,
    start_unix: i64,
    monotonic_ms: u64,
    /// Scheduled virtual ticks where the world wants `sleep_until` to stop early and fire events.
    event_ticks: BTreeSet<Tick>,
    hooks: Vec<AdvanceHook>,
}

/// Virtual clock shared by `SimWorld`, `SimShell`, `RunPod` (`RateClock`), and the scenario harness.
#[derive(Clone)]
pub(crate) struct SimClock {
    inner: Arc<Mutex<SimClockInner>>,
}

impl SimClock {
    pub(crate) fn new(start_unix: i64, seed: u64) -> Self {
        Self {
            inner: Arc::new(Mutex::new(SimClockInner {
                seed,
                start_unix,
                monotonic_ms: Tick::ZERO.as_millis(),
                event_ticks: BTreeSet::new(),
                hooks: Vec::new(),
            })),
        }
    }

    pub(crate) fn seed(&self) -> u64 {
        self.inner.lock().unwrap().seed
    }

    /// Schedule a virtual tick at which `sleep_until` will wake early and fire world hooks.
    pub(crate) fn schedule_event(&self, at: Tick) {
        let mut inner = self.inner.lock().unwrap();
        if at.as_millis() > inner.monotonic_ms {
            inner.event_ticks.insert(at);
        }
    }

    /// Register a callback invoked whenever virtual time advances.
    pub(crate) fn on_advance(&self, hook: impl FnMut(Tick, Timestamp) + Send + 'static) {
        self.inner.lock().unwrap().hooks.push(Box::new(hook));
    }

    /// Advance virtual time by `delta` (stepping through every intermediate scheduled world event).
    pub(crate) fn advance(&self, delta: Duration) {
        Clock::sleep(self, delta);
    }
}

impl Clock for SimClock {
    fn now(&self) -> Timestamp {
        let inner = self.inner.lock().unwrap();
        Timestamp::from_secs(
            inner
                .start_unix
                .saturating_add((inner.monotonic_ms / 1000) as i64),
        )
    }

    fn monotonic(&self) -> Tick {
        Tick::from_millis(self.inner.lock().unwrap().monotonic_ms)
    }

    fn sleep_until(&self, target: Tick) {
        let wall = RealWallStopwatch::start();
        let seed = {
            let mut inner = self.inner.lock().unwrap();
            let current = Tick::from_millis(inner.monotonic_ms);
            if target > current {
                // Advance to `min(target, next_scheduled_event)` per design 9.1.
                let next_event = inner.event_ticks.first().copied();
                let next_tick = match next_event {
                    Some(ev) if ev <= target => ev.max(current),
                    _ => target,
                };
                inner.monotonic_ms = next_tick.as_millis();
                while inner.event_ticks.first().is_some_and(|&ev| ev <= next_tick) {
                    let _ = inner.event_ticks.pop_first();
                }
                let now_ts = Timestamp::from_secs(
                    inner
                        .start_unix
                        .saturating_add((inner.monotonic_ms / 1000) as i64),
                );
                for hook in &mut inner.hooks {
                    hook(next_tick, now_ts);
                }
            }
            inner.seed
        };
        let elapsed = wall.elapsed();
        assert!(
            elapsed < Duration::from_millis(MAX_VIRTUAL_SLEEP_WALL_MS),
            "SimClock::sleep_until took {:?} real wall time (>= {} ms) [seed={seed}]: \
             virtual time tests must never sleep in real wall time (SC-012)",
            elapsed,
            MAX_VIRTUAL_SLEEP_WALL_MS
        );
    }
}

impl RateClock for SimClock {
    fn now_ms(&self) -> u64 {
        self.monotonic().as_millis()
    }

    fn sleep(&self, duration: Duration) {
        Clock::sleep(self, duration);
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;

    #[test]
    fn sim_clock_advances_to_min_of_target_and_next_event() {
        let clock = SimClock::new(1_700_000_000, 42);
        let hits = Arc::new(AtomicUsize::new(0));
        let hits_clone = Arc::clone(&hits);
        clock.on_advance(move |_, _| {
            hits_clone.fetch_add(1, Ordering::SeqCst);
        });
        clock.schedule_event(Tick::from_secs(30));
        clock.sleep_until(Tick::from_secs(120));
        assert_eq!(clock.monotonic(), Tick::from_secs(30));
        assert_eq!(clock.now(), Timestamp::from_secs(1_700_000_030));
        assert_eq!(hits.load(Ordering::SeqCst), 1);

        clock.sleep_until(Tick::from_secs(120));
        assert_eq!(clock.monotonic(), Tick::from_secs(120));
        assert_eq!(clock.now(), Timestamp::from_secs(1_700_000_120));
        assert_eq!(hits.load(Ordering::SeqCst), 2);
    }

    /// SC-012: a real 200 ms sleep inside a fake world callback causes `SimClock::sleep_until` to fail its
    /// `< 50 ms` real-wall-time assertion and report the seed.
    #[test]
    fn sc012_real_sleep_inside_fake_fails_sim_clock_assertion() {
        let clock = SimClock::new(1_700_000_000, 777);
        let real = crate::clock::SystemClock::start();
        clock.on_advance(move |_, _| {
            // Deliberate 200 ms real wall-clock block via SystemClock to prove SimClock catches real sleeps.
            Clock::sleep(&real, Duration::from_millis(200));
        });
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            clock.sleep_until(Tick::from_secs(10));
        }));
        let err = result.expect_err("a 200 ms real sleep inside a fake must fail SimClock");
        let msg = err
            .downcast_ref::<String>()
            .map(String::as_str)
            .or_else(|| err.downcast_ref::<&str>().copied())
            .unwrap_or("");
        assert!(
            msg.contains("real wall time") && msg.contains("seed=777"),
            "expected wall-time assertion naming seed=777, got: {msg}"
        );
    }
}
