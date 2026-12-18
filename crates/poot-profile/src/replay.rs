//! The host cost of replaying recorded steps.

use std::time::Duration;

/// What replaying cost the host, as the engine measured it around each `Device::replay` call.
///
/// `host` is each call's wall less what the device reports it blocked in waits of its own (a watchdog window,
/// a fence, a synchronous run): the work of submitting the recording. A replay whose device cannot say how long
/// it blocked counts in `unseparated` and adds to neither duration, so a wall that holds the device's run is
/// never read as host cost.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ReplayTiming {
    /// Replay calls.
    pub replays: u64,
    /// The calls among `replays` whose device reported no blocked time.
    pub unseparated: u64,
    /// Host cost summed over the other calls.
    pub host: Duration,
    /// Time those calls spent blocked on the device, which `host` leaves out.
    pub blocked: Duration,
}

impl ReplayTiming {
    /// One replay call: its `wall` as the caller measured it, and how long the device blocked inside it
    /// (`None`: the device cannot say).
    pub fn one(wall: Duration, blocked: Option<Duration>) -> Self {
        match blocked {
            Some(blocked) => Self {
                replays: 1,
                unseparated: 0,
                host: wall.saturating_sub(blocked),
                blocked,
            },
            None => Self {
                replays: 1,
                unseparated: 1,
                ..Self::default()
            },
        }
    }

    /// Add `other`'s calls to these.
    pub fn accumulate(&mut self, other: ReplayTiming) {
        self.replays += other.replays;
        self.unseparated += other.unseparated;
        self.host += other.host;
        self.blocked += other.blocked;
    }

    /// The calls of `self` that are not in `earlier`, an earlier snapshot of the same cumulative count.
    pub(crate) fn since(&self, earlier: &ReplayTiming) -> ReplayTiming {
        ReplayTiming {
            replays: self.replays - earlier.replays,
            unseparated: self.unseparated - earlier.unseparated,
            host: self.host - earlier.host,
            blocked: self.blocked - earlier.blocked,
        }
    }

    /// Mean host microseconds one replay call cost. `None` with no calls, and when any call's device reported
    /// no blocked time: a mean over only the other calls would describe another set of replays.
    pub fn host_us_per_replay(&self) -> Option<f64> {
        (self.replays > 0 && self.unseparated == 0)
            .then_some(self.host.as_secs_f64() * 1.0e6 / self.replays as f64)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn us(n: u64) -> Duration {
        Duration::from_micros(n)
    }

    /// The host cost of a call is its wall less what the device blocked, and the mean is over every call.
    /// Mutation: take `wall` as `host` in [`ReplayTiming::one`]; the mean is 105, not 5.
    #[test]
    fn blocked_time_is_not_host_cost() {
        let mut total = ReplayTiming::one(us(104), Some(us(100)));
        total.accumulate(ReplayTiming::one(us(6), Some(Duration::ZERO)));
        assert_eq!(total.host_us_per_replay(), Some(5.0));
        assert_eq!(total.blocked, us(100));
        assert_eq!(ReplayTiming::default().host_us_per_replay(), None);
    }

    /// One call a device could not separate leaves the whole set without a mean, however many it could.
    /// Mutation: drop the `unseparated == 0` condition; the mean reads 2, half the separated call's cost.
    #[test]
    fn an_unseparated_call_leaves_no_mean() {
        let mut total = ReplayTiming::one(us(4), Some(Duration::ZERO));
        total.accumulate(ReplayTiming::one(us(500), None));
        assert_eq!(total.host_us_per_replay(), None);
        assert_eq!(
            (total.replays, total.unseparated, total.host),
            (2, 1, us(4))
        );
    }
}
