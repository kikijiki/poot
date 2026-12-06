//! Virtualizable time (`Clock`, `Timestamp`, `Tick`, `Deadline`), timestamp formatting, and process-unique
//! execution identifiers.
//!
//! Production pool/scheduler paths use [`SystemClock`]; the simulator injects [`crate::sim::SimClock`].
//! Direct `std::thread::sleep`, `Instant::now`, and `SystemTime::now` calls are banned by `clippy.toml`
//! `disallowed-methods` and permitted only here, in the production OpenSSH transport (`ssh.rs`), and on
//! explicitly marked unmigrated legacy functions.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// Wall-clock UTC timestamp in whole seconds since the Unix epoch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub(crate) struct Timestamp(i64);

impl Timestamp {
    pub(crate) const fn from_secs(secs: i64) -> Self {
        Self(secs)
    }

    pub(crate) const fn as_secs(self) -> i64 {
        self.0
    }

    pub(crate) fn iso(self) -> String {
        iso_from_secs(self.0)
    }
}

impl std::fmt::Display for Timestamp {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.iso())
    }
}

/// Monotonic time in milliseconds since a [`Clock`] started.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub(crate) struct Tick(u64);

impl Tick {
    pub(crate) const ZERO: Self = Self(0);

    pub(crate) const fn from_millis(ms: u64) -> Self {
        Self(ms)
    }

    pub(crate) const fn from_secs(secs: u64) -> Self {
        Self(secs.saturating_mul(1000))
    }

    pub(crate) const fn as_millis(self) -> u64 {
        self.0
    }

    pub(crate) const fn as_secs(self) -> u64 {
        self.0 / 1000
    }

    pub(crate) fn saturating_add(self, d: Duration) -> Self {
        let ms = u64::try_from(d.as_millis()).unwrap_or(u64::MAX);
        Self(self.0.saturating_add(ms))
    }

    pub(crate) const fn saturating_duration_since(self, earlier: Self) -> Duration {
        Duration::from_millis(self.0.saturating_sub(earlier.0))
    }
}

/// Monotonic deadline passed to operations with a time budget (design 9.1).
pub(crate) type Deadline = Tick;

/// Time as the pool, scheduler, and provisioning see it: UTC wall clock, monotonic tick, and bounded waits.
/// Production is [`SystemClock`]; tests advance [`crate::sim::SimClock`] instead of sleeping in real time.
pub(crate) trait Clock {
    /// Current wall-clock UTC timestamp (unix seconds).
    fn now(&self) -> Timestamp;
    /// Monotonic elapsed tick since this clock started (milliseconds).
    fn monotonic(&self) -> Tick;
    /// Wait until `target` (or, for `SimClock`, `min(target, next_world_event)`).
    fn sleep_until(&self, target: Tick);

    /// Elapsed monotonic duration since this clock started.
    fn elapsed(&self) -> Duration {
        Duration::from_millis(self.monotonic().as_millis())
    }

    /// Sleep for `d` monotonic time.
    fn sleep(&self, d: Duration) {
        if d.is_zero() {
            return;
        }
        let target = self.monotonic().saturating_add(d);
        while self.monotonic() < target {
            let before = self.monotonic();
            self.sleep_until(target);
            if self.monotonic() <= before {
                break;
            }
        }
    }

    /// Compute a monotonic [`Deadline`] `budget` from now.
    fn deadline(&self, budget: Duration) -> Deadline {
        self.monotonic().saturating_add(budget)
    }
}

pub(crate) struct SystemClock(Instant);

impl SystemClock {
    #[expect(
        clippy::disallowed_methods,
        reason = "SystemClock is the production monotonic time source"
    )]
    pub(crate) fn start() -> Self {
        Self(Instant::now())
    }
}

impl Clock for SystemClock {
    #[expect(
        clippy::disallowed_methods,
        reason = "SystemClock is the production wall-clock time source"
    )]
    fn now(&self) -> Timestamp {
        let secs = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_secs() as i64);
        Timestamp::from_secs(secs)
    }

    fn monotonic(&self) -> Tick {
        Tick::from_millis(u64::try_from(self.0.elapsed().as_millis()).unwrap_or(u64::MAX))
    }

    #[expect(
        clippy::disallowed_methods,
        reason = "SystemClock is the production sleep implementation"
    )]
    fn sleep_until(&self, target: Tick) {
        let now = self.monotonic();
        if target > now {
            std::thread::sleep(target.saturating_duration_since(now));
        }
    }
}

/// Real wall-clock stopwatch used solely by [`crate::sim::SimClock`] to assert that virtual `sleep_until`
/// never blocks on real wall time (SC-012: `< 50 ms`).
pub(crate) struct RealWallStopwatch(Instant);

impl RealWallStopwatch {
    #[expect(
        clippy::disallowed_methods,
        reason = "measures real wall time inside SimClock::sleep_until to enforce SC-012"
    )]
    pub(crate) fn start() -> Self {
        Self(Instant::now())
    }

    pub(crate) fn elapsed(&self) -> Duration {
        self.0.elapsed()
    }
}

static EXEC_RUN_SEQ: AtomicU64 = AtomicU64::new(0);

#[expect(
    clippy::disallowed_methods,
    reason = "legacy wall-clock helper outside pool/scheduler paths"
)]
pub(crate) fn now_iso() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_secs() as i64;
    iso_from_secs(secs)
}

/// UTC ISO `minutes` from now, negative for the past (the `--keep-warm` expiry and the miss window). Same format as
/// [`now_iso`], so they compare as strings.
#[expect(
    clippy::disallowed_methods,
    reason = "legacy wall-clock helper outside pool/scheduler paths"
)]
pub(crate) fn iso_in_minutes(minutes: i64) -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_secs() as i64
        + minutes * 60;
    iso_from_secs(secs)
}

/// How long after its creation a pod may be missing from RunPod's list without being gone: the list is eventually
/// consistent, so a pod created moments before it was read can be absent.
pub(crate) const LISTING_GRACE_SECS: i64 = 60;

/// Was a pod created at `created_at` less than [`LISTING_GRACE_SECS`] before `checked_at` (or after it)? An
/// unparseable timestamp is not within the grace.
pub(crate) fn created_within_listing_grace(created_at: &str, checked_at: i64) -> bool {
    secs_from_iso(created_at).is_some_and(|created| created > checked_at - LISTING_GRACE_SECS)
}

#[expect(
    clippy::disallowed_methods,
    reason = "legacy exec run id helper outside pool/scheduler paths"
)]
pub(crate) fn new_exec_run_id() -> String {
    let seq = EXEC_RUN_SEQ.fetch_add(1, Ordering::Relaxed);
    exec_run_id_from(SystemTime::now(), std::process::id(), seq)
}

pub(crate) fn exec_run_id_from(time: SystemTime, pid: u32, seq: u64) -> String {
    let duration = time.duration_since(UNIX_EPOCH).unwrap();
    format!(
        "exec-{}-{:09}-{pid}-{seq}",
        duration.as_secs(),
        duration.subsec_nanos()
    )
}

pub(crate) fn iso_from_secs(secs: i64) -> String {
    // ISO-8601 UTC without a date crate (Howard Hinnant's civil-from-days).
    let days = secs.div_euclid(86400);
    let tod = secs.rem_euclid(86400);
    let (h, mi, s) = (tod / 3600, (tod % 3600) / 60, tod % 60);
    let z = days + 719468;
    let era = if z >= 0 { z } else { z - 146096 } / 146097;
    let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    format!("{y:04}-{m:02}-{d:02}T{h:02}:{mi:02}:{s:02}Z")
}

/// Seconds since the epoch of an ISO timestamp in the format of [`iso_from_secs`] (the DB's `created_at`/`updated_at`).
/// `None` for any other shape.
pub(crate) fn secs_from_iso(iso: &str) -> Option<i64> {
    let b = iso.as_bytes();
    if b.len() != 20
        || b[4] != b'-'
        || b[7] != b'-'
        || b[10] != b'T'
        || b[13] != b':'
        || b[16] != b':'
        || b[19] != b'Z'
    {
        return None;
    }
    let num = |a: usize, z: usize| iso.get(a..z)?.parse::<i64>().ok();
    let (y, m, d) = (num(0, 4)?, num(5, 7)?, num(8, 10)?);
    let (h, mi, s) = (num(11, 13)?, num(14, 16)?, num(17, 19)?);
    if !(1..=12).contains(&m) || !(1..=31).contains(&d) || h > 23 || mi > 59 || s > 60 {
        return None;
    }
    // Howard Hinnant's days-from-civil, the inverse of the conversion in `iso_from_secs`.
    let y = if m <= 2 { y - 1 } else { y };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400;
    let mp = if m > 2 { m - 3 } else { m + 9 };
    let doy = (153 * mp + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    let days = era * 146097 + doe - 719468;
    Some(days * 86400 + h * 3600 + mi * 60 + s)
}

/// Parse a UTC RFC3339 timestamp with optional fractional seconds (e.g. RunPod v2 `createdAt` such as
/// `"2026-12-06T01:02:03.456Z"` or `"2026-12-06T01:02:03Z"`) into unix seconds.
pub(crate) fn secs_from_rfc3339_utc(ts: &str) -> Option<i64> {
    if let Some(secs) = secs_from_iso(ts) {
        return Some(secs);
    }
    let stripped = ts.strip_suffix('Z')?;
    let (head, frac) = stripped.split_once('.')?;
    if frac.is_empty() || !frac.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let normalized = format!("{head}Z");
    secs_from_iso(&normalized)
}

/// The current time, seconds since the epoch.
#[expect(
    clippy::disallowed_methods,
    reason = "legacy wall-clock helper outside pool/scheduler paths"
)]
pub(crate) fn now_secs() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs() as i64)
}

/// Local UTC offset in seconds, read once from `date +%z` (e.g. "+0900" -> 32400); 0 if `date` is
/// unavailable. The DB stores UTC; the log prefix uses local time.
fn local_offset_secs() -> i64 {
    static OFF: OnceLock<i64> = OnceLock::new();
    *OFF.get_or_init(|| {
        std::process::Command::new("date")
            .arg("+%z")
            .output()
            .ok()
            .and_then(|o| String::from_utf8(o.stdout).ok())
            .and_then(|s| {
                let z = s.trim();
                let b = z.as_bytes();
                if b.len() < 5 {
                    return None;
                }
                let sign = if b[0] == b'-' { -1 } else { 1 };
                let hh: i64 = z.get(1..3)?.parse().ok()?;
                let mm: i64 = z.get(3..5)?.parse().ok()?;
                Some(sign * (hh * 3600 + mm * 60))
            })
            .unwrap_or(0)
    })
}

/// Current local wall-clock as `HH:MM:SS` for the log prefix.
#[expect(
    clippy::disallowed_methods,
    reason = "legacy log timestamp helper outside pool/scheduler paths"
)]
pub(crate) fn now_local_hms() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
        + local_offset_secs();
    let tod = secs.rem_euclid(86400);
    format!("{:02}:{:02}:{:02}", tod / 3600, (tod % 3600) / 60, tod % 60)
}
