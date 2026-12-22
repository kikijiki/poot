//! Residency policy for off-device `HOSTED_ROWS` weight tables (such as `token_embd.weight` and
//! `per_layer_token_embd.weight`).
//!
//! Typed execution policy: never read from an environment variable in library code. At entry load,
//! **after** every device weight upload, pool table, state buffer and activation arena slot of the entry
//! has been allocated on the device (and after unified-memory uploads have dropped their staged page
//! cache), [`HostedResidency::Auto`] compares effective available host memory against the unpopulated
//! hosted-table byte ranges (`hosted_new_bytes`), any pending unified-memory device bytes
//! (`uma_pending_device_bytes`, `0` at post-allocation bind and `0` on discrete GPUs), and
//! `safety_headroom = max(8 GiB, MemTotal / 16)`.

use std::collections::HashMap;
use std::fmt;
use std::ops::Range;
use std::path::Path;
use std::str::FromStr;

use poot_quant::SourceRole;
use poot_quant::weights::{StoreGeneration, WeightKey};

/// Minimum safety headroom kept back under [`HostedResidency::Auto`] (`8 GiB`).
pub(crate) const MIN_HOSTED_SAFETY_HEADROOM_BYTES: u64 = 8 << 30;

/// How off-device `HOSTED_ROWS` weight tables use host memory at bind and inference.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum HostedResidency {
    /// Use [`Self::Resident`] when effective available host RAM (the smaller of `/proc/meminfo`
    /// `MemAvailable` and any active cgroup v2 `memory.max - memory.current` headroom) covers the
    /// unpopulated hosted-table bytes plus any pending unified-memory device allocations and
    /// `max(8 GiB, MemTotal / 16)` safety headroom; otherwise fall back to [`Self::Stream`].
    #[default]
    Auto,
    /// Pre-populate clean read-only file-backed PTEs (`MADV_POPULATE_READ`, falling back to
    /// `MADV_WILLNEED`) at bind and gather rows directly from the private checkpoint mapping
    /// (`RssFile`, zero per-row file syscalls, still reclaimable by the kernel without swap).
    Resident,
    /// Evict hosted-table page cache at bind (`POSIX_FADV_DONTNEED`) and stream only the requested
    /// rows per step via `posix_fadvise(WILLNEED)` and `pread64` (`VmRSS < 1 GiB`).
    Stream,
}

impl HostedResidency {
    /// The CLI flag value that names this policy: what [`FromStr`] parses and [`fmt::Display`] prints.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Resident => "resident",
            Self::Stream => "stream",
        }
    }

    /// Resolve `--hosted-weights` (when explicitly given) and `--low-ram` (shorthand for
    /// `--hosted-weights stream`).
    ///
    /// Passing `--low-ram` alone or alongside `--hosted-weights stream` resolves to [`Self::Stream`];
    /// combining `--low-ram` with `--hosted-weights resident` or `--hosted-weights auto` is refused
    /// with [`HostedResidencyConflict`].
    pub const fn resolve_cli(
        explicit: Option<Self>,
        low_ram: bool,
    ) -> Result<Self, HostedResidencyConflict> {
        match (explicit, low_ram) {
            (None, false) => Ok(Self::Auto),
            (Some(policy), false) => Ok(policy),
            (None | Some(Self::Stream), true) => Ok(Self::Stream),
            (Some(policy), true) => Err(HostedResidencyConflict { policy }),
        }
    }
}

impl fmt::Display for HostedResidency {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// A `--hosted-weights` value that names no [`HostedResidency`].
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[error("unknown hosted-weights policy {name:?}: expected auto, resident or stream")]
pub struct UnknownHostedResidency {
    /// The policy name the caller passed.
    pub name: String,
}

impl FromStr for HostedResidency {
    type Err = UnknownHostedResidency;

    fn from_str(name: &str) -> Result<Self, Self::Err> {
        match name {
            "auto" => Ok(Self::Auto),
            "resident" => Ok(Self::Resident),
            "stream" => Ok(Self::Stream),
            other => Err(UnknownHostedResidency {
                name: other.to_string(),
            }),
        }
    }
}

/// `--low-ram` was passed alongside an incompatible `--hosted-weights` policy.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[error("--low-ram cannot be used with --hosted-weights {policy}")]
pub struct HostedResidencyConflict {
    /// The conflicting `--hosted-weights` policy.
    pub policy: HostedResidency,
}

/// Concrete hosted-table execution mode chosen for a loaded entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ResolvedHostedResidency {
    Resident,
    Stream,
}

impl ResolvedHostedResidency {
    pub(crate) const fn name(self) -> &'static str {
        match self {
            Self::Resident => "resident",
            Self::Stream => "stream",
        }
    }
}

/// Active cgroup v2 `memory.max - memory.current` headroom across the process's hierarchy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CgroupAvail {
    /// No finite v2 memory limit applies (`memory.max` is `"max"`, absent, or no v2 membership).
    Unlimited,
    /// Tightest `memory.max - memory.current` across all limited v2 ancestors.
    Finite(u64),
    /// A finite limit file exists in the hierarchy, or its directory could not be inspected cleanly,
    /// and its limit or `memory.current` could not be parsed.
    Unaccounted,
}

/// Inputs to [`decide_auto_headroom`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct AutoHeadroomInput {
    pub(crate) mem_total: u64,
    pub(crate) mem_avail: u64,
    pub(crate) cgroup_avail: CgroupAvail,
    pub(crate) unified_memory: bool,
    pub(crate) uma_pending_device_bytes: u64,
    pub(crate) hosted_new_bytes: u64,
}

/// Result of [`decide_auto_headroom`], carrying the computed figures for structured logging and tests.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct AutoDecision {
    pub(crate) mode: ResolvedHostedResidency,
    pub(crate) effective_avail: Option<u64>,
    pub(crate) safety_headroom: u64,
    pub(crate) uma_pending_bytes: u64,
}

/// Pure headroom decision for [`HostedResidency::Auto`].
pub(crate) fn decide_auto_headroom(input: AutoHeadroomInput) -> AutoDecision {
    let safety_headroom = MIN_HOSTED_SAFETY_HEADROOM_BYTES.max(input.mem_total / 16);
    let uma_pending_bytes = if input.unified_memory {
        input.uma_pending_device_bytes
    } else {
        0
    };
    let effective_avail = match input.cgroup_avail {
        CgroupAvail::Unlimited => Some(input.mem_avail),
        CgroupAvail::Finite(cgroup_avail) => Some(input.mem_avail.min(cgroup_avail)),
        CgroupAvail::Unaccounted => None,
    };
    let required = uma_pending_bytes
        .checked_add(input.hosted_new_bytes)
        .and_then(|sum| sum.checked_add(safety_headroom));
    let mode = match (effective_avail, required) {
        (Some(avail), Some(req)) if avail >= req => ResolvedHostedResidency::Resident,
        _ => ResolvedHostedResidency::Stream,
    };
    AutoDecision {
        mode,
        effective_avail,
        safety_headroom,
        uma_pending_bytes,
    }
}

/// Parse `MemTotal` and `MemAvailable` (in bytes) from a `/proc/meminfo` snapshot.
pub(crate) fn parse_meminfo_totals(meminfo: &str) -> Option<(u64, u64)> {
    let total = poot_runtime_common::host_memory::meminfo_bytes(meminfo, "MemTotal")?;
    let avail = poot_runtime_common::host_memory::meminfo_bytes(meminfo, "MemAvailable")?;
    Some((total, avail))
}

/// Read active cgroup v2 `memory.max - memory.current` headroom under `root` (`/sys/fs/cgroup`) for a
/// `/proc/self/cgroup` text `membership`, walking every ancestor up to `root`.
///
/// Missing `/proc/self/cgroup` entries, v1-only hierarchies, missing `memory.max` files (`NotFound`)
/// and `"max"` limits impose no cap ([`CgroupAvail::Unlimited`]). A malformed `memory.max` or a finite
/// `memory.max` with a missing or malformed `memory.current` returns [`CgroupAvail::Unaccounted`] so
/// `Auto` fails safe to `Stream` instead of risking a container OOM.
pub(crate) fn cgroup_v2_available(root: &Path, membership: &str) -> CgroupAvail {
    let Some(path) = membership.lines().find_map(|line| line.strip_prefix("0::")) else {
        return CgroupAvail::Unlimited;
    };
    let rel = path.trim().trim_start_matches('/');
    // Reject parent-directory traversal components in malformed cgroup text so `ancestors()` stays
    // strictly inside `root`.
    if Path::new(rel)
        .components()
        .any(|c| matches!(c, std::path::Component::ParentDir))
    {
        return CgroupAvail::Unaccounted;
    }
    let own = root.join(rel);
    let mut min_avail: Option<u64> = None;
    for level in own.ancestors().take_while(|level| level.starts_with(root)) {
        let max_raw = match std::fs::read_to_string(level.join("memory.max")) {
            Ok(text) => text,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => continue,
            Err(_) => return CgroupAvail::Unaccounted,
        };
        let max_trimmed = max_raw.trim();
        if max_trimmed == "max" {
            continue;
        }
        let Ok(limit) = max_trimmed.parse::<u64>() else {
            return CgroupAvail::Unaccounted;
        };
        let Ok(current_raw) = std::fs::read_to_string(level.join("memory.current")) else {
            return CgroupAvail::Unaccounted;
        };
        let Ok(current) = current_raw.trim().parse::<u64>() else {
            return CgroupAvail::Unaccounted;
        };
        let avail = limit.saturating_sub(current);
        min_avail = Some(min_avail.map_or(avail, |prev| prev.min(avail)));
    }
    match min_avail {
        Some(avail) => CgroupAvail::Finite(avail),
        None => CgroupAvail::Unlimited,
    }
}

/// Probe live host memory and cgroup v2 headroom on Linux and decide [`HostedResidency::Auto`].
#[cfg(target_os = "linux")]
pub(crate) fn probe_and_decide_auto(
    unified_memory: bool,
    uma_pending_device_bytes: u64,
    hosted_new_bytes: u64,
) -> AutoDecision {
    let Ok(meminfo) = std::fs::read_to_string("/proc/meminfo") else {
        return AutoDecision {
            mode: ResolvedHostedResidency::Stream,
            effective_avail: None,
            safety_headroom: MIN_HOSTED_SAFETY_HEADROOM_BYTES,
            uma_pending_bytes: if unified_memory {
                uma_pending_device_bytes
            } else {
                0
            },
        };
    };
    let Some((mem_total, mem_avail)) = parse_meminfo_totals(&meminfo) else {
        return AutoDecision {
            mode: ResolvedHostedResidency::Stream,
            effective_avail: None,
            safety_headroom: MIN_HOSTED_SAFETY_HEADROOM_BYTES,
            uma_pending_bytes: if unified_memory {
                uma_pending_device_bytes
            } else {
                0
            },
        };
    };
    let cgroup_avail = match std::fs::read_to_string("/proc/self/cgroup") {
        Ok(membership) => cgroup_v2_available(Path::new("/sys/fs/cgroup"), &membership),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => CgroupAvail::Unlimited,
        Err(_) => CgroupAvail::Unaccounted,
    };
    decide_auto_headroom(AutoHeadroomInput {
        mem_total,
        mem_avail,
        cgroup_avail,
        unified_memory,
        uma_pending_device_bytes,
        hosted_new_bytes,
    })
}

/// Clean non-Linux fallback: without `/proc/meminfo` headroom accounting, conservatively choose
/// [`ResolvedHostedResidency::Stream`].
#[cfg(not(target_os = "linux"))]
pub(crate) fn probe_and_decide_auto(
    unified_memory: bool,
    uma_pending_device_bytes: u64,
    _hosted_new_bytes: u64,
) -> AutoDecision {
    AutoDecision {
        mode: ResolvedHostedResidency::Stream,
        effective_avail: None,
        safety_headroom: MIN_HOSTED_SAFETY_HEADROOM_BYTES,
        uma_pending_bytes: if unified_memory {
            uma_pending_device_bytes
        } else {
            0
        },
    }
}

/// One byte range of a hosted table entry in a [`poot_quant::weights::WeightStore`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct HostedByteSpan {
    pub(crate) key: WeightKey,
    pub(crate) generation: StoreGeneration,
    pub(crate) role: Option<SourceRole>,
    pub(crate) bytes: Range<usize>,
}

/// Tracks which `(StoreGeneration, Option<SourceRole>)` byte intervals have already been pre-populated
/// into `RssFile` PTEs on this engine, so `hosted_new_bytes` counts each distinct unpopulated byte once
/// and multi-entry preparation (`decode`, `prefill`, curve workloads) never re-populates the same range.
#[derive(Default)]
pub(crate) struct HostedPopulation {
    populated: HashMap<(StoreGeneration, Option<SourceRole>), Vec<Range<usize>>>,
}

impl HostedPopulation {
    /// Deduplicate `spans` within the candidate set and subtract intervals already marked populated,
    /// returning `(hosted_new_bytes, unpopulated_spans)`.
    pub(crate) fn unpopulated(&self, spans: &[HostedByteSpan]) -> (u64, Vec<HostedByteSpan>) {
        // First deduplicate within `spans` themselves using a scratch interval map so overlapping or
        // repeated spans across slots/runs of one entry are counted and populated at most once.
        let mut seen = self.populated.clone();
        let mut new_bytes = 0u64;
        let mut unpopulated = Vec::new();
        for span in spans {
            if span.bytes.start >= span.bytes.end {
                continue;
            }
            let intervals = seen.entry((span.generation, span.role)).or_default();
            for piece in subtract_intervals(intervals, span.bytes.clone()) {
                new_bytes = new_bytes.saturating_add((piece.end - piece.start) as u64);
                insert_interval(intervals, piece.clone());
                unpopulated.push(HostedByteSpan {
                    key: span.key.clone(),
                    generation: span.generation,
                    role: span.role,
                    bytes: piece,
                });
            }
        }
        (new_bytes, unpopulated)
    }

    /// Deduplicate `spans` independent of `self.populated`, for `Stream` eviction of an entry's distinct
    /// hosted ranges.
    pub(crate) fn distinct_spans(spans: &[HostedByteSpan]) -> (u64, Vec<HostedByteSpan>) {
        let empty = Self::default();
        empty.unpopulated(spans)
    }

    /// Record `spans` as populated.
    pub(crate) fn mark_populated(&mut self, spans: &[HostedByteSpan]) {
        for span in spans {
            if span.bytes.start < span.bytes.end {
                let intervals = self
                    .populated
                    .entry((span.generation, span.role))
                    .or_default();
                insert_interval(intervals, span.bytes.clone());
            }
        }
    }

    /// Remove `spans` from the populated set when evicted under `Stream`.
    pub(crate) fn mark_evicted(&mut self, spans: &[HostedByteSpan]) {
        for span in spans {
            let Some(intervals) = self.populated.get_mut(&(span.generation, span.role)) else {
                continue;
            };
            remove_interval(intervals, span.bytes.clone());
            if intervals.is_empty() {
                self.populated.remove(&(span.generation, span.role));
            }
        }
    }
}

/// Non-empty sub-ranges of `target` not covered by sorted non-overlapping `covered`.
fn subtract_intervals(covered: &[Range<usize>], target: Range<usize>) -> Vec<Range<usize>> {
    let mut out = Vec::new();
    let mut cursor = target.start;
    for interval in covered {
        if interval.end <= cursor {
            continue;
        }
        if interval.start >= target.end {
            break;
        }
        if interval.start > cursor {
            out.push(cursor..interval.start.min(target.end));
        }
        cursor = cursor.max(interval.end);
        if cursor >= target.end {
            break;
        }
    }
    if cursor < target.end {
        out.push(cursor..target.end);
    }
    out
}

/// Insert `added` into sorted non-overlapping `intervals`, coalescing adjacent or overlapping ranges.
fn insert_interval(intervals: &mut Vec<Range<usize>>, added: Range<usize>) {
    if added.start >= added.end {
        return;
    }
    intervals.push(added);
    intervals.sort_unstable_by_key(|r| r.start);
    let mut merged: Vec<Range<usize>> = Vec::with_capacity(intervals.len());
    for range in intervals.drain(..) {
        if let Some(last) = merged.last_mut()
            && range.start <= last.end
        {
            last.end = last.end.max(range.end);
        } else {
            merged.push(range);
        }
    }
    *intervals = merged;
}

/// Subtract `removed` from sorted non-overlapping `intervals`.
fn remove_interval(intervals: &mut Vec<Range<usize>>, removed: Range<usize>) {
    if removed.start >= removed.end {
        return;
    }
    let mut next = Vec::with_capacity(intervals.len());
    for range in intervals.drain(..) {
        if range.end <= removed.start || range.start >= removed.end {
            next.push(range);
            continue;
        }
        if range.start < removed.start {
            next.push(range.start..removed.start);
        }
        if range.end > removed.end {
            next.push(removed.end..range.end);
        }
    }
    *intervals = next;
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1 << 30;

    #[test]
    fn hosted_residency_round_trips_and_resolves_cli_combinations() {
        assert_eq!(HostedResidency::default(), HostedResidency::Auto);
        for (text, policy) in [
            ("auto", HostedResidency::Auto),
            ("resident", HostedResidency::Resident),
            ("stream", HostedResidency::Stream),
        ] {
            assert_eq!(policy.name(), text);
            assert_eq!(policy.to_string(), text);
            assert_eq!(text.parse::<HostedResidency>(), Ok(policy));
        }
        let unknown = "mmap".parse::<HostedResidency>().unwrap_err();
        assert_eq!(
            unknown,
            UnknownHostedResidency {
                name: "mmap".to_string()
            }
        );
        assert!(
            unknown
                .to_string()
                .contains("expected auto, resident or stream"),
            "{unknown}"
        );

        assert_eq!(
            HostedResidency::resolve_cli(None, false),
            Ok(HostedResidency::Auto)
        );
        assert_eq!(
            HostedResidency::resolve_cli(Some(HostedResidency::Resident), false),
            Ok(HostedResidency::Resident)
        );
        assert_eq!(
            HostedResidency::resolve_cli(None, true),
            Ok(HostedResidency::Stream)
        );
        assert_eq!(
            HostedResidency::resolve_cli(Some(HostedResidency::Stream), true),
            Ok(HostedResidency::Stream)
        );
        assert_eq!(
            HostedResidency::resolve_cli(Some(HostedResidency::Resident), true),
            Err(HostedResidencyConflict {
                policy: HostedResidency::Resident,
            })
        );
        assert_eq!(
            HostedResidency::resolve_cli(Some(HostedResidency::Auto), true),
            Err(HostedResidencyConflict {
                policy: HostedResidency::Auto,
            })
        );
    }

    #[test]
    fn auto_headroom_covers_uma_discrete_boundaries_and_scaling() {
        // 1. Ample 128 GiB UMA (post-upload: 88 GiB MemAvailable, 21 GiB hosted, 8 GiB safety => Resident).
        let ample_uma = decide_auto_headroom(AutoHeadroomInput {
            mem_total: 128 * GIB,
            mem_avail: 88 * GIB,
            cgroup_avail: CgroupAvail::Unlimited,
            unified_memory: true,
            uma_pending_device_bytes: 0,
            hosted_new_bytes: 21 * GIB,
        });
        assert_eq!(ample_uma.mode, ResolvedHostedResidency::Resident);
        assert_eq!(ample_uma.safety_headroom, 8 * GIB);

        // 2. Tight 64 GiB UMA vs Discrete GPU on identical host RAM (50 GiB MemAvailable, 28 GiB pending
        //    device bytes, 20 GiB hosted, 8 GiB safety):
        //    - UMA needs 28 + 20 + 8 = 56 GiB > 50 GiB => Stream.
        //    - Discrete GPU ignores device VRAM (`uma_pending = 0`), needing 20 + 8 = 28 GiB <= 50 GiB => Resident.
        let tight_uma = decide_auto_headroom(AutoHeadroomInput {
            mem_total: 64 * GIB,
            mem_avail: 50 * GIB,
            cgroup_avail: CgroupAvail::Unlimited,
            unified_memory: true,
            uma_pending_device_bytes: 28 * GIB,
            hosted_new_bytes: 20 * GIB,
        });
        assert_eq!(tight_uma.mode, ResolvedHostedResidency::Stream);
        assert_eq!(tight_uma.uma_pending_bytes, 28 * GIB);

        let discrete = decide_auto_headroom(AutoHeadroomInput {
            unified_memory: false,
            ..AutoHeadroomInput {
                mem_total: 64 * GIB,
                mem_avail: 50 * GIB,
                cgroup_avail: CgroupAvail::Unlimited,
                unified_memory: true,
                uma_pending_device_bytes: 28 * GIB,
                hosted_new_bytes: 20 * GIB,
            }
        });
        assert_eq!(discrete.mode, ResolvedHostedResidency::Resident);
        assert_eq!(discrete.uma_pending_bytes, 0);

        // 3. Exact boundary values (`effective_avail == required` => Resident; `required - 1` => Stream),
        //    and `mem_total / 16` safety scaling above 128 GiB (256 GiB => 16 GiB safety headroom).
        let required = 10 * GIB + 20 * GIB + 16 * GIB; // uma_pending + hosted + (256 / 16)
        let exact = decide_auto_headroom(AutoHeadroomInput {
            mem_total: 256 * GIB,
            mem_avail: required,
            cgroup_avail: CgroupAvail::Unlimited,
            unified_memory: true,
            uma_pending_device_bytes: 10 * GIB,
            hosted_new_bytes: 20 * GIB,
        });
        assert_eq!(exact.safety_headroom, 16 * GIB);
        assert_eq!(exact.mode, ResolvedHostedResidency::Resident);

        let one_short = decide_auto_headroom(AutoHeadroomInput {
            mem_avail: required - 1,
            ..AutoHeadroomInput {
                mem_total: 256 * GIB,
                mem_avail: required,
                cgroup_avail: CgroupAvail::Unlimited,
                unified_memory: true,
                uma_pending_device_bytes: 10 * GIB,
                hosted_new_bytes: 20 * GIB,
            }
        });
        assert_eq!(one_short.mode, ResolvedHostedResidency::Stream);

        // 4. Overflow guard: `u64::MAX` hosted_new_bytes never overflows to Resident even at `u64::MAX` avail.
        let overflow = decide_auto_headroom(AutoHeadroomInput {
            mem_total: 128 * GIB,
            mem_avail: u64::MAX,
            cgroup_avail: CgroupAvail::Unlimited,
            unified_memory: false,
            uma_pending_device_bytes: 0,
            hosted_new_bytes: u64::MAX,
        });
        assert_eq!(overflow.mode, ResolvedHostedResidency::Stream);
    }

    #[test]
    fn cgroup_v2_limits_cap_effective_avail_and_malformed_or_missing_cgroups_handle_cleanly() {
        let root = poot_test_util::unique_temp_path("hosted_cgroup");
        std::fs::create_dir_all(root.join("parent/child")).unwrap();
        // Parent cap: 30 GiB max - 6 GiB current = 24 GiB avail (tighter than child's 45 GiB avail).
        std::fs::write(root.join("parent/memory.max"), format!("{}\n", 30 * GIB)).unwrap();
        std::fs::write(root.join("parent/memory.current"), format!("{}\n", 6 * GIB)).unwrap();
        std::fs::write(
            root.join("parent/child/memory.max"),
            format!("{}\n", 50 * GIB),
        )
        .unwrap();
        std::fs::write(
            root.join("parent/child/memory.current"),
            format!("{}\n", 5 * GIB),
        )
        .unwrap();

        let cg = cgroup_v2_available(&root, "0::/parent/child\n");
        assert_eq!(cg, CgroupAvail::Finite(24 * GIB));

        // Host has 100 GiB MemAvailable, but cgroup leaves 24 GiB < 20 GiB hosted + 8 GiB safety (28 GiB) => Stream.
        let capped = decide_auto_headroom(AutoHeadroomInput {
            mem_total: 128 * GIB,
            mem_avail: 100 * GIB,
            cgroup_avail: cg,
            unified_memory: false,
            uma_pending_device_bytes: 0,
            hosted_new_bytes: 20 * GIB,
        });
        assert_eq!(capped.effective_avail, Some(24 * GIB));
        assert_eq!(capped.mode, ResolvedHostedResidency::Stream);

        // Missing v2 line (v1-only), empty membership, or non-existent cgroup directory with no root limit => Unlimited fallback.
        assert_eq!(
            cgroup_v2_available(&root, "4:memory:/legacy\n"),
            CgroupAvail::Unlimited
        );
        assert_eq!(cgroup_v2_available(&root, ""), CgroupAvail::Unlimited);
        assert_eq!(
            cgroup_v2_available(&root, "0::/absent/subpath\n"),
            CgroupAvail::Unlimited
        );

        // Unlimited `"max"` in both levels => Unlimited.
        std::fs::write(root.join("parent/memory.max"), "max\n").unwrap();
        std::fs::write(root.join("parent/child/memory.max"), "max\n").unwrap();
        assert_eq!(
            cgroup_v2_available(&root, "0::/parent/child\n"),
            CgroupAvail::Unlimited
        );

        // Malformed `memory.max` => Unaccounted => Auto fails safe to Stream.
        std::fs::write(root.join("parent/child/memory.max"), "corrupt\n").unwrap();
        let bad_max = cgroup_v2_available(&root, "0::/parent/child\n");
        assert_eq!(bad_max, CgroupAvail::Unaccounted);
        assert_eq!(
            decide_auto_headroom(AutoHeadroomInput {
                mem_total: 128 * GIB,
                mem_avail: 100 * GIB,
                cgroup_avail: bad_max,
                unified_memory: false,
                uma_pending_device_bytes: 0,
                hosted_new_bytes: GIB,
            })
            .mode,
            ResolvedHostedResidency::Stream
        );

        // Finite `memory.max` with missing `memory.current` => Unaccounted => Stream.
        std::fs::write(
            root.join("parent/child/memory.max"),
            format!("{}\n", 50 * GIB),
        )
        .unwrap();
        std::fs::remove_file(root.join("parent/child/memory.current")).unwrap();
        assert_eq!(
            cgroup_v2_available(&root, "0::/parent/child\n"),
            CgroupAvail::Unaccounted
        );

        // Parent-dir traversal in malformed `/proc/self/cgroup` => Unaccounted.
        assert_eq!(
            cgroup_v2_available(&root, "0::/../escape\n"),
            CgroupAvail::Unaccounted
        );

        // Malformed `/proc/meminfo` => None.
        assert_eq!(parse_meminfo_totals("MemTotal: 1024 kB\n"), None);
        assert_eq!(
            parse_meminfo_totals("MemTotal: 2048 kB\nMemAvailable: 1024 kB\n"),
            Some((2048 * 1024, 1024 * 1024))
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn hosted_population_deduplicates_overlaps_and_tracks_eviction() {
        let mut store_builder = poot_quant::weights::WeightStore::builder();
        let dummy = poot_quant::weights::DenseWeight::try_new(
            poot_tensor::DType::I8,
            vec![1000],
            poot_quant::StoredBytes::from(vec![0u8; 1000]),
        )
        .unwrap();
        store_builder
            .insert("t0", poot_quant::weights::WeightEntry::Dense(dummy))
            .unwrap();
        let store = store_builder.build();
        let generation = store.generation("t0").unwrap();
        let span = |range: Range<usize>| HostedByteSpan {
            key: WeightKey::from("t0"),
            generation,
            role: None,
            bytes: range,
        };

        let mut pop = HostedPopulation::default();
        // Overlapping spans 0..400 and 200..600 in one entry => 600 distinct new bytes.
        let (bytes, pieces) = pop.unpopulated(&[span(0..400), span(200..600), span(0..400)]);
        assert_eq!(bytes, 600);
        pop.mark_populated(&pieces);

        // Already populated => 0 new bytes; partial extension 500..900 => only 600..900 (300 bytes) new.
        assert_eq!(pop.unpopulated(&[span(100..500)]).0, 0);
        let (ext_bytes, ext_pieces) = pop.unpopulated(&[span(500..900)]);
        assert_eq!(ext_bytes, 300);
        assert_eq!(ext_pieces.len(), 1);
        assert_eq!(ext_pieces[0].bytes, 600..900);
        pop.mark_populated(&ext_pieces);

        // Evicting 200..700 leaves 0..200 and 700..900 populated, so 0..900 now needs 500 bytes.
        pop.mark_evicted(&[span(200..700)]);
        let (re_bytes, re_pieces) = pop.unpopulated(&[span(0..900)]);
        assert_eq!(re_bytes, 500);
        assert_eq!(re_pieces[0].bytes, 200..700);
    }
}
