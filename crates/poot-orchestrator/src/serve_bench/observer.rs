//! Pure-Rust 50 ms Linux host and GPU observer, page-cache warmer, thermal start gate,
//! foreign contention meter, and ordered `/tmp/poot-gpu.lock` + `/tmp/poot-heavy.lock` guard.
//!
//! Splits process-tree host memory into `peak_rss_anon_bytes` (private heap/arenas),
//! `peak_rss_file_bytes` (reclaimable page-cache mmap), and `peak_rss_shmem_bytes`, records
//! `/proc/meminfo` `MemAvailable` (`before`, `min`, `after`), and cuts exact `load` vs `inference`
//! `memory_phases` at the server's `load_end` and `warmup_end` timestamps.

use std::collections::{HashMap, HashSet};
use std::fs::{File, OpenOptions};
use std::io::Read;
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use serde::{Deserialize, Serialize};

use super::{ServeBenchError, ServeBenchResult};
use crate::clock::Clock;
use crate::progress::ThermalSnapshot;

/// Default device lock acquisition order (matches `benchmarks/harness/device_locks.py::ORDER`).
/// `/tmp/poot-heavy.lock` ALWAYS nests strictly inside `/tmp/poot-gpu.lock` to prevent AB-BA deadlocks with `poot-cargo`.
pub(crate) const DEFAULT_DEVICE_LOCKS: &[&str] = &["/tmp/poot-gpu.lock", "/tmp/poot-heavy.lock"];

/// Minimum `MemAvailable` required on Strix Halo before launching a `>= 20B` / `>= 18 GiB` model locally (`AGENTS.md`).
pub(crate) const STRIX_HALO_LARGE_MODEL_MIN_MEM_AVAILABLE_BYTES: u64 = 48 * (1_u64 << 30);
const LARGE_MODEL_WEIGHT_THRESHOLD_BYTES: u64 = 18 * (1_u64 << 30);

const THERMAL_MARGIN_C: f64 = 22.0;
const GPU_OBSERVED_THROTTLE_C: f64 = 87.0;
const CPU_OBSERVED_THROTTLE_C: f64 = 89.0;
const FOREIGN_CPU_SHARE_LIMIT: f64 = 0.20;

/// Resident host memory of a process tree in bytes (`/proc/<pid>/status`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct ProcessTreeMemory {
    pub(crate) rss_bytes: u64,
    pub(crate) rss_anon_bytes: u64,
    pub(crate) rss_file_bytes: u64,
    pub(crate) rss_shmem_bytes: u64,
    pub(crate) cpu_jiffies: u64,
}

/// Peaks recorded over one exact memory phase (`load` or `inference`) matching `result.schema.json#/definitions/memoryPhase`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct MemoryPhasePeaks {
    pub(crate) rss_bytes: Option<u64>,
    pub(crate) rss_anon_bytes: Option<u64>,
    pub(crate) rss_file_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) rss_shmem_bytes: Option<u64>,
    pub(crate) vram_bytes: Option<u64>,
    pub(crate) gtt_bytes: Option<u64>,
}

/// Exact `load` (up to `load_end`) and `inference` (after `warmup_end`) memory split.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct MemoryPhases {
    pub(crate) load: MemoryPhasePeaks,
    pub(crate) inference: MemoryPhasePeaks,
}

/// Page-cache state recorded per cell (`result.schema.json#/properties/page_cache`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct PageCacheRecord {
    pub(crate) state: String,
    pub(crate) files: usize,
    pub(crate) bytes: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) major_faults: Option<u64>,
}

/// Complete external observer fields merged onto a result row (`_OBSERVER_RESULT_FIELDS` in `bench.py`).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub(crate) struct ObserverSummary {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) mem_available_before_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) mem_available_min_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) mem_available_after_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) peak_vram_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) vram_baseline_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) peak_gtt_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) peak_rss_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) peak_rss_anon_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) peak_rss_file_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) peak_rss_shmem_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) memory_phases: Option<MemoryPhases>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) gpu_util_mean_pct: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) gpu_util_peak_pct: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) cpu_util_mean_pct: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) cpu_util_peak_pct: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) peak_power_w: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) energy_j: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) energy_wh: Option<f64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(crate) util_series: Vec<[serde_json::Value; 6]>,
    pub(crate) sampler_interval_ms: u64,
    #[serde(skip)]
    pub(crate) total_tree_cpu_jiffies: u64,
}

/// Read `MemAvailable` in bytes from `/proc/meminfo`.
pub(crate) fn read_mem_available_bytes(meminfo_path: &Path) -> Option<u64> {
    let text = std::fs::read_to_string(meminfo_path).ok()?;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("MemAvailable:") {
            let kib: u64 = rest.split_whitespace().next()?.parse().ok()?;
            return Some(kib.saturating_mul(1024));
        }
    }
    None
}

/// Enforce the Strix Halo large-model host-memory preflight guard (`>= 48 GiB` `MemAvailable` before launching
/// `>= 20B` / `>= 18 GiB` models locally so unified-memory GTT + page cache never trigger OOM).
pub(crate) fn check_large_model_memory_guard(
    model_id: &str,
    weight_bytes: u64,
    mem_available_bytes: u64,
) -> ServeBenchResult<()> {
    let id_lower = model_id.to_ascii_lowercase();
    let looks_large = weight_bytes >= LARGE_MODEL_WEIGHT_THRESHOLD_BYTES
        || id_lower.contains("35b")
        || id_lower.contains("27b")
        || id_lower.contains("30b")
        || id_lower.contains("32b")
        || id_lower.contains("70b");
    if looks_large && mem_available_bytes < STRIX_HALO_LARGE_MODEL_MIN_MEM_AVAILABLE_BYTES {
        let avail_gib = (mem_available_bytes as f64) / ((1_u64 << 30) as f64);
        let req_gib =
            (STRIX_HALO_LARGE_MODEL_MIN_MEM_AVAILABLE_BYTES as f64) / ((1_u64 << 30) as f64);
        return Err(ServeBenchError::StrixHaloMemoryGuard {
            model_id: model_id.to_string(),
            avail_gib,
            required_gib: req_gib,
        });
    }
    Ok(())
}

/// Enumerate all weight files belonging to `model_path` (a directory, single `.gguf`, or split `-0000N-of-0000M.gguf`).
pub(crate) fn resolve_weight_files(model_path: &Path) -> ServeBenchResult<Vec<PathBuf>> {
    if model_path.is_dir() {
        let mut files = Vec::new();
        collect_files_recursive(model_path, &mut files)?;
        files.sort();
        if files.is_empty() {
            return Err(ServeBenchError::NoWeightsInDir {
                path: model_path.to_path_buf(),
            });
        }
        return Ok(files);
    }
    if let Some((stem, total)) = parse_gguf_shard_name(model_path) {
        let parent = model_path.parent().unwrap_or_else(|| Path::new("."));
        let mut shards = Vec::with_capacity(total);
        let mut missing = Vec::new();
        for idx in 1..=total {
            let name = format!("{stem}-{idx:05}-of-{total:05}.gguf");
            let candidate = parent.join(&name);
            if !candidate.is_file() {
                missing.push(name);
            }
            shards.push(candidate);
        }
        if !missing.is_empty() {
            return Err(ServeBenchError::MissingWeightShards {
                total,
                missing: missing.join(", "),
            });
        }
        return Ok(shards);
    }
    if !model_path.is_file() {
        return Err(ServeBenchError::MissingWeightPath {
            path: model_path.to_path_buf(),
        });
    }
    Ok(vec![model_path.to_path_buf()])
}

fn collect_files_recursive(dir: &Path, out: &mut Vec<PathBuf>) -> ServeBenchResult<()> {
    for entry in std::fs::read_dir(dir).map_err(|source| ServeBenchError::UnreadablePath {
        path: dir.to_path_buf(),
        source,
    })? {
        let entry = entry?;
        let path = entry.path();
        if path.is_dir() {
            collect_files_recursive(&path, out)?;
        } else if path.is_file() {
            out.push(path);
        }
    }
    Ok(())
}

/// Parse `<stem>-<5digit>-of-<5digit>.gguf` -> `Some((stem, total_count))`.
pub(crate) fn parse_gguf_shard_name(path: &Path) -> Option<(String, usize)> {
    let name = path.file_name()?.to_str()?;
    let without_ext = name.strip_suffix(".gguf")?;
    if without_ext.len() < 15 {
        return None;
    }
    let (before_total, total_str) = without_ext.rsplit_once("-of-")?;
    if total_str.len() != 5 || !total_str.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let (stem, idx_str) = before_total.rsplit_once('-')?;
    if idx_str.len() != 5 || !idx_str.bytes().all(|b| b.is_ascii_digit()) || stem.is_empty() {
        return None;
    }
    let total: usize = total_str.parse().ok()?;
    let idx: usize = idx_str.parse().ok()?;
    if total == 0 || idx == 0 || idx > total {
        return None;
    }
    Some((stem.to_string(), total))
}

/// Pre-warm all weight files of `model_path` sequentially into the OS page cache (`POSIX_FADV_SEQUENTIAL`).
pub(crate) fn warm_page_cache(
    model_path: &Path,
    available_bytes: Option<u64>,
) -> ServeBenchResult<PageCacheRecord> {
    let files = resolve_weight_files(model_path)?;
    let mut sizes = Vec::with_capacity(files.len());
    let mut total_bytes = 0_u64;
    for file in &files {
        let sz = file
            .metadata()
            .map_err(|source| ServeBenchError::UnreadablePath {
                path: file.clone(),
                source,
            })?
            .len();
        sizes.push(sz);
        total_bytes = total_bytes.saturating_add(sz);
    }
    let avail = available_bytes
        .or_else(|| read_mem_available_bytes(Path::new("/proc/meminfo")))
        .unwrap_or(u64::MAX);
    if total_bytes > avail {
        return Err(ServeBenchError::ExceedsAvailableMemory {
            weight_bytes: total_bytes,
            avail_bytes: avail,
        });
    }

    let mut buf = vec![0_u8; 8 << 20];
    for (file, &expected_size) in files.iter().zip(sizes.iter()) {
        let mut f = File::open(file).map_err(|source| ServeBenchError::UnreadablePath {
            path: file.clone(),
            source,
        })?;
        // SAFETY: `f.as_raw_fd()` is an open valid file descriptor owned for the duration of this call.
        unsafe {
            let _ = libc::posix_fadvise(f.as_raw_fd(), 0, 0, libc::POSIX_FADV_SEQUENTIAL);
        }
        let mut read_total = 0_u64;
        loop {
            let n = f
                .read(&mut buf)
                .map_err(|source| ServeBenchError::UnreadablePath {
                    path: file.clone(),
                    source,
                })?;
            if n == 0 {
                break;
            }
            read_total += n as u64;
        }
        if read_total != expected_size {
            return Err(ServeBenchError::ShortWeightRead {
                path: file.clone(),
                read_bytes: read_total,
                expected_bytes: expected_size,
            });
        }
    }

    Ok(PageCacheRecord {
        state: "warm".into(),
        files: files.len(),
        bytes: total_bytes,
        major_faults: None,
    })
}

/// Cumulative major page faults (`ru_majflt`) of waited child processes.
pub(crate) fn children_major_faults() -> u64 {
    let mut usage: libc::rusage =
        // SAFETY: `libc::rusage` is a plain-old-data C struct valid when zeroed before `getrusage`.
        unsafe { std::mem::zeroed() };
    // SAFETY: `usage` points to writable stack memory for `getrusage`.
    let rc = unsafe { libc::getrusage(libc::RUSAGE_CHILDREN, &mut usage) };
    if rc == 0 && usage.ru_majflt >= 0 {
        usage.ru_majflt as u64
    } else {
        0
    }
}

/// Exclusive ordered flock guard over `/tmp/poot-gpu.lock` and `/tmp/poot-heavy.lock`.
pub(crate) struct DeviceLockGuard {
    files: Vec<File>,
}

impl DeviceLockGuard {
    /// Acquire each path in `lock_paths` sequentially in exclusive blocking mode.
    pub(crate) fn acquire(lock_paths: &[PathBuf]) -> ServeBenchResult<Self> {
        let mut files = Vec::with_capacity(lock_paths.len());
        for path in lock_paths {
            if let Some(parent) = path.parent() {
                let _ = std::fs::create_dir_all(parent);
            }
            let file = OpenOptions::new()
                .create(true)
                .write(true)
                .truncate(false)
                .open(path)
                .map_err(|source| ServeBenchError::OpenDeviceLock {
                    path: path.clone(),
                    source,
                })?;
            // SAFETY: `file.as_raw_fd()` is a valid open descriptor kept alive in `self.files` until `Drop`.
            let rc = unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX) };
            if rc != 0 {
                return Err(ServeBenchError::AcquireDeviceLock {
                    path: path.clone(),
                    source: std::io::Error::last_os_error(),
                });
            }
            files.push(file);
        }
        Ok(Self { files })
    }
}

impl Drop for DeviceLockGuard {
    fn drop(&mut self) {
        while let Some(file) = self.files.pop() {
            // SAFETY: `file` is still open; unlocking in reverse acquisition order mirrors nested lock release.
            unsafe {
                let _ = libc::flock(file.as_raw_fd(), libc::LOCK_UN);
            }
        }
    }
}

/// Parse `/proc/<pid>/stat` into `(ppid, utime + stime jiffies)`.
fn parse_proc_stat(stat_text: &str) -> Option<(u32, u64)> {
    let close_paren = stat_text.rfind(')')?;
    let after = stat_text.get(close_paren + 2..)?;
    let mut fields = after.split_whitespace();
    let _state = fields.next()?; // field 3
    let ppid: u32 = fields.next()?.parse().ok()?; // field 4
    // Advance fields 5..=13 (9 fields) to reach utime (14) and stime (15).
    for _ in 0..9 {
        fields.next()?;
    }
    let utime: u64 = fields.next()?.parse().ok()?;
    let stime: u64 = fields.next()?.parse().ok()?;
    Some((ppid, utime.saturating_add(stime)))
}

/// Parse `/proc/<pid>/status` into `(VmRSS, RssAnon, RssFile, RssShmem)` in bytes.
fn parse_proc_status(status_text: &str) -> Option<(u64, u64, u64, u64)> {
    let mut vmrss: Option<u64> = None;
    let mut anon = 0_u64;
    let mut file = 0_u64;
    let mut shmem = 0_u64;
    let mut saw_sub = false;
    for line in status_text.lines() {
        let mut parts = line.split_whitespace();
        let Some(key) = parts.next() else {
            continue;
        };
        let parse_kib = |mut p: std::str::SplitWhitespace<'_>| -> Option<u64> {
            p.next()?
                .parse::<u64>()
                .ok()
                .map(|k| k.saturating_mul(1024))
        };
        match key {
            "VmRSS:" => vmrss = parse_kib(parts),
            "RssAnon:" => {
                if let Some(v) = parse_kib(parts) {
                    anon = v;
                    saw_sub = true;
                }
            }
            "RssFile:" => {
                if let Some(v) = parse_kib(parts) {
                    file = v;
                    saw_sub = true;
                }
            }
            "RssShmem:" => {
                if let Some(v) = parse_kib(parts) {
                    shmem = v;
                    saw_sub = true;
                }
            }
            _ => {}
        }
    }
    let rss = vmrss?;
    if !saw_sub {
        anon = rss;
    }
    Some((rss, anon, file, shmem))
}

/// Sum `VmRSS`, `RssAnon`, `RssFile`, `RssShmem`, and CPU jiffies across `root_pid` and all descendant PIDs in `proc_root`.
pub(crate) fn sample_process_tree_proc(
    root_pid: u32,
    proc_root: &Path,
) -> Option<ProcessTreeMemory> {
    let entries = std::fs::read_dir(proc_root).ok()?;
    let mut children_map: HashMap<u32, Vec<u32>> = HashMap::new();
    let mut cpu_by_pid: HashMap<u32, u64> = HashMap::new();

    for entry in entries.flatten() {
        let Ok(name) = entry.file_name().into_string() else {
            continue;
        };
        let Ok(pid) = name.parse::<u32>() else {
            continue;
        };
        let Ok(stat_text) = std::fs::read_to_string(entry.path().join("stat")) else {
            continue;
        };
        if let Some((ppid, ticks)) = parse_proc_stat(&stat_text) {
            children_map.entry(ppid).or_default().push(pid);
            cpu_by_pid.insert(pid, ticks);
        }
    }

    if !cpu_by_pid.contains_key(&root_pid) {
        return None;
    }

    let mut tree_pids = Vec::new();
    let mut visited = HashSet::new();
    let mut stack = vec![root_pid];
    while let Some(pid) = stack.pop() {
        if !visited.insert(pid) {
            continue;
        }
        tree_pids.push(pid);
        if let Some(kids) = children_map.get(&pid) {
            stack.extend(kids.iter().copied());
        }
    }

    let mut total = ProcessTreeMemory::default();
    let mut any_status = false;
    for pid in tree_pids {
        total.cpu_jiffies = total
            .cpu_jiffies
            .saturating_add(cpu_by_pid.get(&pid).copied().unwrap_or(0));
        if let Ok(status_text) =
            std::fs::read_to_string(proc_root.join(pid.to_string()).join("status"))
            && let Some((rss, anon, file, shmem)) = parse_proc_status(&status_text)
        {
            total.rss_bytes = total.rss_bytes.saturating_add(rss);
            total.rss_anon_bytes = total.rss_anon_bytes.saturating_add(anon);
            total.rss_file_bytes = total.rss_file_bytes.saturating_add(file);
            total.rss_shmem_bytes = total.rss_shmem_bytes.saturating_add(shmem);
            any_status = true;
        }
    }
    any_status.then_some(total)
}

#[derive(Debug, Clone, Copy, Default)]
struct GpuSample {
    vram_bytes: Option<u64>,
    gtt_bytes: Option<u64>,
    gpu_util_pct: Option<f64>,
    power_w: Option<f64>,
}

struct GpuProbe {
    amd_device_dir: Option<PathBuf>,
    amd_hwmon_dir: Option<PathBuf>,
    has_nvidia_smi: bool,
}

impl GpuProbe {
    fn detect() -> Self {
        let drm = Path::new("/sys/class/drm");
        if let Ok(entries) = std::fs::read_dir(drm) {
            let mut cards: Vec<PathBuf> = entries
                .flatten()
                .map(|e| e.path())
                .filter(|p| {
                    p.file_name()
                        .and_then(|s| s.to_str())
                        .is_some_and(|n| n.starts_with("card") && !n.contains('-'))
                })
                .collect();
            cards.sort();
            for card in cards {
                let dev = card.join("device");
                if dev.join("mem_info_vram_used").is_file() {
                    let hwmon = dev.join("hwmon");
                    let hw_dir = std::fs::read_dir(hwmon)
                        .ok()
                        .and_then(|it| it.flatten().next().map(|e| e.path()));
                    return Self {
                        amd_device_dir: Some(dev),
                        amd_hwmon_dir: hw_dir,
                        has_nvidia_smi: false,
                    };
                }
            }
        }
        let has_nvidia = Command::new("nvidia-smi")
            .args(["--query-gpu=memory.used", "--format=csv,noheader,nounits"])
            .output()
            .is_ok_and(|o| o.status.success());
        Self {
            amd_device_dir: None,
            amd_hwmon_dir: None,
            has_nvidia_smi: has_nvidia,
        }
    }

    fn read(&self) -> GpuSample {
        if let Some(dev) = &self.amd_device_dir {
            let vram = read_u64_file(&dev.join("mem_info_vram_used"));
            let gtt = read_u64_file(&dev.join("mem_info_gtt_used"));
            let combined_vram = match (vram, gtt) {
                (Some(v), Some(g)) => Some(v.saturating_add(g)),
                (Some(v), None) => Some(v),
                _ => None,
            };
            let util = read_u64_file(&dev.join("gpu_busy_percent")).map(|u| u as f64);
            let power_w = self.amd_hwmon_dir.as_ref().and_then(|hw| {
                read_u64_file(&hw.join("power1_average"))
                    .or_else(|| read_u64_file(&hw.join("power1_input")))
                    .map(|uw| (uw as f64) / 1_000_000.0)
            });
            return GpuSample {
                vram_bytes: combined_vram,
                gtt_bytes: gtt,
                gpu_util_pct: util,
                power_w,
            };
        }
        if self.has_nvidia_smi
            && let Ok(out) = Command::new("nvidia-smi")
                .args([
                    "--query-gpu=memory.used,utilization.gpu,power.draw",
                    "--format=csv,noheader,nounits",
                ])
                .output()
            && out.status.success()
        {
            let text = String::from_utf8_lossy(&out.stdout);
            if let Some(first) = text.lines().next() {
                let cols: Vec<&str> = first.split(',').map(str::trim).collect();
                if cols.len() >= 3 {
                    let vram_mib = cols[0].parse::<f64>().ok();
                    let util = cols[1].parse::<f64>().ok();
                    let power = cols[2].parse::<f64>().ok();
                    return GpuSample {
                        vram_bytes: vram_mib.map(|m| (m * (1024.0 * 1024.0)) as u64),
                        gtt_bytes: None,
                        gpu_util_pct: util,
                        power_w: power,
                    };
                }
            }
        }
        GpuSample::default()
    }
}

fn read_u64_file(path: &Path) -> Option<u64> {
    std::fs::read_to_string(path)
        .ok()?
        .trim()
        .parse::<u64>()
        .ok()
}

/// Hardware thermal sensors (`amdgpu` GPU, `k10temp`/`coretemp` CPU) from `/sys/class/hwmon`.
pub(crate) struct SysfsThermalGate {
    gpu_hwmon: Option<PathBuf>,
    cpu_hwmon: Option<PathBuf>,
    gpu_throttle_c: f64,
    cpu_throttle_c: f64,
}

impl SysfsThermalGate {
    pub(crate) fn detect(hwmon_root: &Path) -> Self {
        let mut gpu_hwmon = None;
        let mut cpu_hwmon = None;
        if let Ok(entries) = std::fs::read_dir(hwmon_root) {
            let mut dirs: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
            dirs.sort();
            for dir in dirs {
                let Ok(name) = std::fs::read_to_string(dir.join("name")) else {
                    continue;
                };
                match name.trim() {
                    "amdgpu" if gpu_hwmon.is_none() => gpu_hwmon = Some(dir),
                    "k10temp" | "coretemp" if cpu_hwmon.is_none() => cpu_hwmon = Some(dir),
                    _ => {}
                }
            }
        }
        let read_crit = |hw: &Option<PathBuf>, fallback: f64| -> f64 {
            hw.as_ref()
                .and_then(|d| read_u64_file(&d.join("temp1_crit")))
                .map(|mc| (mc as f64) / 1000.0)
                .filter(|&c| c > 30.0)
                .unwrap_or(fallback)
        };
        let gpu_throttle_c = read_crit(&gpu_hwmon, GPU_OBSERVED_THROTTLE_C);
        let cpu_throttle_c = read_crit(&cpu_hwmon, CPU_OBSERVED_THROTTLE_C);
        Self {
            gpu_hwmon,
            cpu_hwmon,
            gpu_throttle_c,
            cpu_throttle_c,
        }
    }

    pub(crate) fn is_available(&self) -> bool {
        self.gpu_hwmon.is_some() || self.cpu_hwmon.is_some()
    }

    pub(crate) fn read(&self) -> ThermalSnapshot {
        let read_temp = |hw: &Option<PathBuf>| -> Option<f64> {
            read_u64_file(&hw.as_ref()?.join("temp1_input")).map(|mc| (mc as f64) / 1000.0)
        };
        let gpu_c = read_temp(&self.gpu_hwmon);
        let cpu_c = read_temp(&self.cpu_hwmon);
        let sclk_mhz = self
            .gpu_hwmon
            .as_ref()
            .and_then(|d| read_u64_file(&d.join("freq1_input")))
            .map(|hz| (hz as f64) / 1_000_000.0);
        let gpu_limit_c = self
            .gpu_hwmon
            .as_ref()
            .map(|_| self.gpu_throttle_c - THERMAL_MARGIN_C);
        let cpu_limit_c = self
            .cpu_hwmon
            .as_ref()
            .map(|_| self.cpu_throttle_c - THERMAL_MARGIN_C);
        let throttled = gpu_c.is_some_and(|c| c >= self.gpu_throttle_c)
            || cpu_c.is_some_and(|c| c >= self.cpu_throttle_c);
        ThermalSnapshot {
            gpu_c,
            gpu_limit_c,
            cpu_c,
            cpu_limit_c,
            sclk_mhz,
            throttled,
        }
    }

    pub(crate) fn is_cool(&self, snap: &ThermalSnapshot) -> bool {
        let gpu_ok = match (snap.gpu_c, snap.gpu_limit_c) {
            (Some(c), Some(lim)) => c <= lim,
            _ => true,
        };
        let cpu_ok = match (snap.cpu_c, snap.cpu_limit_c) {
            (Some(c), Some(lim)) => c <= lim,
            _ => true,
        };
        gpu_ok && cpu_ok
    }

    /// Poll until GPU and CPU are at or below start limits (without holding any device lock!).
    pub(crate) fn wait_until_cool(
        &self,
        clock: &dyn Clock,
        timeout: Duration,
        mut on_poll: impl FnMut(&ThermalSnapshot, f64),
    ) -> ServeBenchResult<(ThermalSnapshot, f64)> {
        if !self.is_available() {
            return Ok((ThermalSnapshot::default(), 0.0));
        }
        let start = clock.monotonic();
        loop {
            let snap = self.read();
            let waited_s = clock
                .monotonic()
                .saturating_duration_since(start)
                .as_secs_f64();
            on_poll(&snap, waited_s);
            if self.is_cool(&snap) {
                return Ok((snap, waited_s));
            }
            if waited_s >= timeout.as_secs_f64() {
                return Err(ServeBenchError::ThermalNeverCooled {
                    waited_s,
                    gpu_c: snap.gpu_c,
                    gpu_limit_c: snap.gpu_limit_c,
                    cpu_c: snap.cpu_c,
                    cpu_limit_c: snap.cpu_limit_c,
                });
            }
            clock.sleep(Duration::from_secs(5));
        }
    }

    /// Build the `thermal` JSON record stored on each `results.jsonl` row.
    pub(crate) fn build_row_record(
        &self,
        start: &ThermalSnapshot,
        end: &ThermalSnapshot,
        peak_gpu_c: Option<f64>,
        peak_cpu_c: Option<f64>,
        sclk_min_max: Option<(f64, f64)>,
        waited_s: f64,
    ) -> serde_json::Value {
        if !self.is_available() {
            return serde_json::json!({ "available": false });
        }
        let mut limits = serde_json::Map::new();
        if let Some(lim) = start.gpu_limit_c.or(end.gpu_limit_c) {
            limits.insert(
                "gpu".into(),
                serde_json::json!({
                    "throttle_c": self.gpu_throttle_c,
                    "start_limit_c": lim,
                    "basis": "observed",
                }),
            );
        }
        if let Some(lim) = start.cpu_limit_c.or(end.cpu_limit_c) {
            limits.insert(
                "cpu".into(),
                serde_json::json!({
                    "throttle_c": self.cpu_throttle_c,
                    "start_limit_c": lim,
                    "basis": "observed",
                }),
            );
        }
        let mut throttled_roles = Vec::new();
        if peak_gpu_c.is_some_and(|p| p >= self.gpu_throttle_c) {
            throttled_roles.push("gpu");
        }
        if peak_cpu_c.is_some_and(|p| p >= self.cpu_throttle_c) {
            throttled_roles.push("cpu");
        }
        let mut peak = serde_json::Map::new();
        if let Some(g) = peak_gpu_c {
            peak.insert("gpu".into(), serde_json::json!(g));
        }
        if let Some(c) = peak_cpu_c {
            peak.insert("cpu".into(), serde_json::json!(c));
        }
        let mut out = serde_json::json!({
            "available": true,
            "margin_c": THERMAL_MARGIN_C,
            "limits": limits,
            "start": {
                "gpu_c": start.gpu_c,
                "cpu_c": start.cpu_c,
            },
            "end": {
                "gpu_c": end.gpu_c,
                "cpu_c": end.cpu_c,
            },
            "peak": peak,
            "throttled": !throttled_roles.is_empty(),
            "throttled_roles": throttled_roles,
            "waited_s": (waited_s * 10.0).round() / 10.0,
        });
        if let Some((lo, hi)) = sclk_min_max {
            out["sclk_mhz"] = serde_json::json!({ "min": lo, "max": hi });
        }
        out
    }
}

/// Sample `/proc/stat` aggregate CPU `(busy_jiffies, total_jiffies)`.
pub(crate) fn read_host_cpu_jiffies() -> Option<(u64, u64)> {
    let text = std::fs::read_to_string("/proc/stat").ok()?;
    let cpu_line = text.lines().find(|l| l.starts_with("cpu "))?;
    let nums: Vec<u64> = cpu_line
        .split_whitespace()
        .skip(1)
        .filter_map(|t| t.parse::<u64>().ok())
        .collect();
    if nums.len() < 4 {
        return None;
    }
    let idle = nums[3].saturating_add(nums.get(4).copied().unwrap_or(0));
    let total: u64 = nums.iter().sum();
    Some((total.saturating_sub(idle), total))
}

/// Wait until host CPU utilization falls below `FOREIGN_CPU_SHARE_LIMIT` (20%) before taking device locks.
pub(crate) fn wait_for_quiet_host(
    clock: &dyn Clock,
    max_wait: Duration,
) -> ServeBenchResult<(bool, f64)> {
    let start = clock.monotonic();
    loop {
        let Some((busy1, tot1)) = read_host_cpu_jiffies() else {
            return Ok((true, 0.0));
        };
        clock.sleep(Duration::from_millis(250));
        let Some((busy2, tot2)) = read_host_cpu_jiffies() else {
            return Ok((true, 0.0));
        };
        let dtot = tot2.saturating_sub(tot1);
        let share = if dtot > 0 {
            (busy2.saturating_sub(busy1) as f64) / (dtot as f64)
        } else {
            0.0
        };
        if share <= FOREIGN_CPU_SHARE_LIMIT {
            return Ok((true, share));
        }
        let elapsed = clock.monotonic().saturating_duration_since(start);
        if elapsed >= max_wait {
            return Ok((false, share));
        }
        clock.sleep(Duration::from_millis(750));
    }
}

pub(crate) fn read_loadavg_1m() -> Option<f64> {
    std::fs::read_to_string("/proc/loadavg")
        .ok()?
        .split_whitespace()
        .next()?
        .parse()
        .ok()
}

#[derive(Debug, Clone)]
struct TimedTick {
    mono_us: u64,
    elapsed_s: f64,
    mem: Option<ProcessTreeMemory>,
    gpu: GpuSample,
}

/// Compute exact `load` (`<= load_end_us`) and `inference` (`> warmup_end_us`) memory phase peaks.
fn compute_exact_memory_phases(
    ticks: &[TimedTick],
    load_end_us: Option<u64>,
    warmup_end_us: Option<u64>,
    vram_baseline: u64,
) -> Option<MemoryPhases> {
    let (load_end, warmup_end) = (load_end_us?, warmup_end_us?);
    if warmup_end < load_end {
        return None;
    }
    let load_slice: Vec<&TimedTick> = ticks.iter().filter(|t| t.mono_us <= load_end).collect();
    let infer_slice: Vec<&TimedTick> = ticks.iter().filter(|t| t.mono_us > warmup_end).collect();
    if load_slice.is_empty() || infer_slice.is_empty() {
        return None;
    }
    let peaks_of = |part: &[&TimedTick]| -> MemoryPhasePeaks {
        let rss_bytes = part.iter().filter_map(|t| Some(t.mem?.rss_bytes)).max();
        let rss_anon_bytes = part
            .iter()
            .filter_map(|t| Some(t.mem?.rss_anon_bytes))
            .max();
        let rss_file_bytes = part
            .iter()
            .filter_map(|t| Some(t.mem?.rss_file_bytes))
            .max();
        let rss_shmem_bytes = part
            .iter()
            .filter_map(|t| Some(t.mem?.rss_shmem_bytes))
            .max();
        let vram_bytes = part
            .iter()
            .filter_map(|t| t.gpu.vram_bytes)
            .max()
            .map(|v| v.saturating_sub(vram_baseline));
        let gtt_bytes = part.iter().filter_map(|t| t.gpu.gtt_bytes).max();
        MemoryPhasePeaks {
            rss_bytes,
            rss_anon_bytes,
            rss_file_bytes,
            rss_shmem_bytes,
            vram_bytes,
            gtt_bytes,
        }
    };
    Some(MemoryPhases {
        load: peaks_of(&load_slice),
        inference: peaks_of(&infer_slice),
    })
}

/// Active 50 ms background sampler observing a server process tree and host/GPU counters.
pub(crate) struct LiveObserver {
    stop: Arc<AtomicBool>,
    load_end_us: Arc<AtomicU64>,
    warmup_end_us: Arc<AtomicU64>,
    latest_mem: Arc<Mutex<Option<ProcessTreeMemory>>>,
    latest_vram: Arc<AtomicU64>,
    latest_mem_avail: Arc<AtomicU64>,
    latest_thermal: Arc<Mutex<ThermalSnapshot>>,
    handle: Option<std::thread::JoinHandle<ObserverThreadData>>,
    interval_ms: u64,
    vram_baseline_bytes: Option<u64>,
    mem_available_before_bytes: Option<u64>,
}

struct ObserverThreadData {
    ticks: Vec<TimedTick>,
    mem_available_min_bytes: Option<u64>,
    peak_gpu_c: Option<f64>,
    peak_cpu_c: Option<f64>,
    sclk_min_max: Option<(f64, f64)>,
    end_thermal: ThermalSnapshot,
    cpu_pcts: Vec<f64>,
    total_tree_cpu_jiffies: u64,
}

/// Finished observation bundle returned by [`LiveObserver::finish`].
pub(crate) struct FinishedObservation {
    pub(crate) summary: ObserverSummary,
    pub(crate) peak_gpu_c: Option<f64>,
    pub(crate) peak_cpu_c: Option<f64>,
    pub(crate) sclk_min_max: Option<(f64, f64)>,
    pub(crate) end_thermal: ThermalSnapshot,
}

impl LiveObserver {
    /// Start a 50 ms background observer attached to `root_pid`.
    pub(crate) fn start(root_pid: u32, interval_ms: u64) -> Self {
        let gpu_probe = GpuProbe::detect();
        let baseline_gpu = gpu_probe.read();
        let mem_before = read_mem_available_bytes(Path::new("/proc/meminfo"));
        let thermal_gate = SysfsThermalGate::detect(Path::new("/sys/class/hwmon"));
        let init_thermal = thermal_gate.read();

        let stop = Arc::new(AtomicBool::new(false));
        let load_end_us = Arc::new(AtomicU64::new(0));
        let warmup_end_us = Arc::new(AtomicU64::new(0));
        let latest_mem = Arc::new(Mutex::new(None));
        let latest_vram = Arc::new(AtomicU64::new(baseline_gpu.vram_bytes.unwrap_or(0)));
        let latest_mem_avail = Arc::new(AtomicU64::new(mem_before.unwrap_or(0)));
        let latest_thermal = Arc::new(Mutex::new(init_thermal));

        let stop_bg = Arc::clone(&stop);
        let latest_mem_bg = Arc::clone(&latest_mem);
        let latest_vram_bg = Arc::clone(&latest_vram);
        let latest_avail_bg = Arc::clone(&latest_mem_avail);
        let latest_therm_bg = Arc::clone(&latest_thermal);

        let clk_tck = {
            // SAFETY: `sysconf(_SC_CLK_TCK)` is thread-safe and takes no pointers.
            let v = unsafe { libc::sysconf(libc::_SC_CLK_TCK) };
            if v > 0 { v as f64 } else { 100.0 }
        };

        let handle = std::thread::spawn(move || {
            let clock = crate::clock::SystemClock::start();
            let proc_root = Path::new("/proc");
            let meminfo_path = Path::new("/proc/meminfo");
            let period = Duration::from_millis(interval_ms.max(10));

            let mut ticks = Vec::new();
            let mut mem_min = mem_before;
            let mut peak_gpu_c: Option<f64> = None;
            let mut peak_cpu_c: Option<f64> = None;
            let mut sclk_min_max: Option<(f64, f64)> = None;
            let mut prev_cpu_jiffies: Option<(u64, u64)> = None; // (mono_us, jiffies)
            let mut first_jiffies: Option<u64> = None;
            let mut last_jiffies: u64 = 0;
            let mut cpu_pcts = Vec::new();
            let mut sample_idx = 0_u64;

            while !stop_bg.load(Ordering::Relaxed) {
                let mono_us = clock.monotonic_micros();
                let elapsed_s = (mono_us as f64) / 1_000_000.0;
                let mem = sample_process_tree_proc(root_pid, proc_root);
                let gpu = gpu_probe.read();

                if let Some(m) = mem {
                    if first_jiffies.is_none() {
                        first_jiffies = Some(m.cpu_jiffies);
                    }
                    last_jiffies = m.cpu_jiffies;
                    if let Some((prev_us, prev_j)) = prev_cpu_jiffies {
                        let dt_s = (mono_us.saturating_sub(prev_us) as f64) / 1_000_000.0;
                        if dt_s >= 0.01 {
                            let dj = m.cpu_jiffies.saturating_sub(prev_j) as f64;
                            let pct = ((dj / clk_tck) / dt_s) * 100.0;
                            if pct.is_finite() {
                                cpu_pcts.push(pct);
                            }
                        }
                    }
                    prev_cpu_jiffies = Some((mono_us, m.cpu_jiffies));
                    if let Ok(mut g) = latest_mem_bg.lock() {
                        *g = Some(m);
                    }
                }
                if let Some(v) = gpu.vram_bytes {
                    latest_vram_bg.store(v, Ordering::Relaxed);
                }
                if let Some(avail) = read_mem_available_bytes(meminfo_path) {
                    latest_avail_bg.store(avail, Ordering::Relaxed);
                    mem_min = Some(mem_min.map_or(avail, |cur| cur.min(avail)));
                }

                // Sample thermals every ~500 ms (10 ticks at 50 ms).
                if sample_idx % 10 == 0 && thermal_gate.is_available() {
                    let t = thermal_gate.read();
                    if let Some(gc) = t.gpu_c {
                        peak_gpu_c = Some(peak_gpu_c.map_or(gc, |p| p.max(gc)));
                    }
                    if let Some(cc) = t.cpu_c {
                        peak_cpu_c = Some(peak_cpu_c.map_or(cc, |p| p.max(cc)));
                    }
                    if let Some(sc) = t.sclk_mhz {
                        sclk_min_max = Some(match sclk_min_max {
                            None => (sc, sc),
                            Some((lo, hi)) => (lo.min(sc), hi.max(sc)),
                        });
                    }
                    if let Ok(mut g) = latest_therm_bg.lock() {
                        *g = t;
                    }
                }

                ticks.push(TimedTick {
                    mono_us,
                    elapsed_s,
                    mem,
                    gpu,
                });
                sample_idx += 1;
                clock.sleep(period);
            }

            let end_thermal = thermal_gate.read();
            ObserverThreadData {
                ticks,
                mem_available_min_bytes: mem_min,
                peak_gpu_c,
                peak_cpu_c,
                sclk_min_max,
                end_thermal,
                cpu_pcts,
                total_tree_cpu_jiffies: last_jiffies.saturating_sub(first_jiffies.unwrap_or(0)),
            }
        });

        Self {
            stop,
            load_end_us,
            warmup_end_us,
            latest_mem,
            latest_vram,
            latest_mem_avail,
            latest_thermal,
            handle: Some(handle),
            interval_ms,
            vram_baseline_bytes: baseline_gpu.vram_bytes,
            mem_available_before_bytes: mem_before,
        }
    }

    /// Record the `load_end` timestamp right after `/health` reports 200.
    pub(crate) fn mark_load_end(&self, mono_us: u64) {
        self.load_end_us.store(mono_us.max(1), Ordering::SeqCst);
    }

    /// Record the `warmup_end` timestamp right after untimed warmup requests finish.
    pub(crate) fn mark_warmup_end(&self, mono_us: u64) {
        self.warmup_end_us.store(mono_us.max(1), Ordering::SeqCst);
    }

    /// Latest memory & thermal readings for real-time `progress.json` emission.
    pub(crate) fn latest_snapshot(&self) -> (Option<ProcessTreeMemory>, u64, u64, ThermalSnapshot) {
        let mem = self.latest_mem.lock().ok().and_then(|g| *g);
        let vram = self.latest_vram.load(Ordering::Relaxed);
        let avail = self.latest_mem_avail.load(Ordering::Relaxed);
        let therm = self
            .latest_thermal
            .lock()
            .map(|g| g.clone())
            .unwrap_or_default();
        (mem, vram, avail, therm)
    }

    /// Stop the observer thread and summarize lifetime + phased memory, GPU/CPU utilization, power/energy, and thermals.
    pub(crate) fn finish(mut self) -> FinishedObservation {
        self.stop.store(true, Ordering::SeqCst);
        let data = self
            .handle
            .take()
            .and_then(|h| h.join().ok())
            .unwrap_or(ObserverThreadData {
                ticks: Vec::new(),
                mem_available_min_bytes: self.mem_available_before_bytes,
                peak_gpu_c: None,
                peak_cpu_c: None,
                sclk_min_max: None,
                end_thermal: ThermalSnapshot::default(),
                cpu_pcts: Vec::new(),
                total_tree_cpu_jiffies: 0,
            });
        let mem_after = read_mem_available_bytes(Path::new("/proc/meminfo"));

        let peak_rss_bytes = data
            .ticks
            .iter()
            .filter_map(|t| Some(t.mem?.rss_bytes))
            .max();
        let peak_rss_anon_bytes = data
            .ticks
            .iter()
            .filter_map(|t| Some(t.mem?.rss_anon_bytes))
            .max();
        let peak_rss_file_bytes = data
            .ticks
            .iter()
            .filter_map(|t| Some(t.mem?.rss_file_bytes))
            .max();
        let peak_rss_shmem_bytes = data
            .ticks
            .iter()
            .filter_map(|t| Some(t.mem?.rss_shmem_bytes))
            .max();
        let peak_vram_bytes = data.ticks.iter().filter_map(|t| t.gpu.vram_bytes).max();
        let peak_gtt_bytes = data.ticks.iter().filter_map(|t| t.gpu.gtt_bytes).max();

        let load_end = {
            let v = self.load_end_us.load(Ordering::SeqCst);
            (v > 0).then_some(v)
        };
        let warmup_end = {
            let v = self.warmup_end_us.load(Ordering::SeqCst);
            (v > 0).then_some(v)
        };
        let memory_phases = compute_exact_memory_phases(
            &data.ticks,
            load_end,
            warmup_end,
            self.vram_baseline_bytes.unwrap_or(0),
        );

        let gpu_utils: Vec<f64> = data
            .ticks
            .iter()
            .filter_map(|t| t.gpu.gpu_util_pct)
            .collect();
        let gpu_util_mean_pct = (!gpu_utils.is_empty())
            .then(|| round2(gpu_utils.iter().sum::<f64>() / (gpu_utils.len() as f64)));
        let gpu_util_peak_pct = gpu_utils.iter().copied().reduce(f64::max).map(round2);

        let cpu_util_mean_pct = (!data.cpu_pcts.is_empty())
            .then(|| round2(data.cpu_pcts.iter().sum::<f64>() / (data.cpu_pcts.len() as f64)));
        let cpu_util_peak_pct = data.cpu_pcts.iter().copied().reduce(f64::max).map(round2);

        let mut peak_power_w: Option<f64> = None;
        let mut energy_j_acc = 0.0_f64;
        let mut any_power = false;
        for pair in data.ticks.windows(2) {
            if let Some(pw) = pair[1].gpu.power_w {
                any_power = true;
                peak_power_w = Some(peak_power_w.map_or(pw, |cur| cur.max(pw)));
                let dt = (pair[1].elapsed_s - pair[0].elapsed_s).max(0.0);
                energy_j_acc += pw * dt;
            }
        }
        let energy_j = any_power.then(|| round2(energy_j_acc));
        let energy_wh = energy_j.map(|j| ((j / 3600.0) * 10_000.0).round() / 10_000.0);
        let peak_power_w = peak_power_w.map(round2);

        // Downsample `util_series` to ~1 Hz (`[t_s, gpu_pct, cpu_pct, vram_bytes, rss_bytes, power_w]`).
        let mut util_series = Vec::new();
        let mut next_bucket_s = 0.0_f64;
        for (idx, tick) in data.ticks.iter().enumerate() {
            if tick.elapsed_s + 1e-6 >= next_bucket_s || idx + 1 == data.ticks.len() {
                let cpu_at = data.cpu_pcts.get(idx.saturating_sub(1)).copied();
                util_series.push([
                    serde_json::json!(round2(tick.elapsed_s)),
                    opt_f64_json(tick.gpu.gpu_util_pct),
                    opt_f64_json(cpu_at),
                    opt_u64_json(tick.gpu.vram_bytes),
                    opt_u64_json(tick.mem.map(|m| m.rss_bytes)),
                    opt_f64_json(tick.gpu.power_w),
                ]);
                next_bucket_s = tick.elapsed_s + 1.0;
            }
        }

        let summary = ObserverSummary {
            mem_available_before_bytes: self.mem_available_before_bytes,
            mem_available_min_bytes: data.mem_available_min_bytes,
            mem_available_after_bytes: mem_after,
            peak_vram_bytes,
            vram_baseline_bytes: self.vram_baseline_bytes,
            peak_gtt_bytes,
            peak_rss_bytes,
            peak_rss_anon_bytes,
            peak_rss_file_bytes,
            peak_rss_shmem_bytes,
            memory_phases,
            gpu_util_mean_pct,
            gpu_util_peak_pct,
            cpu_util_mean_pct,
            cpu_util_peak_pct,
            peak_power_w,
            energy_j,
            energy_wh,
            util_series,
            sampler_interval_ms: self.interval_ms,
            total_tree_cpu_jiffies: data.total_tree_cpu_jiffies,
        };
        FinishedObservation {
            summary,
            peak_gpu_c: data.peak_gpu_c,
            peak_cpu_c: data.peak_cpu_c,
            sclk_min_max: data.sclk_min_max,
            end_thermal: data.end_thermal,
        }
    }
}

fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

fn opt_f64_json(v: Option<f64>) -> serde_json::Value {
    v.map_or(serde_json::Value::Null, |x| serde_json::json!(round2(x)))
}

fn opt_u64_json(v: Option<u64>) -> serde_json::Value {
    v.map_or(serde_json::Value::Null, |x| serde_json::json!(x))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn process_tree_proc_sums_parent_and_child_rss_anon_and_file_separately() {
        let tmp = crate::progress::OwnedTempDir::new("poot-proc-tree").unwrap();
        let proc_dir = tmp.path();
        std::fs::create_dir_all(proc_dir.join("100")).unwrap();
        std::fs::create_dir_all(proc_dir.join("205")).unwrap();
        std::fs::create_dir_all(proc_dir.join("999")).unwrap();

        // Note tricky comm name with spaces and parens `(my (server))` to test `rfind(')')` in stat parser!
        std::fs::write(
            proc_dir.join("100/stat"),
            "100 (my (server)) S 1 100 100 0 -1 4194304 0 0 0 0 120 30 0 0 20 0 4 0 1000 0 0\n",
        )
        .unwrap();
        std::fs::write(
            proc_dir.join("100/status"),
            "Name:\tpoot-serve\nVmRSS:\t22000000 kB\nRssAnon:\t1000000 kB\nRssFile:\t21000000 kB\nRssShmem:\t0 kB\n",
        )
        .unwrap();

        // Child worker process of 100:
        std::fs::write(
            proc_dir.join("205/stat"),
            "205 (worker) R 100 100 100 0 -1 4194304 0 0 0 0 40 10 0 0 20 0 1 0 1010 0 0\n",
        )
        .unwrap();
        std::fs::write(
            proc_dir.join("205/status"),
            "Name:\tworker\nVmRSS:\t516096 kB\nRssAnon:\t500000 kB\nRssFile:\t12000 kB\nRssShmem:\t4096 kB\n",
        )
        .unwrap();

        // Unrelated PID 999 (ppid 1): must NOT be included!
        std::fs::write(
            proc_dir.join("999/stat"),
            "999 (other) S 1 999 999 0 -1 0 0 0 0 0 900 900 0 0 20 0 1 0 10 0 0\n",
        )
        .unwrap();
        std::fs::write(
            proc_dir.join("999/status"),
            "VmRSS:\t99000000 kB\nRssAnon:\t99000000 kB\nRssFile:\t0 kB\nRssShmem:\t0 kB\n",
        )
        .unwrap();

        let tree = sample_process_tree_proc(100, proc_dir).expect("sampled tree");
        assert_eq!(tree.rss_bytes, (22_000_000 + 516_096) * 1024);
        assert_eq!(tree.rss_anon_bytes, (1_000_000 + 500_000) * 1024);
        assert_eq!(tree.rss_file_bytes, (21_000_000 + 12_000) * 1024);
        assert_eq!(tree.rss_shmem_bytes, 4096 * 1024);
        assert_eq!(tree.cpu_jiffies, 150 + 50);
    }

    #[test]
    fn exact_memory_phases_cuts_load_staging_from_steady_state_inference() {
        let ticks = vec![
            TimedTick {
                mono_us: 100,
                elapsed_s: 0.1,
                mem: Some(ProcessTreeMemory {
                    rss_bytes: 25_000,
                    rss_anon_bytes: 4_000,
                    rss_file_bytes: 21_000,
                    rss_shmem_bytes: 0,
                    cpu_jiffies: 10,
                }),
                gpu: GpuSample {
                    vram_bytes: Some(1_500),
                    gtt_bytes: Some(500),
                    gpu_util_pct: Some(20.0),
                    power_w: Some(45.0),
                },
            },
            // Warmup tick between load_end (150) and warmup_end (250) belongs to neither phase.
            TimedTick {
                mono_us: 200,
                elapsed_s: 0.2,
                mem: Some(ProcessTreeMemory {
                    rss_bytes: 99_000,
                    rss_anon_bytes: 99_000,
                    rss_file_bytes: 0,
                    rss_shmem_bytes: 0,
                    cpu_jiffies: 20,
                }),
                gpu: GpuSample::default(),
            },
            TimedTick {
                mono_us: 300,
                elapsed_s: 0.3,
                mem: Some(ProcessTreeMemory {
                    rss_bytes: 22_200,
                    rss_anon_bytes: 1_200,
                    rss_file_bytes: 21_000,
                    rss_shmem_bytes: 0,
                    cpu_jiffies: 40,
                }),
                gpu: GpuSample {
                    vram_bytes: Some(2_500),
                    gtt_bytes: Some(800),
                    gpu_util_pct: Some(92.0),
                    power_w: Some(95.0),
                },
            },
        ];

        let phases = compute_exact_memory_phases(&ticks, Some(150), Some(250), 500).unwrap();
        assert_eq!(phases.load.rss_anon_bytes, Some(4_000));
        assert_eq!(phases.load.vram_bytes, Some(1_000));
        assert_eq!(phases.inference.rss_anon_bytes, Some(1_200));
        assert_eq!(phases.inference.rss_file_bytes, Some(21_000));
        assert_eq!(phases.inference.vram_bytes, Some(2_000));
    }

    #[test]
    fn strix_halo_large_model_guard_refuses_when_mem_available_is_below_48_gib() {
        let err = check_large_model_memory_guard(
            "qwen4-35b-a3b-q6",
            28 * (1_u64 << 30),
            32 * (1_u64 << 30),
        )
        .unwrap_err();
        assert!(err.to_string().contains("need >= 48 GiB"), "{err}");

        // 56 GiB passes cleanly; small 0.6B model passes even at 12 GiB.
        check_large_model_memory_guard("qwen4-35b-a3b-q6", 28 * (1_u64 << 30), 56 * (1_u64 << 30))
            .unwrap();
        check_large_model_memory_guard("qwen3-0.6b", 1 << 30, 12 * (1_u64 << 30)).unwrap();
    }
}
