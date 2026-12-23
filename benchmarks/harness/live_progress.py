"""Atomic live progress (`progress.json`) and rolling ETA tracker for `bench.py` (POOT-1771).

Shares the exact schema (`schema_version = 1`) with `crates/poot-orchestrator/src/progress.rs` so both
`poot-orchestrator status` and the `:8787` dashboard display real-time phase, thermals, contention,
latest repeat throughput/latency/VmRSS, and rolling ETA across local Strix Halo runs and RunPod pods.

Pure stdlib. Atomic `.tmp` + `os.replace` writes ensure readers never observe a torn JSON object, and sidecar
files live under `<results_parent>/.orchestrator/progress/` so `results/` directory listings remain untouched.
"""

from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import time

SCHEMA_VERSION = 1

VALID_PHASES = frozenset({
    "starting",
    "cooling",
    "quiet_wait",
    "locking",
    "cache_warmup",
    "server_load",
    "warmup",
    "measuring",
    "done",
    "failed",
})


def _utc_now_iso():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def progress_dir(results_root):
    """Sidecar directory `<results_parent>/.orchestrator/progress`, never inside `results/` itself."""
    resolved = Path(results_root).resolve()
    if resolved.name == "diagnostics":
        base = resolved.parent.parent
    else:
        base = resolved.parent
    return base / ".orchestrator" / "progress"


def progress_side_file(results_root, run_or_plan_id):
    return progress_dir(results_root) / f"{run_or_plan_id}.json"


def write_atomic_json(path, payload):
    """Write `payload` to `path` via sibling `.tmp` + `os.replace`."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.parent / f".{target.name}.{os.getpid()}.tmp"
    body = json.dumps(payload, indent=2) + "\n"
    tmp.write_text(body)
    os.replace(tmp, target)


def estimate_isl_curve_eta(completed_points, remaining_isls):
    """Remaining seconds for `remaining_isls` from `(isl, duration_secs)` points measured so far.

    Uses Newton/Lagrange quadratic interpolation through the last 3 distinct points (clamped to `>= last_dt`)
    once >= 3 points exist, and linear-in-ISL scaling (`>= last_dt`) for 1..2 points so an operator gets an
    immediate finite bound after the first completed context length.
    """
    rem = list(remaining_isls)
    if not rem:
        return 0.0
    valid = [(int(isl), float(dt)) for isl, dt in completed_points if math.isfinite(dt) and dt > 0.0]
    if not valid:
        return None
    last_isl, last_dt = valid[-1]
    total_eta = 0.0
    for target_isl in rem:
        target_isl = int(target_isl)
        if len(valid) >= 3:
            pts = valid[-3:]
            xs = [p[0] for p in pts]
            if len(set(xs)) == 3:
                val = 0.0
                for i, (xi, yi) in enumerate(pts):
                    term = yi
                    for j, (xj, _) in enumerate(pts):
                        if i != j:
                            term *= (target_isl - xj) / (xi - xj)
                    val += term
                pred = max(val, last_dt) if math.isfinite(val) else last_dt
            else:
                pred = last_dt
        else:
            ratio = max(target_isl, last_isl) / max(last_isl, 1)
            pred = max(last_dt * ratio, last_dt)
        total_eta += pred
    return max(total_eta, 0.0)


def estimate_step_eta(
    *,
    completed_steps,
    total_steps,
    step_elapsed_secs,
    cell_current,
    cell_total,
    completed_cells_in_repeat,
    completed_cells_elapsed_secs,
    repeat_current,
    repeat_total,
    completed_repeats,
    completed_repeats_elapsed_secs,
    current_cell_remaining_override=None,
):
    """Total remaining seconds across the current cell, remaining cells in this repeat, and remaining repeats."""
    rem_steps = max(int(total_steps) - int(completed_steps), 0)
    rem_cells = max(int(cell_total) - int(cell_current), 0)
    rem_repeats = max(int(repeat_total) - int(repeat_current), 0)

    step_rate = (
        float(step_elapsed_secs) / int(completed_steps)
        if completed_steps > 0 and math.isfinite(step_elapsed_secs) and step_elapsed_secs > 0.0
        else None
    )
    if completed_cells_in_repeat > 0 and math.isfinite(completed_cells_elapsed_secs) and completed_cells_elapsed_secs > 0.0:
        cell_mean = float(completed_cells_elapsed_secs) / int(completed_cells_in_repeat)
    elif current_cell_remaining_override is not None and math.isfinite(step_elapsed_secs) and step_elapsed_secs > 0.0:
        cell_mean = float(step_elapsed_secs) + float(current_cell_remaining_override)
    elif step_rate is not None:
        cell_mean = step_rate * max(int(total_steps), 1)
    else:
        cell_mean = None

    if completed_repeats > 0 and math.isfinite(completed_repeats_elapsed_secs) and completed_repeats_elapsed_secs > 0.0:
        repeat_mean = float(completed_repeats_elapsed_secs) / int(completed_repeats)
    elif cell_mean is not None:
        repeat_mean = cell_mean * max(int(cell_total), 1)
    else:
        repeat_mean = None

    if current_cell_remaining_override is None and step_rate is None and cell_mean is None and repeat_mean is None:
        return None

    if current_cell_remaining_override is not None:
        current_cell_rem = max(float(current_cell_remaining_override), 0.0)
    elif step_rate is not None:
        current_cell_rem = step_rate * rem_steps
    else:
        current_cell_rem = cell_mean or 0.0

    other_cells_rem = (cell_mean or 0.0) * rem_cells
    other_repeats_rem = (repeat_mean or 0.0) * rem_repeats
    eta = max(current_cell_rem + other_cells_rem + other_repeats_rem, 0.0)
    return round(eta, 2) if math.isfinite(eta) else None


class ProgressTracker:
    """Mutable live progress emitter across all repeats and cells of a `bench.py run` invocation."""

    def __init__(
        self,
        *,
        results_root,
        run_id,
        repeat_total,
        cell_total,
        plan_id=None,
        target=None,
        now_mono=time.monotonic,
        now_iso=_utc_now_iso,
    ):
        self.results_root = Path(results_root)
        self.run_id = run_id
        self.plan_id = plan_id if plan_id is not None else os.environ.get("POOT_ORCHESTRATOR_PLAN_ID")
        if target is not None:
            self.target = target
        elif os.environ.get("POOT_BENCH_IMAGE_DIGEST") or os.environ.get("RUNPOD_POD_ID"):
            self.target = "runpod"
        else:
            self.target = "local"
        self.now_mono = now_mono
        self.now_iso = now_iso
        self.started_mono = self.now_mono()
        self.started_at_utc = self.now_iso()
        self.run_dir = None

        self.repeat_current = 1
        self.repeat_total = max(int(repeat_total), 1)
        self.cell_current = 1
        self.cell_total = max(int(cell_total), 1)

        self.completed_repeats = 0
        self.completed_repeats_elapsed_secs = 0.0
        self._repeat_start_mono = self.started_mono

        self.completed_cells_in_repeat = 0
        self.completed_cells_elapsed_secs = 0.0
        self._cell_start_mono = self.started_mono

        self.phase = "starting"
        self.phase_detail = None
        self.model = None
        self.scenario = None
        self.framework = None
        self.backend = None
        self.concurrency = None
        self.step_unit = None
        self.step_current = None
        self.step_total = None
        self.current_isl = None
        self.eta_secs = None

        self.thermal = {"throttled": False}
        self.latest = {}
        self.contention = {"gpu_foreign": False, "contended": False, "discarded_attempts": 0}

    def begin_repeat(self, repeat_current, run_dir):
        self.repeat_current = int(repeat_current)
        self.run_dir = Path(run_dir)
        self._repeat_start_mono = self.now_mono()
        self.completed_cells_in_repeat = 0
        self.completed_cells_elapsed_secs = 0.0
        self.cell_current = 1

    def finish_repeat(self):
        dt = max(self.now_mono() - self._repeat_start_mono, 0.0)
        self.completed_repeats += 1
        self.completed_repeats_elapsed_secs += dt

    def begin_cell(self, cell_current, *, model, scenario, framework, backend=None, concurrency=None):
        self.cell_current = int(cell_current)
        self._cell_start_mono = self.now_mono()
        self.model = model
        self.scenario = scenario
        self.framework = framework
        self.backend = backend
        self.concurrency = concurrency
        self.step_unit = None
        self.step_current = None
        self.step_total = None
        self.current_isl = None

    def update_thermal(self, reading=None, rules=None, throttled=None):
        reading = reading or {}
        rules = rules or {}
        if reading.get("gpu_c") is not None:
            self.thermal["gpu_c"] = round(float(reading["gpu_c"]), 2)
        if "gpu" in rules and rules["gpu"].get("start_limit_c") is not None:
            self.thermal["gpu_limit_c"] = round(float(rules["gpu"]["start_limit_c"]), 2)
        if reading.get("cpu_c") is not None:
            self.thermal["cpu_c"] = round(float(reading["cpu_c"]), 2)
        if "cpu" in rules and rules["cpu"].get("start_limit_c") is not None:
            self.thermal["cpu_limit_c"] = round(float(rules["cpu"]["start_limit_c"]), 2)
        if reading.get("sclk_mhz") is not None:
            self.thermal["sclk_mhz"] = round(float(reading["sclk_mhz"]), 2)
        if throttled is not None:
            self.thermal["throttled"] = bool(throttled)

    def update_contention(self, probe=None, discarded_attempts=None):
        probe = probe or {}
        share = probe.get("foreign_share_max")
        if share is None:
            share = probe.get("foreign_share")
        if share is not None and math.isfinite(float(share)):
            self.contention["cpu_foreign_pct"] = round(float(share) * 100.0, 2)
        if "gpu_foreign" in probe:
            self.contention["gpu_foreign"] = bool(probe["gpu_foreign"])
        elif isinstance(probe.get("gpu"), dict) and "foreign_busy" in probe["gpu"]:
            self.contention["gpu_foreign"] = bool(probe["gpu"]["foreign_busy"])
        contended = bool(probe.get("contended", False)) or not bool(probe.get("quiet", True))
        self.contention["contended"] = contended
        if discarded_attempts is not None:
            self.contention["discarded_attempts"] = int(discarded_attempts)

    def finish_cell(self, row):
        dt = max(self.now_mono() - self._cell_start_mono, 0.0)
        self.completed_cells_in_repeat += 1
        self.completed_cells_elapsed_secs += dt

        tok_s = row.get("output_tok_s") if row.get("output_tok_s") is not None else row.get("decode_tok_s")
        if tok_s is not None:
            self.latest["tok_s"] = round(float(tok_s), 3)
        if row.get("ttft_ms") is not None:
            self.latest["ttft_ms"] = round(float(row["ttft_ms"]), 3)
        serve = row.get("serve") or {}
        itl = (serve.get("itl_ms") or {}).get("p50")
        if itl is not None:
            self.latest["itl_p50_ms"] = round(float(itl), 3)
        for src, dst in (
            ("peak_rss_bytes", "vm_rss_bytes"),
            ("peak_rss_anon_bytes", "rss_anon_bytes"),
            ("peak_rss_file_bytes", "rss_file_bytes"),
            ("peak_vram_bytes", "vram_bytes"),
            ("mem_available_min_bytes", "mem_available_bytes"),
        ):
            if row.get(src) is not None:
                self.latest[dst] = int(row[src])

        t_rec = row.get("thermal") or {}
        if t_rec.get("available"):
            self.update_thermal(
                reading=t_rec.get("end") or t_rec.get("start"),
                rules=t_rec.get("limits"),
                throttled=t_rec.get("throttled", False),
            )
        h_rec = row.get("host_load") or {}
        if h_rec:
            self.update_contention(h_rec, discarded_attempts=h_rec.get("discarded", 0))

        self.eta_secs = estimate_step_eta(
            completed_steps=self.step_total or 1,
            total_steps=self.step_total or 1,
            step_elapsed_secs=dt,
            cell_current=self.cell_current,
            cell_total=self.cell_total,
            completed_cells_in_repeat=self.completed_cells_in_repeat,
            completed_cells_elapsed_secs=self.completed_cells_elapsed_secs,
            repeat_current=self.repeat_current,
            repeat_total=self.repeat_total,
            completed_repeats=self.completed_repeats,
            completed_repeats_elapsed_secs=self.completed_repeats_elapsed_secs,
            current_cell_remaining_override=0.0,
        )

    def emit(
        self,
        phase,
        *,
        phase_detail=None,
        step_unit=None,
        step_current=None,
        step_total=None,
        current_isl=None,
        current_cell_remaining_override=None,
        step_elapsed_secs=0.0,
    ):
        if phase not in VALID_PHASES:
            raise ValueError(f"invalid live progress phase {phase!r}")
        self.phase = phase
        self.phase_detail = phase_detail
        if step_unit is not None:
            self.step_unit = step_unit
        if step_current is not None:
            self.step_current = int(step_current)
        if step_total is not None:
            self.step_total = int(step_total)
        if current_isl is not None:
            self.current_isl = int(current_isl)

        if phase == "done":
            self.eta_secs = 0.0
        elif phase == "failed":
            self.eta_secs = None
        else:
            self.eta_secs = estimate_step_eta(
                completed_steps=self.step_current or 0,
                total_steps=self.step_total or 1,
                step_elapsed_secs=step_elapsed_secs,
                cell_current=self.cell_current,
                cell_total=self.cell_total,
                completed_cells_in_repeat=self.completed_cells_in_repeat,
                completed_cells_elapsed_secs=self.completed_cells_elapsed_secs,
                repeat_current=self.repeat_current,
                repeat_total=self.repeat_total,
                completed_repeats=self.completed_repeats,
                completed_repeats_elapsed_secs=self.completed_repeats_elapsed_secs,
                current_cell_remaining_override=current_cell_remaining_override,
            )

        snap = self.snapshot()
        if self.run_dir is not None and self.run_dir.is_dir():
            write_atomic_json(self.run_dir / "progress.json", snap)
        side_id = self.plan_id or self.run_id
        if side_id:
            write_atomic_json(progress_side_file(self.results_root, side_id), snap)
        return snap

    def snapshot(self):
        elapsed = round(max(self.now_mono() - self.started_mono, 0.0), 2)
        payload = {
            "schema_version": SCHEMA_VERSION,
            "run_id": self.run_id,
            "target": self.target,
            "pid": os.getpid(),
            "started_at_utc": self.started_at_utc,
            "updated_at_utc": self.now_iso(),
            "elapsed_secs": elapsed,
            "phase": self.phase,
            "repeat_current": self.repeat_current,
            "repeat_total": self.repeat_total,
            "cell_current": self.cell_current,
            "cell_total": self.cell_total,
            "thermal": dict(self.thermal),
            "latest": dict(self.latest),
            "contention": dict(self.contention),
        }
        if self.plan_id is not None:
            payload["plan_id"] = self.plan_id
        if self.eta_secs is not None and math.isfinite(self.eta_secs) and self.eta_secs >= 0.0:
            payload["eta_secs"] = self.eta_secs
        if self.phase_detail is not None:
            payload["phase_detail"] = self.phase_detail
        for key in ("model", "scenario", "framework", "backend", "concurrency",
                    "step_unit", "step_current", "step_total", "current_isl"):
            val = getattr(self, key)
            if val is not None:
                payload[key] = val
        return payload
