#!/usr/bin/env python3
"""poot benchmark suite orchestrator.

Subcommands:
  matrix   Print the (model x framework x scenario) cells the manifest enumerates (no run).
  plan-cells
           Print missing or unverified (gpu_class x model x scenario x framework) cells against a results root (`--json` for poot-orchestrator plan).
  run      Run the matrix (or a filtered subset), wrap each runner with the external observer,
           write env.json + results.jsonl + report.md under a timestamped run directory.
  report   Render a committed run directory to a markdown comparison table (pure stdlib, no GPU).
  compare-committed
           The same comparison with the last committed set of each cell as the baseline (`just bench-compare`).
           With no candidate the committed set is compared with itself, which proves it is a verifiable
           baseline: enough repeats, one binary, a band narrow enough to exclude a practical loss. A cell
           unverified for a measured spread passes only when benchmarks/known-unverified.toml lists it with
           the band measured; an unlisted unverified cell, and a listed cell that verifies, are red.
  compare  Diff a baseline against a candidate (each one or more run directories, ideally NOISE_REPEATS
           repeats of the same matrix), cell by cell. A cell is (model, scenario, framework, backend,
           device); each is judged on every required pair (headline and every curve point) by
           performance_receipt, under the manifest's [performance] policy. Exits 1 on a regression, a failed
           repeat or an incomparable cell, 2 when any cell is unverified, not run or has no baseline, 0 only
           when every baseline cell compared without a regression.

Design (spec 112): runners produce timing; the observer (observer.py) produces memory uniformly across
engines; the manifest declares matched precision per cell and the known gaps of external tools, while poot
refuses a model it cannot run with its own text; unsupported and failed cells are recorded explicitly, never
dropped (FR-005, FR-007).

The report/compare paths are pure stdlib, so they run without a GPU or framework.
"""

import argparse
import contextlib
import hashlib
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
BENCH_ROOT = HERE.parent

try:
    import tomllib  # py3.11+
except ModuleNotFoundError:  # pragma: no cover
    import tomli as tomllib  # type: ignore

try:
    from . import device_locks
    from . import host_load
    from . import live_progress
    from . import short_pass
    from . import known_unverified
    from . import memory_phases
    from . import page_cache
    from . import performance_receipt as receipts
    from . import results_root as results_lookup
    from . import thermal
    from .result_contract import (
        BUILD_IDENTITY_FIELDS,
        CURVE_KIND,
        MEASUREMENT_IDENTITY_FIELDS,
        SERVE_KIND,
        ResultValidationError,
        committed_env_errors,
        known_null_image_digest_sets,
        runner_refusal,
        timing_claim,
        validate_runner_result,
    )
except ImportError:  # direct `python harness/bench.py` execution
    import device_locks
    import host_load
    import live_progress
    import short_pass
    import known_unverified
    import memory_phases
    import page_cache
    import performance_receipt as receipts
    import results_root as results_lookup
    import thermal
    from result_contract import (
        BUILD_IDENTITY_FIELDS,
        CURVE_KIND,
        MEASUREMENT_IDENTITY_FIELDS,
        SERVE_KIND,
        ResultValidationError,
        committed_env_errors,
        known_null_image_digest_sets,
        runner_refusal,
        timing_claim,
        validate_runner_result,
    )

FRAMEWORKS = ["poot", "candle", "transformers", "vllm", "llamacpp"]

# Under results/: the profiled (`--diagnostic`) runs. Nothing that reads the committed results enters it.
DIAGNOSTICS_DIR = "diagnostics"


# --------------------------------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------------------------------
def load_toml(path):
    with open(path, "rb") as f:
        return tomllib.load(f)


def is_supported(fw_cfg):
    """Whether the manifest lets a cell run. Only a hand-checked gap in an external tool says no.

    poot entries carry no `support` key: whether poot runs a model is decided by the runner, which refuses
    with its own text (`runner_refusal`).
    """
    return fw_cfg.get("support", True)


def scenario_cells(scen):
    """The scenarios one manifest scenario runs as: itself, or for a serve scenario one per concurrency it names.

    A serve scenario's concurrency is part of a cell's identity (a row states it, `cell_key` keys on it), so each level
    is its own scenario with one `concurrency` and its own server; the levels are not points of one cell.
    """
    if scen.get("kind") != SERVE_KIND:
        yield scen
        return
    levels = {k: v for k, v in scen.items() if k != "concurrencies"}
    for concurrency in scen["concurrencies"]:
        yield {**levels, "concurrency": concurrency}


def cells(manifest):
    """Yield every (model, scenario, framework, fw_cfg) cell the manifest declares."""
    for model in manifest["model"]:
        for declared in manifest["scenario"]:
            for scen in scenario_cells(declared):
                for fw in FRAMEWORKS:
                    fw_cfg = model.get("frameworks", {}).get(fw)
                    if fw_cfg is None:
                        fw_cfg = {"support": False, "reason": f"not declared for {fw} in manifest"}
                    if scen.get("kind") == SERVE_KIND and fw in scen.get("unsupported", {}):
                        # The scenario states why this engine has no server to measure: its refusal, not a manifest hole.
                        fw_cfg = {**fw_cfg, "support": False, "reason": scen["unsupported"][fw]}
                    yield model, scen, fw, fw_cfg


GPU_CLASS_REQUIRED_FIELDS = {"id", "gpu_types", "clouds", "image", "container_disk_gb", "max_price_per_hour"}
GPU_CLASS_ALLOWED_FIELDS = GPU_CLASS_REQUIRED_FIELDS | {
    "min_cuda",
    "idle_ttl_min",
    "max_age_h",
    "gpu_count",
    "data_centers",
    "boot_deadline_min",
}
VALID_CLOUDS = {"SECURE", "COMMUNITY"}
_CUDA_RE = re.compile(r"^\d+\.\d+(?:\.\d+)?$")
_DC_RE = re.compile(r"^[A-Z0-9-]+$")


def _is_pos_int(value):
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def validate_gpu_classes(manifest):
    """Validate `[[gpu_class]]` and per-model `gpu_classes` in `manifest`, returning `{id: class_dict}`.

    Rejects unknown fields (including legacy v1/cut fields `max_pods`, `park`, `minDownloadMbps`), duplicate ids,
    invalid clouds or CUDA floors, non-positive limits, and models referencing undeclared classes (ADR-0121 8.1).
    """
    classes = {}
    for entry in manifest.get("gpu_class", []):
        cid = entry.get("id")
        where = f"manifest [[gpu_class]] {cid!r}"
        unknown = sorted(set(entry) - GPU_CLASS_ALLOWED_FIELDS)
        if unknown:
            raise ValueError(f"{where}: unknown field(s) {unknown}")
        missing = sorted(GPU_CLASS_REQUIRED_FIELDS - set(entry))
        if missing:
            raise ValueError(f"{where}: missing required field(s) {missing}")
        if not isinstance(cid, str) or not cid.strip():
            raise ValueError(f"{where}: id must be a non-empty string")
        if cid in classes:
            raise ValueError(f"{where}: duplicate gpu_class id")
        gpu_types = entry["gpu_types"]
        if not isinstance(gpu_types, list) or not gpu_types or not all(isinstance(g, str) and g.strip() for g in gpu_types):
            raise ValueError(f"{where}: gpu_types must be a non-empty list of GPU type names")
        clouds = entry["clouds"]
        if not isinstance(clouds, list) or not clouds or not all(isinstance(c, str) and c in VALID_CLOUDS for c in clouds):
            raise ValueError(f"{where}: clouds must be a non-empty list of {sorted(VALID_CLOUDS)}")
        if len(set(clouds)) != len(clouds):
            raise ValueError(f"{where}: duplicate cloud entry in {clouds}")
        image = entry["image"]
        if not isinstance(image, str) or not image.strip():
            raise ValueError(f"{where}: image must be a non-empty string")
        disk = entry["container_disk_gb"]
        if not _is_pos_int(disk):
            raise ValueError(f"{where}: container_disk_gb must be a positive integer")
        price = entry["max_price_per_hour"]
        if isinstance(price, bool) or not isinstance(price, (int, float)) or not math.isfinite(price) or price <= 0:
            raise ValueError(f"{where}: max_price_per_hour must be a positive finite number")
        idle_ttl = entry.get("idle_ttl_min", 15)
        if not _is_pos_int(idle_ttl):
            raise ValueError(f"{where}: idle_ttl_min must be a positive integer")
        max_age = entry.get("max_age_h", 12)
        if not _is_pos_int(max_age):
            raise ValueError(f"{where}: max_age_h must be a positive integer")
        gpu_count = entry.get("gpu_count", 1)
        if not _is_pos_int(gpu_count):
            raise ValueError(f"{where}: gpu_count must be a positive integer")
        min_cuda = entry.get("min_cuda")
        if min_cuda is not None and (not isinstance(min_cuda, str) or not _CUDA_RE.match(min_cuda)):
            raise ValueError(f"{where}: min_cuda {min_cuda!r} must be major.minor[.patch]")
        boot_deadline = entry.get("boot_deadline_min")
        if boot_deadline is not None and (not _is_pos_int(boot_deadline) or not (15 <= boot_deadline <= 60)):
            raise ValueError(f"{where}: boot_deadline_min must be an integer between 15 and 60")
        data_centers = entry.get("data_centers", [])
        if not isinstance(data_centers, list) or not all(isinstance(d, str) and _DC_RE.match(d) for d in data_centers):
            raise ValueError(f"{where}: data_centers must be uppercase datacenter ids (e.g. EU-RO-1)")
        classes[cid] = {
            "id": cid,
            "gpu_types": list(gpu_types),
            "clouds": list(clouds),
            "image": image,
            "container_disk_gb": disk,
            "gpu_count": gpu_count,
            "min_cuda": min_cuda,
            "max_price_per_hour": float(price),
            "idle_ttl_min": idle_ttl,
            "max_age_h": max_age,
            "boot_deadline_min": boot_deadline,
            "data_centers": list(data_centers),
        }

    for model in manifest.get("model", []):
        model_classes = model.get("gpu_classes")
        if classes:
            if not isinstance(model_classes, list) or not model_classes:
                raise ValueError(f"manifest model {model['id']!r}: missing non-empty gpu_classes")
        elif model_classes is None:
            continue
        if not isinstance(model_classes, list) or not all(isinstance(c, str) and c in classes for c in model_classes):
            unknown_classes = [c for c in (model_classes or []) if c not in classes]
            raise ValueError(f"manifest model {model['id']!r}: unknown gpu_classes {unknown_classes}")
        if len(set(model_classes)) != len(model_classes):
            raise ValueError(f"manifest model {model['id']!r}: duplicate entries in gpu_classes {model_classes}")
    return classes


def _device_matches_class(device, gpu_class):
    if not device:
        return False
    norm = device.strip().lower()
    return any(g.strip().lower() == norm for g in gpu_class["gpu_types"])


def _covered_curve_isls(rows):
    ok = [r for r in rows if r.get("status") == "ok" and r.get("curve")]
    if not ok:
        return set()
    return set.intersection(*({p["isl"] for p in r["curve"] if "isl" in p} for r in ok))


def plan_cells(manifest, manifest_path, results_dir=None, repeats=None,
               scenario_filter=None, model_filter=None, gpu_class_filter=None):
    """Compute missing or unverified (gpu_class x model x scenario x framework) cells for `poot-orchestrator plan`.

    Pure stdlib, GPU-free. An empty or non-existent `results_dir` yields every required cell of the manifest
    as `missing` (ADR-0121 section 8.2, SC-020).
    """
    gpu_classes = validate_gpu_classes(manifest)
    if not gpu_classes:
        raise ValueError("manifest declares no [[gpu_class]] entries")
    policy = receipts.load_policy(manifest_path) if manifest.get("performance") else receipts.POLICY
    needed_repeats = policy["min_trials"] if repeats is None else repeats
    if not _is_pos_int(needed_repeats):
        raise ValueError(f"repeats must be a positive integer, got {needed_repeats!r}")

    if results_dir is not None:
        resolved_results = Path(results_dir)
    else:
        try:
            resolved_results = results_lookup.committed_root()
        except results_lookup.ResultsRootMissing:
            resolved_results = None

    baseline_rows = []
    if resolved_results is not None and resolved_results.is_dir():
        _, baseline_rows = last_committed_set(resolved_results)

    compared = compare_cells(baseline_rows, baseline_rows, policy) if baseline_rows else []
    rows_by_key = _rows_by_cell(baseline_rows) if baseline_rows else {}

    model_set = {m.strip() for m in model_filter.split(",") if m.strip()} if isinstance(model_filter, str) else (
        set(model_filter) if model_filter else None
    )
    if gpu_class_filter and gpu_class_filter not in gpu_classes:
        raise ValueError(f"unknown gpu_class {gpu_class_filter!r}; declared: {sorted(gpu_classes)}")

    total_required = verified = missing = unverified = 0
    planned = []
    for model, scen, fw, fw_cfg in cells(manifest):
        if not is_supported(fw_cfg):
            continue
        if scenario_filter and scen["id"] != scenario_filter:
            continue
        if model_set and model["id"] not in model_set:
            continue
        concurrency = scen.get("concurrency")
        wanted_isls = set(scen.get("isl") or ())
        for class_id in model.get("gpu_classes", []):
            if gpu_class_filter and class_id != gpu_class_filter:
                continue
            gclass = gpu_classes[class_id]
            total_required += 1

            matches = [
                entry for entry in compared
                if entry["key"][0] == model["id"]
                and entry["key"][1] == scen["id"]
                and entry["key"][2] == fw
                and entry["key"][7] == concurrency
                and _device_matches_class(entry["key"][4], gclass)
            ]

            satisfied = False
            best_unverified = None
            for entry in matches:
                entry_rows = rows_by_key.get(entry["key"], [])
                missing_isls = sorted(wanted_isls - _covered_curve_isls(entry_rows)) if wanted_isls else []
                if (
                    entry["verdict"] in receipts.COMPARED_VERDICTS
                    and entry["n_a"] >= needed_repeats
                    and not missing_isls
                ):
                    satisfied = True
                    break
                if entry["n_a"] > 0 or entry["verdict"] != receipts.NO_BASELINE:
                    reason = (
                        f"missing context length(s) {missing_isls}"
                        if missing_isls
                        else (
                            f"only {entry['n_a']} of {needed_repeats} repeats"
                            if entry["verdict"] in receipts.COMPARED_VERDICTS and entry["n_a"] < needed_repeats
                            else f"{entry['verdict']}{': ' + entry['note'] if entry['note'] else ''}"
                        )
                    )
                    short_only = entry["verdict"] in receipts.COMPARED_VERDICTS and not missing_isls and entry["n_a"] < needed_repeats
                    candidate = (entry["n_a"], short_only, reason)
                    if best_unverified is None or candidate[0] > best_unverified[0]:
                        best_unverified = candidate

            if satisfied:
                verified += 1
                continue

            if best_unverified is not None:
                n_have, short_only, reason = best_unverified
                unverified += 1
                planned.append({
                    "gpu_class": class_id,
                    "model": model["id"],
                    "scenario": scen["id"],
                    "framework": fw,
                    "concurrency": concurrency,
                    "precision": fw_cfg.get("precision", model.get("match_precision", "")),
                    "status": "unverified",
                    "reason": reason,
                    "repeats_have": n_have,
                    "repeats_needed": max(needed_repeats - n_have, 1) if short_only else needed_repeats,
                })
            else:
                missing += 1
                planned.append({
                    "gpu_class": class_id,
                    "model": model["id"],
                    "scenario": scen["id"],
                    "framework": fw,
                    "concurrency": concurrency,
                    "precision": fw_cfg.get("precision", model.get("match_precision", "")),
                    "status": "missing",
                    "reason": "no committed results",
                    "repeats_have": 0,
                    "repeats_needed": needed_repeats,
                })

    return {
        "schema_version": 1,
        "manifest": repo_relative(manifest_path),
        "results_dir": str(resolved_results) if resolved_results is not None else None,
        "repeats": needed_repeats,
        "gpu_classes": [gpu_classes[cid] for cid in gpu_classes if not gpu_class_filter or cid == gpu_class_filter],
        "summary": {
            "total_required": total_required,
            "verified": verified,
            "missing": missing,
            "unverified": unverified,
        },
        "cells": planned,
    }


def cmd_plan_cells(args):
    manifest = load_toml(args.manifest)
    try:
        plan = plan_cells(
            manifest,
            args.manifest,
            results_dir=args.results_dir,
            repeats=args.repeats,
            scenario_filter=args.scenario,
            model_filter=args.model,
            gpu_class_filter=args.gpu_class,
        )
    except ValueError as exc:
        sys.exit(f"bench plan-cells: {exc}")
    if args.json:
        print(json.dumps(plan, indent=2))
        return 0
    s = plan["summary"]
    print(f"{'gpu_class':14} {'model':20} {'scenario':18} {'framework':14} {'status':12} {'repeats':8} reason")
    for cell in plan["cells"]:
        scen = f"{cell['scenario']} x{cell['concurrency']}" if cell["concurrency"] is not None else cell["scenario"]
        print(
            f"{cell['gpu_class']:14} {cell['model']:20} {scen:18} {cell['framework']:14} "
            f"{cell['status']:12} {cell['repeats_have']}/{cell['repeats_needed']:<6} {cell['reason']}"
        )
    print(
        f"\n{s['total_required']} required cell(s): {s['verified']} verified, "
        f"{s['missing']} missing, {s['unverified']} unverified."
    )
    return 0


# --------------------------------------------------------------------------------------------------
# Environment capture (FR-004)
# --------------------------------------------------------------------------------------------------
def sh(cmd):
    try:
        return subprocess.check_output(cmd, stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return None


def _rocm_gpu_name():
    """Marketing name of the first GPU agent `rocminfo` lists (AMD devices have no nvidia-smi), or None."""
    listing = sh(["rocminfo"])
    marketing_name = None
    for line in (listing or "").splitlines():
        field, _, value = line.partition(":")
        if field.strip() == "Marketing Name":
            marketing_name = value.strip()
        elif field.strip() == "Device Type" and value.strip() == "GPU":
            return marketing_name
    return None


def repo_relative(path):
    """`path` as the receipt records it: relative to the repository root, never an absolute checkout location."""
    resolved = Path(path).resolve()
    try:
        return str(resolved.relative_to(BENCH_ROOT.parent))
    except ValueError:
        return resolved.name


def capture_env(manifest_path):
    smi = sh(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
              "--format=csv,noheader"])
    gpu_name = gpu_driver = gpu_total = None
    if smi:
        parts = [p.strip() for p in smi.splitlines()[0].split(",")]
        if len(parts) == 3:
            gpu_name, gpu_driver, gpu_total = parts
    # The poot commit is not captured here: the checkout the harness runs in says nothing about the binary
    # under test. Each poot result row carries the sha the binary reports it was built from.
    if gpu_name is None:
        gpu_name = _rocm_gpu_name()
    return {
        "captured_at_utc": datetime.now(timezone.utc).isoformat(),
        "gpu_name": gpu_name,
        "gpu_driver": gpu_driver,
        "gpu_memory_total": gpu_total,
        "cuda_version": sh(["bash", "-lc", "nvcc --version 2>/dev/null | grep -oE 'release [0-9.]+' | head -1"]),
        # The pre-baked bench image is tagged `latest`, so its digest is the version of every baseline in it.
        # The pod sets it; a run outside the image records none.
        "image_digest": os.environ.get("POOT_BENCH_IMAGE_DIGEST"),
        "host_kernel": sh(["uname", "-r"]),
        "cpu": sh(["bash", "-lc", "grep -m1 'model name' /proc/cpuinfo | cut -d: -f2"]),
        "manifest": repo_relative(manifest_path),
        "harness_version": "0.1.0",
    }


# --------------------------------------------------------------------------------------------------
# Running one cell
# --------------------------------------------------------------------------------------------------
def resolve_binary(runner, field="bin"):
    """The executable a runner entry names under `field` (`bin`, or `serve_bin` for a serve cell's server): its
    `<field>_env` environment variable when set, else the default the entry gives."""
    bin_env = runner.get(f"{field}_env")
    return (os.environ.get(bin_env) if bin_env else None) or runner.get(field)


def binary_sha256(binary):
    """SHA-256 of the executable `binary` resolves to (PATH lookup included), or None if it does not."""
    path = shutil.which(binary)
    if path is None:
        return None
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stage_runners(runners, stage_dir):
    """The runners with every repository-built one replaced by a private copy (POOT-1508).

    Other lanes rebuild the shared `poot-bench-runner` in the shared cargo target and kache can restore a stale build,
    so rows of one sweep were labelled with different checksums and `-dirty` shas. A sweep measures a copy made once,
    before its first cell, in `stage_dir`; each row records the copy's digest as `staged_sha256` beside the
    `binary_sha256` it measured, and publication refuses a row whose two differ. External tools run through
    interpreters and are not copied. A runner whose binary cannot be found is left as it is: the cell reports that.
    """
    staged = {}
    for fw, cfg in runners.items():
        entry = cfg
        for field, digest_field in (("bin", "staged_sha256"), ("serve_bin", "staged_serve_sha256")):
            source = shutil.which(resolve_binary(cfg, field) or "") if fw in receipts.BUILD_IDENTITY_FRAMEWORKS else None
            if source is None:
                continue
            dest = Path(stage_dir) / fw / Path(source).name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, dest)
            digest, original = binary_sha256(str(dest)), binary_sha256(source)
            if digest != original:
                raise RuntimeError(f"the private copy of the {fw} {field} differs from {source} ({digest} against {original}): "
                                   "the shared binary changed while it was copied")
            entry = {**{k: v for k, v in entry.items() if k != f"{field}_env"}, field: str(dest), digest_field: digest}
        staged[fw] = entry
    return staged


def resolve_cmd(runner, subst, field="cmd"):
    """The argv of `runner` under `field` (`cmd`, or `serve_cmd` for a serve cell) with its placeholders filled."""
    binary = resolve_binary(runner)
    serve_binary = resolve_binary(runner, "serve_bin")
    orch_binary = os.environ.get("POOT_ORCHESTRATOR_BIN") or "poot-orchestrator"
    out = []
    for tok in runner[field]:
        t = (
            tok.replace("{bin}", binary or "")
            .replace("{serve_bin}", serve_binary or "")
            .replace("{orchestrator_bin}", orch_binary)
        )
        for k, v in subst.items():
            t = t.replace("{" + k + "}", str(v))
        out.append(t)
    return out


_ISL_DONE_RE = re.compile(r"isl=(\d+)\s+done")


def _predict_increment(points, x):
    """Time one more context length `x` will take, extrapolated from the (isl, seconds) points measured so far.

    The cost of a curve point is a fixed part (model load on the first point, the decode window) plus a part
    that grows with the context (prefill, attention over the cache), so it is neither constant nor proportional
    to the ISL. Newton/Lagrange extrapolation through the last three points captures the fixed part, the slope
    and the curvature; it is clamped to the last measured point, since a longer context never gets cheaper."""
    pts = points[-3:]
    total = 0.0
    for i, (xi, yi) in enumerate(pts):
        term = yi
        for j, (xj, _) in enumerate(pts):
            if i != j:
                term *= (x - xj) / (xi - xj)
        total += term
    return max(total, pts[-1][1])


def _curve_progress(fw, isls, progress=None):
    """Callback for the observer's live stream: runners print `isl=<N> done ...` per context length; this
    reports progress (k/total, elapsed) and an ETA for the remaining context lengths. The ETA needs three finished
    points: one cannot separate the fixed cost from the growth with context, and two give a straight line that
    underestimates a curve which bends upward. It fits the cost of a point as a polynomial in the ISL (see
    `_predict_increment`)."""
    now_fn = progress.now_mono if progress is not None else time.time
    start = now_fn()
    done = []     # (isl, cumulative_elapsed_s)
    points = []   # (isl, seconds this point took)
    total = len(isls)

    def cb(line):
        m = _ISL_DONE_RE.search(line)
        if not m:
            return
        isl = int(m.group(1))
        if any(d[0] == isl for d in done):   # dedupe: a runner may echo the line on both streams
            return
        el = now_fn() - start
        points.append((isl, max(el - (done[-1][1] if done else 0.0), 1e-6)))
        done.append((isl, el))
        remaining = [s for s in isls if s not in {d[0] for d in done}]
        eta = ""
        if remaining and len(points) >= 3:
            est = sum(_predict_increment(points, s) for s in remaining)
            eta = f", eta ~{est / 60:.1f}m"
        if progress is not None:
            rem_est = live_progress.estimate_isl_curve_eta(points, remaining)
            progress.emit(
                "measuring",
                phase_detail=f"isl {isl} done ({len(done)}/{total})",
                step_unit="isl",
                step_current=len(done),
                step_total=total,
                current_isl=isl,
                current_cell_remaining_override=rem_est,
                step_elapsed_secs=el,
            )
        print(f"      [progress] {fw}: isl {isl} done ({len(done)}/{total}), elapsed {el / 60:.1f}m{eta}",
              file=sys.stderr, flush=True)

    return cb


def model_path(models_dir, model):
    """What a runner is handed as `{model_dir}`: the checkpoint directory, or for a model that names a
    `weights_file` (a pre-quantized GGUF, the first shard of a split set) that file inside it."""
    if not model.get("local_dir"):
        return model["id"]
    root = Path(models_dir) / model["local_dir"]
    return str(root / model["weights_file"]) if model.get("weights_file") else str(root)


def run_cell(model, scen, fw, fw_cfg, runners, models_dir, suite, interval_ms, overrides=None,
             device=None, diagnostic=False, progress=None):
    """Run one cell and return its result row.

    `device` names the accelerator the cell runs on (env capture); it and the backend are part of the row's
    identity, so a compare never merges cells that ran on different ones. `diagnostic` runs the poot runner
    with device timing (`--profile`): the row then carries `device_time` and `profiled: true`, and is evidence
    of where time goes, never of throughput (device timing perturbs submission).
    """
    base = {
        "framework": fw,
        "model": model["id"],
        "precision": fw_cfg.get("precision", model.get("match_precision", "")),
        "scenario": scen["id"],
    }
    served = is_serve(scen)
    if served:
        base["concurrency"] = scen["concurrency"]
    if model.get("hf_revision"):
        # The commit of the weights repo the cell ran on: a repo re-quantised in place changes what the name means.
        base["weights_revision"] = model["hf_revision"]
    if not is_supported(fw_cfg):
        return {**base, "status": "unsupported", "reason": fw_cfg.get("reason", "unsupported"),
                "caveats": _caveats(model, fw_cfg)}

    from observer import NO_JSON_RESULT, parse_last_json_line, run_observed

    model_dir = model_path(models_dir, model)
    # decode-curve uses synthetic tokens; fall back to short.txt so {prompt_file} still substitutes
    # (ignored under --synthetic, but candle/llamacpp need a real path).
    prompt_file = str(BENCH_ROOT / "prompts" / scen.get("prompt_file", "short.txt"))
    image = ""
    if model.get("image_file"):
        image = str(BENCH_ROOT / "prompts" / model["image_file"])
    overrides = overrides or {}
    subst = {
        "model_dir": model_dir,
        "prompt_file": prompt_file,
        "gen_tokens": overrides.get("gen_tokens") or scen.get("gen_tokens", suite.get("default_gen_tokens", 128)),
        "warmup": overrides.get("warmup") if overrides.get("warmup") is not None else suite.get("warmup_iters", 1),
        "iters": overrides.get("iters") or suite.get("timed_iters", 3),
        "precision": base["precision"],
        "image": image,
        "bench_root": str(BENCH_ROOT),
        # poot backend: ptx by default; a dev-box run sets POOT_BENCH_BACKEND=rocm|wgpu|vulkan. Only the poot cmd
        # references {backend}.
        "backend": os.environ.get("POOT_BENCH_BACKEND", "ptx"),
    }
    if served:
        subst.update({k: scen[k] for k in ("concurrency", "prompt_tokens", "output_tokens", "warmup_requests", "requests")})
        if diagnostic:
            raise ValueError("--diagnostic times the device of a single-stream run: a serve cell has no profiled mode")
    cmd = resolve_cmd(runners[fw], subst, "serve_cmd" if served else "cmd")
    # Attribution: a repository-built runner is the binary under test, so the digest of the executable that is
    # about to run is part of its row. An external tool runs through an interpreter whose digest says nothing
    # about the tool: its row carries the version the tool reports instead (`framework_version`).
    if fw in receipts.BUILD_IDENTITY_FRAMEWORKS:
        # A serve cell measures the server binary, not the single-stream runner.
        field, staged = ("serve_bin", "staged_serve_sha256") if served else ("bin", "staged_sha256")
        base["binary_sha256"] = binary_sha256(resolve_binary(runners[fw], field))
        if staged in runners[fw]:
            base["staged_sha256"] = runners[fw][staged]
    base["device"] = device
    requested_backend = subst["backend"] if fw in receipts.BUILD_IDENTITY_FRAMEWORKS else None
    if requested_backend is not None:
        base["backend"] = requested_backend
    if diagnostic:
        if fw not in receipts.BUILD_IDENTITY_FRAMEWORKS:
            raise ValueError(f"--diagnostic times the device through {sorted(receipts.BUILD_IDENTITY_FRAMEWORKS)} only, not {fw}")
        cmd.append("--profile")
    if fw == "llamacpp" and fw_cfg.get("override_tensor"):
        cmd += ["--override-tensor", fw_cfg["override_tensor"]]
    if served and scen.get("prompt_lengths"):
        cmd += ["--prompt-lengths", ",".join(str(x) for x in scen["prompt_lengths"])]
    curve = is_curve(scen)
    on_line = None
    if curve:
        isls = list(scen.get("isl", []))
        cmd += ["--mode", "decode-curve",
                "--isl-list", ",".join(str(x) for x in isls),
                "--osl", str(scen.get("osl", 128))]
        if scen.get("synthetic", True):
            cmd.append("--synthetic")
        # A scenario may bound one prefill forward (a device whose watchdog kills a long dispatch). Only
        # poot's runner takes the knob: it is poot's driver option, the baselines chunk on their own.
        if fw == "poot" and scen.get("prefill_chunk") is not None:
            cmd += ["--prefill-chunk", str(scen["prefill_chunk"])]
        on_line = _curve_progress(fw, isls, progress=progress)
    # The page cache is an explicit condition of every cell, identical whichever engine ran before: the weights are
    # read to the end first (POOT-1510), and the major faults the cell's process tree takes are recorded beside it.
    if model.get("local_dir"):
        if progress is not None:
            progress.emit("cache_warmup", phase_detail=f"warming {Path(model_dir).name}")
        try:
            base["page_cache"] = page_cache.warm(model_dir)
        except page_cache.WarmRefusal as refusal:
            return {**base, "status": "unsupported", "reason": f"page cache not warmed ({refusal})",
                    "caveats": _caveats(model, fw_cfg)}
    if progress is not None:
        if curve:
            isls = list(scen.get("isl", []))
            progress.emit("measuring", phase_detail=f"isl 0/{len(isls)}", step_unit="isl",
                          step_current=0, step_total=len(isls), current_isl=isls[0] if isls else None)
        elif served:
            progress.emit("server_load", phase_detail="starting server", step_unit="request",
                          step_current=0, step_total=scen.get("requests", 1))
        else:
            progress.emit("measuring", phase_detail="running iterations", step_unit="iter",
                          step_current=0, step_total=subst["iters"])
    faults_before = page_cache.children_major_faults()
    obs = run_observed(cmd, device=device, interval_s=interval_ms / 1000.0, on_line=on_line)
    if "page_cache" in base:
        base["page_cache"]["major_faults"] = page_cache.children_major_faults() - faults_before
    timing = parse_last_json_line(obs["stdout"])
    caveats = _merge_caveats(_caveats(model, fw_cfg), _runner_caveats(timing))
    caveats += [f"memory split unavailable: {error}" for error in obs["memory_mark_errors"]]

    if obs["timed_out"] or obs["returncode"] != 0:
        failure = f"timeout (rc={obs['returncode']})" if obs["timed_out"] else f"rc={obs['returncode']}"
        return _error_row(base, obs, _diagnostic_reason(failure + ":", timing, obs["stderr"]), caveats)

    if timing is NO_JSON_RESULT:
        return _error_row(
            base,
            obs,
            _diagnostic_reason("invalid runner result: no result JSON object", None, obs["stderr"]),
            caveats,
        )

    try:
        refusal = runner_refusal(timing, framework=fw, backend=requested_backend)
    except ResultValidationError as error:
        return _error_row(
            base,
            obs,
            _diagnostic_reason(f"invalid runner result: {error}", timing, obs["stderr"]),
            caveats,
        )
    if refusal is not None:
        row = {**base, "status": "unsupported", "reason": refusal, "caveats": caveats}
        for key in (*BUILD_IDENTITY_FIELDS, "family"):
            if key in timing:
                row[key] = timing[key]
        return row

    try:
        timing = validate_runner_result(
            timing,
            framework=fw,
            precision=base["precision"],
            scenario=scen,
            gen_tokens=subst["gen_tokens"],
            backend=requested_backend,
        )
    except ResultValidationError as error:
        return _error_row(
            base,
            obs,
            _diagnostic_reason(f"invalid runner result: {error}", timing, obs["stderr"]),
            caveats,
        )

    row = {**base, "status": "ok", "timing_claim": timing_claim(fw, scen)}
    # Timing fields come from the runner; copy only the schema-known keys for this scenario.
    timing_fields = [*BUILD_IDENTITY_FIELDS, *MEASUREMENT_IDENTITY_FIELDS, "framework_version", "family",
                     "engine", "profiled", "prefill_chunk", "kv_dtype", "kv_capacity", "token_fixture",
                     "driver", "backend", "self_reported_vram_bytes", "preparation", "memory_classes"]
    if not curve and not served:
        timing_fields += [
            "prompt_tokens", "gen_tokens", "ttft_ms", "tpot_ms", "e2e_ms",
            "decode_tok_s", "iterations", "ttft_ms_stdev", "decode_tok_s_stdev", "device_time",
        ]
    for k in timing_fields:
        if k in timing:
            row[k] = timing[k]
    if served:
        # The contract has aggregated the load client's raw requests; the row states the cell's headline and its detail.
        summary = timing["serve"]
        row.update({
            "prompt_tokens": scen["prompt_tokens"], "gen_tokens": scen["output_tokens"], "iterations": summary["requests"],
            "server_slots": timing["server_slots"], "output_tok_s": summary["output_tok_s"],
            "ttft_ms": summary["ttft_ms"]["p50"], "tpot_ms": summary["tpot_ms"]["p50"], "e2e_ms": summary["e2e_ms"]["p50"],
            "serve": summary,
        })
    # For curves, the contract has already aggregated raw samples into schema-safe points.
    if curve:
        osl = timing["osl"]
        pts = timing["curve"]
        row["osl"] = osl
        row["curve"] = pts
        # Top-level summary is the smallest-ISL point, so report/index show one headline number.
        if pts:
            p0 = pts[0]
            row["isl"] = p0["isl"]
            row["decode_tok_s"] = p0["decode_tok_s"]
            row["ttft_ms"] = (p0.get("ttft_ms") or {}).get("p50")
            row["tpot_ms"] = (p0.get("tpot_ms") or {}).get("p50")
    # Memory and utilization fields come from the observer.
    _copy_observer_fields(row, obs)
    row["caveats"] = caveats
    return row


_OBSERVER_RESULT_FIELDS = (
    "mem_available_before_bytes",
    "mem_available_min_bytes",
    "mem_available_after_bytes",
    "peak_vram_bytes",
    "vram_baseline_bytes",
    "peak_gtt_bytes",
    "peak_rss_bytes",
    "peak_rss_anon_bytes",
    "peak_rss_file_bytes",
    "peak_rss_shmem_bytes",
    "memory_phases",
    "gpu_util_mean_pct",
    "gpu_util_peak_pct",
    "cpu_util_mean_pct",
    "cpu_util_peak_pct",
    "peak_power_w",
    "energy_j",
    "energy_wh",
    "util_series",
    "sampler_interval_ms",
)


def _error_row(base, observation, reason, caveats):
    row = {**base, "status": "error", "reason": reason}
    _copy_observer_fields(row, observation)
    if caveats:
        row["caveats"] = caveats
    return row


def _copy_observer_fields(row, observation):
    """Copy only available optional observer values into a stored result row."""
    for field in _OBSERVER_RESULT_FIELDS:
        if observation.get(field) is not None:
            row[field] = observation[field]


def _diagnostic_reason(prefix, timing, stderr):
    details = []
    if isinstance(timing, dict):
        for field in ("error", "reason"):
            if field in timing:
                value = timing[field]
                rendered = value if isinstance(value, str) else json.dumps(value, sort_keys=True)
                details.append(f"runner {field}: {rendered}")
    tail = (stderr or "").strip().splitlines()[-8:]
    if tail:
        details.append("stderr: " + " | ".join(tail))
    separator = " " if prefix.endswith(":") else " | "
    reason = prefix + (separator + " | ".join(details) if details else "")
    # Strip progress bars and other non-ASCII runner output before writing snapshots and reports.
    return reason.encode("ascii", "ignore").decode()[:1200]


def _runner_caveats(timing):
    if not isinstance(timing, dict) or not isinstance(timing.get("caveats"), list):
        return []
    return [caveat for caveat in timing["caveats"] if isinstance(caveat, str)]


def _merge_caveats(*groups):
    return list(dict.fromkeys(caveat for group in groups for caveat in group))


def _caveats(model, fw_cfg):
    cv = []
    if fw_cfg.get("caveat"):
        cv.append(fw_cfg["caveat"])
    fw_prec = fw_cfg.get("precision")
    target = model.get("match_precision")
    if fw_prec and target and fw_prec != target:
        cv.append(f"precision {fw_prec} != matched target {target}")
    return cv


def is_curve(scen):
    return scen.get("kind") == CURVE_KIND


def is_serve(scen):
    return scen.get("kind") == SERVE_KIND


# --------------------------------------------------------------------------------------------------
# Subcommands
# --------------------------------------------------------------------------------------------------
def cmd_matrix(args):
    manifest = load_toml(args.manifest)
    n_ok = n_unsup = 0
    print(f"{'model':22} {'scenario':12} {'framework':14} {'precision':12} support")
    for model, scen, fw, fw_cfg in cells(manifest):
        sup = is_supported(fw_cfg)
        n_ok += sup
        n_unsup += not sup
        prec = fw_cfg.get("precision", "-") if sup else "-"
        flag = "yes" if sup else f"NO ({fw_cfg.get('reason','')[:40]})"
        if args.framework and fw != args.framework:
            continue
        if args.model and model["id"] != args.model:
            continue
        print(f"{model['id']:22} {scen['id']:12} {fw:14} {prec:12} {flag}")
    print(f"\n{n_ok} runnable cells, {n_unsup} unsupported.")


class NoGpuError(RuntimeError):
    """The host lists no GPU: every cell of a GPU matrix would error or silently run on the CPU."""


def require_gpu(env):
    """Refuse a repeat on a host whose GPU is gone. A pod's GPU can die between repeats; the matrix then errors
    on every CUDA framework while llama.cpp falls back to the CPU, and the set looks like a result. The text names
    the CUDA marker the orchestrator reads as a host fault, so the pod is replaced at the first such repeat."""
    if not env["gpu_name"]:
        raise NoGpuError("no CUDA-capable device is detected: neither nvidia-smi nor rocminfo lists a GPU")


def cmd_run(args):
    if args.repeats < 1:
        sys.exit("bench run: --repeats must be at least 1")
    if args.diagnostic and (args.repeats != 1 or args.framework != "poot"):
        sys.exit("bench run: --diagnostic is one profiled run of the poot runner (--framework poot, --repeats 1)")
    manifest = load_toml(args.manifest)
    runners = load_toml(args.runners)
    suite = manifest.get("suite", {})
    # Checkpoint root: --models-dir flag > POOT_MODELS_DIR env > manifest `models_dir`; no other default.
    models_dir = args.models_dir or os.environ.get("POOT_MODELS_DIR") or suite.get("models_dir")
    if not models_dir:
        sys.exit("bench run: no models directory: pass --models-dir or set POOT_MODELS_DIR")

    sys.path.insert(0, str(HERE))  # so run_cell can import observer
    results_root = Path(args.results_dir or results_lookup.recording_root())
    if args.diagnostic:
        # Device timing perturbs submission: a profiled row is stored where `index`, `compare` and the
        # committed-set check never read it.
        results_root = results_root / DIAGNOSTICS_DIR
    run_id = args.run_id
    with tempfile.TemporaryDirectory(prefix="poot-bench-runner-") as stage_dir:
        runners = stage_runners(runners, stage_dir)
        _run_repeats(args, manifest, runners, suite, models_dir, results_root, run_id)


def _selected_cells(args, manifest):
    selected = []
    for model, scen, fw, fw_cfg in cells(manifest):
        if args.framework and fw != args.framework:
            continue
        if args.model and model["id"] != args.model:
            continue
        if args.scenario and scen["id"] != args.scenario:
            continue
        if args.skip_unsupported and not is_supported(fw_cfg):
            continue
        selected.append((model, scen, fw, fw_cfg))
    return selected


def _run_repeats(args, manifest, runners, suite, models_dir, results_root, run_id):
    skipped = {int(n) for n in args.skip_repeats.split(",") if n.strip()} if args.skip_repeats else set()
    deterministic_failures = {}
    selected_count = max(len(_selected_cells(args, manifest)), 1)
    tracker = None
    for repeat in range(1, args.repeats + 1):
        if repeat in skipped:
            # A resumed sweep: this repeat's set was gathered from an earlier pod; it stays one set with the rest.
            print(f"[run] repeat {repeat}/{args.repeats}: skipped (already gathered)", file=sys.stderr, flush=True)
            continue
        env = capture_env(args.manifest)
        try:
            require_gpu(env)
        except NoGpuError as e:
            if tracker is not None:
                tracker.emit("failed", phase_detail=str(e))
            sys.exit(f"bench run: repeat {repeat}/{args.repeats}: {e}")
        # A poot-only run names its backend: two backends on one machine are two sets of the same date and model.
        backend = os.environ.get("POOT_BENCH_BACKEND", "ptx") if args.framework == "poot" else None
        run_id = run_id or _default_run_id(env, args.model, backend)
        # One repeat is the run itself. Several are one run directory each (`<run-id>-r1` ...): each is a valid
        # input to `compare`, which counts one run per repeat of a cell.
        repeat_id = run_id if args.repeats == 1 else f"{run_id}-r{repeat}"
        repeat_dir = results_root / repeat_id
        if tracker is None:
            tracker = live_progress.ProgressTracker(
                results_root=results_root,
                run_id=run_id,
                repeat_total=args.repeats,
                cell_total=selected_count,
            )
        tracker.begin_repeat(repeat, repeat_dir)
        print(f"[run] repeat {repeat}/{args.repeats}: {repeat_id}", file=sys.stderr, flush=True)
        _run_matrix(args, manifest, runners, suite, models_dir, env, repeat_dir,
                    deterministic_failures=deterministic_failures, progress=tracker)
        tracker.finish_repeat()
    if tracker is not None:
        tracker.emit("done", phase_detail="all repeats complete")


def cmd_quiet(args):
    quiet, waited, probe = host_load.wait_quiet(args.wait_s)
    print(json.dumps({"quiet": quiet, "waited_s": round(waited, 1), **probe}))
    return 0 if quiet else 1


# On a quiet, uncontended host, a flat-branch short pass gets at most one retry for a one-off jitter; a
# window-mode short pass that still fell short of TIMED_WINDOW_S on a quiet host is a deterministic runner
# sizing failure and is not retried.
QUIET_SHORT_PASS_MAX_DISCARDS = 1


def _is_quiet_host_load(load):
    return load.get("quiet", True) and not load.get("contended", False)


def run_quiet_cell(run_once, quiet_wait_s, gate=None, lock_paths=(), progress=None):
    """Run one cell on a quiet, cool host (POOT-1523, POOT-1508), for every framework and backend alike.

    Before each attempt the host must be cool (`gate`, the thermal start gate) and quiet (`host_load.wait_quiet`);
    both waits hold no lock. Only then are the device locks `lock_paths` taken, the temperatures re-checked under
    them (a queue for a lock heats or cools the box), and the attempt run with the foreign load and the temperatures
    metered. An attempt whose CPU windows exceeded the limit is discarded and run again, at most
    `host_load.MAX_DISCARDS` times. An attempt with a short first-token pass that is neither timed for a window nor
    flat (`short_pass`, the same rule for every framework) is retried the same way when the host was contended; on a
    completely quiet host, a flat-branch jitter gets at most `QUIET_SHORT_PASS_MAX_DISCARDS` retry and a
    deterministic timed-window shortfall fails immediately without retrying. The row records the load of the attempt
    it keeps and a summary of every discarded one, so a discard is never silent. A GPU-contended or throttled
    attempt is kept and marked (`host_load.contended`, `thermal.throttled`), and the comparison names it. A cell
    that never ran quiet, or never cooled, is an error row that says so, not a number.
    """
    discarded = []
    quiet_short_pass_discards = 0
    thermal_row = None
    requeued = 0
    while True:
        waited = None
        if gate is not None and gate.available():
            if progress is not None:
                def _on_thermal_poll(poll):
                    progress.update_thermal(poll["reading"], poll["rules"])
                    hot_desc = ", ".join(poll["hot"]) if poll["hot"] else "cool"
                    progress.emit("cooling", phase_detail=f"thermal gate ({hot_desc})")
                waited = gate.wait(on_poll=_on_thermal_poll)
            else:
                waited = gate.wait()
            if not waited["cooled"]:
                load = {}
                row = {"status": "error", "failure": thermal.NEVER_COOLED, "reason": gate.refusal(waited)}
                thermal_row = {"available": True, "limits": gate.rules, "waited_s": waited["waited_s"],
                               "start": {k: v for k, v in waited["reading"].items() if k.endswith("_c")}}
                break
        if progress is not None:
            progress.emit("quiet_wait", phase_detail="waiting for quiet host")
        quiet, _, probe = host_load.wait_quiet(quiet_wait_s)
        if progress is not None:
            progress.update_contention(probe, discarded_attempts=len(discarded))
        if not quiet:
            load = probe
            row = {"status": "error", "reason": f"host not quiet before the run: {_load_summary(probe)}"}
            break
        if progress is not None and lock_paths:
            progress.emit("locking", phase_detail="acquiring device locks")
        with device_locks.held(lock_paths):
            if gate is not None and gate.available():
                cool, reading = gate.check()
                if progress is not None:
                    progress.update_thermal(reading, gate.rules)
                if not cool:
                    requeued += 1
                    if requeued > host_load.MAX_DISCARDS:
                        load = {}
                        row = {"status": "error", "failure": thermal.NEVER_COOLED,
                               "reason": f"{thermal.NEVER_COOLED}: the box was above its start limit again each of the "
                                         f"{requeued} times the device locks were obtained"}
                        thermal_row = {"available": True, "limits": gate.rules,
                                       "start": {k: v for k, v in reading.items() if k.endswith("_c")}}
                        break
                    continue
            observed_locks = tuple(lock_paths) or device_locks.ORDER
            with host_load.LoadMeter(lock_paths=observed_locks) as meter, (
                gate.meter() if gate is not None and gate.available() else contextlib.nullcontext()
            ) as thermal_meter:
                row = run_once()
            load = meter.result()
            thermal_row = thermal_meter.result(waited) if thermal_meter is not None else None
        if row.get("status") != "ok":
            break
        uncovered = short_pass.uncovered_in_row(row)
        if load.get("quiet", True) and not uncovered:
            break
        discarded.append({**_load_summary(load), **({"uncovered_short_passes": uncovered} if uncovered else {})})
        if progress is not None:
            progress.update_contention(load, discarded_attempts=len(discarded))
        if _is_quiet_host_load(load) and uncovered:
            if short_pass.has_deterministic_uncovered(row):
                row = {
                    **row,
                    "status": "error",
                    "reason": (
                        f"short pass without evidence on a quiet host (deterministic under-sizing, "
                        f"not retried after {len(discarded)} attempt(s)): {discarded}"
                    ),
                }
                break
            quiet_short_pass_discards += 1
            if quiet_short_pass_discards > QUIET_SHORT_PASS_MAX_DISCARDS:
                row = {
                    **row,
                    "status": "error",
                    "reason": (
                        f"short pass without evidence repeated on a quiet host "
                        f"({quiet_short_pass_discards} quiet attempt(s) discarded): {discarded}"
                    ),
                }
                break
        if len(discarded) > host_load.MAX_DISCARDS:
            row = {**row, "status": "error",
                   "reason": f"every one of {len(discarded)} attempts was discarded (host load above "
                             f"{host_load.FOREIGN_SHARE_LIMIT:.0%}, or a short pass without evidence): {discarded}"}
            break
    row["host_load"] = {**load, "discarded": len(discarded)}
    locks_record = dict(row["host_load"].get("device_locks") or {})
    locks_record["held_by_harness"] = list(lock_paths)
    row["host_load"]["device_locks"] = locks_record
    if discarded:
        row["host_load"]["discarded_loads"] = discarded
    if gate is not None:
        row["thermal"] = thermal_row if thermal_row is not None else {"available": False}
    return row


def _load_summary(load):
    return {k: load.get(k) for k in ("foreign_share_max", "foreign_share_mean", "windows_over_limit", "loadavg_start",
                                     "loadavg_end") if k in load}


def _run_matrix(args, manifest, runners, suite, models_dir, env, run_dir, deterministic_failures=None, progress=None):
    """Run the selected cells once and write the run directory: env.json, results.jsonl and report.md."""
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "env.json").write_text(json.dumps(env, indent=2))
    results_path = run_dir / "results.jsonl"

    rows = []
    gate = thermal.Gate(timeout_s=args.thermal_timeout_s)
    lock_paths = device_locks.ORDER if args.hold_locks else ()
    selected = _selected_cells(args, manifest)
    if progress is not None:
        progress.cell_total = max(len(selected), 1)
        progress.emit("starting", phase_detail=f"starting {run_dir.name}")
    with open(results_path, "w") as out:
        for cell_idx, (model, scen, fw, fw_cfg) in enumerate(selected, 1):
            label = f"{model['id']} / {scen['id']}{f' x{scen['concurrency']}' if is_serve(scen) else ''} / {fw}"
            print(f"[run] {label} ...", file=sys.stderr, flush=True)
            req_backend = os.environ.get("POOT_BENCH_BACKEND", "ptx") if fw in receipts.BUILD_IDENTITY_FRAMEWORKS else None
            if progress is not None:
                progress.begin_cell(
                    cell_idx,
                    model=model["id"],
                    scenario=scen["id"],
                    framework=fw,
                    backend=req_backend,
                    concurrency=scen.get("concurrency") if is_serve(scen) else None,
                )
            def run_once():
                extra = {"progress": progress} if progress is not None else {}
                return run_cell(model, scen, fw, fw_cfg, runners, models_dir, suite,
                                interval_ms=args.sample_interval_ms, device=env["gpu_name"],
                                overrides={"gen_tokens": args.gen_tokens, "warmup": args.warmup,
                                           "iters": args.iters},
                                diagnostic=args.diagnostic, **extra)
            identity = {"framework": fw, "model": model["id"], "scenario": scen["id"],
                        "precision": fw_cfg.get("precision", model.get("match_precision", ""))}
            if is_serve(scen):
                identity["concurrency"] = scen["concurrency"]
            cell_id = (model["id"], scen["id"], fw, scen.get("concurrency"))
            if deterministic_failures is not None and cell_id in deterministic_failures:
                row = {
                    **identity,
                    "status": "error",
                    "reason": f"skipped repeat after deterministic short-pass failure: {deterministic_failures[cell_id]}",
                }
            else:
                try:
                    row = (
                        run_once()
                        if not is_supported(fw_cfg)
                        else run_quiet_cell(run_once, args.quiet_wait_s, gate, lock_paths, progress=progress)
                    )
                    row = {**identity, **row}  # a cell refused before it ran (not quiet, never cooled) still names itself
                except Exception as exc:  # one cell's failure is that cell's error row, never the whole sweep's end
                    row = {**identity, "status": "error", "reason": f"harness exception: {exc!r}"[:1200]}
                if (
                    deterministic_failures is not None
                    and row.get("status") == "error"
                    and _is_quiet_host_load(row.get("host_load") or {})
                    and short_pass.has_deterministic_uncovered(row)
                ):
                    deterministic_failures[cell_id] = row.get("reason", "")
            out.write(json.dumps(row) + "\n")
            out.flush()
            rows.append(row)
            if progress is not None:
                progress.finish_cell(row)
                progress.emit("measuring", phase_detail=f"completed {label} ({row['status']})")
            print(f"      -> {row['status']}"
                  + (f"  {row.get('output_tok_s' if is_serve(scen) else 'decode_tok_s','?')} tok/s" if row["status"] == "ok" else
                     f"  ({row.get('reason','')[:60]})"), file=sys.stderr)

    report = render_report(env, rows)
    (run_dir / "report.md").write_text(report)
    print(f"\nrun complete: {run_dir}\n  results.jsonl ({len(rows)} rows), env.json, report.md",
          file=sys.stderr)
    print(report)


def _default_run_id(env, model=None, backend=None):
    captured = env.get("captured_at_utc") or ""
    date = captured[:10] or "undated"
    # The time of day keeps repeated runs of one matrix (a compare needs several) in distinct directories.
    clock = captured[11:19].replace(":", "") or "000000"
    gpu = re.sub(r"[^a-z0-9]+", "-", (env.get("gpu_name") or "nogpu").lower()).replace("nvidia-", "").strip("-")
    # Include the model for single-model sweeps (the orchestrator runs one `bench run` per model) so runs
    # do not overwrite one date-gpu-clock dir.
    mid = "-".join(part for part in ((model or "").replace("/", "-").replace(".", "-"), backend) if part)
    return f"{date}-{gpu}-{mid}-{clock}" if mid else f"{date}-{gpu}-{clock}"


def cmd_report(args):
    run_dir = Path(args.run_dir)
    env = json.loads((run_dir / "env.json").read_text()) if (run_dir / "env.json").exists() else {}
    rows = [json.loads(l) for l in (run_dir / "results.jsonl").read_text().splitlines() if l.strip()]
    print(render_report(env, rows))


# A directory the orchestrator mirrors a set's in-progress rows into while the sweep runs, named
# `<set name>.partial`. It is not a result: it may hold a half-finished cell list, so no tool that reads the
# results directory (index, committed sets, the performance page) may see it. It is also git-ignored.
PARTIAL_SUFFIX = ".partial"


def result_dirs(results_dir):
    """The result directories under `results_dir`, in name order: everything but a `.partial` mirror."""
    return [d for d in sorted(Path(results_dir).iterdir()) if not d.name.endswith(PARTIAL_SUFFIX)]


def load_runs(results_dir):
    """Every snapshot under `results_dir` as (run id, env, rows), in run-id order."""
    runs = []
    for d in result_dirs(results_dir):
        rj = d / "results.jsonl"
        if not rj.is_dir() and rj.exists():
            env = json.loads((d / "env.json").read_text()) if (d / "env.json").exists() else {}
            rows = [json.loads(l) for l in rj.read_text().splitlines() if l.strip()]
            runs.append((d.name, env, rows))
    return runs


def _run_date(env):
    """The date a run was captured, as a date; None when the snapshot recorded none."""
    captured = (env.get("captured_at_utc") or "")[:10]
    try:
        return datetime.strptime(captured, "%Y-%m-%d").date()
    except ValueError:
        return None


def render_index(runs, known=()):
    """The progress index for `runs` (see `load_runs`), a pure function of the results.

    Staleness is measured against the newest run in the results, never the clock, so the index only changes
    when a result does. `known` is the known-unverified list (`known_unverified.load`), shown as its own table.
    """
    dates = [d for d in (_run_date(env) for _, env, _ in runs) if d]
    newest = max(dates) if dates else None
    out = ["# poot benchmark index", "",
           "Every committed run, grouped by model and scenario. The point is to watch poot's column move as we "
           "optimize. Regenerate with `bench index`. Full tables: `bench report results/<run>`; to test a "
           "change, `bench compare --baseline <runs> --candidate <runs>` (5 repeats per side). `behind` is "
           "how many days a run is older than the newest run here.", ""]
    # Group by (model, scenario); one table, rows = runs.
    groups = {}
    for run_id, env, rows in runs:
        for r in rows:
            if r.get("status") != "ok":
                continue
            groups.setdefault((r["model"], r["scenario"]), {}).setdefault(run_id, {})[r["framework"]] = r
            groups[(r["model"], r["scenario"])].setdefault("_env", {})[run_id] = env

    for (model, scenario), per_run in sorted(groups.items()):
        env_by_run = per_run.pop("_env", {})
        out += [f"## {model} - {scenario}", "",
                "| run | date | behind | backend | poot commit | GPU | host CPU | poot tok/s | poot TTFT ms | "
                "poot GPU GiB at inference | fastest baseline | poot vs fastest |",
                "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for run_id in sorted(per_run):
            cells = per_run[run_id]
            env = env_by_run.get(run_id, {})
            poot = cells.get("poot")
            baselines = {k: v for k, v in cells.items() if k != "poot" and v.get("decode_tok_s")}
            best = max(baselines.items(), key=lambda kv: kv[1]["decode_tok_s"]) if baselines else None
            ptoks = poot.get("decode_tok_s") if poot else None
            ratio = (f"{ptoks / best[1]['decode_tok_s']:.3f}x"
                     if poot and best and best[1]["decode_tok_s"] else "-")
            date = _run_date(env)
            behind = str((newest - date).days) if date and newest else "-"
            commit = poot.get("build_sha") if poot else None
            out.append(
                f"| {run_id} | {date or ''} | {behind} | {(poot.get('backend') or '-') if poot else '-'} | "
                f"{_short_sha(commit)} | "
                f"{(env.get('gpu_name') or '').replace('NVIDIA ', '')} | {host_identity(env)['host_cpu'] or '-'} | "
                f"{_num(ptoks) if poot else '-'} | {_num(poot.get('ttft_ms')) if poot else '-'} | "
                f"{_memory_gib(poot, 'vram') if poot else '-'} | "
                f"{(best[0] + ' ' + _num(best[1]['decode_tok_s']) + ' tok/s') if best else '-'} | {ratio} |")
        out.append("")
    if known:
        out += ["## Known-unverified cells", "",
                "Committed cells whose repeats do not verify (`benchmarks/known-unverified.toml`). The page shows their "
                "measured median muted and labelled unverified, never ranked and never in a ratio; "
                "`bench compare-committed` fails when an entry goes stale.", "",
                "| model | scenario | framework | backend | device | host CPU | driver | pair | band | repeats | follow-up | reason |",
                "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for entry in sorted(known.values(), key=lambda e: tuple(e.get(f) or "" for f in known_unverified.KEY_FIELDS)):
            # The concurrency of a serve cell reads beside its scenario; a cell with none keeps the columns it always had.
            fields = {**entry, "scenario": f"{entry['scenario']} x{entry['concurrency']}" if entry.get("concurrency") else entry["scenario"]}
            out.append("| " + " | ".join(
                [str(fields.get(f) or "-") for f in known_unverified.KEY_FIELDS[:-1]]
                + [entry["pair"], f"{entry['band']:.2%}", str(entry["repeats"]), entry["follow_up"], entry["reason"]]) + " |")
        out.append("")
    return "\n".join(out)


def cmd_short_passes(args):
    """List the short prefill passes of the committed results whose timed iterations are not evidence (short_pass.py)."""
    results_dir = committed_results_dir(args)
    found = short_pass.uncovered(load_runs(results_dir))
    for run_id, row, point, window_s, spread in found:
        print(f"{run_id}\t{row['framework']}/{row.get('backend') or '-'}\t{row['model']}\tisl={point['isl']}"
              f"\titers={point['iters']}\twindow={window_s:.1f}s\tspread={spread:.0%}")
    print(f"{len(found)} uncovered short pass(es)", file=sys.stderr)
    return 1 if found else 0


def cmd_index(args):
    """Scan every results/<run>/ snapshot into results/INDEX.md."""
    results_dir = Path(args.results_dir or results_lookup.recording_root())
    runs = load_runs(results_dir)
    text = render_index(runs, known_unverified.load(known_unverified.committed_path()))
    (results_dir / "INDEX.md").write_text(text)
    print(f"wrote {results_dir / 'INDEX.md'} ({len(runs)} run(s))")
    print(text)


def cmd_compare(args):
    rows_a = [row for run_dir in args.baseline for row in _load_rows(run_dir)]
    rows_b = [row for run_dir in args.candidate for row in _load_rows(run_dir)]
    cells = compare_cells(rows_a, rows_b, receipts.load_policy(args.manifest))
    print(render_compare(args.baseline, args.candidate, cells))
    return compare_exit_code(cells)


def committed_sets(results_dir):
    """The committed run directories grouped into sets, oldest first: one set is the repeats of one run id
    (`<run-id>-r1` ... `<run-id>-rN`), or the single directory of a run with one repeat. The diagnostics
    directory holds no `results.jsonl` of its own and is never a set."""
    sets = {}
    for run_dir in result_dirs(results_dir):
        if run_dir.is_dir() and (run_dir / "results.jsonl").is_file():
            sets.setdefault(_REPEAT_SUFFIX.sub("", run_dir.name), []).append(run_dir)
    return dict(sorted(sets.items()))


_REPEAT_SUFFIX = re.compile(r"-r\d+$")


def last_committed_set(results_dir):
    """The baseline of `bench compare-committed`: for every cell, the newest committed set that ran it.

    Returns (run directories, rows). A cell re-recorded later replaces the older set's rows, so a stale
    binary is never mixed into the band of a newer one.
    """
    sets = committed_sets(results_dir)
    rows_of = {name: [row for run_dir in dirs for row in _load_rows(run_dir)] for name, dirs in sets.items()}
    newest = {}
    for name, rows in rows_of.items():
        for row in rows:
            newest[cell_key(row)] = name
    chosen = [name for name in sets if name in set(newest.values())]
    rows = [row for name in chosen for row in rows_of[name] if newest[cell_key(row)] == name]
    return [d for name in chosen for d in sets[name]], rows


def committed_results_dir(args):
    """`--results-dir`, else the committed baseline of `results_root.py`; a baseline that is missing ends the command.
    Only the committed baseline carries the committed list of known-unverified cells: a directory named by
    `--results-dir` is judged on its own rows unless `--known-unverified` names a list."""
    if args.results_dir:
        return Path(args.results_dir)
    try:
        return results_lookup.committed_root()
    except results_lookup.ResultsRootMissing as error:
        sys.exit(f"bench {args.cmd}: {error}")


def cmd_compare_committed(args):
    results_dir = committed_results_dir(args)
    baseline_dirs, baseline_rows = last_committed_set(results_dir)
    if not baseline_rows:
        sys.exit(f"bench compare-committed: no committed run under {results_dir}")
    candidate_dirs = [Path(d) for d in args.candidate] or baseline_dirs
    candidate_rows = [row for run_dir in candidate_dirs for row in _load_rows(run_dir)]
    policy = receipts.load_policy(args.manifest)
    cells = compare_cells(baseline_rows, candidate_rows, policy)
    cells = _without_error_only_cells(cells, baseline_rows + candidate_rows)
    if not args.candidate:
        # Only the committed set judged against itself is a statement about the set; a candidate's band is
        # also the candidate's, so the exceptions say nothing about it.
        cells = known_unverified.apply(
            cells, known_unverified.load(args.known_unverified or (None if args.results_dir else known_unverified.committed_path())),
            lambda key: _compare_cell(key, None, None, policy))
    print(render_compare(baseline_dirs, candidate_dirs, cells))
    code = compare_exit_code(cells)
    env_errors = committed_set_env_errors(results_dir)
    for error in env_errors:
        print(f"unattributable: {error}", file=sys.stderr)
    return code or (2 if env_errors else 0)


def committed_set_env_errors(results_dir):
    """Why a committed run directory is not tied to the image that ran it: each `env.json` is held to
    `committed_env_errors`, apart from the sets the allow-list names."""
    known_null = known_null_image_digest_sets()
    errors = []
    for name, dirs in committed_sets(results_dir).items():
        for run_dir in dirs:
            env_path = run_dir / "env.json"
            env = json.loads(env_path.read_text()) if env_path.exists() else {}
            errors += committed_env_errors(env, run_dir.name, name in known_null)
    return errors


def _without_error_only_cells(cells, rows):
    """The cells minus those whose every committed row is an error: such a cell has no throughput to judge (owner
    decision 2026-10-24). That a required cell was never measured is the grid check's job (`grid.py check`), not this
    comparator's: a required cell with no verified data fails there."""
    by_cell = _rows_by_cell(rows)
    return [cell for cell in cells if any(r.get("status") == "ok" for r in by_cell[cell["key"]])]


def host_identity(env):
    """The hardware a run's `env.json` states beyond the accelerator: the host CPU model and the GPU driver
    (both part of a cell's identity), and the host kernel (shown, not part of the identity).

    A field the capture did not record is None: unknown, which is its own identity and never a wildcard.
    """
    return {"host_cpu": env.get("cpu") or None, "gpu_driver": env.get("gpu_driver") or None,
            "host_kernel": env.get("host_kernel") or None}


def _load_rows(run_dir):
    """The rows of one run directory, each stamped with the host identity of that directory's `env.json`.

    The stamp is per run directory, so repeats recorded on different hosts keep their own identity.
    """
    run_dir = Path(run_dir)
    env_path = run_dir / "env.json"
    host = host_identity(json.loads(env_path.read_text()) if env_path.exists() else {})
    lines = (run_dir / "results.jsonl").read_text().splitlines()
    return [{**host, **json.loads(l)} for l in lines if l.strip()]


# --------------------------------------------------------------------------------------------------
# Compare: cells, the noise band and the exit code (pure stdlib)
# --------------------------------------------------------------------------------------------------
# Repeats of one cell (one runner invocation each, across as many run directories) that make a band.
NOISE_REPEATS = receipts.POLICY["min_trials"]


def cell_key(row):
    """What makes two rows the same cell: the same model and scenario on the same engine, backend and hardware.

    The hardware is the accelerator, the host CPU model and the GPU driver: time metrics that include host-side
    launch work differ between hosts of one GPU, so repeats from two hosts are never one band. A backend, device,
    host CPU or driver the row does not record is part of the key as None (unknown), never a wildcard, so a row
    of unknown hardware is never pooled with one of known hardware. A serve row states the concurrency it ran at,
    and each concurrency is its own cell (None for every other scenario).
    """
    return (row["model"], row["scenario"], row["framework"], row.get("backend"), row.get("device"),
            row.get("host_cpu"), row.get("gpu_driver"), row.get("concurrency"))


def _is_finite(value):
    return receipts.is_finite(value)


def compare_cells(rows_a, rows_b, policy):
    """Compare a baseline against a candidate, one verdict per cell.

    Every verdict comes from `performance_receipt`, the one comparator: the headline (smallest context) and,
    for a decode-curve cell, TPOT and TTFT at every context length the baseline measured. The cell's verdict
    is the most serious of them, so a good headline never hides a slower long-context token, a context the
    candidate did not run, or a failed repeat. A cell whose rows state different workloads (precision,
    prompt length, output length) is incomparable. Runs that mix binaries have no honest band.
    """
    cells_a, cells_b = _rows_by_cell(rows_a), _rows_by_cell(rows_b)

    def order(key):
        return tuple("" if part is None else part for part in key)

    return [
        _compare_cell(key, cells_a.get(key), cells_b.get(key), policy)
        for key in sorted(set(cells_a) | set(cells_b), key=order)
    ]


def _rows_by_cell(rows):
    cells = {}
    for row in rows:
        cells.setdefault(cell_key(row), []).append(row)
    return cells


def _distinct(rows, field):
    return sorted({row[field] for row in rows if row.get(field)})


def _compare_cell(key, rows_a, rows_b, policy):
    cell = {"key": key, "verdict": None, "note": "", "n_a": 0, "n_b": 0,
            "median_a": None, "range_a": None, "median_b": None, "range_b": None,
            "vram_a": None, "vram_b": None, "builds_a": [], "builds_b": [], "entries": [],
            "band": None, "band_pair": None, "failed_repeats": 0}
    ok_a = [r for r in rows_a or [] if r.get("status") == "ok"]
    ok_b = [r for r in rows_b or [] if r.get("status") == "ok"]
    cell.update(n_a=len(ok_a), n_b=len(ok_b),
                builds_a=_distinct(ok_a, "build_sha"), builds_b=_distinct(ok_b, "build_sha"))

    def settle(verdict, note=""):
        cell.update(verdict=verdict, note=note)
        return cell

    if rows_b is None:
        return settle(receipts.NOT_RUN, "cell is not in the candidate")
    if rows_a is None:
        return settle(receipts.NEW, "cell is not in the baseline")
    bad = [side for side, ok in (("baseline", ok_a), ("candidate", ok_b))
           if not all(_is_finite(r.get(receipts.headline_metric(r, policy))) for r in ok)]
    if bad:
        what = "output tok/s" if key[7] is not None else "decode tok/s"
        return settle(receipts.INVALID, f"non-finite {what} in the {' and '.join(bad)}")
    if not ok_a:
        return settle(receipts.NO_BASELINE, "the baseline has no successful run of this cell")
    if not ok_b:
        reasons = [r.get("reason", "") for r in rows_b if r.get("status") != "ok"]
        return settle(receipts.CANDIDATE_FAILED, (reasons[0] if reasons else "no successful run")[:80])

    cell.update(vram_a=_median_of(ok_a, "peak_vram_bytes"), vram_b=_median_of(ok_b, "peak_vram_bytes"))
    for side, ok in (("baseline", ok_a), ("candidate", ok_b)):
        cold = [(n, faults) for n, r in enumerate(ok, 1) if (faults := page_cache.unexpected_faults(r)) is not None]
        if cold:
            repeats = ", ".join(f"repeat {n} took {faults} major faults" for n, faults in cold)
            return settle(receipts.UNVERIFIED, f"the {side} was not on a warm page cache: {repeats}")
        if len({r.get("binary_sha256") for r in ok}) > 1:
            return settle(receipts.UNVERIFIED, f"the {side} runs mix binaries")
        contended = [(n, host_load.describe_contention(r)) for n, r in enumerate(ok, 1) if host_load.contenders(r)]
        if contended:
            repeats = "; ".join(f"repeat {n} by {who}" for n, who in contended)
            return settle(receipts.UNVERIFIED, f"the {side} was contended: {repeats}")
        throttled = thermal.asymmetric_throttled_repeats(ok)
        if throttled:
            repeats = "; ".join(f"repeat {n} reached the throttle point of the {' and '.join(roles)}" for n, roles in throttled)
            return settle(receipts.UNVERIFIED, f"the {side} was throttled: {repeats}")
        identities = [receipts.row_identity(r) for r in ok]
        mixed = [f for f in receipts.row_identity_fields(key[2], key[7] is not None) if len({repr(i[f]) for i in identities}) > 1]
        if mixed:
            return settle(receipts.UNVERIFIED, f"the {side} runs differ in {', '.join(mixed)}")

    uniform_a, uniform_b = thermal.uniformly_throttled(ok_a), thermal.uniformly_throttled(ok_b)
    if uniform_a != uniform_b:
        throttled_side, other_side, throttled_ok = (
            ("baseline", "candidate", ok_a) if uniform_a else ("candidate", "baseline", ok_b)
        )
        throttled = thermal.throttled_repeats(throttled_ok)
        repeats = "; ".join(f"repeat {n} reached the throttle point of the {' and '.join(roles)}" for n, roles in throttled)
        return settle(receipts.UNVERIFIED, f"the {throttled_side} was throttled while the {other_side} was not: {repeats}")

    baseline, candidate = receipts.rows_receipt(rows_a, policy), receipts.rows_receipt(rows_b, policy)
    report = receipts.compare_receipts(
        baseline, candidate, receipts.rows_spec(baseline, policy), policy, fields=receipts.row_identity_fields(key[2], key[7] is not None)
    )
    if report["verdict"] == receipts.INCOMPARABLE:
        fields = ", ".join(f"{field} ({why})" for field, why in report["identity_mismatches"])
        return settle(receipts.INCOMPARABLE, f"the rows state different workloads: {fields}")
    cell["entries"] = report["entries"]
    headline = next(e for e in report["entries"] if e["cell"] == receipts.HEADLINE_CELL)
    cell.update({field: headline[field] for field in ("median_a", "range_a", "median_b", "range_b")})
    if report["verdict"] in (receipts.WITHIN_NOISE, receipts.IMPROVEMENT):
        return settle(report["verdict"])
    worst = next(e for e in report["entries"] if e["verdict"] == report["verdict"])
    if report["verdict"] == receipts.UNVERIFIED:
        _record_band(cell, [e for e in report["entries"] if e["verdict"] == receipts.UNVERIFIED])
    elif report["verdict"] == receipts.REPEAT_FAILED:
        # The spread of the repeats that did run is what a listing states, beside how many failed.
        spread = _compare_cell(key, ok_a, ok_a, policy)
        cell.update(band=spread["band"], band_pair=spread["band_pair"], failed_repeats=len(rows_a) - len(ok_a))
    detail = f": {worst['note']}" if worst["note"] else ""
    return settle(report["verdict"], f"{worst['cell']} {worst['metric']}{detail}")


def _record_band(cell, unverified):
    """The spread an unverified cell is unverified for: the widest relative band over its unverified pairs.

    Only a cell whose every unverified pair is a measured spread has one (too few repeats or identical runs
    size no band); only such a cell can be listed as a known-unverified exception.
    """
    if any(e["relative_band"] is None for e in unverified):
        return
    widest = max(unverified, key=lambda e: e["relative_band"])
    cell.update(band=widest["relative_band"], band_pair=f"{widest['cell']} {widest['metric']}")


def _median_of(rows, field):
    values = [r[field] for r in rows if _is_finite(r.get(field))]
    return statistics.median(values) if values else None


def compare_exit_code(cells):
    """1 when a cell regressed, failed or is invalid; 2 when nothing failed but a cell (or the whole compare)
    could not be verified, was not run or had no baseline; 0 when at least one cell was compared and every
    cell the baseline measured was compared without a regression."""
    verdicts = [cell["verdict"] for cell in cells if cell["verdict"] != receipts.NEW]
    if any(v in receipts.FAILING_VERDICTS for v in verdicts):
        return 1
    if not verdicts or any(v not in receipts.COMPARED_VERDICTS | {receipts.KNOWN_UNVERIFIED} for v in verdicts):
        return 2
    return 0


# --------------------------------------------------------------------------------------------------
# Rendering (pure stdlib)
# --------------------------------------------------------------------------------------------------
def _gib(b):
    return f"{b / 2**30:.2f}" if isinstance(b, (int, float)) and b else "-"


def _num(x, fmt="{:.1f}"):
    return fmt.format(x) if isinstance(x, (int, float)) else "-"


def _memory_gib(row, kind):
    """A row's `kind` ("vram" or "rss") memory in GiB at inference, the peak after the load and the warmup (memory_phases.py),
    with the load peak in parentheses; "incl. load" marks a row whose series shows no boundary, so its lifetime peak is shown."""
    phases = memory_phases.row_phases(row, memory_phases.warmup_iters(BENCH_ROOT / "manifest.toml"))
    if phases is None:
        return f"{_gib(row.get(f'peak_{kind}_bytes'))} incl. load"
    return f"{_gib(phases['inference'][f'{kind}_bytes'])} (load {_gib(phases['load'][f'{kind}_bytes'])})"


def render_curve(grp):
    """The decode-degradation tables: decode tok/s and TPOT-p50 vs context length (ISL), per engine."""
    curved = [r for r in grp if r.get("status") == "ok" and r.get("curve")]
    if not curved:
        return []
    isls = sorted({p["isl"] for r in curved for p in r["curve"]})

    def cell(r, isl, field, sub="p50"):
        for p in r["curve"]:
            if p["isl"] == isl:
                v = p.get(field)
                return _num(v.get(sub) if isinstance(v, dict) else v)
        return "-"

    head = "| framework | " + " | ".join(f"ISL {i}" for i in isls) + " |"
    sep = "|---|" + "---|" * len(isls)
    lines = ["", "**Decode degradation - steady decode tok/s vs context length (ISL), higher is better:**",
             "", head, sep]
    for r in sorted(curved, key=lambda x: x["framework"]):
        lines.append("| " + _framework_label(r) + " | "
                     + " | ".join(cell(r, i, "decode_tok_s") for i in isls) + " |")
    lines += ["", "**TPOT p50 ms (per-token decode cost, prefill excluded) vs ISL, lower is better:**",
              "", head, sep]
    for r in sorted(curved, key=lambda x: x["framework"]):
        lines.append("| " + _framework_label(r) + " | "
                     + " | ".join(cell(r, i, "tpot_ms", "p50") for i in isls) + " |")
    lines.append("")
    return lines


def render_serve(model, scenario, concurrency, grp):
    """One serve cell's table: the engines at one concurrency, by aggregate output tokens per second and the median
    time to first token and per output token of their requests."""
    lines = [f"## {model} - {scenario} at concurrency {concurrency}", "",
             "| framework | precision | status | output tok/s | TTFT p50 ms | TPOT p50 ms | notes |",
             "|---|---|---|---|---|---|---|"]
    for r in sorted(grp, key=lambda x: x["framework"]):
        if r["status"] == "ok":
            lines.append(f"| {_framework_label(r)} | {r['precision']} | ok | {_num(r.get('output_tok_s'))} | "
                         f"{_num(r.get('ttft_ms'))} | {_num(r.get('tpot_ms'))} | {'; '.join(r.get('caveats', []))} |")
        else:
            lines.append(f"| {_framework_label(r)} | {r.get('precision', '-')} | {r['status']} | - | - | - | {r.get('reason', '')[:80]} |")
    return lines + [""]


def render_report(env, rows):
    lines = ["# poot benchmark report", ""]
    if env:
        lines += [
            f"- GPU: {env.get('gpu_name','?')} (driver {env.get('gpu_driver','?')}, "
            f"{env.get('gpu_memory_total','?')})",
            f"- captured: {env.get('captured_at_utc','?')}",
            "",
        ]
    builds = sorted({r["build_sha"] for r in rows if r.get("build_sha")})
    if builds:
        lines += [f"- poot build: {', '.join(_short_sha(b) for b in builds)}", ""]
    # Group by (model, scenario); one table per group, frameworks as rows.
    groups = {}
    for r in rows:
        groups.setdefault((r["model"], r["scenario"], r.get("concurrency") or 0), []).append(r)

    for (model, scenario, concurrency), grp in sorted(groups.items()):
        if concurrency:
            lines += render_serve(model, scenario, concurrency, grp)
            continue
        lines += [f"## {model} - {scenario}", "",
                  "| framework | precision | status | TTFT ms | TPOT ms | decode tok/s | "
                  "GPU GiB at inference | host GiB at inference | peak power W | energy Wh | notes |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in sorted(grp, key=lambda x: x["framework"]):
            if r["status"] == "ok":
                notes = "; ".join(r.get("caveats", [])) or ""
                lines.append(
                    f"| {_framework_label(r)} | {r['precision']} | ok | {_num(r.get('ttft_ms'))} | "
                    f"{_num(r.get('tpot_ms'))} | {_num(r.get('decode_tok_s'))} | "
                    f"{_memory_gib(r, 'vram')} | {_memory_gib(r, 'rss')} | "
                    f"{_num(r.get('peak_power_w'))} | {_num(r.get('energy_wh'), '{:.3f}')} | {notes} |")
            else:
                lines.append(
                    f"| {_framework_label(r)} | {r.get('precision','-')} | {r['status']} | - | - | - | "
                    f"- | - | - | - | {r.get('reason','')[:80]} |")
        lines.append("")
        lines += render_curve(grp)
    # Footer.
    lines += ["---", "",
              "_Memory numbers come from one external sampler (total device VRAM, process-tree RSS) under "
              "the one-engine-per-GPU assumption. Memory is the peak at inference, after the model is loaded and the warmup "
              "request has run, cut at the runner's load and warmup marks (or inferred from the 1 Hz trace when a runner prints none); "
              "the load peak is in parentheses, and \"incl. load\" "
              "marks a run whose trace shows no load boundary (its lifetime peak). Peak power W and energy Wh come from the same sampler "
              "(NVML board power draw, or amdgpu hwmon power on AMD, integrated over wall-clock time); omitted when the device exposes none. "
              "Timing comes from each runner. Cells with a precision or "
              "format mismatch vs the matched target carry a note; vLLM VRAM reflects its KV-pool "
              "reservation unless run at a low gpu_memory_utilization. See benchmarks/README.md._"]
    return "\n".join(lines)


def _short_sha(sha):
    """First 8 characters of a build sha, keeping a `-dirty` mark; `-` when there is none."""
    if not sha:
        return "-"
    return sha[:8] + ("-dirty" if sha.endswith("-dirty") else "")


def _framework_label(row):
    return f"{row['framework']} ({row['backend']})" if row.get("backend") else row["framework"]


def _band(median, spread):
    return "-" if median is None else f"{median:.1f} +/- {spread:.1f}"


def render_compare(baseline_dirs, candidate_dirs, cells):
    lines = ["# benchmark diff", "",
             *(f"- baseline: `{d}`" for d in baseline_dirs),
             *(f"- candidate: `{d}`" for d in candidate_dirs), "",
             f"A cell is (model, scenario, framework, backend, device, host CPU, GPU driver) and needs "
             f"{NOISE_REPEATS} runs per side; hardware a run did not record is shown as `-` and is never pooled with "
             "hardware it did. tok/s is the median +/- the range (max - min) over those runs. Every required pair (the "
             "headline and each curve point's TPOT and TTFT) is judged against a band of twice the larger "
             "robust noise (2.33 interquartile-range sigmas at the minimum repeats, narrowing as 1 / sqrt(n)), "
             "within the manifest's uncertainty limits; the verdict is the most serious pair.", "",
             "| model | scenario | framework | backend | device | host CPU | driver | runs A/B | tok/s A | tok/s B | delta % | "
             "verdict | build A | build B | VRAM A GiB | VRAM B GiB |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for cell in cells:
        model, scenario, framework, backend, device, host_cpu, driver, concurrency = cell["key"]
        if concurrency is not None:
            scenario = f"{scenario} x{concurrency}"
        delta = (
            f"{100.0 * (cell['median_b'] - cell['median_a']) / cell['median_a']:+.1f}"
            if cell["median_a"] and cell["median_b"] is not None else "-"
        )
        verdict = cell["verdict"] + (f" ({cell['note']})" if cell["note"] else "")
        lines.append(
            f"| {model} | {scenario} | {framework} | {backend or '-'} | {device or '-'} | "
            f"{host_cpu or '-'} | {driver or '-'} | "
            f"{cell['n_a']}/{cell['n_b']} | {_band(cell['median_a'], cell['range_a'])} | "
            f"{_band(cell['median_b'], cell['range_b'])} | {delta} | {verdict} | "
            f"{', '.join(_short_sha(b) for b in cell['builds_a']) or '-'} | "
            f"{', '.join(_short_sha(b) for b in cell['builds_b']) or '-'} | "
            f"{_gib(cell['vram_a'])} | {_gib(cell['vram_b'])} |")
    return "\n".join(lines)


# --------------------------------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(description="poot cross-framework inference benchmark suite")
    p.add_argument("--manifest", default=str(BENCH_ROOT / "manifest.toml"))
    p.add_argument("--runners", default=str(BENCH_ROOT / "runners.toml"))
    sub = p.add_subparsers(dest="cmd", required=True)

    m = sub.add_parser("matrix", help="enumerate the model x framework x scenario cells")
    m.add_argument("--model")
    m.add_argument("--framework", choices=FRAMEWORKS)
    m.set_defaults(func=cmd_matrix)

    pc = sub.add_parser("plan-cells", help="list missing or unverified (gpu_class x model x scenario x framework) cells")
    pc.add_argument("--results-dir", help="results directory to check (empty or absent means every required cell is missing)")
    pc.add_argument("--repeats", type=int, metavar="N", help=f"verified repeats required per cell (default: manifest min_trials = {NOISE_REPEATS})")
    pc.add_argument("--scenario", help="filter to one scenario id")
    pc.add_argument("--model", help="filter to comma-separated model id(s)")
    pc.add_argument("--gpu-class", help="filter to one [[gpu_class]] id")
    pc.add_argument("--json", action="store_true", help="emit machine-readable JSON for `poot-orchestrator plan`")
    pc.set_defaults(func=cmd_plan_cells)

    r = sub.add_parser("run", help="run the matrix and write a result snapshot")
    r.add_argument("--model")
    r.add_argument("--framework", choices=FRAMEWORKS)
    r.add_argument("--scenario")
    r.add_argument("--models-dir")
    r.add_argument("--results-dir")
    r.add_argument("--run-id")
    r.add_argument("--repeats", type=int, default=1, metavar="N",
                   help="run the whole matrix N times, one run directory per repeat (`<run-id>-r1` ...); "
                        f"`compare` needs {NOISE_REPEATS} repeats of a side")
    r.add_argument("--skip-repeats", metavar="N,N",
                   help="repeat numbers not to run (their sets exist from an earlier pod); the others keep their "
                        "`<run-id>-rN` names so all repeats stay one set")
    r.add_argument("--diagnostic", action="store_true",
                   help="run the poot runner with device timing (--profile) and store the run under "
                        "results/diagnostics/: where the time goes, never throughput evidence")
    r.add_argument("--skip-unsupported", action="store_true",
                   help="omit unsupported cells instead of recording them")
    r.add_argument("--quiet-wait-s", type=float, default=60.0,
                   help="how long a cell may wait for a quiet host before it is an error row (the box should be "
                        "quiet before the locks are taken: `bench quiet`)")
    r.add_argument("--thermal-timeout-s", type=float, default=thermal.DEFAULT_TIMEOUT_S,
                   help="how long an attempt may wait for the GPU and CPU to cool to their start limits before it is a "
                        f"`{thermal.NEVER_COOLED}` error row (the wait holds no lock)")
    r.add_argument("--hold-locks", action="store_true",
                   help=f"take {' and '.join(device_locks.ORDER)} for each attempt, after the waits; do not wrap this "
                        "command in `flock`, which would hold them through the waits")
    r.add_argument("--sample-interval-ms", type=float, default=50.0)
    r.add_argument("--gen-tokens", type=int, help="override the scenario gen-tokens (quick smoke runs)")
    r.add_argument("--warmup", type=int, help="override the suite warmup iters")
    r.add_argument("--iters", type=int, help="override the suite timed iters")
    r.set_defaults(func=cmd_run)

    q = sub.add_parser("quiet", help="wait for a quiet host (exit 0), or give up (exit 1): the gate every cell runs behind")
    q.add_argument("--wait-s", type=float, default=0.0)
    q.set_defaults(func=cmd_quiet)

    rp = sub.add_parser("report", help="render a run directory to a table")
    rp.add_argument("run_dir")
    rp.set_defaults(func=cmd_report)

    c = sub.add_parser("compare", help="diff a baseline against a candidate (exit 1: regression, 2: unverified)")
    c.add_argument("--baseline", nargs="+", required=True, metavar="RUN_DIR",
                   help=f"run directories of the baseline: repeats of one matrix, at least {NOISE_REPEATS}")
    c.add_argument("--candidate", nargs="+", required=True, metavar="RUN_DIR",
                   help=f"run directories of the candidate: repeats of one matrix, at least {NOISE_REPEATS}")
    c.set_defaults(func=cmd_compare)

    cc = sub.add_parser("compare-committed",
                        help="compare candidate runs (default: the committed set itself) against the last "
                             "committed set of each cell (exit 1: regression, 2: unverified)")
    cc.add_argument("--results-dir")
    cc.add_argument("--candidate", nargs="*", default=[], metavar="RUN_DIR",
                    help=f"run directories of the candidate: repeats of one matrix, at least {NOISE_REPEATS}")
    cc.add_argument("--known-unverified",
                    help="the reviewed list of committed cells that stay unverified (default: known-unverified.toml next to the results directory)")
    cc.set_defaults(func=cmd_compare_committed)

    sp = sub.add_parser("short-passes", help="list the short prefill passes whose timed iterations are not evidence (exit 1: some)")
    sp.add_argument("--results-dir")
    sp.set_defaults(func=cmd_short_passes)

    ix = sub.add_parser("index", help="regenerate results/INDEX.md from all snapshots (progress view)")
    ix.add_argument("--results-dir")
    ix.set_defaults(func=cmd_index)

    args = p.parse_args()
    sys.exit(args.func(args) or 0)


if __name__ == "__main__":
    main()
