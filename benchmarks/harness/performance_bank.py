"""The performance bank: case definitions, their identities and the receipts claimed for them.

`performance-bank/cases.json` defines every case (shape, storage, numerics, token fixture, cache condition,
schedules) once, for both the Python validator and the Rust backend runners. `receipts.json`, in the bank's
measured-output directory (`results_root.committed_bank_root`, not part of this repository), lists, per case and backend, what is claimed: a verified baseline receipt, or the case as missing or refused
with its reason. `validate_bank` rebuilds every identity from the case definitions and refuses a claim the
receipt files do not back; it never decides a speed verdict (that is `performance_receipt`).

Hardware receipts live under `receipts/<backend>/` of that directory, apart from the model-free fixtures in
`harness/tests`: a receipt is a measurement, a fixture is a deterministic synthetic sample. A function given one
`root` treats it as a self-contained bank (definitions and measured output together); without one, the definitions
come from the checkout and the measured output from the results setting.
"""

import hashlib
import json
import os
import re
import shlex
import statistics
import subprocess
import tomllib
from pathlib import Path

try:
    from . import performance_receipt as receipts
    from . import results_root
except ImportError:  # direct execution from harness/
    import performance_receipt as receipts
    import results_root

BANK_ROOT = Path(__file__).resolve().parents[1] / "performance-bank"
REPO_ROOT = Path(__file__).resolve().parents[2]

BACKENDS = ("wgpu", "rocm", "ptx")
BACKEND_PACKAGES = {"wgpu": "poot-wgpu-device", "rocm": "poot-rocm-device", "ptx": "poot-ptx-device"}
# Packages renamed after receipts were recorded (POOT-758). A receipt's `command` is the historical record of
# how it was measured and is never rewritten, so the claimed command is compared after mapping a recorded
# package name to the package that exists now.
RENAMED_PACKAGES = {"poot-gpu": "poot-wgpu-device", "poot-rocm-gpu": "poot-rocm-device", "poot-ptx-gpu": "poot-ptx-device"}
RUNNABLE = "runnable"
PLANNED = "planned"
CASE_STATUSES = (RUNNABLE, PLANNED)
CLAIM_STATUSES = ("verified", "missing", "refused")

# What an independent reference is: computed without the engine under test. Internal parity (the engine
# against itself on another backend or path) is a different claim and does not back a speed receipt.
INDEPENDENT_REFERENCE = "independent-golden"
KERNEL_CELL = "kernel"
DEVICE_CELL = "device"
KERNEL_METRIC = "step_us"
DEVICE_METRIC = "device_us"
BASELINE_ROLE = "baseline"
NOISY_FILE_NAME = "known-noisy-baselines.toml"
NOISY_REQUIRED = ("case", "backend", "follow_up", "reason")
FOLLOW_UP = re.compile(r"POOT-\d+")

_SHA256_HEX = set("0123456789abcdef")


def committed_noisy_path():
    """The committed exception list for noisy verified baselines: `benchmarks/known-noisy-baselines.toml`."""
    return Path(__file__).resolve().parent.parent / NOISY_FILE_NAME


def load_noisy_baselines(path):
    """The explicitly listed noisy verified baselines as `{(case, backend): entry}`; absent file lists none."""
    if path is None or not Path(path).exists():
        return {}
    with open(path, "rb") as f:
        entries = tomllib.load(f).get("baseline", [])
    errors, found = [], {}
    for i, entry in enumerate(entries, 1):
        where = f"[[baseline]] #{i}"
        missing = [field for field in NOISY_REQUIRED if entry.get(field) in (None, "")]
        if missing:
            errors.append(f"{where} lacks {', '.join(missing)}")
            continue
        if not FOLLOW_UP.fullmatch(entry["follow_up"]):
            errors.append(f"{where} follow_up must be a card id like POOT-1234")
        has_spread = False
        for field in ("spread", "device_spread"):
            if field in entry:
                has_spread = True
                if not (isinstance(entry[field], (int, float)) and not isinstance(entry[field], bool) and entry[field] > 0):
                    errors.append(f"{where} {field} must be a positive number")
        if not has_spread:
            errors.append(f"{where} must state spread and/or device_spread")
        key = (entry["case"], entry["backend"])
        if key in found:
            errors.append(f"{where} lists {key} twice")
        found[key] = entry
    if errors:
        raise ValueError(f"{path}: " + "; ".join(errors))
    return found


def _sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def load_json(path):
    return json.loads(Path(path).read_text())


def fixture_id(bank, case):
    """What the work is: token fixture (recipe included), shape, storage, layout and numerics."""
    return _sha(
        receipts.canonical(
            {
                "token_fixture": bank["token_fixtures"][case["token_fixture"]],
                "producer": case["producer"],
                "shape": case["shape"],
                "storage": case["storage"],
                "layout": case["layout"],
                "numerics": case["numerics"],
            }
        )
    )


def schedule_id(case):
    """The parent/default and candidate schedules the case names."""
    return _sha(receipts.canonical(case["schedules"]))


def cache_id(bank, case):
    """The cache-conditioning recipe itself, not its name, so editing the recipe changes the identity."""
    return _sha(receipts.canonical(bank["cache_conditions"][case["cache"]]))


def case_identity(bank, case, hardware=None):
    """The workload identity a receipt of this case states. `hardware` fills the backend/device/driver group."""
    hardware = hardware or {}
    rows = case["shape"].get("m", 1)
    fixture = bank["token_fixtures"][case["token_fixture"]]
    return {
        "checkpoint_digest": "synthetic-no-checkpoint",
        "token_fixture": f"{case['token_fixture']}:{_sha(receipts.canonical(fixture))[:16]}",
        "precision": case["storage"],
        "layout": case["layout"],
        "dimensions": case["shape"],
        "prompt_tokens": rows,
        "live_context": case["shape"].get("live", case["shape"].get("cap", "n/a")),
        "max_context": case["shape"].get("cap", "n/a"),
        "requested_output": "n/a",
        "actual_output": "n/a",
        "sampler": "n/a",
        "template": "n/a",
        "cache_state": {"condition": case["cache"], "id": cache_id(bank, case)},
        "prepared_set": [case["id"]],
        "timing_policy": bank["timing_policy"],
        "backend": hardware.get("backend"),
        "device": hardware.get("device"),
        "driver": hardware.get("driver"),
    }


def case_identity_digest(bank, case):
    """The backend-independent identity: the hardware group is excluded so every backend shares one digest."""
    identity = case_identity(bank, case)
    hardware = receipts.IDENTITY_GROUPS["hardware"]
    return _sha(receipts.canonical({k: v for k, v in identity.items() if k not in hardware}))


def stamps(bank, case):
    """The identities a case carries, recomputed from its definition."""
    return {
        "fixture_id": fixture_id(bank, case),
        "schedule_id": schedule_id(case),
        "cache_id": cache_id(bank, case),
        "identity_digest": case_identity_digest(bank, case),
    }


def stamp_bank(root=None):
    """Rewrite `cases.json` with the identities its definitions give (run after editing a case on purpose)."""
    path = Path(root or BANK_ROOT) / "cases.json"
    bank = load_json(path)
    for case in bank["cases"]:
        case.update(stamps(bank, case))
    path.write_text(json.dumps(bank, indent=2) + "\n")


def bank_command(bank, case, backend):
    """The one command that produces this case's baseline receipt on `backend`."""
    return [
        "cargo",
        "run",
        "--release",
        "-p",
        BACKEND_PACKAGES[backend],
        "--example",
        "performance_bank",
        "--",
        "--bank",
        "benchmarks/performance-bank/cases.json",
        "--case",
        case["id"],
        "--out",
        f"benchmarks/performance-bank/receipts/{backend}/{case['id']}.json",
    ]


def current_command(recorded):
    """A recorded command with each renamed package replaced by the package that exists now."""
    return [RENAMED_PACKAGES.get(part, part) for part in recorded or []]


def bank_errors(bank):
    """Why the case definitions are not a sound bank: stale identities, dangling references, bad fields."""
    errors = []
    seen = set()
    for case in bank["cases"]:
        name = case.get("id", "<unnamed>")
        if name in seen:
            errors.append(f"{name}: duplicate case id")
        seen.add(name)
        if case.get("status") not in CASE_STATUSES:
            errors.append(f"{name}: status must be one of {CASE_STATUSES}")
        resolved = True
        for ref, table in (("token_fixture", "token_fixtures"), ("cache", "cache_conditions")):
            if case.get(ref) not in bank[table]:
                resolved = False
                errors.append(f"{name}: {ref} {case.get(ref)!r} is not defined in {table}")
        if bad := [b for b in case.get("backends", []) if b not in BACKENDS]:
            errors.append(f"{name}: unknown backends {bad}")
        if case.get("status") == PLANNED and not case.get("planned_reason"):
            errors.append(f"{name}: a planned case states why it is not runnable")
        if not resolved:
            continue
        for label, expected in stamps(bank, case).items():
            if case.get(label) != expected:
                errors.append(f"{name}: {label} is {case.get(label)!r} but the definition gives {expected!r}")
    return errors


def _is_sha256(value):
    return isinstance(value, str) and len(value) == 64 and set(value) <= _SHA256_HEX


def _is_git_sha(value):
    return isinstance(value, str) and len(value) == 40 and set(value) <= _SHA256_HEX


def observed_errors(bank, case, observed):
    """Why the workload a runner says it executed is not the case's: shape, storage, layout, cache rotation."""
    errors = []
    for field in ("shape", "storage", "layout"):
        if observed.get(field) != case[field]:
            errors.append(f"observed {field} {observed.get(field)!r} is not the case's {case[field]!r}")
    condition = bank["cache_conditions"][case["cache"]]
    copies, per_copy = observed.get("weight_copies"), observed.get("weight_bytes_per_copy")
    if not (isinstance(copies, int) and isinstance(per_copy, int) and copies >= 1 and per_copy > 0):
        errors.append("observed weight_copies and weight_bytes_per_copy must be positive integers")
    elif condition["kind"] == "weight-rotation" and copies * per_copy < condition["min_rotation_bytes"]:
        errors.append(
            f"{copies} weight copies of {per_copy} bytes rotate {copies * per_copy} bytes, "
            f"less than the {condition['min_rotation_bytes']} the cold-weights condition needs"
        )
    elif condition["kind"] == "single-copy" and copies != 1:
        errors.append(f"a single-copy condition measured {copies} weight copies")
    return errors


def receipt_errors(bank, case, backend, receipt):
    """Why `receipt` is not a verified same-parent baseline for (case, backend); empty when it is."""
    errors = []
    if receipt.get("case") != case["id"] or receipt.get("backend") != backend:
        errors.append(f"receipt is for {receipt.get('case')!r} on {receipt.get('backend')!r}")
    if receipt.get("role") != BASELINE_ROLE:
        errors.append(f"role must be {BASELINE_ROLE!r}; got {receipt.get('role')!r}")
    if not _is_git_sha(receipt.get("parent_revision")):
        errors.append("parent_revision must be the 40-digit git sha the baseline was built from")
    if not _is_sha256(receipt.get("binary_sha256")):
        errors.append("binary_sha256 must be the 64-digit digest of the measuring binary")
    if current_command(receipt.get("command")) != bank_command(bank, case, backend):
        errors.append("command is not the checked-in bank command for this case and backend")

    errors.extend(observed_errors(bank, case, receipt.get("observed", {})))
    identity = receipt.get("identity", {})
    hardware = {k: identity.get(k) for k in ("backend", "device", "driver")}
    expected = case_identity(bank, case, hardware)
    if mismatches := receipts.identity_mismatches(expected, identity):
        fields = ", ".join(field for field, _ in mismatches)
        errors.append(f"identity differs from the case definition in: {fields}")
    if receipt.get("identity_digest") != case["identity_digest"]:
        errors.append("identity_digest is not the case's checked-in identity digest")
    if identity.get("backend") != backend:
        errors.append(f"identity names backend {identity.get('backend')!r}, not {backend!r}")
    if receipt.get("schedule_id") != case["schedule_id"]:
        errors.append("schedule_id is not the case's checked-in schedule identity")
    if not receipt.get("plan_id"):
        errors.append("plan_id (the realized parent schedule) is required")

    reference = receipt.get("reference", {})
    if reference.get("provenance") != INDEPENDENT_REFERENCE:
        errors.append(
            f"reference provenance is {reference.get('provenance')!r}: only an {INDEPENDENT_REFERENCE!r} "
            "backs a speed receipt, internal parity does not"
        )
    if reference.get("agrees") is not True:
        errors.append("the measured output does not agree with its reference")

    repeats = receipt.get("cells", {}).get("kernel", {}).get("repeats", [])
    min_trials = receipts.POLICY["min_trials"]
    if len(repeats) < min_trials:
        errors.append(f"{len(repeats)} repeats recorded; the policy needs {min_trials}")
    for index, repeat in enumerate(repeats):
        value = repeat.get("metrics", {}).get(KERNEL_METRIC)
        if repeat.get("status") != "ok" or not (receipts.is_finite(value) and value > 0):
            errors.append(f"repeat {index} is not a finite successful {KERNEL_METRIC} sample: {repeat!r}")
    errors.extend(device_cell_errors(receipt, len(repeats)))
    return errors


def device_cell_errors(receipt, wall_repeats):
    """Why the receipt's optional `device` cell (the device-clock time of the same steps, beside the wall
    `kernel` cell) is malformed; empty when it is sound or absent. A device that reports no timestamps
    records no cell: an absent cell is not a zero."""
    cell = receipt.get("cells", {}).get("device")
    if cell is None:
        return []
    repeats = cell.get("repeats", [])
    errors = []
    if len(repeats) != wall_repeats:
        errors.append(f"the device cell has {len(repeats)} repeats beside {wall_repeats} wall repeats")
    for index, repeat in enumerate(repeats):
        value = repeat.get("metrics", {}).get(DEVICE_METRIC)
        if repeat.get("status") != "ok" or not (receipts.is_finite(value) and value > 0):
            errors.append(f"device repeat {index} is not a finite successful {DEVICE_METRIC} sample: {repeat!r}")
    return errors


def manifest_errors(bank, manifest, root=BANK_ROOT, noisy=None):
    """Why the claims in `receipts.json` are not backed by `root`'s receipt files; empty when they are."""
    errors = []
    noisy = noisy or {}
    claims = {}
    for entry in manifest["entries"]:
        key = (entry.get("case"), entry.get("backend"))
        if key in claims:
            errors.append(f"{key}: claimed twice")
        claims[key] = entry

    cases = {case["id"]: case for case in bank["cases"]}
    for key in claims:
        if key[0] not in cases:
            errors.append(f"{key}: names a case the bank does not define")
        elif key[1] not in cases[key[0]].get("backends", []):
            errors.append(f"{key}: the case does not claim this backend")

    verified_keys = set()
    for case in bank["cases"]:
        for backend in case.get("backends", []):
            key = (case["id"], backend)
            entry = claims.get(key)
            if entry is None:
                errors.append(f"{key}: required but neither verified nor declared missing or refused")
                continue
            status = entry.get("status")
            if status not in CLAIM_STATUSES:
                errors.append(f"{key}: status must be one of {CLAIM_STATUSES}; got {status!r}")
            elif status != "verified":
                if not entry.get("reason"):
                    errors.append(f"{key}: {status} needs the reason it is not covered")
                if entry.get("receipt"):
                    errors.append(f"{key}: {status} cannot name a receipt")
            elif case["status"] != RUNNABLE:
                errors.append(f"{key}: a {case['status']} case cannot be verified")
            else:
                verified_keys.add(key)
                errors.extend(f"{key}: {e}" for e in _verified_errors(bank, case, backend, entry, root, noisy))
    for key, item in sorted(noisy.items()):
        if key not in verified_keys:
            errors.append(
                f"{key}: listed in {NOISY_FILE_NAME} ({item['follow_up']}) but is not a verified baseline: delete the entry"
            )
    return errors


def spread_of(receipt, policy=receipts.POLICY):
    """`{"spread", "exceeds_max_uncertainty", "device_spread", "device_exceeds_max_uncertainty"}` of a receipt's
    repeats: (max - min) / median against each metric's tolerated uncertainty. `device_*` are `None` when the
    receipt has no `device` cell. A baseline noisier than the tolerance on wall or device time makes comparisons
    unverified until tightened or explicitly listed."""
    samples = [r["metrics"][KERNEL_METRIC] for r in receipt["cells"]["kernel"]["repeats"]]
    median = statistics.median(samples)
    spread = round((max(samples) - min(samples)) / median, 4)
    exceeds = 2 * spread > policy["metrics"][KERNEL_METRIC]["max_uncertainty"]
    device_cell = receipt["cells"].get(DEVICE_CELL)
    if device_cell is None:
        device_spread, device_exceeds = None, None
    else:
        dev_samples = [r["metrics"][DEVICE_METRIC] for r in device_cell["repeats"]]
        dev_median = statistics.median(dev_samples)
        device_spread = round((max(dev_samples) - min(dev_samples)) / dev_median, 4)
        device_exceeds = 2 * device_spread > policy["metrics"][DEVICE_METRIC]["max_uncertainty"]
    return {
        "spread": spread,
        "exceeds_max_uncertainty": exceeds,
        "device_spread": device_spread,
        "device_exceeds_max_uncertainty": device_exceeds,
    }


def work_flop(case):
    """The useful floating-point work of one step of `case`, from its definition, or `None` for a producer whose
    cost is not a FLOP count (the scans are bound by their serial recurrence). A multiply-add is two FLOP.
    Attention counts `Q K^T` and `P V` over the key pairs the mask leaves visible: `4 * d` per pair, so a causal
    prefill counts its causal half, as FlashAttention and llama.cpp report it."""
    shape, producer = case["shape"], case["producer"]
    if producer in ("dense_matmul", "dense_contraction"):
        return 2 * shape["m"] * shape["k"] * shape["n"]
    if producer in ("grouped_experts", "packed_grouped_experts"):
        # Every routed row contracts against its own expert once.
        return 2 * shape["tokens"] * shape.get("top_k", 1) * shape["k"] * shape["n"]
    if producer == "attention_decode":
        return shape["hq"] * 4 * shape["d"] * shape.get("live", shape["cap"])
    if producer == "attention_prefill":
        lq, cap = shape["lq"], shape["cap"]
        # Query row i sits at position cap - lq + i and sees keys 0..=that position.
        pairs = lq * (cap - lq) + lq * (lq + 1) // 2
        return shape["hq"] * 4 * shape["d"] * pairs
    return None


def throughput_of(case, receipt):
    """`tflop_per_s` of a receipt: the case's work over its median wall repeat, and `device_tflop_per_s`: the
    same work over the median device-clock repeat, which judges the kernel without the readback. Each is
    `None` when the case has no FLOP model, or (device) when the receipt has no device cell. Derived, like
    the spread, so the manifest states it and validation recomputes it."""
    flop = work_flop(case)
    device_cell = receipt["cells"].get("device")
    if flop is None:
        return {"tflop_per_s": None, "device_tflop_per_s": None}

    def tflops(cell, metric):
        median_us = statistics.median(r["metrics"][metric] for r in cell["repeats"])
        return round(flop / (median_us * 1e-6) / 1e12, 4)

    return {
        "tflop_per_s": tflops(receipt["cells"]["kernel"], KERNEL_METRIC),
        "device_tflop_per_s": tflops(device_cell, DEVICE_METRIC) if device_cell else None,
    }


def derived_of(case, receipt):
    """Every field a verified claim derives from its receipt."""
    return {**spread_of(receipt), **throughput_of(case, receipt)}


def _verified_errors(bank, case, backend, entry, root, noisy=None):
    path = Path(root) / entry.get("receipt", "")
    if not entry.get("receipt") or not path.is_file():
        return [f"verified but its receipt {entry.get('receipt')!r} is not a file under the bank"]
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != entry.get("receipt_sha256"):
        return ["receipt_sha256 does not match the receipt file"]
    if current_command(entry.get("command")) != bank_command(bank, case, backend):
        return ["the claimed command is not the checked-in bank command for this case and backend"]
    receipt = json.loads(data)
    errors = receipt_errors(bank, case, backend, receipt)
    if errors:
        return errors
    derived = derived_of(case, receipt)
    for field, value in derived.items():
        if field in ("device_spread", "device_exceeds_max_uncertainty") and value is not None and field not in entry:
            # Older committed receipts.json entries predate recording device_spread; the receipt's recomputed
            # device_exceeds_max_uncertainty is still strictly enforced below.
            continue
        if entry.get(field) != value:
            errors.append(f"{field} is {entry.get(field)!r} but the receipt's repeats give {value!r}")
    wall_noisy = derived["exceeds_max_uncertainty"]
    dev_noisy = bool(derived["device_exceeds_max_uncertainty"])
    listed = (noisy or {}).get((case["id"], backend))
    if wall_noisy or dev_noisy:
        if listed is None:
            parts = []
            if wall_noisy:
                parts.append(f"wall spread {derived['spread']} exceeds max_uncertainty")
            if dev_noisy:
                parts.append(f"device spread {derived['device_spread']} exceeds max_uncertainty")
            errors.append(
                f"verified baseline exceeds max_uncertainty ({', '.join(parts)}) and is not listed in {NOISY_FILE_NAME}"
            )
        else:
            mismatches = []
            if wall_noisy and listed.get("spread") != derived["spread"]:
                mismatches.append(f"spread {listed.get('spread')!r} != {derived['spread']!r}")
            if not wall_noisy and "spread" in listed:
                mismatches.append(f"wall spread no longer exceeds max_uncertainty (listed {listed['spread']!r})")
            if dev_noisy and listed.get("device_spread") != derived["device_spread"]:
                mismatches.append(f"device_spread {listed.get('device_spread')!r} != {derived['device_spread']!r}")
            if not dev_noisy and "device_spread" in listed:
                mismatches.append(f"device spread no longer exceeds max_uncertainty (listed {listed['device_spread']!r})")
            if mismatches:
                errors.append(
                    f"listed in {NOISY_FILE_NAME} ({listed['follow_up']}) but measurement changed "
                    f"({'; '.join(mismatches)}): re-review or delete the entry"
                )
    elif listed is not None:
        errors.append(
            f"listed in {NOISY_FILE_NAME} ({listed['follow_up']}) but no longer exceeds max_uncertainty: delete the entry"
        )
    return errors


def _git(*args, repo=REPO_ROOT):
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()


def _sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def device_identity():
    """`(device, driver)` of the machine, from the harness's own environment capture."""
    try:
        from . import bench
    except ImportError:
        import bench
    env = bench.capture_env(BANK_ROOT)
    return env["gpu_name"], env["gpu_driver"] or f"host kernel {env['host_kernel']}"


def record(case_id, backend, *, wrap=(), root=None, repo=REPO_ROOT, device=None, run=subprocess.run):
    """Measure `case_id` on `backend` with the checked-in command and register the receipt as verified.

    The tree must be clean: the receipt names the commit the measuring binary was built from. The runner
    reports what it executed; this completes the receipt from the case definition and refuses it when the
    two disagree or any validation fails, so a receipt that is written is one `validate_bank` accepts.
    """
    cases_root, root = _roots(root, results_root.recording_bank_root)
    bank = load_json(cases_root / "cases.json")
    case = next((c for c in bank["cases"] if c["id"] == case_id), None)
    if case is None or backend not in case.get("backends", []):
        raise SystemExit(f"{case_id} on {backend} is not a bank case")
    if _git("status", "--porcelain", repo=repo):
        raise SystemExit("the tree has uncommitted source changes: a receipt names the commit it was built from")
    name, driver = device or device_identity()
    if not (name and driver):
        raise SystemExit("this host reports no device or driver to name in the receipt")

    command = bank_command(bank, case, backend)
    path = root / "receipts" / backend / f"{case_id}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    measured = [*command[:-1], str(path)]  # the claimed command names the bank-relative path; the run writes under `root`
    env = {**os.environ, "POOT_BANK_DEVICE": name, "POOT_BANK_DRIVER": driver}
    run([*wrap, *measured], cwd=repo, env=env, check=True)

    receipt = json.loads(path.read_text())
    hardware = receipt.pop("hardware")
    binary = Path(receipt.pop("binary"))
    identity = case_identity(bank, case, hardware)
    receipt.update(
        command=command,
        parent_revision=_git("rev-parse", "HEAD", repo=repo),
        binary_sha256=_sha256_file(binary),
        identity=identity,
        identity_digest=case["identity_digest"],
        schedule_id=case["schedule_id"],
    )
    if errors := receipt_errors(bank, case, backend, receipt):
        raise SystemExit("the measured receipt is not a verified baseline:\n  " + "\n  ".join(errors))
    path.write_text(json.dumps(receipt, indent=2) + "\n")

    manifest_path = root / "receipts.json"
    manifest = load_json(manifest_path) if manifest_path.exists() else {"schema": 1, "entries": []}
    previous = next((e for e in manifest["entries"] if (e["case"], e["backend"]) == (case_id, backend)), {})
    manifest["entries"] = [e for e in manifest["entries"] if (e["case"], e["backend"]) != (case_id, backend)]
    manifest["entries"].append(
        {
            "case": case_id,
            "backend": backend,
            "status": "verified",
            "receipt": str(path.relative_to(root)),
            "receipt_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "command": command,
            **{k: v for k, v in derived_of(case, receipt).items() if v is not None},
            **({"note": previous["note"]} if "note" in previous else {}),
        }
    )
    manifest["entries"].sort(key=lambda e: (e["case"], e["backend"]))
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return path


def _roots(root, default):
    """`(definitions root, measured-output root)`: one self-contained `root`, else the checkout's definitions and
    the measured output `default()` resolves."""
    if root is not None:
        return Path(root), Path(root)
    return BANK_ROOT, default()


def _has_device_time(rec):
    cells = rec.get("cells") if isinstance(rec, dict) else None
    device = (cells or {}).get(DEVICE_CELL) if isinstance(cells, dict) else None
    if not isinstance(device, dict):
        return False
    repeats = device.get("repeats")
    if not isinstance(repeats, list) or not repeats:
        return False
    return any(
        isinstance(repeat, dict)
        and isinstance(repeat.get("metrics"), dict)
        and receipts.is_finite(repeat["metrics"].get(DEVICE_METRIC))
        for repeat in repeats
    )


def compare_kernel_receipts(baseline, candidate, policy=receipts.POLICY):
    """Compare two performance-bank kernel receipts on their device clock (`cells.device` / `device_us`).

    A bank kernel claim without device time fails the comparator (`INVALID`): host wall time (`cells.kernel` /
    `step_us`) includes submission, synchronization and readback overhead and cannot back a kernel claim.
    """
    mismatches = receipts.identity_mismatches(baseline.get("identity") or {}, candidate.get("identity") or {})
    if mismatches:
        return {
            "status": receipts.INCOMPLETE,
            "passed": False,
            "verdict": receipts.INCOMPARABLE,
            "identity_mismatches": mismatches,
            "entries": [],
        }
    missing = [
        side
        for side, rec in (("baseline", baseline), ("candidate", candidate))
        if not _has_device_time(rec)
    ]
    if missing:
        note = (
            f"bank kernel claim has no device time (missing cells.{DEVICE_CELL} on {' and '.join(missing)}); "
            "wall time cannot back a kernel claim"
        )
        return {
            "status": receipts.INCOMPLETE,
            "passed": False,
            "verdict": receipts.INVALID,
            "identity_mismatches": [],
            "entries": [{"cell": DEVICE_CELL, "metric": DEVICE_METRIC, "verdict": receipts.INVALID, "note": note}],
        }
    return receipts.compare_receipts(baseline, candidate, {"cells": {DEVICE_CELL: [DEVICE_METRIC]}}, policy)


def validate_bank(root=None, noisy_path=None):
    """Every error in the bank and its receipt claims, case definitions first. Without `root` the receipts are read
    from the committed bank of `results_root.py`, and fail loudly when it is missing."""
    cases_root, resolved_root = _roots(root, results_root.committed_bank_root)
    bank = load_json(cases_root / "cases.json")
    errors = bank_errors(bank)
    if errors:
        return errors
    if noisy_path is not None:
        noisy = load_noisy_baselines(noisy_path)
    elif root is None:
        noisy = load_noisy_baselines(committed_noisy_path())
    else:
        noisy = load_noisy_baselines(resolved_root / NOISY_FILE_NAME)
    return manifest_errors(bank, load_json(resolved_root / "receipts.json"), resolved_root, noisy)


def coverage(root=None):
    """`{status: [(case, backend)]}` over the claims, so a report separates verified from missing/refused."""
    _, root = _roots(root, results_root.committed_bank_root)
    manifest = load_json(root / "receipts.json")
    found = {status: [] for status in CLAIM_STATUSES}
    for entry in manifest["entries"]:
        found.setdefault(entry["status"], []).append((entry["case"], entry["backend"]))
    return found


def main(argv=None):
    import argparse

    parser = argparse.ArgumentParser(description="validate the performance bank and its receipt claims")
    parser.add_argument("--root", help="a self-contained bank directory; default: the checkout's cases and the results setting's receipts")
    parser.add_argument("--noisy", help=f"the noisy-baseline exception list; default: the checkout's {NOISY_FILE_NAME}")
    parser.add_argument("--stamp", action="store_true", help="rewrite the case identities after an intended edit")
    parser.add_argument("--record", nargs=2, metavar=("CASE", "BACKEND"), help="measure a case and register its receipt")
    parser.add_argument("--compare", nargs=2, metavar=("BASELINE", "CANDIDATE"), help="compare two bank kernel receipts on device_us")
    parser.add_argument("--wrap", default="", help="command prefix for --record, one string, e.g. 'poot-cargo nix develop -c'")
    args = parser.parse_args(argv)
    if args.compare:
        report = compare_kernel_receipts(load_json(args.compare[0]), load_json(args.compare[1]))
        print(json.dumps(report, indent=2))
        return 0 if report["passed"] else 1
    if args.stamp:
        stamp_bank(args.root)
    if args.record:
        record(*args.record, wrap=shlex.split(args.wrap), root=args.root)
    errors = validate_bank(args.root, args.noisy)
    for error in errors:
        print(f"error: {error}")
    for status, pairs in coverage(args.root).items():
        print(f"{status}: {len(pairs)}")
    return 1 if errors else 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except results_root.ResultsRootMissing as error:
        raise SystemExit(f"performance_bank.py: {error}")
