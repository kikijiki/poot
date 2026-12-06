#!/usr/bin/env python3
"""Fail when a test runs in no lane (card 1058), or a device lane runs a row its case lists do not classify
(card 1658).

`just test-lane-coverage` passes each device lane as `<lane>=<arguments>`: the nextest selection words the lane
recipe runs (`<lane>_lane` in the justfile). This gate has the shell expand them as it does for the recipe and asks
nextest to list what they select, so nextest itself decides which rows each lane runs; a listing needs the test
binaries and no device. It then

compares each lane's rows with scripts/required-device-cases/<lane>{,.unlisted,.parked}.txt: a row the lane runs and
no list names fails, and so does a required or unlisted row the lane does not run. These are the classification
verdicts scripts/check-required-cases.py reaches after the lane has run on its hardware, reached here without it;
whether a row passes, fails or skips is what only the hardware answers. Every lane that has a list must be named. The
`checkpoint-*` lanes are not passed: their recipes select exactly their lists' rows (`--lane-filter`), so they cannot
run an unclassified one, and a row naming no test is caught here.

And it classes every test of the workspace that no device lane runs:

  model-free, real-dims   run by the model-free lane (`just test`); not this gate's concern
  checkpoint              loads a model: it MUST be a row of a checkpoint lane (scripts/required-checkpoint-cases.txt, or
                          scripts/required-device-cases/checkpoint-*.txt for a device row), whose recipe sets
                          POOT_REQUIRE_MODELS=1 so a missing model fails
  device                  dispatches on a device: a device lane MUST run it
  not in the inventory    a test of a package the model-free lane excludes (poot-wgpu-device, poot-rocm-device, poot-npu,
                          poot-vulkan-device), or one that exists only under a feature
                          (poot-npu/vpu): a device lane MUST run it

An ignored test is run by no selection but `--run-ignored`, so it must be a row of a lane's list instead (the
checkpoint list, or a scripts/required-device-cases/<lane>.txt list), or be deleted: an ignored test in no list runs
nowhere.

The classes are scripts/test-model-free-inventory.tsv's. The required-checkpoint list is hand-maintained
(`lane<TAB>binary id<TAB>test name`, sorted) and never generated from a run, and so are the device lanes' lists,
required and unlisted alike (a moved test is a row of the lane that now runs it): a row that names no test of the
workspace is stale and fails, so a renamed or deleted test cannot leave a lane selecting nothing.
`--lane-filter <lane>` prints the nextest filterset of one lane's rows, the exact names the recipe runs (an ignored
row is run by exact name only). `--model-free-filter <package>...` prints the filterset of those packages'
model-free rows, which a device lane that must not rerun them takes out of its selection. The lane selections, the
inventory and the lists are independent of each other, so a gate that read them from one source would pass
trivially: `--self-test` proves the gate red against fixtures.
"""

from __future__ import annotations

import csv
import functools
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import tomllib
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
INVENTORY = ROOT / "scripts" / "test-model-free-inventory.tsv"
REQUIRED_CHECKPOINTS = ROOT / "scripts" / "required-checkpoint-cases.txt"
REQUIRED_DEVICE_CASES = ROOT / "scripts" / "required-device-cases"
NEXTEST_CONFIG = ROOT / ".config" / "nextest.toml"

# The features the device lanes build, named here so the listing sees the tests that exist only under them
# (R2-L13-012). A lane may ask for no other, except through the NPU shell: `poot-npu/xdna` needs `nix develop .#npu`
# (XRT), so its listings run there.
FEATURES = "poot-npu/vpu,poot-npu-rows/vpu,poot-serve/vpu"
NPU_FEATURES = "poot-npu/xdna,poot-npu/vpu,poot-npu-rows/xdna,poot-npu-rows/vpu"
XDNA_FEATURE = "poot-npu/xdna"
# A host with no NPU shell sets this to skip the xdna listings, as `just npu-build` does.
ALLOW_NO_NPU_SHELL = "POOT_ALLOW_NO_NPU_SHELL"

# The words a lane may pass: each decides which rows run. `--profile` and `--test-threads` belong to the recipe.
LANE_FLAGS = ("-p", "--features", "--run-ignored", "-E")

COVERED_ELSEWHERE = {"model-free", "real-dims"}

# The lanes of the required-checkpoint list: each is a `just` recipe that runs its rows by exact name (a
# `checkpoint*` lane with POOT_REQUIRE_MODELS=1). The device lanes' rows (`checkpoint-<backend>`) are in
# scripts/required-device-cases/, where `check-required-cases.py` also reads them.
CHECKPOINT_LANES = {
    "checkpoint",
    "checkpoint-large",
    "npu-toolchain",
    "real-dims-long",
    "regen-kernel-assets",
    "vpu-ttft",
    "xdna-ttft",
}


def load_inventory(path: Path) -> dict[tuple[str, str], str]:
    """(binary id, test name) -> class, for every row of the committed inventory."""
    with path.open(newline="", encoding="ascii") as handle:
        rows = list(csv.reader(handle, delimiter="\t"))
    return {(row[1], row[3]): row[2] for row in rows[1:]}


def load_checkpoint_cases(path: Path) -> tuple[dict[tuple[str, str], str], list[str]]:
    """(binary id, test name) -> lane for every row of the required-checkpoint list, plus its schema problems."""
    if not path.is_file():
        return {}, [f"required-checkpoint list missing: {path.relative_to(ROOT)}"]
    cases: dict[tuple[str, str], str] = {}
    problems = []
    keys = []
    for number, line in enumerate(path.read_text(encoding="ascii").splitlines(), 1):
        if not line.strip() or line.startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) != 3 or not all(parts):
            problems.append(f"required-checkpoint list line {number}: expected lane<TAB>binary id<TAB>test name")
            continue
        lane, binary, name = parts
        if lane not in CHECKPOINT_LANES:
            problems.append(f"required-checkpoint list line {number}: unknown lane {lane} ({sorted(CHECKPOINT_LANES)})")
        if (binary, name) in cases:
            problems.append(f"required-checkpoint list line {number}: duplicate row {binary} {name}")
        cases[(binary, name)] = lane
        keys.append((lane, binary, name))
    if keys != sorted(keys):
        problems.append("required-checkpoint list is not sorted by lane, binary id, test name (LC_ALL=C order)")
    if not cases and not problems:
        problems.append("required-checkpoint list names no test")
    return cases, problems


def device_lane_path(lane: str) -> Path:
    return REQUIRED_DEVICE_CASES / f"{lane}.txt"


def load_device_cases(directory: Path) -> tuple[dict[tuple[str, str], str], dict[tuple[str, str], str]]:
    """(binary id, test name) -> lane for every device-lane list row, and the `checkpoint-*` subset of it.

    The device lanes' lists are `binary id<TAB>test name` (`check-required-cases.py` owns their schema checks). Every
    list of the directory counts, `<lane>.unlisted.txt` and `<lane>.parked.txt` too: a parked row (an `#[ignore]`d,
    measured, not-yet-passing row naming the card that fixes it) is listed, so it stays covered, while
    `lane_filter` runs only the rows of `<lane>.txt` itself, so the lane does not run it."""
    every: dict[tuple[str, str], str] = {}
    for path in sorted(directory.glob("*.txt")):
        for line in path.read_text(encoding="ascii").splitlines():
            parts = line.split("\t")
            if line.startswith("#") or len(parts) < 2:
                continue
            every[(parts[0], parts[1])] = path.stem
    checkpoint = {key: lane for key, lane in every.items() if lane.startswith("checkpoint-")}
    return every, checkpoint


def stale_list_cases(listing: dict, cases: dict[tuple[str, str], str]) -> list[str]:
    """`lane binary test` for each list row that names no test of the workspace, ignored or not."""
    existing = {
        (binary, name) for binary, suite in listing["rust-suites"].items() for name in suite["testcases"]
    }
    return [
        f"{lane}  {binary}  {name}  (names no test)"
        for (binary, name), lane in sorted(cases.items())
        if (binary, name) not in existing
    ]


def lane_filter(cases: dict[tuple[str, str], str], lane: str) -> str:
    """The nextest filterset that selects exactly the rows of `lane` by identity."""
    rows = sorted(key for key, row_lane in cases.items() if row_lane == lane)
    if not rows:
        raise SystemExit(f"no required row for lane {lane}")
    return " | ".join(f"(binary_id(={binary}) & test(={name}))" for binary, name in rows)


def model_free_filter(inventory: dict[tuple[str, str], str], packages: list[str]) -> str:
    """The nextest filterset of the rows of `packages` the model-free lane runs, by identity.

    One `binary_id(..) & (test(..) | ..)` group per binary: the filterset is part of one argv string, which Linux
    caps. A package with no inventory row is an error: its filter would silently take nothing out."""
    by_binary: dict[str, list[str]] = {}
    inventoried: set[str] = set()
    for (binary, name), cls in sorted(inventory.items()):
        package = binary.split("::")[0]
        if package not in packages:
            continue
        inventoried.add(package)
        if cls == "model-free":
            by_binary.setdefault(binary, []).append(name)
    unknown = sorted(set(packages) - inventoried)
    if unknown or not by_binary:
        raise SystemExit(f"no model-free inventory rows to filter for {unknown or packages}")
    return " | ".join(
        f"(binary_id(={binary}) & ({' | '.join(f'test(={name})' for name in names)}))"
        for binary, names in by_binary.items()
    )


@dataclass(frozen=True)
class Lane:
    """One device lane's selection, as its recipe passes it to nextest."""

    name: str
    packages: tuple[str, ...]
    features: tuple[str, ...]
    run_ignored: str | None
    filterset: str


def shell_words(arguments: str) -> list[str]:
    """`arguments` split and expanded by the shell, as on the lane's recipe line."""
    script = f"set -- {arguments}\nprintf '%s\\0' \"$@\""
    result = subprocess.run(["bash", "-euc", script], cwd=ROOT, capture_output=True, text=True)
    if result.returncode != 0:
        sys.stderr.write(result.stderr)
        raise SystemExit(f"lane arguments are not shell words: {arguments}")
    return result.stdout.split("\0")[:-1]


def parse_lane(argument: str) -> Lane:
    """A `<lane>=<arguments>` command-line argument."""
    name, separator, arguments = argument.partition("=")
    if not separator or not name or not name.replace("-", "").isalnum():
        raise SystemExit(f"expected <lane>=<nextest arguments>, got: {argument}")
    words = shell_words(arguments)
    if len(words) % 2:
        raise SystemExit(f"lane {name}: every flag takes one value: {words}")
    values: dict[str, list[str]] = {flag: [] for flag in LANE_FLAGS}
    for flag, value in zip(words[::2], words[1::2]):
        if flag not in values:
            raise SystemExit(f"lane {name}: {flag} is not a selection flag ({', '.join(LANE_FLAGS)})")
        values[flag].append(value)
    if not values["-p"] or len(values["-E"]) != 1 or len(values["--run-ignored"]) > 1:
        raise SystemExit(f"lane {name}: needs at least one -p, exactly one -E and at most one --run-ignored")
    return Lane(
        name,
        tuple(values["-p"]),
        tuple(feature for value in values["--features"] for feature in value.split(",")),
        values["--run-ignored"][0] if values["--run-ignored"] else None,
        values["-E"][0],
    )


def lane_listing_command(lane: Lane) -> list[str]:
    """The command that lists the rows `lane` runs.

    A lane that builds in the default shell is listed from the one workspace build the rest of this gate uses, its
    `-p` packages as a term of the filterset, so that the lanes do not each build a feature variant of the workspace.
    The xdna lane is listed with its own packages and features in the NPU shell."""
    command = ["cargo", "nextest", "list", "--lib", "--bins", "--tests", "--message-format", "json"]
    if lane.run_ignored:
        command += ["--run-ignored", lane.run_ignored]
    if XDNA_FEATURE in lane.features:
        for package in lane.packages:
            command += ["-p", package]
        return ["nix", "develop", ".#npu", "-c", *command, "--features", ",".join(lane.features), "-E", lane.filterset]
    missing = sorted(set(lane.features) - set(FEATURES.split(",")))
    if missing:
        raise SystemExit(f"lane {lane.name}: features {missing} are not in this gate's FEATURES ({FEATURES})")
    packages = " | ".join(f"package(={package})" for package in lane.packages)
    return [*command, "--workspace", "--features", FEATURES, "-E", f"({lane.filterset}) & ({packages})"]


def matched_rows(listing: dict) -> set[tuple[str, str]]:
    """(binary id, test name) of every row a filtered listing would run."""
    return {
        (binary, name)
        for binary, suite in listing["rust-suites"].items()
        for name, case in suite["testcases"].items()
        if case["filter-match"]["status"] == "matches"
    }


@functools.cache
def case_lists():
    """scripts/check-required-cases.py, the owner of the case lists' schemas."""
    spec = importlib.util.spec_from_file_location("required_cases", ROOT / "scripts" / "check-required-cases.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def lane_classification(lane: str, runs: set[tuple[str, str]], directory: Path) -> list[str]:
    """Where the rows a lane runs and the rows its lists in `directory` name disagree, schema problems included."""
    lists = case_lists()
    required_rows, problems = lists.parse_required_list(directory / f"{lane}.txt")
    unlisted_rows, unlisted_problems = lists.parse_unlisted_list(directory / f"{lane}.unlisted.txt")
    parked_rows, parked_problems = lists.parse_parked_list(directory / f"{lane}.parked.txt")
    problems += unlisted_problems + parked_problems
    if problems:
        return [f"{lane}: {problem}" for problem in problems]
    required, unlisted, parked = set(required_rows), set(unlisted_rows), set(parked_rows)
    found = [
        f"{lane}: runs an unclassified row (list it in {lane}.txt, or give it a reason in {lane}.unlisted.txt): "
        f"{binary} {name}"
        for binary, name in sorted(runs - required - unlisted - parked)
    ]
    found += [
        f"{lane}: runs a parked row (a parked row is #[ignore]d and its lane does not run it): {binary} {name}"
        for binary, name in sorted(runs & parked)
    ]
    found += [
        f"{lane}: lists a row it does not run (in {lane}.txt or {lane}.unlisted.txt): {binary} {name}"
        for binary, name in sorted((required | unlisted) - runs)
    ]
    return found


def unnamed_lanes(directory: Path, named: set[str]) -> list[str]:
    """The device lanes with a case list in `directory` whose selection was not passed. `checkpoint-*` lanes select
    their lists' rows by name."""
    listed = {path.name.split(".")[0] for path in directory.glob("*.txt")}
    return [
        f"{lane}: has a case list in scripts/required-device-cases, but test-lane-coverage passes no selection for it"
        for lane in sorted(listed - named)
        if not lane.startswith("checkpoint-")
    ]


def uncovered(
    listing: dict,
    lane_rows: set[tuple[str, str]],
    inventory: dict[tuple[str, str], str],
    lane_cases: dict[tuple[str, str], str],
    device_cases: dict[tuple[str, str], str],
) -> list[str]:
    """`package binary test (why)` for each test that must be run by a device lane (`lane_rows`) and is not.

    An active test must be a device lane's row, be model-free or real-dims, or (a checkpoint) be a lane row. An
    ignored test must be a row of a lane list: `lane_cases` (the checkpoint list) or `device_cases` (the device
    lanes' lists)."""
    problems = []
    for binary, suite in sorted(listing["rust-suites"].items()):
        for name, case in sorted(suite["testcases"].items()):
            key = (binary, name)
            where = f"{suite['package-name']}  {binary}  {name}"
            if case["ignored"]:
                if key not in lane_cases and key not in device_cases:
                    problems.append(f"{where}  (ignored, in no lane's required list: list it or delete it)")
                continue
            if key in lane_rows:
                continue
            cls = inventory.get(key)
            if cls in COVERED_ELSEWHERE:
                continue
            if cls == "checkpoint" and (key in lane_cases or key in device_cases):
                continue
            why = f"class {cls}" if cls else "not in the inventory"
            problems.append(f"{where}  ({why})")
    return problems


def run_listing(command: list[str]) -> dict:
    result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
    if result.returncode != 0:
        sys.stderr.write(result.stderr)
        raise SystemExit(f"{' '.join(command[:6])} failed ({result.returncode})")
    # `nix develop` prints the devshell banner on stdout before the command's own output; the listing is the
    # one line that is a JSON object.
    document = [line for line in result.stdout.splitlines() if line.startswith("{")]
    if len(document) != 1:
        raise SystemExit(f"{' '.join(command[:6])}: expected one JSON document on stdout, found {len(document)}")
    return json.loads(document[0])


@functools.cache
def npu_shell_available() -> bool:
    """Whether `nix develop .#npu` can be entered. Where it cannot, the gate fails unless the host says it has none."""
    if subprocess.run(["nix", "develop", ".#npu", "-c", "true"], cwd=ROOT, capture_output=True).returncode == 0:
        return True
    if os.environ.get(ALLOW_NO_NPU_SHELL) != "1":
        raise SystemExit(
            f"nix develop .#npu cannot be entered: the xdna rows cannot be listed (set {ALLOW_NO_NPU_SHELL}=1 "
            "on a host that has no NPU shell)"
        )
    return False


def nextest_listing(filterset: str) -> dict:
    """Every test of the workspace built with the lane features, `filter-match` evaluated against `filterset`.

    The poot-npu suites come from the `xdna` build in `nix develop .#npu`, which lists a superset of the default
    shell's (the `vpu` and `xdna` rows)."""
    listing = run_listing([
        "cargo", "nextest", "list", "--workspace", "--lib", "--bins", "--tests",
        "--features", FEATURES, "--message-format", "json", "-E", filterset,
    ])  # fmt: skip
    if not npu_shell_available():
        print(f"{ALLOW_NO_NPU_SHELL}=1: the xdna rows are not listed", file=sys.stderr)
        return listing
    npu = run_listing([
        "nix", "develop", ".#npu", "-c", "cargo", "nextest", "list", "-p", "poot-npu", "-p", "poot-npu-rows",
        "--lib", "--bins", "--tests", "--features", NPU_FEATURES, "--message-format", "json", "-E", filterset,
    ])  # fmt: skip
    listing["rust-suites"] = {
        binary: suite
        for binary, suite in listing["rust-suites"].items()
        if suite["package-name"] not in ("poot-npu", "poot-npu-rows")
    } | npu["rust-suites"]
    return listing


def gpu_group_filter(path: Path) -> str:
    """The filterset of the nextest override that puts tests into the `gpu` test group."""
    overrides = tomllib.loads(path.read_text(encoding="ascii"))["profile"]["default"]["overrides"]
    filters = [entry["filter"].strip() for entry in overrides if entry.get("test-group") == "gpu"]
    if len(filters) != 1:
        raise SystemExit(f"{path.relative_to(ROOT)}: expected one override into the gpu group, found {len(filters)}")
    return filters[0]


def ungrouped(
    listing: dict, lane_rows: set[tuple[str, str]], grouped: dict, inventory: dict[tuple[str, str], str]
) -> list[str]:
    """`package binary test` for each active test a device lane runs that the `gpu` test group does not hold.

    A lane's row that is model-free or real-dims is host-only (a `package(...)` selection also picks up its
    package's host tests) and needs no group; every other row can reach the device, and two of them on the one GPU
    at once hang it (R2-L13-008)."""
    in_group = matched_rows(grouped)
    problems = []
    for binary, suite in sorted(listing["rust-suites"].items()):
        for name, case in sorted(suite["testcases"].items()):
            key = (binary, name)
            if key not in lane_rows or case["ignored"]:
                continue
            if inventory.get(key) in COVERED_ELSEWHERE or key in in_group:
                continue
            problems.append(f"{suite['package-name']}  {binary}  {name}")
    return problems


def check(lanes: list[Lane]) -> int:
    names = [lane.name for lane in lanes]
    if len(set(names)) != len(names):
        raise SystemExit(f"a lane is passed twice: {names}")
    listing = nextest_listing("all()")
    classification = unnamed_lanes(REQUIRED_DEVICE_CASES, set(names))
    lane_rows: set[tuple[str, str]] = set()
    classified = 0
    for lane in lanes:
        if XDNA_FEATURE in lane.features and not npu_shell_available():
            print(f"{ALLOW_NO_NPU_SHELL}=1: lane {lane.name} is not listed or classified", file=sys.stderr)
            continue
        runs = matched_rows(run_listing(lane_listing_command(lane)))
        lane_rows |= runs
        classification += lane_classification(lane.name, runs, REQUIRED_DEVICE_CASES)
        classified += 1
    cases, problems = load_checkpoint_cases(REQUIRED_CHECKPOINTS)
    every_device, _ = load_device_cases(REQUIRED_DEVICE_CASES)
    problems += stale_list_cases(listing, {**cases, **every_device})
    inventory = load_inventory(INVENTORY)
    unselected = uncovered(listing, lane_rows, inventory, cases, every_device)
    escaped = ungrouped(listing, lane_rows, nextest_listing(gpu_group_filter(NEXTEST_CONFIG)), inventory)
    if problems:
        print("required-case lists (scripts/required-checkpoint-cases.txt, scripts/required-device-cases/*.txt):")
        for problem in problems:
            print(f"  {problem}")
    if classification:
        print("device lanes whose rows and case lists (scripts/required-device-cases/) disagree:")
        for problem in classification:
            print(f"  {problem}")
    if unselected:
        print("tests that no lane runs (a device test must match a lane's selection and -p in the justfile; select")
        print("the crate by package(...); a test that loads a model is class `checkpoint` in the inventory and a row")
        print("of a checkpoint lane's list; an ignored test is a row of a lane's list or is deleted):")
        for problem in unselected:
            print(f"  {problem}")
    if escaped:
        print("tests a lane runs that the `gpu` test group of .config/nextest.toml does not hold (add the crate, binary")
        print("or test name to that override's filter; two device tests at once can hang the GPU):")
        for problem in escaped:
            print(f"  {problem}")
    if problems or classification or unselected or escaped:
        return 1
    print(
        f"lane coverage: {classified} device lanes classify every row they run; every device test runs in a lane and "
        "is in the gpu test group, every checkpoint and ignored test is a required row"
    )
    return 0


def fixture(cases: list[tuple[str, str, str, bool, bool]]) -> dict:
    """A nextest listing: (package, binary, test, ignored, matched) per case."""
    suites: dict[str, dict] = {}
    for package, binary, name, ignored, matched in cases:
        suite = suites.setdefault(binary, {"package-name": package, "testcases": {}})
        suite["testcases"][name] = {
            "ignored": ignored,
            "filter-match": {"status": "matches" if matched else "mismatch"},
        }
    return {"rust-suites": suites}


def classification_self_test() -> bool:
    """The lane classification (card 1658) against fixture lists: a clean lane, then each way it can disagree."""
    required = "pkg\talpha\n"
    unlisted = "pkg\tbeta\thost-only fixture row\n"
    parked = "pkg\tgamma\tPOOT-9999: fails until the fix lands\n"
    alpha, beta, gamma, delta = (("pkg", name) for name in ("alpha", "beta", "gamma", "delta"))

    def verdict(runs: set[tuple[str, str]], files: dict[str, str], named: set[str]) -> list[str]:
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            for filename, text in files.items():
                (directory / filename).write_text(text, encoding="ascii")
            return unnamed_lanes(directory, named) + lane_classification("fix", runs, directory)

    clean = {
        "fix.txt": required,
        "fix.unlisted.txt": unlisted,
        "fix.parked.txt": parked,
        "checkpoint-fix.txt": required,
    }
    found = verdict({alpha, beta}, clean, {"fix"})
    if found:
        print(f"self-test: a classified lane was reported: {found}", file=sys.stderr)
        return False
    mutations = [
        ("a row the lane runs that no list names", {alpha, beta, delta}, clean, {"fix"}, "unclassified row"),
        ("a required row the lane does not run", {beta}, clean, {"fix"}, "lists a row it does not run"),
        ("an unlisted row the lane does not run", {alpha}, clean, {"fix"}, "lists a row it does not run"),
        ("a parked row the lane runs", {alpha, beta, gamma}, clean, {"fix"}, "runs a parked row"),
        ("a lane with a list that is not passed", {alpha, beta}, clean | {"other.txt": required}, {"fix"},
         "other: has a case list"),
        ("a lane without an unlisted list", {alpha}, {"fix.txt": required}, {"fix"}, "unlisted-case list missing"),
    ]  # fmt: skip
    for label, runs, files, named, needle in mutations:
        found = verdict(runs, files, named)
        if len(found) != 1 or needle not in found[0]:
            print(f"self-test: {label} was not the only report (wanted {needle}, got {found})", file=sys.stderr)
            return False
        print(f"mutation rejected: {label}: {found[0]}")
    return True


def lane_arguments_self_test() -> bool:
    """The lane arguments are read as the recipe's shell reads them, and the listing keeps the lane's selection."""
    lane = parse_lane("""fix=-p one -p two --run-ignored only -E "test(/_x$/) & not ($(echo 'test(=y)'))" """)
    expected = Lane("fix", ("one", "two"), (), "only", "test(/_x$/) & not (test(=y))")
    if lane != expected:
        print(f"self-test: lane arguments parsed as {lane}, wanted {expected}", file=sys.stderr)
        return False
    command = lane_listing_command(lane)
    selection = "(test(/_x$/) & not (test(=y))) & (package(=one) | package(=two))"
    if command[-1] != selection or "-p" in command or command[command.index("--run-ignored") + 1] != "only":
        print(f"self-test: the workspace listing of a lane lost its selection: {command}", file=sys.stderr)
        return False
    for label, argument in (
        ("a flag that selects nothing", "fix=-p one --test-threads 1 -E 'all()'"),
        ("a lane without -p", "fix=-E 'all()'"),
        ("a lane without -E", "fix=-p one"),
        ("a feature the gate does not build", "fix=-p one --features one/other -E 'all()'"),
    ):
        try:
            lane_listing_command(parse_lane(argument))
        except SystemExit as error:
            print(f"mutation rejected: {label}: {error}")
        else:
            print(f"self-test: {label} was accepted: {argument}", file=sys.stderr)
            return False

    rows = {("pkg", "host"): "model-free", ("pkg::bin", "also_host"): "model-free", ("pkg", "dispatch"): "device"}
    filterset = model_free_filter(rows, ["pkg"])
    if filterset != "(binary_id(=pkg) & (test(=host))) | (binary_id(=pkg::bin) & (test(=also_host)))":
        print(f"self-test: the model-free filter is wrong: {filterset}", file=sys.stderr)
        return False
    try:
        model_free_filter(rows, ["pkg", "absent"])
    except SystemExit as error:
        print(f"mutation rejected: a model-free filter for a package with no rows: {error}")
    else:
        print("self-test: a package with no inventory rows was accepted by the model-free filter", file=sys.stderr)
        return False
    return True


def self_test() -> int:
    inventory = {
        ("pkg", "host"): "model-free",
        ("pkg", "slow"): "real-dims",
        ("pkg", "model"): "checkpoint",
        ("pkg", "dispatch"): "device",
        ("pkg", "second_model"): "checkpoint",
    }
    cases = {("pkg", "model"): "checkpoint"}
    base = [
        ("pkg", "pkg", "host", False, False),
        ("pkg", "pkg", "slow", False, False),
        ("pkg", "pkg", "model", False, False),
        ("pkg", "pkg", "dispatch", False, True),
        ("pkg-gpu", "pkg-gpu", "gpu_test", False, True),
    ]
    clean = uncovered(fixture(base), matched_rows(fixture(base)), inventory, cases, {})
    if clean:
        print(f"self-test: a covered workspace was reported: {clean}", file=sys.stderr)
        return 1
    stale = stale_list_cases(fixture(base), cases)
    if stale:
        print(f"self-test: a list naming an existing test was reported stale: {stale}", file=sys.stderr)
        return 1

    mutations = {
        "a device test no lane runs": (
            [c for c in base if c[2] != "dispatch"] + [("pkg", "pkg", "dispatch", False, False)],
            cases,
            "dispatch",
        ),
        "a test of a package outside the inventory that no lane runs": (
            base + [("pkg-gpu", "pkg-gpu", "added_later", False, False)],
            cases,
            "added_later",
        ),
        "a feature-only test that no lane runs": (
            base + [("pkg", "pkg::rocm_only", "rocm_only_test", False, False)],
            cases,
            "rocm_only_test",
        ),
        "a checkpoint test that is no row of the required-checkpoint list": (base, {}, "model"),
        "a second checkpoint test the list does not name": (
            base + [("pkg", "pkg", "second_model", False, False)],
            cases,
            "second_model",
        ),
    }
    for label, (listed, listed_cases, needle) in mutations.items():
        found = uncovered(fixture(listed), matched_rows(fixture(listed)), inventory, listed_cases, {})
        if not any(needle in line for line in found):
            print(f"self-test: {label} was not reported (got {found})", file=sys.stderr)
            return 1
        print(f"mutation rejected: {label}: {found[0]}")

    stale_cases = {**cases, ("pkg", "renamed_away"): "checkpoint"}
    found = stale_list_cases(fixture(base), stale_cases)
    if not any("renamed_away" in line for line in found):
        print(f"self-test: a list row naming no test was not reported (got {found})", file=sys.stderr)
        return 1
    print(f"mutation rejected: a list row naming no test: {found[0]}")

    hung = fixture(base + [("pkg-gpu", "pkg-gpu", "hangs", True, False)])
    found = uncovered(hung, matched_rows(hung), inventory, cases, {})
    if not any("hangs" in line and "ignored" in line for line in found):
        print(f"self-test: an ignored test in no lane list was not reported (got {found})", file=sys.stderr)
        return 1
    print(f"mutation rejected: an ignored test in no lane list: {found[0]}")
    for label, lane_cases, device_cases in (
        ("the checkpoint list", {**cases, ("pkg-gpu", "hangs"): "checkpoint"}, {}),
        ("a device lane's list", cases, {("pkg-gpu", "hangs"): "wgpu"}),
    ):
        found = uncovered(hung, matched_rows(hung), inventory, lane_cases, device_cases)
        if found:
            print(f"self-test: an ignored test listed in {label} was reported: {found}", file=sys.stderr)
            return 1

    # A lane's row the gpu group lacks (R2-L13-008): `escapee` dispatches but no group filter holds it.
    workspace = fixture([
        ("pkg-gpu", "pkg-gpu", "grouped", False, True),
        ("pkg-gpu", "pkg-gpu", "escapee", False, True),
        ("pkg", "pkg", "host", False, True),
        ("pkg", "pkg", "unselected", False, True),
    ])  # fmt: skip
    runs = {("pkg-gpu", "grouped"), ("pkg-gpu", "escapee"), ("pkg", "host")}
    group = fixture([
        ("pkg-gpu", "pkg-gpu", "grouped", False, True),
        ("pkg-gpu", "pkg-gpu", "escapee", False, False),
        ("pkg", "pkg", "host", False, False),
    ])  # fmt: skip
    found = ungrouped(workspace, runs, group, inventory)
    if found != ["pkg-gpu  pkg-gpu  escapee"]:
        print(f"self-test: a lane's row outside the gpu group was not the only report (got {found})", file=sys.stderr)
        return 1
    print(f"mutation rejected: a lane's row outside the gpu group: {found[0]}")
    if not classification_self_test() or not lane_arguments_self_test():
        return 1
    print("lane coverage self-test: ok")
    return 0


def main(argv: list[str]) -> int:
    if argv == ["--self-test"]:
        return self_test()
    if len(argv) >= 2 and argv[0] == "--model-free-filter":
        print(model_free_filter(load_inventory(INVENTORY), argv[1:]))
        return 0
    if len(argv) == 2 and argv[0] == "--lane-filter":
        cases, problems = load_checkpoint_cases(REQUIRED_CHECKPOINTS)
        if problems:
            raise SystemExit("\n".join(problems))
        _, checkpoint_device = load_device_cases(REQUIRED_DEVICE_CASES)
        print(lane_filter({**cases, **checkpoint_device}, argv[1]))
        return 0
    usage = (
        "usage: check-lane-coverage.py --self-test | --lane-filter <lane> | --model-free-filter <package>... "
        "| <lane>=<nextest arguments>..."
    )
    if argv in (["--help"], ["-h"]):
        print(usage)
        return 0
    if not argv or any(arg.startswith("-") for arg in argv):
        print(usage, file=sys.stderr)
        return 2
    return check([parse_lane(argument) for argument in argv])


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
