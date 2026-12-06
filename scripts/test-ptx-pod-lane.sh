#!/usr/bin/env bash
# Hermetic stubbed test for scripts/ptx-pod-lane, scripts/ptx-pod-lane-remote.sh, and scripts/calibrate-launch (POOT-1674).
#
# Runs entirely inside a temporary scratch directory with stubbed `cargo`, `curl`, `just`, `nix-store`, `rustc`,
# `flock`, `ssh`, `scp`, and `poot-orchestrator`, an invalid proxy, a dummy RUNPOD_API_KEY, and an isolated PBO_STATE_DB
# path that must never be created. Zero network, zero SSH, zero real builds, and zero route to RunPod or state.db.
set -uo pipefail

REPO_ROOT=$(cd "$(dirname "$0")/.." && pwd)
H=$(mktemp -d "${TMPDIR:-/tmp}/poot-pod-lane-test.XXXXXX")
trap 'rm -rf "$H"' EXIT

unset RUNPOD_API_KEY
mkdir -p "$H/stub" "$H/podstub" "$H/home" "$H/xdg-state" "$H/models/m" "$H/xml" "$H/repo/scripts" "$H/repo/.patched/wgpu-hal"

# Copy the real scripts under test and symlink read-only gate inputs into a tiny isolated git repo so `git archive HEAD`
# is instantaneous and `target/` writes stay inside `$H/repo`.
cp "$REPO_ROOT/scripts/ptx-pod-lane" "$H/repo/scripts/ptx-pod-lane"
cp "$REPO_ROOT/scripts/ptx-pod-lane-remote.sh" "$H/repo/scripts/ptx-pod-lane-remote.sh"
cp "$REPO_ROOT/scripts/calibrate-launch" "$H/repo/scripts/calibrate-launch"
cp "$REPO_ROOT/scripts/check-required-cases.py" "$H/repo/scripts/check-required-cases.py"
cp "$REPO_ROOT/scripts/check-lane-coverage.py" "$H/repo/scripts/check-lane-coverage.py"
ln -s "$REPO_ROOT/scripts/required-device-cases" "$H/repo/scripts/required-device-cases"
ln -s "$REPO_ROOT/scripts/required-checkpoint-cases.txt" "$H/repo/scripts/required-checkpoint-cases.txt"
ln -s "$REPO_ROOT/scripts/test-model-free-inventory.tsv" "$H/repo/scripts/test-model-free-inventory.tsv"
ln -s "$REPO_ROOT/scripts/ptx-pod-models" "$H/repo/scripts/ptx-pod-models"
mkdir -p "$H/repo/.config" "$H/repo/benchmarks/performance-bank"
ln -s "$REPO_ROOT/.config/nextest.toml" "$H/repo/.config/nextest.toml"
echo '{"cases":[]}' > "$H/repo/benchmarks/performance-bank/cases.json"
cat > "$H/repo/scripts/wgpu-hal-patched.sh" <<'EOF'
#!/usr/bin/env bash
mkdir -p "$(dirname "$0")/../.patched/wgpu-hal"
EOF
chmod +x "$H/repo/scripts/ptx-pod-lane" "$H/repo/scripts/ptx-pod-lane-remote.sh" "$H/repo/scripts/calibrate-launch" "$H/repo/scripts/wgpu-hal-patched.sh"

(
  cd "$H/repo" || exit 1
  git init -q
  git config user.email "stub@example.invalid"
  git config user.name "stub"
  git add scripts/ptx-pod-lane scripts/ptx-pod-lane-remote.sh scripts/calibrate-launch benchmarks/performance-bank/cases.json
  git commit -qm "stub repo"
)

# Generate synthetic passing JUnit XML fixtures directly from committed `scripts/required-device-cases/` lists.
python3 - "$REPO_ROOT/scripts/required-device-cases" "$H/xml" <<'PY'
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

req_dir = Path(sys.argv[1])
out_dir = Path(sys.argv[2])

for lane in ("ptx", "ptx-2gpu", "ptx-4gpu", "checkpoint-ptx"):
    profile = f"device-{lane}"
    evidence = set()
    ev_path = req_dir / f"{lane}.batched-decode.txt"
    if ev_path.is_file():
        for line in ev_path.read_text(encoding="ascii").splitlines():
            if line.strip() and not line.lstrip().startswith("#"):
                b, t = line.split("\t")
                evidence.add((b, t))
    root = ET.Element("testsuites", name=profile)
    suite = ET.SubElement(root, "testsuite", name="stub")
    for src_path in (req_dir / f"{lane}.txt", req_dir / f"{lane}.unlisted.txt"):
        if not src_path.is_file():
            continue
        for line in src_path.read_text(encoding="ascii").splitlines():
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            parts = line.split("\t")
            binary_id, test_name = parts[0], parts[1]
            tc = ET.SubElement(suite, "testcase", classname=binary_id, name=test_name)
            if (binary_id, test_name) in evidence:
                so = ET.SubElement(tc, "system-out")
                so.text = "POOT-EVIDENCE batched-decode: tokens=8 steps=8\n"
    ET.ElementTree(root).write(out_dir / f"{profile}.xml", encoding="utf-8", xml_declaration=True)
PY

# Mini checkpoint manifest + fixtures.
printf 'stub-ship-bytes\n' > "$H/models/m/ship.bin"
printf '{"stub":"dl"}\n' > "$H/dl.json"
ship_sha=$(sha256sum "$H/models/m/ship.bin" | cut -d' ' -f1)
dl_sha=$(sha256sum "$H/dl.json" | cut -d' ' -f1)
cat > "$H/mini.tsv" <<EOF
# mini manifest
m/ship.bin	ship	$ship_sha
m/dl.json	https://example.invalid/dl.json	$dl_sha
EOF

# Poison stubs for real network/SSH/orchestrator binaries so no bug can escape the sandbox.
for forbidden in ssh scp poot-orchestrator; do
  cat > "$H/stub/$forbidden" <<EOF
#!/usr/bin/env bash
echo "HERMETIC VIOLATION: unexpected call to $forbidden: \$*" >&2
exit 99
EOF
  chmod +x "$H/stub/$forbidden"
done

cat > "$H/stub/flock" <<'EOF'
#!/bin/sh
exit 0
EOF

cat > "$H/stub/just" <<'EOF'
#!/bin/sh
echo 'stub-selection'
EOF

cat > "$H/stub/rustc" <<'EOF'
#!/bin/sh
exit 0
EOF

cat > "$H/stub/nix-store" <<'EOF'
#!/bin/sh
echo "$H/stub/rustc"
EOF

cat > "$H/stub/curl" <<'EOF'
#!/usr/bin/env bash
[ "$*" = "-sfL https://get.nexte.st/latest/linux" ] || { echo "stub curl: unexpected $*" >&2; exit 97; }
d=$(mktemp -d)
cp "$H/podstub/nextest" "$d/cargo-nextest"
tar -C "$d" -czf - cargo-nextest
rm -rf "$d"
EOF

cat > "$H/stub/cargo" <<'EOF'
#!/usr/bin/env bash
if [ "${1:-} ${2:-}" = "nextest archive" ]; then
  echo "build $*" >> "$H/build.log"
  out=
  while [ $# -gt 0 ]; do [ "$1" = --archive-file ] && out=$2; shift; done
  d=$(mktemp -d)
  mkdir -p "$d/target"
  echo x > "$d/target/x"
  tar -C "$d" -cf - target | zstd -q -o "$out"
  rm -rf "$d"
  exit 0
fi
if [ "${1:-}" = build ]; then
  echo "build $*" >> "$H/build.log"
  mkdir -p "$CARGO_TARGET_DIR/release/examples"
  for f in release/examples/performance_bank release/examples/calibrate_launch release/poot-bench-runner; do
    cp "$H/podstub/tool" "$CARGO_TARGET_DIR/$f"
  done
  exit 0
fi
case " $* " in
  *" -p poot-orchestrator -- exec "*) exec "$H/orchestrator" "$@" ;;
esac
echo "stub cargo: unexpected: $*" >&2
exit 97
EOF

chmod +x "$H/stub/flock" "$H/stub/just" "$H/stub/rustc" "$H/stub/nix-store" "$H/stub/curl" "$H/stub/cargo"

# Pod-side stubs.
cat > "$H/podstub/curl" <<'EOF'
#!/usr/bin/env bash
cp "$H/dl.json" "${@: -2:1}"
EOF

cat > "$H/podstub/ldconfig" <<'EOF'
#!/bin/sh
echo "libcuda.so.1 (stub)"
EOF

cat > "$H/podstub/llc" <<'EOF'
#!/bin/sh
echo "stub llc"
EOF

cat > "$H/podstub/nvidia-smi" <<'EOF'
#!/bin/sh
echo "GPU 0: stub"
EOF

REAL_SLEEP=$(command -v sleep)
REAL_TAR=$(command -v tar)
export REAL_SLEEP REAL_TAR

cat > "$H/podstub/tar" <<'EOF'
#!/usr/bin/env bash
case " ${SIM:-} " in
  *" bank-pass2-timeout "*) "$REAL_SLEEP" 0.15 ;;
esac
exec "$REAL_TAR" "$@"
EOF

cat > "$H/podstub/sleep" <<'EOF'
#!/bin/sh
exit 0
EOF

cat > "$H/podstub/ptx-check" <<'EOF'
#!/usr/bin/env bash
case " ${SIM:-} " in *" ptxcheck-fail "*) echo "wrong kernel"; exit 1 ;; esac
[ -e "$1/fixture" ] || { echo "no fixtures staged"; exit 1; }
EOF

cat > "$H/podstub/nextest" <<'EOF'
#!/usr/bin/env bash
has() { case " ${SIM:-} " in *" $1 "*) return 0 ;; *) return 1 ;; esac; }
profile=
while [ $# -gt 0 ]; do [ "$1" = --profile ] && profile=$2; shift; done
if [ -z "$profile" ]; then
  has emit-silent || echo fixture > "$POOT_PTX_STAGE_DIR/fixture"
  has emit-fail && exit 100
  exit 0
fi
mkdir -p "$SIM_POD/ex/target/debug"
cp "$H/podstub/ptx-check" "$SIM_POD/ex/target/debug/ptx-check"
step=nextest
[ "$profile" = device-checkpoint-ptx ] && step=checkpoint
has "$step-die" && exit 137
has "$step-noreport" && exit 0
mkdir -p "target/nextest/$profile"
cp "$H/xml/$profile.xml" "target/nextest/$profile/results.xml"
has "$step-fail" && exit 100
exit 0
EOF

cat > "$H/podstub/tool" <<'EOF'
#!/usr/bin/env bash
has() { case " ${SIM:-} " in *" $1 "*) return 0 ;; *) return 1 ;; esac; }
case $(basename "$0") in
  performance_bank)
    out=
    while [ $# -gt 0 ]; do [ "$1" = --out ] && out=$2; shift; done
    if has bank-pass2-timeout && [[ "$out" == *.2.json ]]; then
      echo "simulated --max-cmd timeout during pass 2" >&2
      ( "$REAL_SLEEP" 0.05; kill -HUP "${REMOTE_MAIN_PID:?}" 2>/dev/null || true ) >/dev/null 2>&1 </dev/null &
      kill -TERM "${REMOTE_MAIN_PID:?}"
      exit 143
    fi
    has bank-fail && exit 1
    has bank-silent && exit 0
    echo "{\"run\":\"${RUN_TAG:-ok}\"}" > "$out"
    ;;
  poot-bench-runner)
    has speed-fail && exit 1
    has speed-silent && exit 0
    echo "{\"run\":\"${RUN_TAG:-ok}\"}"
    ;;
  calibrate_launch)
    sub=${1:-}
    out=
    args=("$@")
    for ((i = 0; i < ${#args[@]}; i++)); do
      [ "${args[$i]}" = --out ] && out="${args[$((i + 1))]:-}"
    done
    case "$sub" in
      packed-gemv-cells)
        has probe-fail && exit 1
        printf 'q4_k\t4096x4096\t4\t4\t16\t2\n'
        ;;
      packed-gemv-measure)
        has calib-fail && exit 1
        has packedgemv-all-refused && exit 1
        has calib-silent && exit 0
        printf 'q4_k\t4096x4096\t4\t4\t16\t2\t12.3\n'
        ;;
      shapes)
        printf '4096x4096\t64x64\n'
        ;;
      measure)
        has calib-fail && exit 1
        has calib-silent && exit 0
        printf '4096x4096\t64x64\t10.0\n'
        ;;
      indexed-cells)
        printf 'cell0\n'
        ;;
      indexed-measure)
        has calib-fail && exit 1
        has calib-silent && exit 0
        printf 'cell0\tgemv\t8.5\n'
        ;;
      indexed-choice)
        has calib-silent && exit 0
        printf 'cell0\tgemv\n'
        ;;
      gemv-cells)
        printf '4096x4096\t4\n'
        ;;
      gemv-measure)
        has calib-fail && exit 1
        has calib-silent && exit 0
        printf '4096x4096\t4\t5.1\n'
        ;;
      packed-cells)
        printf '128\tnarrow\t64x64\n'
        ;;
      packed-measure)
        has calib-fail && exit 1
        has calib-silent && exit 0
        printf '128\tnarrow\t64x64\t9.2\n'
        ;;
      dense-cells)
        printf '4096x4096\tnarrow\t64x64\n'
        ;;
      dense-measure)
        has calib-fail && exit 1
        has calib-silent && exit 0
        printf '4096x4096\tnarrow\t64x64\t7.4\n'
        ;;
      fit|indexed-fit|gemv-fit)
        has calib-fail && exit 1
        has calib-silent && exit 0
        has calib-no-entry && exit 0
        [ -n "$out" ] && printf '// fitted entry\n' > "$out"
        ;;
      *)
        has calib-fail && exit 1
        ;;
    esac
    ;;
esac
EOF

chmod +x "$H/podstub/"*

# Fake `poot-orchestrator exec`: copies `--upload` files into `$H/pod` (persisting across runs until `fresh` to model a
# warm pool pod) and runs `ptx-pod-lane-remote.sh` there with pod stubs on PATH.
cat > "$H/orchestrator" <<'EOF'
#!/usr/bin/env bash
printf '%s\n' "$@" > "$H/orch.args"
P=$H/pod
mkdir -p "$P" "$H/tcroot"
while [ $# -gt 0 ]; do
  if [ "$1" = --upload ]; then
    cp "${2%%:*}" "$P/${2#*:/root/}"
    shift
  fi
  shift
done
sed -e "s|/root|$P|g" -e "s|tar -C / -xzf|tar -C $H/tcroot -xzf|" "$P/ptx-pod-lane-remote.sh" > "$H/remote.run.sh"
(
  export SIM_POD=$P PATH=$H/podstub:$PATH
  bash -c 'export REMOTE_MAIN_PID=$$; exec bash "$1"' _ "$H/remote.run.sh"
) > "$H/pod.out" 2> "$H/pod.err"
rc=$?
if [ -n "${DROP_LINE:-}" ]; then grep -v "^$DROP_LINE" "$H/pod.out"; else cat "$H/pod.out"; fi
if [ "$rc" -ne 0 ] || [ -n "${ORCH_FAIL:-}" ]; then
  echo "exec job ended Failed (rc=$rc)" >&2
  exit "${ORCH_EXIT_CODE:-1}"
fi
EOF
chmod +x "$H/orchestrator"

export H
M=$H/mini.tsv
FAILURES=0

fresh() { rm -rf "$H/pod" "$H/tcroot"; }
orch_called() { [ -e "$H/orch.args" ] && echo called || echo no; }

run_lane() {
  local envs=()
  while [ "$1" != -- ]; do envs+=("$1"); shift; done
  shift
  rm -f "$H/orch.args" "$H/build.log"
  OUT=$(env \
    -u RUNPOD_API_KEY \
    -u PTX_POD_WORK \
    -u PTX_POD_GPU_TYPES \
    -u PTX_POD_MAX_PRICE \
    -u PTX_POD_MAX_CMD \
    -u PTX_POD_DISK_GB \
    -u CALIBRATE_LAUNCH_BIN \
    -u CALIBRATE_LAUNCH_LOCKED \
    -u CALIBRATE_LAUNCH_CASE \
    -u CALIBRATE_LAUNCH_PTXAS \
    -u CALIBRATE_LAUNCH_ARCH \
    -u CALIBRATE_LAUNCH_REPEAT_CELLS \
    -u CALIBRATE_LAUNCH_ONLY_CELLS \
    -u NO_PROXY \
    -u no_proxy \
    ${envs[@]+"${envs[@]}"} bash -c '
    export PATH="$H/stub:$PATH"
    export HOME="$H/home"
    export XDG_STATE_HOME="$H/xdg-state"
    export PBO_STATE_DB="$H/never-state.db"
    export HTTP_PROXY="http://127.0.0.1:1"
    export HTTPS_PROXY="http://127.0.0.1:1"
    export http_proxy="http://127.0.0.1:1"
    export https_proxy="http://127.0.0.1:1"
    export RUNPOD_API_KEY="dry-run-not-a-key"
    export PTX_POD_BUDGET_USD="1"
    export POOT_MODELS_DIR="$H/models"
    export CARGO_TARGET_DIR="$H/cargo-target"
    export PTX_POD_HEAVY_LOCK="$H/heavy.lock"
    export PTX_POD_GPU_LOCK="$H/gpu.lock"
    for tool in cargo curl ssh scp poot-orchestrator; do
      [ "$(command -v "$tool")" = "$H/stub/$tool" ] || { echo "$tool did not resolve to stub" >&2; exit 98; }
    done
    exec "$H/repo/scripts/ptx-pod-lane" "$@"
  ' _ "$@" 2>&1)
  RC=$?
}

assert_outcome() { # label want(pass|fail)
  local label=$1 want=$2 got=pass
  [ "$RC" -eq 0 ] || got=fail
  if [ "$got" != "$want" ]; then
    FAILURES=$((FAILURES + 1))
    printf 'BAD  %-68s want=%s rc=%s | %s\n' "$label" "$want" "$RC" "$(tail -3 <<<"$OUT" | tr '\n' ' ' | cut -c1-180)" >&2
  fi
}

assert_cond() { # label ok(0|1) detail
  local label=$1 ok=$2 detail=${3:-}
  if [ "$ok" -ne 0 ]; then
    FAILURES=$((FAILURES + 1))
    printf 'BAD  %-68s %s\n' "$label" "$detail" >&2
  fi
}

# 1. Step exit checks (every requested pod step must report EXIT=0 even when XML is all-green).
for spec in \
  "default|nextest-fail|" \
  "default|emit-fail|" \
  "default|ptxcheck-fail|" \
  "--two-gpu|nextest-fail|--two-gpu" \
  "--four-gpu|nextest-fail|--four-gpu" \
  "--checkpoint-lane --no-device-lane|checkpoint-fail|--checkpoint-lane --models $M --no-device-lane" \
  "--checkpoint-lane + device|checkpoint-fail|--checkpoint-lane --models $M" \
  "checkpoint subset|checkpoint-fail|--models $M --checkpoint-filter x --no-device-lane"; do
  IFS='|' read -r label sim args <<<"$spec"
  fresh
  # shellcheck disable=SC2086
  run_lane SIM="$sim" -- $args
  assert_outcome "exit-check: $label ($sim)" fail
done

fresh
run_lane DROP_LINE=EMIT_EXIT --
assert_outcome "exit-check: missing EMIT_EXIT line" fail

fresh
run_lane ORCH_FAIL=1 --
assert_outcome "exit-check: orchestrator exec non-zero" fail
assert_cond "exit-check: results.xml still saved when orchestrator fails" \
  "$([ -s "$H/repo/target/nextest/device-ptx/results.xml" ] && echo 0 || echo 1)" \
  "missing results.xml"

# 2. Pre-run cleanup on both host (`begin`) and warm pod (`rm -rf` / `rm -f results.xml`).
for spec in \
  "default|nextest-die|" \
  "--two-gpu|nextest-die|--two-gpu" \
  "--four-gpu|nextest-die|--four-gpu" \
  "--checkpoint-lane --no-device-lane|checkpoint-die|--checkpoint-lane --models $M --no-device-lane" \
  "default noreport|nextest-noreport|" \
  "--checkpoint-lane noreport|checkpoint-noreport|--checkpoint-lane --models $M --no-device-lane" \
  "default emit-silent|emit-silent|"; do
  IFS='|' read -r label sim args <<<"$spec"
  fresh
  # shellcheck disable=SC2086
  run_lane -- $args
  assert_outcome "warm-cleanup ($label): run 1" pass
  # shellcheck disable=SC2086
  run_lane SIM="$sim" -- $args
  assert_outcome "warm-cleanup ($label): run 2 ($sim)" fail
done

fresh
run_lane RUN_TAG=first -- --bank-case c1 --passes 1
assert_outcome "warm-cleanup (bank): run 1" pass
run_lane RUN_TAG=second SIM=bank-silent -- --bank-case c1 --passes 1
assert_outcome "warm-cleanup (bank): run 2 silent must fail" fail
stale_bank=$(grep -l first "$H"/repo/target/ptx-pod-lane/bank/*.json 2>/dev/null | wc -l)
assert_cond "warm-cleanup (bank): run 1 bank json not carried into run 2" \
  "$([ "$stale_bank" -eq 0 ] && echo 0 || echo 1)" \
  "stale_bank=$stale_bank"

# 3. Side-step output file verification (exit 0 with missing/empty output or all-refused packedgemv must fail!).
fresh
run_lane SIM=bank-silent -- --bank-case c1 --passes 2
assert_outcome "side-files: bank exits 0 without writing json" fail

fresh
run_lane SIM=speed-silent -- --models "$M" --checkpoint-filter x --speed m --no-device-lane
assert_outcome "side-files: speed exits 0 with empty json" fail

fresh
run_lane SIM=calib-silent -- --calibrate --no-device-lane
assert_outcome "side-files: calibrate exits 0 with empty rows.tsv" fail

fresh
run_lane SIM=calib-no-entry -- --calibrate --no-device-lane
assert_outcome "side-files: calibrate fit exits 0 without entry.rs" fail

fresh
run_lane SIM=packedgemv-all-refused -- --calibrate --calibrate-modes packedgemv --no-device-lane
assert_outcome "side-files: packedgemv with every geometry refused" fail

# 4. Timeout mid-run preserves finished steps' results while still failing cleanly.
fresh
rm -rf "$H/repo/target"
run_lane SIM=bank-pass2-timeout ORCH_EXIT_CODE=124 -- --bank-case c1 --passes 2
assert_outcome "timeout-preserve: timed-out run exits non-zero" fail
assert_cond "timeout-preserve: device-ptx results.xml preserved on timeout" \
  "$([ -s "$H/repo/target/nextest/device-ptx/results.xml" ] && echo 0 || echo 1)" \
  "results.xml missing after bank pass 2 timeout"
assert_cond "timeout-preserve: finished bank pass 1 json preserved on timeout" \
  "$([ -s "$H/repo/target/ptx-pod-lane/bank/c1.1.json" ] && echo 0 || echo 1)" \
  "c1.1.json missing after bank pass 2 timeout"

# 5. Every valid mode passes on a fresh pod.
for args in \
  "" \
  "--bank-case c1 --bank-case c2 --passes 2" \
  "--models $M --checkpoint-filter x" \
  "--models $M --checkpoint-filter x --no-device-lane" \
  "--models $M --checkpoint-filter x --speed m" \
  "--models $M --checkpoint-filter x --speed m --no-device-lane" \
  "--calibrate" \
  "--calibrate --no-device-lane" \
  "--calibrate --calibrate-modes packedgemv --no-device-lane" \
  "--calibrate --calibrate-modes 'fragment heldout' --no-device-lane" \
  "--calibrate --bank-case c1" \
  "--two-gpu" \
  "--four-gpu" \
  "--two-gpu --release" \
  "--four-gpu --release" \
  "--checkpoint-lane --models $M" \
  "--checkpoint-lane --models $M --no-device-lane" \
  "--checkpoint-lane --models $M --bank-case c1 --speed m --calibrate"; do
  fresh
  if [[ "$args" == *"'"* ]]; then
    run_lane -- --calibrate --calibrate-modes "fragment heldout" --no-device-lane
  else
    # shellcheck disable=SC2086
    run_lane -- $args
  fi
  assert_outcome "green-mode: ${args//$M/MINI}" pass
done

# 6. Side steps failing with non-zero exit codes fail the driver, while saving what did come back.
for spec in \
  "bank-fail|--bank-case c1" \
  "speed-fail|--models $M --checkpoint-filter x --speed m --no-device-lane" \
  "calib-fail|--calibrate --no-device-lane" \
  "probe-fail|--calibrate --no-device-lane" \
  "calib-fail|--calibrate"; do
  IFS='|' read -r sim args <<<"$spec"
  fresh
  # shellcheck disable=SC2086
  run_lane SIM="$sim" -- $args
  assert_outcome "side-exit-nonzero: $sim (${args//$M/MINI})" fail
done

fresh
run_lane DROP_LINE=BANK_2_c2_EXIT -- --bank-case c1 --bank-case c2 --passes 2
assert_outcome "side-exit-nonzero: missing BANK_2_c2_EXIT" fail

# 7. Invalid flag combinations are refused with exit 2 before any build or orchestrator call.
for bad_args in \
  "--no-device-lane --calibrate --bank-case c1" \
  "--no-device-lane --bank-case c1 --checkpoint-lane" \
  "--no-device-lane --bank-case c1 --models $M --checkpoint-filter x" \
  "--two-gpu --no-device-lane" \
  "--no-device-lane --four-gpu" \
  "--passes 0" \
  "--bank-case c1 --passes x" \
  "BLANK_MODES" \
  "--calibrate --calibrate-modes unknownmode" \
  "--checkpoint-lane --checkpoint-filter x" \
  "--checkpoint-lane --two-gpu" \
  "--two-gpu --four-gpu" \
  "--release" \
  "--two-gpu --calibrate" \
  "--no-device-lane" \
  "--keep-warm 30"; do
  fresh
  if [ "$bad_args" = "BLANK_MODES" ]; then
    run_lane -- --calibrate --calibrate-modes " "
  else
    # shellcheck disable=SC2086
    run_lane -- $bad_args
  fi
  ok=0
  { [ "$RC" -eq 2 ] && [ ! -e "$H/build.log" ] && [ "$(orch_called)" = no ]; } || ok=1
  assert_cond "arg-refusal: ${bad_args//$M/MINI}" "$ok" "rc=$RC build=$([ -e "$H/build.log" ] && echo yes || echo no) orch=$(orch_called)"
done

# 8. Warm pod across mode transitions: second run passes and emits only its own blocks.
pod_blocks() { grep -oE '^===[A-Z-]+-BEGIN===' "$H/pod.out" | sed 's/=//g; s/-BEGIN//' | paste -sd, -; }
for pair in \
  "--two-gpu||RESULTS" \
  "--models $M --checkpoint-filter x||RESULTS" \
  "--calibrate --no-device-lane||RESULTS" \
  "--models $M --checkpoint-filter x --speed m --no-device-lane||RESULTS" \
  "--bank-case c1||RESULTS" \
  "|--two-gpu|RESULTS" \
  "--checkpoint-lane --models $M --no-device-lane|--calibrate --no-device-lane|CALIBRATE"; do
  IFS='|' read -r first second expected_blocks <<<"$pair"
  fresh
  # shellcheck disable=SC2086
  run_lane -- $first
  assert_outcome "warm-transition 1 (${first//$M/MINI})" pass
  # shellcheck disable=SC2086
  run_lane -- $second
  assert_outcome "warm-transition 2 (${second//$M/MINI})" pass
  got_blocks=$(pod_blocks)
  assert_cond "warm-transition blocks (${first//$M/MINI} -> ${second//$M/MINI})" \
    "$([ "$got_blocks" = "$expected_blocks" ] && echo 0 || echo 1)" \
    "expected=$expected_blocks got=$got_blocks"
done

# 9. Build profile reporting in final summary line + hermetic DB check.
fresh
run_lane -- --two-gpu --release
assert_cond "profile-line: --two-gpu --release" \
  "$(grep -q 'ptx-pod-lane: PASS, test archive build profile: release' <<<"$OUT" && echo 0 || echo 1)" \
  "$(tail -1 <<<"$OUT")"

fresh
run_lane -- --calibrate --no-device-lane
assert_cond "profile-line: --calibrate --no-device-lane" \
  "$(grep -q 'ptx-pod-lane: PASS, test archive build profile: none' <<<"$OUT" && echo 0 || echo 1)" \
  "$(tail -1 <<<"$OUT")"

assert_cond "hermetic: PBO_STATE_DB never created" "$([ ! -e "$H/never-state.db" ] && echo 0 || echo 1)" "state db touched!"

if [ "$FAILURES" -ne 0 ]; then
  echo "test-ptx-pod-lane: FAILED ($FAILURES check(s) failed)" >&2
  exit 1
fi
echo "test-ptx-pod-lane: ok (all stubbed pod-lane checks passed)"
