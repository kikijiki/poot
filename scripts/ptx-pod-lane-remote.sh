#!/bin/bash
# Pod side of scripts/ptx-pod-lane: runs on the RunPod pod (ubuntu, bench image, no python/just/cargo), after the
# driver has uploaded everything to /root. Prints the results back between markers; the driver runs the gate.
# Every step the driver asked for ends in one `NAME_EXIT=CODE` line of its own, and the driver fails on a line that is
# missing or not 0; this script goes on after a failed step so the other results still come back.
# A kept-warm pod keeps /root: the driver uploads every mode file each run (empty: the mode is off), and everything a
# run writes and sends back is deleted before the run writes it, so a step that dies returns nothing.
# The kernel cache is no exception: `poot-orchestrator exec` exports POOT_KERNEL_CACHE_DIR, a new empty directory for each
# exec, and this script sets no cache directory, so the lane reads no kernel an earlier exec compiled (POOT-1692). A
# script an exec runs that sets its own directory should default to this one (`${POOT_KERNEL_CACHE_DIR:-...}`).
set -u
cd /root || exit 1
nvidia-smi -L
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
ldconfig -p | grep libcuda.so.1 || { echo "no libcuda.so.1: not a GPU pod"; exit 1; }
rm -rf ex ws stage bank speed calibrate checkpoint.log lane.log probe-cells.tsv probe.err
mkdir -p ex ws stage bank
cpid=
remote_done=
checkpoint_sent=
speed_sent=
calibrate_sent=
bank_sent=
results_sent=
results_xml_target=
emit_dir_if_nonempty() { # NAME dir
  [ -d "$2" ] && [ -n "$(find "$2" -type f -size +0c 2>/dev/null | head -n 1)" ] || return 0
  echo "===$1-BEGIN==="
  tar -C "$2" -czf - . | base64 -w0
  echo
  echo "===$1-END==="
}
flush_partial_on_exit() {
  trap '' TERM HUP INT
  if [ -n "${cpid:-}" ] && kill -0 "$cpid" 2>/dev/null; then
    kill -TERM "$cpid" 2>/dev/null || true
    wait "$cpid" 2>/dev/null || true
  fi
  [ -z "${remote_done:-}" ] || return 0
  if [ -z "$checkpoint_sent" ] && [ -s /root/checkpoint-filter.txt ] && [ -s /root/ws/target/nextest/device-checkpoint-ptx/results.xml ]; then
    checkpoint_sent=1
    echo ===CHECKPOINT-RESULTS-BEGIN===
    gzip -c /root/ws/target/nextest/device-checkpoint-ptx/results.xml | base64 -w0
    echo
    echo ===CHECKPOINT-RESULTS-END===
  fi
  if [ -z "$speed_sent" ] && [ -s /root/speed-model ]; then speed_sent=1; emit_dir_if_nonempty SPEED /root/speed; fi
  if [ -z "$calibrate_sent" ] && [ -s /root/calibrate-modes ]; then calibrate_sent=1; emit_dir_if_nonempty CALIBRATE /root/calibrate; fi
  if [ -z "$results_sent" ] && [ -n "$results_xml_target" ] && [ -s "$results_xml_target" ]; then
    results_sent=1
    echo ===RESULTS-BEGIN===
    gzip -c "$results_xml_target" | base64 -w0
    echo
    echo ===RESULTS-END===
  fi
  if [ -z "$bank_sent" ] && [ -s /root/bank-cases.txt ]; then bank_sent=1; emit_dir_if_nonempty BANK /root/bank; fi
}
trap flush_partial_on_exit EXIT
trap 'exit 143' TERM HUP INT
tar -C ws -xzf src.tar.gz
if [ -f toolchain.tar.gz ]; then          # a calibrate-only run ships neither the lane archive nor the toolchain
  tar -C / -xzf toolchain.tar.gz          # the toolchain closure at its /nix/store paths
  rust=$(cat rust-path)
  chmod +x cargo-nextest
  export PATH=$rust/bin:$PATH LD_LIBRARY_PATH=$rust/lib
fi
export POOT_REQUIRE_PTX=1 POOT_LLC="${POOT_LLC:-$(command -v llc || echo /usr/local/bin/llc)}"
if [ -z "${POOT_OPT:-}" ]; then
  llc_real=$(readlink -f "$POOT_LLC" 2>/dev/null || echo "$POOT_LLC")
  for cand in "$(dirname "$llc_real")/opt" "$(dirname "$POOT_LLC")/opt" "$(command -v opt 2>/dev/null || true)"; do
    if [ -n "$cand" ] && [ -x "$cand" ]; then
      export POOT_OPT="$cand"
      break
    fi
  done
fi
[ -x "${POOT_OPT:-}" ] || { echo "missing executable POOT_OPT=${POOT_OPT:-} (from POOT_LLC=$POOT_LLC)" >&2; exit 1; }
"$POOT_LLC" --version | head -2
"$POOT_OPT" --version | head -2
nx="/root/cargo-nextest nextest run --archive-file /root/archive.tar.zst --extract-to /root/ex --extract-overwrite --workspace-remap /root/ws --no-tests=fail --no-fail-fast"
cd /root/ws || exit 1
# the real-checkpoint rows (--models): the checkpoints first, every file checked against the manifest's sha256
if [ -s /root/checkpoint-filter.txt ]; then
  rm -rf /root/models; mkdir -p /root/models
  tar -C /root/models -xzf /root/models.tar.gz && rm /root/models.tar.gz   # the disk holds the models once
  free -g; nproc
  # four downloads at a time: the whole checkpoint-ptx manifest is about 72 GB. Neither a path nor a URL has a space.
  t0=$SECONDS
  awk -F'\t' '$2 != "ship" { print $1, $2 }' /root/models.tsv | xargs -r -n 2 -P 4 bash -c '
    mkdir -p "/root/models/$(dirname "$0")"
    curl -fsSL --retry 5 --retry-delay 5 --retry-all-errors -o "/root/models/$0" "$1" || echo "DOWNLOAD FAILED: $0"'
  echo "MODELS_DOWNLOAD_SECONDS=$((SECONDS - t0))"
  awk -F'\t' '{ print $3 "  " $1 }' /root/models.tsv > /root/models.sha256
  # --quiet prints only the files that do not match, so none is cut off
  (cd /root/models && sha256sum --quiet -c /root/models.sha256); sha=$?; echo "MODELS_SHA_EXIT=$sha ($(wc -l < /root/models.sha256) files, $((SECONDS - t0)) s with the downloads)"
  df -h /root | tail -1
  rm -f /root/ws/target/nextest/device-checkpoint-ptx/results.xml
  if [ "$sha" -eq 0 ]; then
    POOT_MODELS_DIR=/root/models POOT_REQUIRE_MODELS=1 $nx --profile device-checkpoint-ptx --run-ignored all \
      --test-threads=1 -E "$(cat /root/checkpoint-filter.txt)" > /root/checkpoint.log 2>&1; crc=$?
  else
    # A checkpoint that is not the measured one is never run: no results file comes back, and the driver fails.
    echo "a checkpoint file does not match its sha256: no row runs" > /root/checkpoint.log; crc=1
  fi
  grep -E '^NARROW-GATE|POOT-SKIP|RECEIPT peak host memory' /root/checkpoint.log
  grep -E '^ +(FAIL|TIMEOUT|SIG[A-Z]+|ABORT|LEAK) +\[' /root/checkpoint.log
  tail -60 /root/checkpoint.log; echo "CHECKPOINT_EXIT=$crc"
  checkpoint_sent=1
  echo ===CHECKPOINT-RESULTS-BEGIN===
  gzip -c /root/ws/target/nextest/device-checkpoint-ptx/results.xml | base64 -w0
  echo
  echo ===CHECKPOINT-RESULTS-END===
fi
# the same-pod speed check (--speed): ABBA of the two policies on one model, decode-curve mode
if [ -s /root/speed-model ]; then
  mkdir -p /root/speed; chmod +x /root/poot-bench-runner; n=0
  model=/root/models/$(cat /root/speed-model)
  for policy in exact narrow narrow exact; do
    n=$((n + 1))
    /root/poot-bench-runner --backend ptx --mode decode-curve --model-dir "$model" --matmul-precision "$policy" --precision bf16 \
      --isl-list 128,1024,4096 --osl 64 --warmup 2 --iters 5 --json \
      > "/root/speed/$n.$policy.json" 2> "/root/speed/$n.$policy.log"; rc=$?; echo "speed $n $policy"; echo "SPEED_${n}_EXIT=$rc"
  done
  speed_sent=1
  echo ===SPEED-BEGIN===; tar -C /root/speed -czf - . | base64 -w0; echo; echo ===SPEED-END===
fi
# the launch calibration (--calibrate): scripts/calibrate-launch over the prebuilt example, one process per measurement,
# on the pod's one GPU before anything else shares it. A mode that fails prints its exit code and the others still run.
if [ -s /root/calibrate-modes ]; then
  mkdir -p /root/calibrate
  export POOT_BANK_DEVICE="$(nvidia-smi --query-gpu=name --format=csv,noheader)" CALIBRATE_LAUNCH_BIN=/root/calibrate_launch CALIBRATE_LAUNCH_LOCKED=1
  chmod +x /root/calibrate_launch
  # the device must open (cuInit, context, timing events) before any sweep spends the pod's hours
  /root/calibrate_launch packed-gemv-cells --bank benchmarks/performance-bank/cases.json > /root/probe-cells.tsv 2> /root/probe.err; rc=$?
  if [ "$rc" -eq 0 ]; then echo "device probe ok: $(wc -l < /root/probe-cells.tsv) packed Gemv cells"; else echo "DEVICE PROBE FAILED"; cat /root/probe.err; fi
  echo "CALIBRATE_PROBE_EXIT=$rc"
  for mode in $(cat /root/calibrate-modes); do
    # the mode runs in the background so the driver sees its progress (rows written) and a stall shows in the output
    bash scripts/calibrate-launch ptx "$mode" "/root/calibrate/$mode" > "/root/calibrate/$mode.log" 2>&1 &
    cpid=$!
    while kill -0 $cpid 2>/dev/null; do
      sleep 60; echo "calibrate $mode progress $(date +%T): $(cat /root/calibrate/$mode/rows.tsv 2>/dev/null | wc -l) rows"
    done
    wait $cpid; rc=$?
    tail -3 "/root/calibrate/$mode.log"
    echo "CALIBRATE_${mode}_EXIT=$rc"
  done
  cpid=
  calibrate_sent=1
  echo ===CALIBRATE-BEGIN===; tar -C /root/calibrate -czf - . | base64 -w0; echo; echo ===CALIBRATE-END===
fi
if [ -s /root/no-device-lane ]; then remote_done=1; exit 0; fi
if [ -s /root/multi-gpu ]; then
  n=$(cat /root/multi-gpu)
  nvidia-smi -L
  results_xml_target="/root/ws/target/nextest/device-ptx-${n}gpu/results.xml"
  rm -f "$results_xml_target"
  env "POOT_REQUIRE_PTX_${n}GPU=1" $nx --profile "device-ptx-${n}gpu" -E "$(cat /root/selection.txt)" > /root/lane.log 2>&1; rc=$?
  tail -300 /root/lane.log; echo "NEXTEST_EXIT=$rc"
  results_sent=1
  echo ===RESULTS-BEGIN===; gzip -c "$results_xml_target" | base64 -w0; echo; echo ===RESULTS-END===
  remote_done=1
  exit 0
fi
results_xml_target=/root/ws/target/nextest/device-ptx/results.xml
rm -f "$results_xml_target"
$nx --profile device-ptx -E "$(cat /root/selection.txt)" > /root/lane.log 2>&1; rc=$?
tail -400 /root/lane.log; echo "NEXTEST_EXIT=$rc"
results_sent=1
echo ===RESULTS-BEGIN===
gzip -c "$results_xml_target" | base64 -w0
echo
echo ===RESULTS-END===
# the kernels `ptx-check` runs, staged fresh for this run (the justfile's recipe does the same)
POOT_PTX_STAGE_DIR=/root/stage $nx -E 'binary_id(=poot-kernelgen) | binary_id(=poot-kernelgen::emit_nvptx)' 2>&1 | tail -15
echo "EMIT_EXIT=${PIPESTATUS[0]}"
/root/ex/target/debug/ptx-check /root/stage 2>&1 | tail -30
echo "PTXCHECK_EXIT=${PIPESTATUS[0]}"
if [ -s /root/bank-cases.txt ]; then
  export POOT_BANK_DEVICE="$(nvidia-smi --query-gpu=name --format=csv,noheader)" POOT_BANK_DRIVER="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader)"
  for pass in $(seq 1 "$(cat /root/bank-passes)"); do
    while read -r c; do
      /root/performance_bank --bank /root/ws/benchmarks/performance-bank/cases.json --case "$c" --out "/root/bank/$c.$pass.json" \
        < /dev/null > "/root/bank/$c.$pass.log" 2>&1; rc=$?; echo "bank $c pass $pass"; echo "BANK_${pass}_${c}_EXIT=$rc"
    done < /root/bank-cases.txt
  done
  bank_sent=1
  echo ===BANK-BEGIN===; tar -C /root/bank -czf - . | base64 -w0; echo; echo ===BANK-END===
fi
remote_done=1
