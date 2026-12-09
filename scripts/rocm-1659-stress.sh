#!/usr/bin/env bash
# rocm-1659-stress.sh [duration] - stress the POOT-1659 fault shape on this box's ROCm GPU.
#
# The recorded fault (`bf16_adapter_generation_replacement_is_isolated_and_freed_rocm` panicking with
# `Device(Poisoned)`, kernel log `page fault ... address 0 ... SQC (data)`) happened once while the whole
# ROCm lane ran, so the row alone is not the shape: the merged-weight reference run and the
# adapter-replacement run share the process, the binary and the box with their neighbours. This harness
# repeats that neighbourhood under the GPU lock, for a duration that beats the earlier probes, and
# keeps the kernel log of each run so a fault leaves the kernel's own account.
#
#   duration   nextest's stress duration (default `$POOT_STRESS_DURATION` or 20m). Every iteration runs
#              the whole selection again.
#   POOT_STRESS_ROWS
#              `fast` (default): the 17 rows of the first recorded neighbourhood probe, the recorded row
#              among them, so an iteration is ~8 s and a run holds hundreds of them.
#              `binary`: every `driver::device_tests` ROCm row (117), the pressure the lane itself has.
#   POOT_STRESS_OUT
#              where the run's evidence goes (default: a fresh `mktemp -d`); holds the nextest log, the
#              kernel-log window and its delta, and the metadata.
#
# Run it inside the devshell: `nix develop -c scripts/rocm-1659-stress.sh 30m`. It takes
# `/tmp/poot-gpu.lock` for the whole run (one lane command per hold) and a private kernel cache under
# `$POOT_STRESS_OUT` (a run compiles kernels, and the shared cache may hold another checkout's).
# A detected fault does not make the script exit non-zero by itself: read `klog-delta.txt`. The window is
# the whole box's, so another lane's GPU process (or a row of ours) appears in it too; the `Process` line
# and its pid say whose it is. The nextest exit status is the script's.
set -uo pipefail

duration="${1:-${POOT_STRESS_DURATION:-20m}}"
[ -n "$duration" ] || { echo "usage: $0 [duration]" >&2; exit 2; }

# The first recorded neighbourhood probe (receipts/1659-rocm-adapter-fault/round3/hunt/combo): the rows
# a..b of the driver binary, the recorded one among them.
fast_rows=(
  a_chain_over_a_hosted_gather_is_refused_at_prepare_rocm
  a_deepseek4_chunk_that_is_not_a_granule_multiple_is_refused_before_any_executable_rocm
  a_deepseek4_prompt_of_ten_runs_as_prefill_eight_and_two_decode_steps_rocm
  a_guided_row_takes_the_adjusted_head_for_the_whole_step_rocm
  a_nan_deepseek4_hash_router_weight_is_a_typed_validation_fault_rocm
  a_nan_deepseek4_router_weight_is_a_typed_validation_fault_rocm
  a_nan_glm53_flash_router_weight_is_a_typed_validation_fault_rocm
  a_nan_minimax_router_weight_is_a_typed_validation_fault_rocm
  a_nan_router_weight_is_a_typed_validation_fault_rocm
  a_refused_shape_is_typed_before_any_dispatch_rocm
  a_tied_decode_chains_and_equals_stepwise_decode_rocm
  adapter_generation_replacement_is_isolated_and_freed_rocm
  an_overflow_is_refused_by_the_sampler_without_the_detector_rocm
  an_unsupported_request_is_the_same_variant_for_two_families_rocm
  attached_device_limit_refuses_an_oversized_constant_rocm
  bert_encode_matches_the_oracle_whatever_the_padding_rocm
  bf16_adapter_generation_replacement_is_isolated_and_freed_rocm
)

rows="${POOT_STRESS_ROWS:-fast}"
case "$rows" in
  fast)
    pattern="^driver::device_tests::("
    separator=""
    for name in "${fast_rows[@]}"; do
      pattern+="$separator$name"
      separator="|"
    done
    pattern+=")$"
    ;;
  binary)
    pattern="^driver::device_tests::.*_rocm$"
    ;;
  *)
    echo "POOT_STRESS_ROWS must be fast or binary, not '$rows'" >&2
    exit 2
    ;;
esac
selection="binary_id(=poot-llm) & test(/$pattern/)"

out="${POOT_STRESS_OUT:-$(mktemp -d "${TMPDIR:-/tmp}/poot-1659-stress.XXXXXX")}"
mkdir -p "$out"
chmod 700 "$out"
cache="$out/kernel-cache"
mkdir -p "$cache"
chmod 700 "$cache"
log="$out/nextest.log"
klog_before="$out/klog-before.txt"
klog_after="$out/klog-after.txt"
klog_delta="$out/klog-delta.txt"
metadata="$out/run.txt"

{
  echo "started $(date -Is)"
  echo "duration $duration"
  echo "rows $rows"
  echo "selection $selection"
  echo "kernel cache $cache"
  git rev-parse HEAD
} | tee "$metadata"

# The kernel log's own account of the window: `dmesg` is usually restricted; the journal's kernel
# records are not.
journal_start=$(date -Is)
journalctl -k --no-pager -o short-iso >"$klog_before"

exec 9>/tmp/poot-gpu.lock
flock 9
echo "holding /tmp/poot-gpu.lock"

status=0
POOT_KERNEL_CACHE_DIR="$cache" \
  cargo nextest run --profile device-rocm --no-fail-fast --lib --bins --tests \
  --stress-duration "$duration" -p poot-llm -E "$selection" 2>&1 | tee "$log" || status=$?

journalctl -k --no-pager -o short-iso >"$klog_after"
# Only the window's lines: the before snapshot is context, not a filter over identical messages.
journalctl -k --since "$journal_start" --no-pager -o short-iso >"$klog_delta"
iterations=$(grep -c 'Stress test iteration' "$log" || true)
echo "finished $(date -Is) after $iterations iterations, nextest status $status" | tee -a "$metadata"
echo "kernel-log delta $klog_delta:"
if [ -s "$klog_delta" ]; then
  grep -E 'page fault|ring .*timeout|device wedged|Process poot_|Dumping IP State' "$klog_delta" || cat "$klog_delta"
else
  echo "  (no kernel line in the window)"
fi
echo "evidence $out"
exit "$status"
