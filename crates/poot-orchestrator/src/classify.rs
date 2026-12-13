//! The failure classifiers of the taxonomy (design 6.3, POOT-1351): which text is a host CUDA fault, which is a
//! model missing from the pod, and what identifies one failure for the identical-failure count. They read text
//! the pod wrote (a log tail, a result row) and decide a [`crate::db::attempts::FailureCause`]; nothing here
//! touches a pod, a database or a clock.

use std::path::Path;

use crate::gather::GatherResult;

/// A failure on THIS machine (a name the orchestrator cannot parse, a file it cannot write), not the pod's: the pod
/// is fine and may hold the only copy of the results. It is never retried or counted toward the identical
/// failures: the job pauses and the pod is kept so the results can be pulled by hand.
#[derive(Debug, thiserror::Error)]
#[error("{0}")]
pub(crate) struct LocalFault(pub(crate) String);

/// The host cannot run CUDA for this image (its driver is older than the image's runtime, or it has no usable
/// GPU). That is the pod's fault, not the work's: the pod is replaced and the failure is not charged.
#[derive(Debug, thiserror::Error)]
#[error("host CUDA fault: {0}")]
pub(crate) struct HostFault(pub(crate) String);

/// A repeat in which no row measured anything and a row says the model's files are not on the pod: the pod was
/// not (fully) set up. Repeating the sweep cannot fix it; running the model's setup again can.
#[derive(Debug, thiserror::Error)]
#[error("setup fault: {0}")]
pub(crate) struct SetupFault(pub(crate) String);

/// Error text of a CUDA driver/runtime incompatibility or a host with no usable GPU, lower-cased. A cell's own
/// failure (a model that does not load, an out-of-memory) is none of these.
const HOST_FAULT_MARKERS: [&str; 7] = [
    "cuda driver version is insufficient for cuda runtime version",
    "cudaerrorinsufficientdriver",
    "cuda_error_insufficient_driver",
    "cuinit failed",
    "cuda_error_no_device",
    "no cuda-capable device is detected",
    "unsatisfied condition: cuda>=",
];

/// Is `text` (a failure message, a log tail) a host CUDA fault? Returns the marker it matched.
pub(crate) fn host_fault_in(text: &str) -> Option<HostFault> {
    let lower = text.to_lowercase();
    HOST_FAULT_MARKERS
        .iter()
        .find(|marker| lower.contains(*marker))
        .map(|marker| HostFault((*marker).to_string()))
}

/// Error text of a row whose model is not on the pod, lower-cased. A cell's own failure is none of these.
const SETUP_FAULT_MARKERS: [&str; 2] = ["no such file or directory", "failed to load model"];

/// Is `text` (a row's error) a missing-model error? Returns the marker it matched. A missing file only counts when
/// the text names a path under a `models/` directory (every runner prints the model path it failed to open), so a
/// missing runner binary or harness file is not taken for a missing model.
pub(crate) fn setup_fault_in(text: &str) -> Option<SetupFault> {
    let lower = text.to_lowercase();
    if !lower.contains("models/") {
        return None;
    }
    SETUP_FAULT_MARKERS
        .iter()
        .find(|marker| lower.contains(*marker))
        .map(|marker| SetupFault((*marker).to_string()))
}

/// What identifies a failure for the identical-failure count: the model, where it happened and the first line of
/// what went wrong without its digits (pod ids and numbers are not part of it).
pub(crate) fn failure_key(model: &str, phase: &str, detail: &str) -> String {
    let line = detail.lines().next().unwrap_or("");
    let kind: String = line
        .chars()
        .filter(|c| !c.is_ascii_digit())
        .take(80)
        .collect();
    format!("{model}|{phase}|{kind}")
}

/// Is `text` (a download log tail) a hiccup with the pod answering, not a missing or forbidden repo? An HF
/// 5xx or 429, a dropped connection or a timeout is; a 401, 403 or 404 is not (design 6.3 `Transient`).
pub(crate) fn transient_download_failure(text: &str) -> bool {
    let lower = text.to_lowercase();
    const PERMANENT: [&str; 3] = ["401", "403", "404"];
    const TRANSIENT: [&str; 9] = [
        "429",
        "500 server error",
        "502",
        "503",
        "504",
        "connection reset",
        "connection error",
        "timed out",
        "temporary failure in name resolution",
    ];
    if PERMANENT.iter().any(|code| {
        lower.contains(&format!("{code} client error")) || lower.contains(&format!("error {code}"))
    }) {
        return false;
    }
    TRANSIENT.iter().any(|marker| lower.contains(marker))
}

/// Number of identical failures of one repeat on fresh hosts after which it is recorded as failed.
pub(crate) const IDENTICAL_FAILURES_LIMIT: u32 = 3;

/// Write `dir` as a complete result set holding one failed row, so a later pod skips the repeat and the set
/// stays complete: the repeat failed deterministically (design 6.3 `BenchDeterministic`).
pub(crate) fn record_failed_cell(
    results: &Path,
    dir: &str,
    model: &str,
    scenario: &str,
    reason: &str,
) -> GatherResult<()> {
    // Its only row is an error, so it is a failed set (see `gather::failed_dir`).
    let set = crate::gather::failed_dir(results).join(crate::gather::canonical_dir(dir, None)?);
    std::fs::create_dir_all(&set)?;
    let row = serde_json::json!({
        "framework": "poot",
        "model": model,
        "scenario": scenario,
        "status": "error",
        "reason": format!(
            "recorded by the orchestrator after the same failure on two distinct hosts or {IDENTICAL_FAILURES_LIMIT} times on one: {reason}"
        ),
    });
    std::fs::write(set.join("results.jsonl"), format!("{row}\n"))?;
    std::fs::write(
        set.join("env.json"),
        serde_json::json!({ "note": "recorded by the orchestrator, not measured" }).to_string(),
    )?;
    std::fs::write(
        set.join("report.md"),
        format!("{model} / {scenario}: failed, recorded after repeated identical failures.\n"),
    )?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Each known driver/runtime incompatibility text is a host fault; an ordinary model-load error and a cell's own
    /// out-of-memory are not. Mutation: drop a marker from `HOST_FAULT_MARKERS` and its row goes red; match
    /// "cuda" alone and the last rows go red.
    #[test]
    fn the_known_cuda_driver_failures_are_host_faults_and_a_model_error_is_not() {
        for text in [
            "RuntimeError: CUDA driver version is insufficient for CUDA runtime version",
            "cudaErrorInsufficientDriver: CUDA driver version is insufficient",
            "CUDA_ERROR_INSUFFICIENT_DRIVER",
            "ptx runtime: cuInit failed: CUDA_ERROR_NO_DEVICE",
            "DriverError(CUDA_ERROR_NO_DEVICE)",
            "RuntimeError: No CUDA-capable device is detected",
            "nvidia-container-cli: requirement error: unsatisfied condition: cuda>=13.0",
        ] {
            assert!(host_fault_in(text).is_some(), "{text}");
        }
        for text in [
            "Error: failed to load model /root/models/x.gguf: invalid magic",
            "CUDA out of memory. Tried to allocate 2.00 GiB",
            "alloc_storage element count 7200034561 exceeds the native u32 kernel-length ABI",
            "cuda 13.0 toolkit found",
            "",
        ] {
            assert!(host_fault_in(text).is_none(), "{text}");
        }
    }

    /// A missing file is a missing model only when it names a path under `models/`: a missing runner binary or
    /// harness file is not. Mutation: drop the `models/` condition in `setup_fault_in` and the second row goes red.
    #[test]
    fn only_a_missing_model_path_is_a_setup_fault() {
        assert!(
            setup_fault_in("load /root/models/qwen3-4b: No such file or directory (os error 2)")
                .is_some()
        );
        assert!(setup_fault_in("FileNotFoundError: [Errno 2] No such file or directory: '/root/models/q/config.json'").is_some());
        assert!(
            setup_fault_in("spawn /root/poot-bench-runner: No such file or directory (os error 2)")
                .is_none()
        );
        assert!(setup_fault_in("CUDA out of memory").is_none());
    }

    /// Pod ids and numbers are not part of a failure's identity; the model and the phase are.
    #[test]
    fn a_failure_key_ignores_digits_but_not_the_model_or_phase() {
        let a = failure_key("m", "sweep", "sweep FAILED (SWEEP_EXIT=1) on pod 123");
        let b = failure_key("m", "sweep", "sweep FAILED (SWEEP_EXIT=2) on pod 456");
        assert_eq!(a, b);
        assert_ne!(
            a,
            failure_key("n", "sweep", "sweep FAILED (SWEEP_EXIT=1) on pod 123")
        );
        assert_ne!(
            a,
            failure_key("m", "setup", "sweep FAILED (SWEEP_EXIT=1) on pod 123")
        );
    }

    /// A Hugging Face 5xx or 429 or a dropped connection is a hiccup to retry; a forbidden or missing repo is not.
    #[test]
    fn download_hiccups_are_transient_and_permanent_refusals_are_not() {
        for text in [
            "huggingface_hub.errors.HfHubHTTPError: 429 Client Error: Too Many Requests",
            "503 Server Error: Service Unavailable for url",
            "ConnectionResetError: Connection reset by peer",
            "ReadTimeout: HTTPSConnectionPool: Read timed out.",
        ] {
            assert!(transient_download_failure(text), "{text}");
        }
        for text in [
            "401 Client Error: Unauthorized for url (gated repo)",
            "huggingface_hub.errors.RepositoryNotFoundError: 404 Client Error",
            "403 Client Error: Forbidden",
            "disk quota exceeded",
        ] {
            assert!(!transient_download_failure(text), "{text}");
        }
    }
}
