//! The persisted half of a `bench` job: its immutable spec and the progress the scheduler keeps in
//! `jobs.payload_json`, and the per-pod facts a bench job reads and records (models present, runner build).
//! ADR-0121 stage 3, design 4.2, 5.4, 6.3.

use rusqlite::{OptionalExtension, params};
use serde::{Deserialize, Serialize};

use crate::db::pool::UploadSpec;
use crate::db::{Db, PoolJob, Result};
use crate::hardware::Hardware;

/// Where a leased `bench` job is: setup runs `Upload`, `Download` and `Convert` (job state `setup`), the sweep and
/// its gather run in `Sweep` (job state `running`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum BenchPhase {
    #[default]
    Upload,
    Download,
    Convert,
    Sweep,
}

/// JSON stored in `jobs.payload_json` for `kind = 'bench'`: the job's spec as `run` wrote it, then the progress of
/// its current attempt as the scheduler advances it.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct BenchJobPayload {
    /// Manifest id of the model.
    pub(crate) model: String,
    pub(crate) hf_repo: String,
    #[serde(default)]
    pub(crate) hf_include: Vec<String>,
    #[serde(default)]
    pub(crate) hf_revision: Option<String>,
    /// The model's directory on the pod (`<models root>/<dir name>`).
    pub(crate) model_dir: String,
    /// The file under `model_dir` that shows the weights are there.
    pub(crate) weights_marker: String,
    /// Whether llama.cpp needs an f16 GGUF converted on the pod.
    #[serde(default)]
    pub(crate) needs_gguf: bool,
    pub(crate) scenario: String,
    /// `<ref>=<short sha>` of the poot runner under test.
    pub(crate) git_ref: String,
    /// `sha256:` digest of the pod image, recorded in every result's `env.json`.
    pub(crate) image_digest: String,
    pub(crate) models_root: String,
    /// Seconds one repeat of the sweep may take.
    pub(crate) sweep_timeout_s: u64,
    /// The runner binary, the harness bundle and the Hugging Face token to put on the pod.
    #[serde(default)]
    pub(crate) uploads: Vec<UploadSpec>,
    /// SHA-256 of the runner binary every pod must run (`StaleBinary` otherwise).
    pub(crate) runner_sha: String,
    /// The local results root the sets are gathered into.
    pub(crate) results_dir: String,
    /// The local harness directory whose identity rule every gathered row must pass.
    pub(crate) harness_dir: String,
    pub(crate) ssh_key: String,
    /// The local file the job's progress lines are appended to (what `run` follows).
    pub(crate) log_path: String,
    /// `--extend-set`: the job adds repeats to sets measured elsewhere, so a host of another identity is refused.
    #[serde(default)]
    pub(crate) extend_set: bool,
    /// Optional explicit poot backend override (`ptx`, `rocm`, `vulkan`, `wgpu`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) backend: Option<String>,
    /// Optional framework filter (`poot`, `llamacpp`, `vllm`, or comma-separated list).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) framework: Option<String>,
    /// Optional single concurrency level filter for serving scenarios.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) concurrency: Option<u32>,
    /// True when the scenario is a persistent-server scenario executed directly by `/root/poot-orchestrator bench-worker` on the pod (zero Python runner scripts).
    #[serde(default)]
    pub(crate) native_serve: bool,

    /// The lease the progress below belongs to; a new lease starts the attempt over.
    #[serde(default)]
    pub(crate) attempt_token: i64,
    /// Current phase of the attempt.
    #[serde(default)]
    pub(crate) phase: BenchPhase,
    /// Unix second the current phase's session started (the sweep's timeout runs from it).
    #[serde(default)]
    pub(crate) phase_started_at: i64,
    /// The detached session of the current phase has been started.
    #[serde(default)]
    pub(crate) session_started: bool,
    /// Retries of the current step after a transient failure (at most [`MAX_TRANSIENT_RETRIES`]).
    #[serde(default)]
    pub(crate) transient_retries: u32,
    /// Do not retry the current step before this unix second (the step's backoff).
    #[serde(default)]
    pub(crate) step_not_before: i64,
    /// Pods on which the model's setup has already been redone once.
    #[serde(default)]
    pub(crate) setup_redone_on: Vec<String>,
    /// Pods discarded because a setup fault repeated after the redo.
    #[serde(default)]
    pub(crate) setup_fault_pods: Vec<String>,
    /// Times the runner on a pod was found stale after an upload of this attempt.
    #[serde(default)]
    pub(crate) stale_retries: u32,
    /// Bytes of the sweep log already read.
    #[serde(default)]
    pub(crate) log_offset: u64,
    /// Unix seconds of the last incremental gather, partial mirror and GPU probe of the sweep.
    #[serde(default)]
    pub(crate) last_gather_at: i64,
    #[serde(default)]
    pub(crate) last_gpu_probe_at: i64,
    /// First unix second at which the pod stopped answering ssh (`PodLost` after the grace).
    #[serde(default)]
    pub(crate) unreachable_since: Option<i64>,
    /// Unix second a `LocalFault` hold of this attempt ends (design 6.3: the job is paused and its lease
    /// kept for at most 30 minutes while results that may exist only on the pod can be pulled by hand);
    /// `None` while the job is not holding.
    #[serde(default)]
    pub(crate) local_fault_hold_until: Option<i64>,
}

/// The `detail` of a fetch operation whose set was committed (or refused) locally.
pub(crate) const OPERATION_PROMOTED: &str = "promoted";

/// The results directories of `repeats` repeats of the set stem `stem`: the stem itself for one repeat, else
/// `<stem>-r1` .. `-rN`, each a valid `bench compare` input.
pub(crate) fn repeat_dirs(stem: &str, repeats: u32) -> Vec<String> {
    if repeats == 1 {
        vec![stem.to_string()]
    } else {
        (1..=repeats).map(|n| format!("{stem}-r{n}")).collect()
    }
}

/// Retries of one step after a transient failure before it is a setup fault (design 6.3: 5 per step).
pub(crate) const MAX_TRANSIENT_RETRIES: u32 = 5;

impl BenchJobPayload {
    /// Start the attempt of lease `token` over: the phases begin again, what earlier attempts learned about pods
    /// (setup faults) stays.
    pub(crate) fn begin_attempt(&mut self, token: i64) {
        self.attempt_token = token;
        self.phase = BenchPhase::Upload;
        self.phase_started_at = 0;
        self.session_started = false;
        self.transient_retries = 0;
        self.step_not_before = 0;
        self.stale_retries = 0;
        self.log_offset = 0;
        self.last_gather_at = 0;
        self.last_gpu_probe_at = 0;
        self.unreachable_since = None;
        self.local_fault_hold_until = None;
    }

    /// Move on to `phase`: its session has not started and no retry is pending.
    pub(crate) fn enter(&mut self, phase: BenchPhase) {
        self.phase = phase;
        self.session_started = false;
        self.transient_retries = 0;
        self.step_not_before = 0;
        self.phase_started_at = 0;
        self.log_offset = 0;
    }
}

impl PoolJob {
    pub(crate) fn bench_payload(&self) -> Result<BenchJobPayload> {
        Ok(serde_json::from_str(&self.payload_json)?)
    }
}

impl Db {
    /// Update `repeats_gathered` and `set_id` for a local workstation benchmark job (`class_id = "local"`).
    pub(crate) fn record_local_job_sets(
        &self,
        job_id: &str,
        set_id: Option<&str>,
        repeats_gathered: u32,
        now: i64,
    ) -> Result<()> {
        self.conn.execute(
            "UPDATE jobs
             SET repeats_gathered = ?2,
                 set_id = COALESCE(?3, set_id),
                 updated_at = ?4
             WHERE id = ?1",
            params![job_id, repeats_gathered, set_id, now],
        )?;
        Ok(())
    }
}

impl Db {
    /// Replace a job's `payload_json` (the scheduler is the only writer after submission).
    pub(crate) fn save_bench_payload(
        &self,
        job_id: &str,
        payload: &BenchJobPayload,
        now: i64,
    ) -> Result<()> {
        self.conn.execute(
            "UPDATE jobs SET payload_json = ?2, updated_at = ?3 WHERE id = ?1",
            params![job_id, serde_json::to_string(payload)?, now],
        )?;
        Ok(())
    }

    /// Record a job's result set, pinned host identity and repeats gathered so far.
    pub(crate) fn update_job_progress(
        &self,
        job_id: &str,
        set_id: &str,
        host_identity: Option<&Hardware>,
        repeats_gathered: u32,
        now: i64,
    ) -> Result<()> {
        let host_json = host_identity.map(serde_json::to_string).transpose()?;
        self.conn.execute(
            "UPDATE jobs
             SET set_id = ?2, host_identity = ?3, repeats_gathered = ?4, updated_at = ?5
             WHERE id = ?1",
            params![job_id, set_id, host_json, repeats_gathered, now],
        )?;
        Ok(())
    }

    /// Record the SHA-256 of the runner installed on `pod_id`.
    pub(crate) fn set_pod_runner_sha(&self, pod_id: &str, runner_sha: &str) -> Result<()> {
        self.conn.execute(
            "UPDATE pods SET runner_sha = ?2 WHERE id = ?1",
            params![pod_id, runner_sha],
        )?;
        Ok(())
    }

    /// Delete the failed and cancelled operation rows of a lease so the step that owned them can be retried.
    pub(crate) fn forget_failed_operations(&self, job_id: &str, lease_token: i64) -> Result<()> {
        self.conn.execute(
            "DELETE FROM operations
             WHERE job_id = ?1 AND lease_token = ?2 AND state IN ('failed', 'cancelled')",
            params![job_id, lease_token],
        )?;
        Ok(())
    }

    /// The pods on which `job_id` already had a charged failure with `failure_key` (one entry per failure).
    pub(crate) fn charged_failure_pods(
        &self,
        job_id: &str,
        failure_key: &str,
    ) -> Result<Vec<Option<String>>> {
        let mut stmt = self.conn.prepare(
            "SELECT pod_id FROM job_attempts
             WHERE job_id = ?1 AND failure_key = ?2 AND charged = 1 ORDER BY id",
        )?;
        let rows = stmt
            .query_map(params![job_id, failure_key], |row| row.get(0))?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(rows)
    }

    /// Mark a fetch operation as promoted into the results root (it is not looked at again).
    pub(crate) fn mark_operation_promoted(&self, op_id: i64) -> Result<()> {
        self.conn.execute(
            "UPDATE operations SET detail = ?2 WHERE id = ?1",
            params![op_id, OPERATION_PROMOTED],
        )?;
        Ok(())
    }

    pub(crate) fn pod_models(&self, pod_id: &str) -> Result<Vec<String>> {
        let json: Option<String> = self
            .conn
            .query_row(
                "SELECT models_json FROM pods WHERE id = ?1",
                params![pod_id],
                |row| row.get(0),
            )
            .optional()?;
        Ok(json
            .as_deref()
            .and_then(|text| serde_json::from_str(text).ok())
            .unwrap_or_default())
    }

    /// Whether `pod_id` has the weights of `model` on its disk, as earlier jobs recorded.
    pub(crate) fn pod_has_model(&self, pod_id: &str, model: &str) -> Result<bool> {
        Ok(self.pod_models(pod_id)?.iter().any(|m| m == model))
    }

    /// Record that `model`'s weights are on `pod_id` (`present`) or are not (a setup fault found them missing).
    pub(crate) fn set_pod_model_present(
        &self,
        pod_id: &str,
        model: &str,
        present: bool,
    ) -> Result<()> {
        let mut models = self.pod_models(pod_id)?;
        models.retain(|m| m != model);
        if present {
            models.push(model.to_string());
            models.sort();
        }
        self.conn.execute(
            "UPDATE pods SET models_json = ?2 WHERE id = ?1",
            params![pod_id, serde_json::to_string(&models)?],
        )?;
        Ok(())
    }
}
