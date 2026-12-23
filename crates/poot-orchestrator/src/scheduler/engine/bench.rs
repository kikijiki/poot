//! `Bench` job lease execution: upload, model setup, the sweep, the incremental gather and the failure policy of
//! design 6.3 (ADR-0121 stage 3). A leased bench job is advanced by one [`Scheduler::handle_advance_bench`] call per
//! tick; every call does short bounded work, and anything long (uploads, set copies, downloads, the sweep) is a
//! background transfer or a detached `tmux` session that later ticks poll.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Result, anyhow};

use crate::classify::{
    HostFault, IDENTICAL_FAILURES_LIMIT, failure_key, host_fault_in, record_failed_cell,
    transient_download_failure,
};
use crate::clock::Timestamp;
use crate::db::attempts::{AttemptEnd, FailureCause, NewAttempt};
use crate::db::bench::{
    BenchJobPayload, BenchPhase, MAX_TRANSIENT_RETRIES, OPERATION_PROMOTED, repeat_dirs,
};
use crate::db::pool::NewOperation;
use crate::db::{JobState, Lease, LeaseState, OperationKind, OperationState, PoolJob, PoolPod};
use crate::gather::{self, POD_RESULTS, Promotion};
use crate::hardware::Hardware;
use crate::logging::{format_error_chain, log};
use crate::runpod::{SpendGuard, SpendPolicy};
use crate::shell::{
    Detached, PREPARE_STALE_EXIT, PodError, PodOp, PodReply, PodShell, SessionState, SweepSpec,
};

use super::super::decide::{DEFAULT_IDLE_TTL_SECS, idle_pod_deadline};
use super::super::transfers::FetchJob;
use super::uploads::UploadProgress;
use super::{SHORT_OP_TIMEOUT, Scheduler};

/// How long a pod may stay unreachable over ssh before it counts as lost (design 6.3).
const SSH_GRACE_SECS: i64 = 10 * 60;

/// Seconds between the sweep's incremental gathers and live-results mirrors.
const GATHER_INTERVAL_SECS: i64 = 120;

/// Seconds between the sweep's checks that the pod still lists its GPU.
const GPU_PROBE_INTERVAL_SECS: i64 = 300;

/// Backoff before a repeat that failed flakily is retried on the same pod (design 6.3: 30 s).
const FLAKY_BACKOFF_SECS: i64 = 30;

/// Backoff before a job that discarded a pod after a setup fault competes for another (design 6.3: 30 s).
const SETUP_BACKOFF_SECS: i64 = 30;

/// How much of a log's tail a failure is classified from.
const LOG_TAIL_BYTES: u64 = 16 * 1024;

/// How long a `LocalFault` pauses the job and keeps its lease before the hard-stop order for its pod
/// (design 6.3: at most 30 minutes; results may exist only on the pod).
const LOCAL_FAULT_HOLD_SECS: i64 = 30 * 60;

/// The most a progress read takes from a sweep log in one tick.
const PROGRESS_CHUNK_BYTES: u64 = 64 * 1024;

/// What one step of a leased bench job decided.
enum Step {
    /// Nothing to do until a later tick.
    Wait,
    /// The step is finished: run the next one on this tick.
    Next,
    /// Every repeat is gathered.
    Done,
    /// The attempt failed.
    Fail(Failure),
}

/// A failure of one attempt, before the taxonomy decides what it costs.
enum Failure {
    /// The pod is at fault (design 6.3 `HostFault`, `PodLost`, `Unhealthy`): replace it, nothing is charged.
    Pod(FailureCause, String),
    /// The model is not on the pod (`SetupFault`).
    Setup(String),
    /// A hiccup with the pod answering (`Transient`).
    Transient(String),
    /// A repeat failed (`BenchFlaky` or `BenchDeterministic`).
    Repeat(String),
    /// This machine failed (`LocalFault`).
    Local(String),
    /// The runner on the pod is not the pinned build (`StaleBinary`).
    Stale(String),
}

/// Everything one advance of a leased bench job works with.
struct Ctx {
    pod: PoolPod,
    job: PoolJob,
    lease: Lease,
    payload: BenchJobPayload,
    shell: Box<dyn PodShell>,
    now_s: i64,
    /// `<set id>-<model>`: the stem of the job's result sets.
    stem: String,
    /// The pod-side names of the job's repeats, in order.
    dirs: Vec<String>,
    results: PathBuf,
}

impl Ctx {
    fn session(&self, kind: &str) -> String {
        format!("bench-{kind}-{}", self.lease.token)
    }

    fn log_path(&self, kind: &str) -> String {
        format!("/tmp/poot-bench-{kind}-{}.log", self.lease.token)
    }

    /// The repeats (1-based) whose set is already gathered here.
    fn present(&self) -> Vec<u32> {
        gather::repeats_present(&self.results, &self.dirs)
    }

    fn gathered(&self) -> u32 {
        self.present().len() as u32
    }
}

/// Run `op` on the pod; a failure that is not an answer is turned into the [`Step`] that handles it.
macro_rules! pod_op {
    ($self:expr, $ctx:expr, $op:expr) => {
        match $self.run_op($ctx, $op) {
            Ok(reply) => reply,
            Err(step) => return Ok(step),
        }
    };
}

impl Scheduler<'_> {
    /// Advance a leased `bench` job by one tick.
    pub(super) fn handle_advance_bench(
        &mut self,
        pod_id: &str,
        job_id: &str,
        token: i64,
        now_s: i64,
    ) -> Result<()> {
        let (Some(pod), Some(job), Some(lease)) = (
            self.db.pool_pod(pod_id)?,
            self.db.job(job_id)?,
            self.db.lease_by_token(token)?,
        ) else {
            return Ok(());
        };
        let mut payload = job.bench_payload()?;
        if payload.attempt_token != token {
            payload.begin_attempt(token);
        }
        let stem = job
            .set_id
            .clone()
            .ok_or_else(|| anyhow!("bench job {job_id} has no result-set stem"))?;
        let dirs = repeat_dirs(&stem, job.repeats);
        let shell = self.shells.shell_for(&pod, &payload.ssh_key)?;
        let mut ctx = Ctx {
            pod,
            lease,
            results: PathBuf::from(&payload.results_dir),
            payload,
            shell,
            now_s,
            stem,
            dirs,
            job,
        };

        let step = if let Some(hold_until) = ctx.payload.local_fault_hold_until {
            // The job is paused under a LocalFault hold (design 6.3): the lease stays, no step advances,
            // and the hold ends by the hard-stop order of `end_local_fault_hold`.
            match self.local_fault_hold(&mut ctx, hold_until)? {
                Some(reason) => self.end_local_fault_hold(&mut ctx, &reason)?,
                None => Step::Wait,
            }
        } else {
            self.bench_step(&mut ctx)?
        };
        match step {
            Step::Wait | Step::Next => {}
            Step::Done => self.bench_done(&mut ctx)?,
            Step::Fail(failure) => self.apply_failure(&mut ctx, failure)?,
        }
        // The job may have left this lease (done, failed, requeued): only a live bench lease keeps progress.
        if self
            .db
            .job(job_id)?
            .is_some_and(|j| j.lease_token == Some(token) && !j.state.is_terminal())
        {
            self.db.save_bench_payload(job_id, &ctx.payload, now_s)?;
        }
        Ok(())
    }

    /// Run phases until one has to wait for a later tick.
    fn bench_step(&mut self, ctx: &mut Ctx) -> Result<Step> {
        if ctx.job.state == JobState::Queued {
            return Ok(Step::Wait);
        }
        // The attempt may never run past the budget the pod's deadline was set from.
        if ctx.now_s >= ctx.lease.granted_at + ctx.job.budget_s
            && let Some(step) = self.stop_sessions_and_time_out(ctx)?
        {
            return Ok(step);
        }
        loop {
            let step = match ctx.payload.phase {
                BenchPhase::Upload => self.step_upload(ctx)?,
                BenchPhase::Download => self.step_download(ctx)?,
                BenchPhase::Convert => self.step_convert(ctx)?,
                BenchPhase::Sweep => self.step_sweep(ctx)?,
            };
            if !matches!(step, Step::Next) {
                return Ok(step);
            }
        }
    }

    /// Past its budget the sweep is stopped and the overrun is a failed repeat (nothing about the pod is wrong).
    fn stop_sessions_and_time_out(&mut self, ctx: &mut Ctx) -> Result<Option<Step>> {
        for kind in ["dl", "convert", "sweep"] {
            let _ = ctx.shell.run(
                PodOp::StopSession(&ctx.session(kind)),
                self.clock.deadline(SHORT_OP_TIMEOUT),
            );
        }
        Ok(Some(Step::Fail(Failure::Repeat(format!(
            "job budget of {}s exceeded",
            ctx.job.budget_s
        )))))
    }

    /// Run one op; map what is not an answer to the step that deals with it. Time on the pod's side is bounded by
    /// the short-op deadline, and ssh trouble is waited out for [`SSH_GRACE_SECS`].
    fn run_op(&self, ctx: &mut Ctx, op: PodOp<'_>) -> std::result::Result<PodReply, Step> {
        match ctx.shell.run(op, self.clock.deadline(SHORT_OP_TIMEOUT)) {
            Ok(reply) => {
                ctx.payload.unreachable_since = None;
                Ok(reply)
            }
            Err(PodError::Unreachable(why)) => {
                let since = *ctx.payload.unreachable_since.get_or_insert(ctx.now_s);
                if ctx.now_s - since >= SSH_GRACE_SECS {
                    Err(Step::Fail(Failure::Pod(
                        FailureCause::PodLost,
                        format!("ssh unreachable beyond the {SSH_GRACE_SECS}s grace: {why}"),
                    )))
                } else {
                    Err(Step::Wait)
                }
            }
            Err(PodError::Timeout) => Err(Step::Wait),
            Err(PodError::HostFault(why)) => {
                Err(Step::Fail(Failure::Pod(FailureCause::HostFault, why)))
            }
            Err(err @ (PodError::CommandFailed { .. } | PodError::Parse(_))) => {
                Err(Step::Fail(Failure::Transient(err.to_string())))
            }
            Err(PodError::Local(why)) => Err(Step::Fail(Failure::Local(why))),
        }
    }

    // --- Upload and prepare ---

    fn step_upload(&mut self, ctx: &mut Ctx) -> Result<Step> {
        if let Some(step) = self.check_host_identity(ctx)? {
            return Ok(step);
        }
        if ctx.now_s < ctx.payload.step_not_before {
            return Ok(Step::Wait);
        }
        if ctx.job.state != JobState::Setup {
            self.db.update_leased_job_state(
                &ctx.job.id,
                &ctx.pod.id,
                ctx.lease.token,
                JobState::Setup,
                ctx.now_s,
            )?;
        }
        match self.drive_uploads(
            &ctx.pod,
            &ctx.job,
            ctx.lease.token,
            &ctx.payload.uploads,
            &ctx.payload.ssh_key,
            ctx.now_s,
        )? {
            UploadProgress::Pending => return Ok(Step::Wait),
            UploadProgress::Failed(detail) => {
                return Ok(Step::Fail(Failure::Transient(format!(
                    "upload failed: {detail}"
                ))));
            }
            UploadProgress::Done => {}
        }
        let bundle = ctx
            .payload
            .uploads
            .iter()
            .find(|u| u.remote_path.ends_with(".tar"))
            .map(|u| u.remote_path.clone())
            .ok_or_else(|| anyhow!("bench job {} uploads no harness bundle", ctx.job.id))?;
        let sha = ctx.payload.runner_sha.clone();
        match ctx.shell.run(
            PodOp::PrepareBench {
                runner_sha256: &sha,
                harness_bundle: &bundle,
            },
            self.clock.deadline(SHORT_OP_TIMEOUT),
        ) {
            Ok(_) => {}
            Err(PodError::CommandFailed { code, .. }) if code == PREPARE_STALE_EXIT => {
                return Ok(Step::Fail(Failure::Stale(format!(
                    "the runner on the pod is not sha256 {sha}"
                ))));
            }
            Err(err) => match self.classify_pod_error(ctx, err) {
                Some(step) => return Ok(step),
                None => return Ok(Step::Wait),
            },
        }
        self.db.set_pod_runner_sha(&ctx.pod.id, &sha)?;
        ctx.payload.enter(BenchPhase::Download);
        Ok(Step::Next)
    }

    /// The step a pod error of an op that is not [`Self::run_op`] maps to (`None`: wait for the next tick).
    fn classify_pod_error(&self, ctx: &mut Ctx, err: PodError) -> Option<Step> {
        let probe: std::result::Result<PodReply, PodError> = Err(err);
        match probe {
            Err(PodError::Unreachable(why)) => {
                let since = *ctx.payload.unreachable_since.get_or_insert(ctx.now_s);
                (ctx.now_s - since >= SSH_GRACE_SECS).then(|| {
                    Step::Fail(Failure::Pod(
                        FailureCause::PodLost,
                        format!("ssh unreachable beyond the {SSH_GRACE_SECS}s grace: {why}"),
                    ))
                })
            }
            Err(PodError::Timeout) => None,
            Err(PodError::HostFault(why)) => {
                Some(Step::Fail(Failure::Pod(FailureCause::HostFault, why)))
            }
            Err(err @ (PodError::CommandFailed { .. } | PodError::Parse(_))) => {
                Some(Step::Fail(Failure::Transient(err.to_string())))
            }
            Err(PodError::Local(why)) => Some(Step::Fail(Failure::Local(why))),
            Ok(_) => None,
        }
    }

    /// A job that moved pods continues only on a host equivalent to the one its first repeat ran on (design 5.4):
    /// on another host it starts over under a new set id and the old sets are set aside. An extension never does.
    fn check_host_identity(&mut self, ctx: &mut Ctx) -> Result<Option<Step>> {
        let (Some(pinned), Some(here)) = (&ctx.job.host_identity, &ctx.pod.hardware) else {
            return Ok(None);
        };
        if pinned == here {
            return Ok(None);
        }
        if ctx.payload.extend_set {
            return Ok(Some(Step::Fail(Failure::Local(format!(
                "--extend-set: this pod's host ({here}) differs from the sets' ({pinned}); \
                 sets of different hosts are different cells"
            )))));
        }
        let why = format!("the job moved from {pinned} to {here}");
        let moved = gather::orphan_sets(&ctx.results, &ctx.stem, &ctx.dirs, &why)?;
        let new_stem = new_set_stem(&ctx.job, ctx.now_s);
        log(format!(
            "scheduler: job {} restarts from repeat 1 as {new_stem} ({why}); {} set(s) set aside in {}",
            ctx.job.id,
            moved.len(),
            gather::orphan_dir(&ctx.results).display()
        ));
        self.db
            .update_job_progress(&ctx.job.id, &new_stem, None, 0, ctx.now_s)?;
        ctx.job.set_id = Some(new_stem.clone());
        ctx.job.host_identity = None;
        ctx.job.repeats_gathered = 0;
        ctx.dirs = repeat_dirs(&new_stem, ctx.job.repeats);
        ctx.stem = new_stem;
        Ok(None)
    }

    // --- Models ---

    fn step_download(&mut self, ctx: &mut Ctx) -> Result<Step> {
        if ctx.now_s < ctx.payload.step_not_before {
            return Ok(Step::Wait);
        }
        let marker = format!("{}/{}", ctx.payload.model_dir, ctx.payload.weights_marker);
        let on_pod = self.db.pod_has_model(&ctx.pod.id, &ctx.payload.model)?;
        if !ctx.payload.session_started {
            if on_pod {
                let PodReply::FileExists(exists) = pod_op!(self, ctx, PodOp::FileExists(&marker))
                else {
                    return Ok(Step::Wait);
                };
                if exists {
                    ctx.payload.enter(BenchPhase::Convert);
                    return Ok(Step::Next);
                }
                // The record says it is there and the disk says it is not: the record was wrong.
                self.db
                    .set_pod_model_present(&ctx.pod.id, &ctx.payload.model, false)?;
            }
            self.update_setup_state(ctx)?;
            let log_file = ctx.log_path("dl");
            let session = ctx.session("dl");
            // The spec is built from owned copies: `run_op` needs `&mut ctx` while the op is in flight.
            let repo = ctx.payload.hf_repo.clone();
            let revision = ctx.payload.hf_revision.clone();
            let include = ctx.payload.hf_include.clone();
            let dest = ctx.payload.model_dir.clone();
            pod_op!(
                self,
                ctx,
                PodOp::StartDetached {
                    session: &session,
                    job: Detached::Download {
                        repo: &repo,
                        revision: revision.as_deref(),
                        include: &include,
                        dest: &dest,
                        log_file: &log_file,
                    },
                }
            );
            ctx.payload.session_started = true;
            ctx.payload.phase_started_at = ctx.now_s;
            self.note(
                ctx,
                &format!("fetching {} ({})", ctx.payload.model, ctx.payload.hf_repo),
            );
            return Ok(Step::Wait);
        }
        let session = ctx.session("dl");
        let PodReply::SessionStatus(state) = pod_op!(self, ctx, PodOp::SessionStatus(&session))
        else {
            return Ok(Step::Wait);
        };
        match state {
            SessionState::Running => Ok(Step::Wait),
            SessionState::Missing => Ok(Step::Fail(Failure::Pod(
                FailureCause::PodLost,
                format!("detached session {session} disappeared"),
            ))),
            SessionState::Exited(0) => {
                let PodReply::FileExists(exists) = pod_op!(self, ctx, PodOp::FileExists(&marker))
                else {
                    return Ok(Step::Wait);
                };
                if !exists {
                    return Ok(Step::Fail(Failure::Setup(format!(
                        "model directory {} has no {} after the download",
                        ctx.payload.model_dir, ctx.payload.weights_marker
                    ))));
                }
                self.db
                    .set_pod_model_present(&ctx.pod.id, &ctx.payload.model, true)?;
                ctx.payload.enter(BenchPhase::Convert);
                Ok(Step::Next)
            }
            SessionState::Exited(code) => {
                let tail = self.tail(ctx, &ctx.log_path("dl"));
                if transient_download_failure(&tail) {
                    Ok(Step::Fail(Failure::Transient(format!(
                        "download exited {code}: {}",
                        tail.trim()
                    ))))
                } else {
                    Ok(Step::Fail(Failure::Setup(format!(
                        "download exited {code}: {}",
                        tail.trim()
                    ))))
                }
            }
        }
    }

    /// The best-effort GGUF conversion llama.cpp needs; a failure only makes its cells unsupported.
    fn step_convert(&mut self, ctx: &mut Ctx) -> Result<Step> {
        let gguf = format!("{}/{}-f16.gguf", ctx.payload.model_dir, ctx.payload.model);
        if !ctx.payload.needs_gguf {
            ctx.payload.enter(BenchPhase::Sweep);
            return Ok(Step::Next);
        }
        let session = ctx.session("convert");
        if !ctx.payload.session_started {
            let PodReply::FileExists(exists) = pod_op!(self, ctx, PodOp::FileExists(&gguf)) else {
                return Ok(Step::Wait);
            };
            if exists {
                ctx.payload.enter(BenchPhase::Sweep);
                return Ok(Step::Next);
            }
            let log_file = ctx.log_path("convert");
            let src_dir = ctx.payload.model_dir.clone();
            pod_op!(
                self,
                ctx,
                PodOp::StartDetached {
                    session: &session,
                    job: Detached::Convert {
                        src_dir: &src_dir,
                        outfile: &gguf,
                        log_file: &log_file,
                    },
                }
            );
            ctx.payload.session_started = true;
            return Ok(Step::Wait);
        }
        let PodReply::SessionStatus(state) = pod_op!(self, ctx, PodOp::SessionStatus(&session))
        else {
            return Ok(Step::Wait);
        };
        match state {
            SessionState::Running => Ok(Step::Wait),
            SessionState::Exited(0) => {
                ctx.payload.enter(BenchPhase::Sweep);
                Ok(Step::Next)
            }
            SessionState::Exited(_) | SessionState::Missing => {
                self.note(
                    ctx,
                    &format!(
                        "GGUF convert for {} failed (the llama.cpp cell will be skipped)",
                        ctx.payload.model
                    ),
                );
                ctx.payload.enter(BenchPhase::Sweep);
                Ok(Step::Next)
            }
        }
    }

    /// Setup is done when the sweep starts, not before: until then the job's state is `setup`.
    fn update_setup_state(&mut self, ctx: &mut Ctx) -> Result<()> {
        if ctx.job.state != JobState::Setup {
            self.db.update_leased_job_state(
                &ctx.job.id,
                &ctx.pod.id,
                ctx.lease.token,
                JobState::Setup,
                ctx.now_s,
            )?;
        }
        Ok(())
    }

    // --- Sweep ---

    fn step_sweep(&mut self, ctx: &mut Ctx) -> Result<Step> {
        let missing = ctx.dirs.len() as u32 - ctx.gathered();
        if missing == 0 {
            return Ok(Step::Done);
        }
        if !ctx.payload.session_started {
            return self.start_sweep(ctx);
        }
        let session = ctx.session("sweep");
        let PodReply::SessionStatus(state) = pod_op!(self, ctx, PodOp::SessionStatus(&session))
        else {
            return Ok(Step::Wait);
        };
        self.read_progress(ctx);
        match state {
            SessionState::Running => {
                let limit = ctx.payload.phase_started_at
                    + (ctx.payload.sweep_timeout_s as i64).saturating_mul(i64::from(missing));
                if ctx.now_s >= limit {
                    let _ = ctx.shell.run(
                        PodOp::StopSession(&session),
                        self.clock.deadline(SHORT_OP_TIMEOUT),
                    );
                    return Ok(Step::Fail(Failure::Repeat(format!(
                        "the sweep exceeded {}s for {missing} repeat(s)",
                        ctx.payload.sweep_timeout_s
                    ))));
                }
                self.sweep_housekeeping(ctx)
            }
            SessionState::Missing => Ok(Step::Fail(Failure::Pod(
                FailureCause::PodLost,
                format!("detached session {session} disappeared"),
            ))),
            SessionState::Exited(code) => {
                let tail = self.tail(ctx, &ctx.log_path("sweep"));
                if let Some(HostFault(marker)) = host_fault_in(&tail) {
                    return Ok(Step::Fail(Failure::Pod(
                        FailureCause::HostFault,
                        format!("host CUDA fault ({marker}) in the sweep log"),
                    )));
                }
                // Whatever finished is gathered before a failure is judged: it is not lost with the session.
                let gathered = self.gather_pass(ctx)?;
                match gathered {
                    Gather::Fail(failure) => return Ok(Step::Fail(failure)),
                    Gather::Pending => return Ok(Step::Wait),
                    Gather::Clean => {}
                }
                if ctx.gathered() == ctx.dirs.len() as u32 {
                    return Ok(Step::Done);
                }
                let detail = if code == 0 {
                    format!(
                        "the sweep exited 0 but sets {:?} are not on the pod",
                        self.missing_dirs(ctx)
                    )
                } else {
                    format!(
                        "sweep FAILED (exit {code}); last log lines:\n{}",
                        tail.trim()
                    )
                };
                Ok(Step::Fail(Failure::Repeat(detail)))
            }
        }
    }

    fn missing_dirs(&self, ctx: &Ctx) -> Vec<String> {
        ctx.dirs
            .iter()
            .filter(|dir| !gather::set_is_complete(&ctx.results, dir))
            .cloned()
            .collect()
    }

    fn start_sweep(&mut self, ctx: &mut Ctx) -> Result<Step> {
        if ctx.now_s < ctx.payload.step_not_before {
            return Ok(Step::Wait);
        }
        // A dead GPU is caught here, before a repeat starts, not after the harness swept a repeat of errors.
        match ctx
            .shell
            .run(PodOp::ProbeGpu, self.clock.deadline(SHORT_OP_TIMEOUT))
        {
            Ok(_) => {}
            Err(PodError::HostFault(why)) => {
                return Ok(Step::Fail(Failure::Pod(FailureCause::HostFault, why)));
            }
            Err(err) => {
                return Ok(self.classify_pod_error(ctx, err).unwrap_or(Step::Wait));
            }
        }
        // Repeats whose sets are here, or complete on the pod and on their way, are not run again.
        let mut skip = ctx.present();
        let listed = match ctx.shell.run(
            PodOp::ListCompleteSets(&ctx.dirs),
            self.clock.deadline(SHORT_OP_TIMEOUT),
        ) {
            Ok(PodReply::CompleteSets(sets)) => sets,
            _ => Vec::new(),
        };
        for (dir, n) in ctx.dirs.iter().zip(1u32..) {
            if listed.contains(dir) && !skip.contains(&n) {
                skip.push(n);
            }
        }
        skip.sort_unstable();
        let log_file = ctx.log_path("sweep");
        let session = ctx.session("sweep");
        let models_root = ctx.payload.models_root.clone();
        let image_digest = ctx.payload.image_digest.clone();
        let model = ctx.payload.model.clone();
        let scenario = ctx.payload.scenario.clone();
        let run_id = ctx.stem.clone();
        let repeats = ctx.job.repeats;
        let backend = ctx.payload.backend.clone();
        let framework = ctx.payload.framework.clone();
        let concurrency = ctx.payload.concurrency;
        let native_serve = ctx.payload.native_serve;
        let spec = SweepSpec {
            models_root: &models_root,
            image_digest: &image_digest,
            model: &model,
            scenario: &scenario,
            run_id: &run_id,
            repeats,
            skip_repeats: &skip,
            log_file: &log_file,
            backend: backend.as_deref(),
            framework: framework.as_deref(),
            concurrency,
            native_serve,
        };
        pod_op!(
            self,
            ctx,
            PodOp::StartDetached {
                session: &session,
                job: Detached::Sweep(spec),
            }
        );
        ctx.payload.session_started = true;
        ctx.payload.phase_started_at = ctx.now_s;
        ctx.payload.last_gather_at = ctx.now_s;
        ctx.payload.last_gpu_probe_at = ctx.now_s;
        self.db.update_leased_job_state(
            &ctx.job.id,
            &ctx.pod.id,
            ctx.lease.token,
            JobState::Running,
            ctx.now_s,
        )?;
        self.note(
            ctx,
            &format!(
                "=== sweep: {} ({session}, {} repeat(s) to run)",
                ctx.payload.model,
                ctx.job.repeats - skip.len() as u32
            ),
        );
        Ok(Step::Wait)
    }

    /// Between polls of a running sweep: copy the sets the harness finished, mirror the rows so far and check the
    /// pod still has its GPU.
    fn sweep_housekeeping(&mut self, ctx: &mut Ctx) -> Result<Step> {
        if ctx.now_s - ctx.payload.last_gpu_probe_at >= GPU_PROBE_INTERVAL_SECS {
            ctx.payload.last_gpu_probe_at = ctx.now_s;
            if let Err(PodError::HostFault(why)) = ctx
                .shell
                .run(PodOp::ProbeGpu, self.clock.deadline(SHORT_OP_TIMEOUT))
            {
                return Ok(Step::Fail(Failure::Pod(FailureCause::HostFault, why)));
            }
        }
        if ctx.now_s - ctx.payload.last_gather_at < GATHER_INTERVAL_SECS {
            return Ok(Step::Wait);
        }
        ctx.payload.last_gather_at = ctx.now_s;
        match self.gather_pass(ctx)? {
            Gather::Fail(failure) => return Ok(Step::Fail(failure)),
            Gather::Pending | Gather::Clean => {}
        }
        self.mirror(ctx);
        Ok(Step::Wait)
    }

    /// The incremental gather: ask the pod which of the missing sets are complete, copy each in the background and
    /// commit the copies that have arrived. [`Gather::Pending`] while a copy is still on its way.
    fn gather_pass(&mut self, ctx: &mut Ctx) -> Result<Gather> {
        let missing = self.missing_dirs(ctx);
        if missing.is_empty() {
            return Ok(Gather::Clean);
        }
        let ready = match ctx.shell.run(
            PodOp::ListCompleteSets(&missing),
            self.clock.deadline(SHORT_OP_TIMEOUT),
        ) {
            Ok(PodReply::CompleteSets(sets)) => sets,
            Ok(_) => Vec::new(),
            Err(PodError::Unreachable(_) | PodError::Timeout) => return Ok(Gather::Pending),
            Err(other) => {
                return Ok(Gather::Fail(Failure::Transient(other.to_string())));
            }
        };
        let (staging, rejected) = gather::side_dirs(&ctx.results);
        let harness = PathBuf::from(&ctx.payload.harness_dir);
        let mut pending = false;
        for dir in ready {
            if !missing.contains(&dir) {
                continue;
            }
            let remote = format!("{POD_RESULTS}/{dir}");
            let ops = self.db.operations_for_lease(&ctx.job.id, ctx.lease.token)?;
            let op = ops.iter().rev().find(|op| {
                op.kind == OperationKind::Fetch && op.remote_path.as_deref() == Some(&remote)
            });
            match op.map(|op| (op.id, op.state, op.detail.clone())) {
                Some((id, OperationState::Completed, detail))
                    if detail.as_deref() != Some(OPERATION_PROMOTED) =>
                {
                    self.db.mark_operation_promoted(id)?;
                    match self.promote(ctx, &staging, &rejected, &harness, &dir)? {
                        Some(failure) => return Ok(Gather::Fail(failure)),
                        None => continue,
                    }
                }
                Some((_, OperationState::Queued | OperationState::Running, _)) => pending = true,
                Some((_, OperationState::Completed, _)) => {}
                Some((_, OperationState::Failed | OperationState::Cancelled, detail)) => {
                    return Ok(Gather::Fail(Failure::Transient(format!(
                        "copy of set {dir} failed: {}",
                        detail.unwrap_or_default()
                    ))));
                }
                None => {
                    // A copy interrupted earlier left a partial directory; it is never promoted.
                    let fresh = staging.join(&dir);
                    if fresh.exists() {
                        std::fs::remove_dir_all(&fresh)?;
                    }
                    std::fs::create_dir_all(&staging)?;
                    let op_id = self.db.insert_operation(&NewOperation {
                        kind: OperationKind::Fetch,
                        pod_id: &ctx.pod.id,
                        job_id: &ctx.job.id,
                        lease_token: ctx.lease.token,
                        local_path: Some(&staging.to_string_lossy()),
                        remote_path: Some(&remote),
                        sha256: None,
                        session_name: None,
                        started_at: ctx.now_s,
                        deadline_at: ctx.now_s + 600,
                        total_bytes: 0,
                    })?;
                    self.transfers.enqueue_fetch(
                        FetchJob {
                            db_op_id: op_id,
                            pod_id: ctx.pod.id.clone(),
                            endpoint: self
                                .shells
                                .transfer_endpoint(&ctx.pod, &ctx.payload.ssh_key),
                            remote_dir: remote,
                            local_dir: staging.clone(),
                            deadline: self.clock.deadline(std::time::Duration::from_secs(600)),
                        },
                        self.clock.monotonic(),
                    );
                    pending = true;
                }
            }
        }
        Ok(if pending {
            Gather::Pending
        } else {
            Gather::Clean
        })
    }

    /// Commit the copy of `dir` a fetch left in staging; the failure it records, if any.
    fn promote(
        &mut self,
        ctx: &mut Ctx,
        staging: &Path,
        rejected: &Path,
        harness: &Path,
        dir: &str,
    ) -> Result<Option<Failure>> {
        let check = |set: &Path| -> crate::gather::GatherResult<Vec<String>> {
            (self.cfg.identity_check)(harness, set)
        };
        match gather::promote_fetched_set(&ctx.results, staging, rejected, dir, &check) {
            Ok(Promotion::Committed { name, failed }) => {
                let home = if failed {
                    gather::failed_dir(&ctx.results).join(&name)
                } else {
                    ctx.results.join(&name)
                };
                let env = std::fs::read_to_string(home.join("env.json")).unwrap_or_default();
                let hardware = Hardware::of_env(&env).ok();
                let gathered = ctx.gathered();
                // The first gathered repeat pins the job's host (design 5.4).
                let pinned = ctx.job.host_identity.clone().or(hardware);
                self.db.update_job_progress(
                    &ctx.job.id,
                    &ctx.stem,
                    pinned.as_ref(),
                    gathered,
                    ctx.now_s,
                )?;
                ctx.job.host_identity = pinned;
                ctx.job.repeats_gathered = gathered;
                self.note(
                    ctx,
                    &format!(
                        "  {}: gathered {dir} ({gathered}/{})",
                        ctx.payload.model,
                        ctx.dirs.len()
                    ),
                );
                Ok(None)
            }
            Ok(Promotion::Rejected { errors, .. }) => Ok(Some(Failure::Repeat(format!(
                "set {dir} was rejected by the identity check: {}",
                errors.join("; ")
            )))),
            Err(gather::GatherError::Host(fault)) => Ok(Some(Failure::Pod(
                FailureCause::HostFault,
                fault.to_string(),
            ))),
            Err(gather::GatherError::Setup(fault)) => Ok(Some(Failure::Setup(fault.to_string()))),
            Err(gather::GatherError::Local(fault)) => Ok(Some(Failure::Local(fault.to_string()))),
            Err(error) => Ok(Some(Failure::Local(format!(
                "committing set {dir} failed: {}",
                format_error_chain(&error),
            )))),
        }
    }

    /// Mirror the rows so far of the sets still being swept into `.partial` directories (live results).
    fn mirror(&mut self, ctx: &Ctx) {
        let read = |dirs: &[String]| -> Result<String> {
            match ctx.shell.run(
                PodOp::MirrorSets(dirs),
                self.clock.deadline(SHORT_OP_TIMEOUT),
            ) {
                Ok(PodReply::Frames(frames)) => Ok(frames),
                Ok(other) => Err(anyhow!("unexpected reply to a mirror read: {other:?}")),
                Err(e) => Err(anyhow!(e)),
            }
        };
        if let Err(e) = gather::partial::mirror_partials_for_job(
            read,
            &ctx.results,
            &ctx.dirs,
            Some(&ctx.job.id),
        ) {
            log(format!("  live results paused: {}", format_error_chain(&e)));
        }
    }

    /// Log the harness's progress lines since the last tick and keep the latest for the dashboard.
    fn read_progress(&mut self, ctx: &mut Ctx) {
        let log_file = ctx.log_path("sweep");
        let Ok(PodReply::LogChunk(chunk)) = ctx.shell.run(
            PodOp::ReadLog {
                path: &log_file,
                offset: ctx.payload.log_offset,
                max_bytes: PROGRESS_CHUNK_BYTES,
            },
            self.clock.deadline(SHORT_OP_TIMEOUT),
        ) else {
            return;
        };
        ctx.payload.log_offset += chunk.len() as u64;
        for line in String::from_utf8_lossy(&chunk).lines() {
            if line.contains("[progress]")
                || line.contains("[run]")
                || line.trim_start().starts_with("->")
            {
                self.note(ctx, &format!("  {}: {}", ctx.payload.model, line.trim()));
            }
            if line.contains("[progress]") {
                let _ = gather::write_progress(
                    &ctx.results,
                    &ctx.job.id,
                    &format!("{}: {}", ctx.payload.model, line.trim()),
                );
            }
        }
    }

    /// The tail of a pod log as text (empty when it cannot be read).
    fn tail(&self, ctx: &Ctx, path: &str) -> String {
        match ctx.shell.run(
            PodOp::TailLog {
                path,
                bytes: LOG_TAIL_BYTES,
            },
            self.clock.deadline(SHORT_OP_TIMEOUT),
        ) {
            Ok(PodReply::LogChunk(bytes)) => String::from_utf8_lossy(&bytes).into_owned(),
            _ => String::new(),
        }
    }

    /// One line for the user following the job (`run` tails this file) and for the scheduler log.
    fn note(&self, ctx: &Ctx, line: &str) {
        use std::io::Write as _;
        log(format!("scheduler: job {}: {line}", ctx.job.id));
        if let Ok(mut file) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&ctx.payload.log_path)
        {
            let _ = writeln!(file, "{line}");
        }
    }

    // --- LocalFault hold (design 6.3) ---

    /// One tick of a `LocalFault` hold: the job stays paused and its lease kept, so results that may
    /// exist only on the pod can still be pulled by hand. A latched halt or the plan's budget overrides
    /// the hold at once; otherwise it runs until its 30-minute end. `Some(reason)` is the hard-stop
    /// order for this pod.
    fn local_fault_hold(&self, ctx: &mut Ctx, hold_until: i64) -> Result<Option<String>> {
        if !self.db.spend_halts()?.is_empty() {
            return Ok(Some(
                "a latched halt overrides the LocalFault hold".to_string(),
            ));
        }
        if ctx.now_s >= hold_until {
            return Ok(Some(format!(
                "the {LOCAL_FAULT_HOLD_SECS}s LocalFault hold expired"
            )));
        }
        // Holding the pod to the end of the hold may need its deadline raised, and an extension is a
        // spend decision (design 4.5, 5.6): the plan's budget, the balance floor or a halt can refuse it.
        if ctx.pod.deadline_at < hold_until {
            return Ok(self.extend_pod_for_hold(ctx, hold_until));
        }
        Ok(None)
    }

    /// Raise the pod's deadline to `target` through `SpendGuard` and the lease's single extension.
    /// `Some(reason)` means the extension did not go through and the hold must end now.
    fn extend_pod_for_hold(&self, ctx: &mut Ctx, target: i64) -> Option<String> {
        if ctx.lease.extended {
            return Some("the lease already used its single deadline extension".to_string());
        }
        let clock_for_guard = Arc::clone(&self.clock);
        let guard = SpendGuard::new(
            self.rp.clone(),
            self.db,
            SpendPolicy {
                budget_usd: ctx.job.budget_usd,
                max_burn_usd_per_hour: ctx.job.max_burn_usd_per_hour,
                max_pod_age: Duration::from_secs(
                    (ctx.pod.max_age_at - ctx.pod.created_at).max(60) as u64
                ),
            },
            self.cfg.spend_limits,
            move || clock_for_guard.now().as_secs(),
        );
        let admitted = match guard.admit_pool_deadline(
            &ctx.pod.id,
            &ctx.job.plan_id,
            target,
            ctx.pod.max_age_at,
        ) {
            Err(err) => {
                return Some(format!(
                    "the extension could not be admitted: {}",
                    format_error_chain(&err),
                ));
            }
            Ok(Err(refusal)) => {
                return Some(format!(
                    "the plan refuses to hold the pod to the end of the LocalFault hold: {refusal}"
                ));
            }
            Ok(Ok(dl)) => dl,
        };
        if admitted <= ctx.pod.deadline_at {
            return Some(
                "the pod's own limit leaves no room to hold it to the end of the LocalFault hold"
                    .to_string(),
            );
        }
        if let Err(err) = ctx.shell.run(
            PodOp::WriteDeadline(Timestamp::from_secs(admitted)),
            self.clock.deadline(SHORT_OP_TIMEOUT),
        ) {
            return Some(format!(
                "failed to write the hold deadline on the pod: {err}"
            ));
        }
        match self
            .db
            .extend_lease_deadline(&ctx.pod.id, ctx.lease.token, admitted, ctx.now_s)
        {
            Ok(true) => None,
            Ok(false) => Some("the lease deadline could not be extended for the hold".to_string()),
            Err(err) => Some(format!(
                "extending the lease deadline failed: {}",
                format_error_chain(&err),
            )),
        }
    }

    /// The hold is over (30 minutes, a latched halt or the budget): the hard-stop order for this pod
    /// (design 6.3, 5.5). The job ends `LocalFault` (never charged), then the pod is deleted; results
    /// still only on the pod are lost, which is what the hold's pull hint was for.
    fn end_local_fault_hold(&mut self, ctx: &mut Ctx, reason: &str) -> Result<Step> {
        ctx.payload.local_fault_hold_until = None;
        let detail = format!("{reason}; hard-stop order for pod {}", ctx.pod.id);
        self.note(
            ctx,
            &format!("LOCAL FAULT hold ended: {detail}; results still only on the pod are lost"),
        );
        let alarm = format!(
            "job {} LocalFault hold ended ({reason}); hard-stopping pod {}",
            ctx.job.id, ctx.pod.id
        );
        log(format!("ALARM: {alarm}"));
        self.alarms.push(alarm);
        self.fail_job(ctx, FailureCause::LocalFault, &detail)?;
        let pod_id = ctx.pod.id.clone();
        self.handle_terminate_pod(
            &pod_id,
            None,
            &format!("LocalFault hard stop: {detail}"),
            ctx.now_s,
        )?;
        Ok(Step::Wait)
    }

    // --- Policy ---

    /// What a failure costs and what happens next (design 6.3).
    fn apply_failure(&mut self, ctx: &mut Ctx, failure: Failure) -> Result<()> {
        match failure {
            Failure::Pod(cause, detail) => {
                self.handle_terminate_pod(&ctx.pod.id, Some(cause), &detail, ctx.now_s)
            }
            Failure::Stale(detail) => {
                if ctx.payload.stale_retries >= 1 {
                    return self.fail_job(
                        ctx,
                        FailureCause::StaleBinary,
                        &format!("{detail} again after a fresh upload"),
                    );
                }
                ctx.payload.stale_retries += 1;
                // The cached copy is what is stale: drop it so the next upload sends the file again.
                let _ = ctx.shell.run(
                    PodOp::Exec {
                        cmd: &format!(
                            "rm -f /workspace/cache/{} /root/poot-bench-runner",
                            ctx.payload.runner_sha
                        ),
                    },
                    self.clock.deadline(SHORT_OP_TIMEOUT),
                );
                self.db
                    .forget_failed_operations(&ctx.job.id, ctx.lease.token)?;
                self.next_attempt(ctx, FailureCause::StaleBinary, &detail, false, None)?;
                self.db.cancel_operations_for_lease(
                    &ctx.job.id,
                    ctx.lease.token,
                    "stale runner",
                    ctx.now_s,
                )?;
                Ok(())
            }
            Failure::Transient(detail) => {
                if ctx.payload.transient_retries >= MAX_TRANSIENT_RETRIES {
                    return self.apply_failure(
                        ctx,
                        Failure::Setup(format!("{detail} (after {MAX_TRANSIENT_RETRIES} retries)")),
                    );
                }
                let backoff = (10_i64 << ctx.payload.transient_retries).min(300);
                ctx.payload.transient_retries += 1;
                ctx.payload.step_not_before = ctx.now_s + backoff;
                ctx.payload.session_started = false;
                self.db
                    .forget_failed_operations(&ctx.job.id, ctx.lease.token)?;
                self.next_attempt(ctx, FailureCause::Transient, &detail, false, None)
            }
            Failure::Setup(detail) => self.setup_failed(ctx, &detail),
            Failure::Repeat(detail) => self.repeat_failed(ctx, &detail),
            Failure::Local(detail) => {
                // Design 6.3: pause the job and keep the lease for at most 30 minutes (results may
                // exist only on the pod), alarm, then the hard-stop order for this pod.
                self.note(
                    ctx,
                    &format!(
                        "LOCAL FAULT: {detail}. This machine failed; the job is paused and the pod is \
                         kept for up to {} minutes so results can be pulled by hand:\n{}",
                        LOCAL_FAULT_HOLD_SECS / 60,
                        crate::ssh::pull_hint(
                            &ctx.payload.ssh_key,
                            ctx.pod.ssh_host.as_deref().unwrap_or("?"),
                            ctx.pod.ssh_port.unwrap_or(22),
                            &format!("{POD_RESULTS}/run-*"),
                            &format!("{}/", ctx.results.display())
                        )
                    ),
                );
                if ctx.payload.local_fault_hold_until.is_none() {
                    ctx.payload.local_fault_hold_until = Some(ctx.now_s + LOCAL_FAULT_HOLD_SECS);
                    let alarm = format!(
                        "job {} paused on LocalFault: {detail}; holding pod {} for up to {} minutes \
                         (results may exist only on the pod)",
                        ctx.job.id,
                        ctx.pod.id,
                        LOCAL_FAULT_HOLD_SECS / 60
                    );
                    log(format!("ALARM: {alarm}"));
                    self.alarms.push(alarm);
                    self.close_attempt(ctx, Some(FailureCause::LocalFault), &detail, false, None)?;
                }
                Ok(())
            }
        }
    }

    /// A model missing from the pod: set it up again once on this pod, then discard the pod; the job fails when the
    /// same happens on a second pod (design 6.3 `SetupFault`).
    fn setup_failed(&mut self, ctx: &mut Ctx, detail: &str) -> Result<()> {
        let pod_id = ctx.pod.id.clone();
        self.db
            .set_pod_model_present(&pod_id, &ctx.payload.model, false)?;
        if !ctx.payload.setup_redone_on.contains(&pod_id) {
            ctx.payload.setup_redone_on.push(pod_id);
            ctx.payload.enter(BenchPhase::Download);
            self.note(
                ctx,
                &format!("setup fault ({detail}); setting the model up again on this pod"),
            );
            return self.next_attempt(ctx, FailureCause::SetupFault, detail, false, None);
        }
        if !ctx.payload.setup_fault_pods.contains(&ctx.pod.id) {
            ctx.payload.setup_fault_pods.push(ctx.pod.id.clone());
        }
        let on_second_pod = ctx.payload.setup_fault_pods.len() >= 2;
        self.close_attempt(
            ctx,
            Some(FailureCause::SetupFault),
            detail,
            on_second_pod,
            None,
        )?;
        if on_second_pod {
            self.db.charge_job(&ctx.job.id, ctx.now_s)?;
            return self.finish_lease(
                ctx,
                JobState::Failed,
                &format!("SetupFault on a second pod: {detail}"),
            );
        }
        // Discard this pod; the job waits out its backoff and takes another.
        self.handle_terminate_pod(
            &ctx.pod.id,
            None,
            &format!("SetupFault repeated after redoing the setup: {detail}"),
            ctx.now_s,
        )?;
        Ok(self.db.set_job_retry_wait(
            &ctx.job.id,
            ctx.now_s + SETUP_BACKOFF_SECS,
            &format!("SetupFault: {detail}"),
            ctx.now_s,
        )?)
    }

    /// A repeat failed: decide whether it is flaky, a bad host or deterministic (design 6.3) and what it costs.
    fn repeat_failed(&mut self, ctx: &mut Ctx, detail: &str) -> Result<()> {
        let key = failure_key(&ctx.payload.model, "sweep", detail);
        let history = self.db.charged_failure_pods(&ctx.job.id, &key)?;
        let pod_id = ctx.pod.id.as_str();
        let here = history
            .iter()
            .filter(|p| p.as_deref() == Some(pod_id))
            .count();
        let elsewhere = history
            .iter()
            .any(|p| p.as_deref().is_some_and(|other| other != pod_id));
        // The same failure on two distinct hosts, or three times on one, is the work's fault, not a host's.
        let deterministic = elsewhere || here as u32 + 1 >= IDENTICAL_FAILURES_LIMIT;
        let cause = if deterministic {
            FailureCause::BenchDeterministic
        } else {
            FailureCause::BenchFlaky
        };
        let charged_total = self.db.charge_job(&ctx.job.id, ctx.now_s)?;
        self.close_attempt(ctx, Some(cause), detail, true, Some(&key))?;
        if deterministic {
            for dir in self.missing_dirs(ctx) {
                record_failed_cell(
                    &ctx.results,
                    &dir,
                    &ctx.payload.model,
                    &ctx.payload.scenario,
                    detail,
                )?;
            }
            return self.finish_lease(
                ctx,
                JobState::Failed,
                &format!("BenchDeterministic: {detail}"),
            );
        }
        // Design 6.3: at most three charged attempts per repeat and six per job, then FAILED with the
        // last cause.
        let per_repeat = self.db.charged_for_repeat(&ctx.job.id, ctx.gathered())?;
        if per_repeat >= crate::db::attempts::MAX_CHARGED_PER_REPEAT {
            return self.finish_lease(
                ctx,
                JobState::Failed,
                &format!(
                    "repeat budget exhausted ({per_repeat} charged attempts on one repeat); last: {detail}"
                ),
            );
        }
        ctx.job.attempts_charged = charged_total;
        if ctx.job.budget_exhausted() {
            return self.finish_lease(
                ctx,
                JobState::Failed,
                &format!("attempt budget exhausted ({charged_total} charged); last: {detail}"),
            );
        }
        ctx.payload.session_started = false;
        ctx.payload.step_not_before = ctx.now_s + FLAKY_BACKOFF_SECS;
        if here > 0 {
            // The second identical failure on this pod: another host tells a bad host from a bad repeat.
            self.note(
                ctx,
                "the same failure again on this pod; verifying on another host",
            );
            self.open_attempt(ctx)?;
            self.handle_terminate_pod(
                &ctx.pod.id,
                None,
                &format!("BenchFlaky: {detail}; verifying on another host"),
                ctx.now_s,
            )?;
            return Ok(self.db.set_job_retry_wait(
                &ctx.job.id,
                ctx.now_s + FLAKY_BACKOFF_SECS,
                "BenchFlaky: verifying on another host",
                ctx.now_s,
            )?);
        }
        self.note(
            ctx,
            &format!("repeat failed ({detail}); retrying on this pod"),
        );
        self.open_attempt(ctx)
    }

    // --- Attempts and leases ---

    fn close_attempt(
        &self,
        ctx: &Ctx,
        cause: Option<FailureCause>,
        detail: &str,
        charged: bool,
        key: Option<&str>,
    ) -> Result<()> {
        if let Some(attempt) = self
            .db
            .open_attempt_for_lease(&ctx.job.id, ctx.lease.token)?
        {
            self.db.close_job_attempt(
                attempt.id,
                &AttemptEnd {
                    ended_at: ctx.now_s,
                    repeats_gathered: ctx.gathered(),
                    cause,
                    detail: Some(detail),
                    charged,
                    failure_key: key,
                },
            )?;
        }
        Ok(())
    }

    fn open_attempt(&self, ctx: &Ctx) -> Result<()> {
        self.db.open_job_attempt(&NewAttempt {
            job_id: &ctx.job.id,
            pod_id: Some(&ctx.pod.id),
            lease_token: Some(ctx.lease.token),
            host_identity: ctx.pod.hardware.as_ref(),
            started_at: ctx.now_s,
        })?;
        Ok(())
    }

    /// End the current attempt with `cause` and start the next one on the same lease (the job retries here).
    fn next_attempt(
        &self,
        ctx: &Ctx,
        cause: FailureCause,
        detail: &str,
        charged: bool,
        key: Option<&str>,
    ) -> Result<()> {
        self.close_attempt(ctx, Some(cause), detail, charged, key)?;
        self.open_attempt(ctx)
    }

    /// The job ends with `cause`, not charged: the attempt records it and the lease is released.
    fn fail_job(&mut self, ctx: &mut Ctx, cause: FailureCause, detail: &str) -> Result<()> {
        self.close_attempt(ctx, Some(cause), detail, false, None)?;
        self.finish_lease(ctx, JobState::Failed, &format!("{cause}: {detail}"))
    }

    /// Every repeat is gathered: the attempt succeeded.
    fn bench_done(&mut self, ctx: &mut Ctx) -> Result<()> {
        self.close_attempt(ctx, None, "all repeats gathered", false, None)?;
        self.finish_lease(ctx, JobState::Done, "all repeats gathered")
    }

    /// Release the lease, settle the job in `state`, drop what the job left in flight and return the pod.
    fn finish_lease(&mut self, ctx: &mut Ctx, state: JobState, reason: &str) -> Result<()> {
        for kind in ["dl", "convert", "sweep"] {
            let _ = ctx.shell.run(
                PodOp::StopSession(&ctx.session(kind)),
                self.clock.deadline(SHORT_OP_TIMEOUT),
            );
        }
        for op_id in
            self.db
                .cancel_operations_for_lease(&ctx.job.id, ctx.lease.token, reason, ctx.now_s)?
        {
            self.transfers.cancel(op_id);
        }
        for dir in &ctx.dirs {
            if let Some(partial) = gather::local_partial(&ctx.results, dir) {
                let _ = std::fs::remove_dir_all(ctx.results.join(partial));
            }
        }
        self.db.end_lease(
            &ctx.pod.id,
            ctx.lease.token,
            LeaseState::Released,
            reason,
            ctx.now_s,
        )?;
        let gathered = ctx.gathered();
        self.db.update_job_progress(
            &ctx.job.id,
            &ctx.stem,
            ctx.job.host_identity.as_ref(),
            gathered,
            ctx.now_s,
        )?;
        let exit_code = (state == JobState::Done).then_some(0).or(Some(1));
        self.db
            .update_job_state(&ctx.job.id, state, exit_code, Some(reason), ctx.now_s)?;
        self.note(ctx, &format!("job {:?}: {reason}", state));
        let idle_ttl = self
            .db
            .gpu_classes()?
            .get(&ctx.pod.class_id)
            .map_or(DEFAULT_IDLE_TTL_SECS, |c| c.idle_ttl_secs);
        let idle_dl = idle_pod_deadline(ctx.now_s, idle_ttl, ctx.pod.max_age_at);
        let ssh_key = ctx.payload.ssh_key.clone();
        self.return_pod_to_idle_or_terminate(&ctx.pod.clone(), idle_dl, &ssh_key, ctx.now_s)
    }

    /// Release a bench job that went terminal while it held a pod (cancelled): stop its sessions, drop its
    /// transfers and mirrors, end the lease and return the pod.
    pub(super) fn release_cancelled_bench(
        &mut self,
        pod_id: &str,
        job_id: &str,
        token: i64,
        idle_deadline_at: i64,
        reason: &str,
        now_s: i64,
    ) -> Result<()> {
        let (Some(pod), Some(job)) = (self.db.pool_pod(pod_id)?, self.db.job(job_id)?) else {
            return Ok(());
        };
        let payload = job.bench_payload()?;
        if let Ok(shell) = self.shells.shell_for(&pod, &payload.ssh_key) {
            for kind in ["dl", "convert", "sweep"] {
                let _ = shell.run(
                    PodOp::StopSession(&format!("bench-{kind}-{token}")),
                    self.clock.deadline(SHORT_OP_TIMEOUT),
                );
            }
        }
        for op_id in self
            .db
            .cancel_operations_for_lease(job_id, token, reason, now_s)?
        {
            self.transfers.cancel(op_id);
        }
        if let Some(stem) = &job.set_id {
            let results = PathBuf::from(&payload.results_dir);
            for dir in repeat_dirs(stem, job.repeats) {
                if let Some(partial) = gather::local_partial(&results, &dir) {
                    let _ = std::fs::remove_dir_all(results.join(partial));
                }
            }
        }
        self.db
            .end_lease(pod_id, token, LeaseState::Released, reason, now_s)?;
        self.finish_attempt(job_id, token, Some(FailureCause::Cancelled), reason, now_s)?;
        let ssh_key = payload.ssh_key.clone();
        self.return_pod_to_idle_or_terminate(&pod, idle_deadline_at, &ssh_key, now_s)
    }
}

/// What one gather pass found.
enum Gather {
    /// Nothing is on its way and nothing failed.
    Clean,
    /// A copy is still on its way.
    Pending,
    /// A copy failed or a set was refused.
    Fail(Failure),
}

/// A set id for a job that starts over: the old one with the restart time, so its sets cannot be confused with
/// the sets set aside.
fn new_set_stem(job: &PoolJob, now_s: i64) -> String {
    let model = job.model.as_deref().unwrap_or("model");
    let epoch_pid = job
        .set_id
        .as_deref()
        .and_then(|stem| stem.strip_suffix(&format!("-{model}")))
        .unwrap_or("run");
    let base = epoch_pid
        .strip_prefix("run-")
        .and_then(|rest| rest.split_once('-'))
        .map_or("0", |(_, pid)| pid);
    format!("run-{now_s}-{base}-{model}")
}
