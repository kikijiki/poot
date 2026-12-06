//! `Exec` job lease execution (`Setup`, `Running`, cancellation, scratch cleanup, and pod return)
//! for [`Scheduler`] (ADR-0121 stage 2, design 4.5, 5, 9.2).

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use anyhow::Result;

use crate::clock::Timestamp;
use crate::db::pool::NewOperation;
use crate::db::{JobState, LeaseState, OperationKind, OperationState, PoolJob, PoolPod};
use crate::logging::log;
use crate::runpod::{SpendGuard, SpendPolicy};
use crate::shell::{Detached, PodError, PodOp, PodReply, SessionState, shell_quote};

use super::super::decide::{DEFAULT_IDLE_TTL_SECS, idle_pod_deadline};
use super::super::transfers::UploadJob;
use super::{SHORT_OP_TIMEOUT, Scheduler};

impl Scheduler<'_> {
    pub(super) fn handle_release_cancelled_exec(
        &mut self,
        pod_id: &str,
        job_id: &str,
        token: i64,
        idle_deadline_at: i64,
        reason: &str,
        now_s: i64,
    ) -> Result<()> {
        let Some(pod) = self.db.pool_pod(pod_id)? else {
            return Ok(());
        };
        let ssh_key = self
            .db
            .job(job_id)?
            .map(|j| self.job_ssh_key(&j))
            .unwrap_or_else(|| self.cfg.default_ssh_key.clone());
        let session_name = format!("exec-{token}");
        let remote_log = format!("/tmp/poot-exec-{token}.log");
        let cancelled_ops = self
            .db
            .cancel_operations_for_lease(job_id, token, reason, now_s)?;
        for op_id in cancelled_ops {
            self.transfers.cancel(op_id);
        }

        if let Ok(shell) = self.shells.shell_for(&pod, &ssh_key) {
            let _ = shell.run(
                PodOp::StopSession(&session_name),
                self.clock.deadline(SHORT_OP_TIMEOUT),
            );
            if let Some(local_log) = self
                .db
                .job(job_id)?
                .and_then(|j| j.exec_payload().ok())
                .map(|p| p.log_path)
            {
                super::super::exec_log::drain_exec_log(
                    &*shell,
                    &*self.clock,
                    &remote_log,
                    std::path::Path::new(&local_log),
                );
            }
            let cleanup = exec_scratch_cleanup_cmd(token, &remote_log);
            let _ = shell.run(
                PodOp::Exec { cmd: &cleanup },
                self.clock.deadline(SHORT_OP_TIMEOUT),
            );
        }

        self.db
            .end_lease(pod_id, token, LeaseState::Released, reason, now_s)?;
        log(format!(
            "scheduler: released cancelled exec lease {token} (job {job_id}) on pod {pod_id}: {reason}"
        ));
        self.return_pod_to_idle_or_terminate(&pod, idle_deadline_at, &ssh_key, now_s)
    }

    pub(super) fn handle_advance_exec(
        &mut self,
        pod_id: &str,
        job_id: &str,
        token: i64,
        now_s: i64,
    ) -> Result<()> {
        let Some(pod) = self.db.pool_pod(pod_id)? else {
            return Ok(());
        };
        let Some(job) = self.db.job(job_id)? else {
            return Ok(());
        };
        let Some(lease) = self.db.lease_by_token(token)? else {
            return Ok(());
        };
        let payload = job.exec_payload()?;
        let ssh_key = if payload.ssh_key.is_empty() {
            self.cfg.default_ssh_key.clone()
        } else {
            payload.ssh_key.clone()
        };
        let session_name = format!("exec-{token}");
        let remote_log = format!("/tmp/poot-exec-{token}.log");

        match job.state {
            JobState::Setup => {
                // Ensure every upload is tracked in `operations` and enqueued non-blockingly on `TransferPool`.
                let existing_ops = self.db.operations_for_lease(job_id, token)?;
                let mut all_done = true;
                let mut failed_detail: Option<String> = None;

                for up in &payload.uploads {
                    let matching = existing_ops.iter().find(|op| {
                        op.kind == OperationKind::Upload
                            && op.remote_path.as_deref() == Some(up.remote_path.as_str())
                            && op.sha256.as_deref() == Some(up.sha256.as_str())
                    });
                    let (op_id, op_state) = match matching {
                        Some(op) => (op.id, op.state),
                        None => {
                            let op_deadline_s = now_s + job.budget_s.max(1800);
                            let id = self.db.insert_operation(&NewOperation {
                                kind: OperationKind::Upload,
                                pod_id,
                                job_id,
                                lease_token: token,
                                local_path: Some(&up.local_path),
                                remote_path: Some(&up.remote_path),
                                sha256: Some(&up.sha256),
                                session_name: None,
                                started_at: now_s,
                                deadline_at: op_deadline_s,
                                total_bytes: up.bytes,
                            })?;
                            (id, OperationState::Queued)
                        }
                    };
                    match op_state {
                        OperationState::Completed => {}
                        OperationState::Failed | OperationState::Cancelled => {
                            failed_detail = matching
                                .and_then(|o| o.detail.clone())
                                .or_else(|| Some("upload failed".to_string()));
                            all_done = false;
                        }
                        OperationState::Queued | OperationState::Running => {
                            if let Some(op) = matching
                                && now_s >= op.deadline_at
                            {
                                self.transfers.cancel(op_id);
                                self.db.update_operation(
                                    op_id,
                                    OperationState::Failed,
                                    op.transferred_bytes,
                                    false,
                                    Some("upload deadline exceeded"),
                                    now_s,
                                )?;
                                failed_detail = Some("upload deadline exceeded".to_string());
                                all_done = false;
                            } else {
                                let rem_s = matching
                                    .map(|o| (o.deadline_at - now_s) as u64)
                                    .unwrap_or(job.budget_s.max(1800) as u64);
                                self.transfers.enqueue_upload(
                                    UploadJob {
                                        db_op_id: op_id,
                                        pod_id: pod_id.to_string(),
                                        endpoint: self.shells.transfer_endpoint(&pod, &ssh_key),
                                        local_path: PathBuf::from(&up.local_path),
                                        remote_path: up.remote_path.clone(),
                                        sha256: up.sha256.clone(),
                                        total_bytes: up.bytes,
                                        deadline: self.clock.deadline(Duration::from_secs(rem_s)),
                                    },
                                    self.clock.monotonic(),
                                );
                                all_done = false;
                            }
                        }
                    }
                }

                if let Some(detail) = failed_detail {
                    log(format!(
                        "scheduler: job {job_id} upload failed on pod {pod_id}: {detail}"
                    ));
                    let sibling_ops = self
                        .db
                        .cancel_operations_for_lease(job_id, token, &detail, now_s)?;
                    for op_id in sibling_ops {
                        self.transfers.cancel(op_id);
                    }
                    self.db
                        .end_lease(pod_id, token, LeaseState::Released, &detail, now_s)?;
                    self.db.update_job_state(
                        job_id,
                        JobState::Failed,
                        Some(1),
                        Some(&format!("Transient upload error: {detail}")),
                        now_s,
                    )?;
                    let idle_ttl = self
                        .db
                        .gpu_classes()?
                        .get(&pod.class_id)
                        .map_or(DEFAULT_IDLE_TTL_SECS, |c| c.idle_ttl_secs);
                    let idle_dl = idle_pod_deadline(now_s, idle_ttl, pod.max_age_at);
                    return self.return_pod_to_idle_or_terminate(&pod, idle_dl, &ssh_key, now_s);
                }

                if !all_done {
                    // Transfers still running in background; return immediately so tick stays non-blocking!
                    return Ok(());
                }

                // All uploads complete! Bound post-upload setup time, patch any `--bin` uploads,
                // create a fresh kernel cache, and start detached exec.
                let setup_deadline_at = lease.granted_at
                    + if payload.uploads.is_empty() {
                        job.budget_s
                    } else {
                        job.budget_s.max(1800)
                    };
                if now_s >= setup_deadline_at {
                    let reason = format!(
                        "exec setup exceeded deadline ({}s)",
                        setup_deadline_at - lease.granted_at
                    );
                    return self.finish_exec_and_return_pod(ExecFinish {
                        pod: &pod,
                        job: &job,
                        local_log_path: &payload.log_path,
                        remote_log: &remote_log,
                        token,
                        ssh_key: &ssh_key,
                        final_state: JobState::Failed,
                        exit_code: Some(124),
                        reason: Some(&reason),
                        now_s,
                    });
                }

                let shell = self.shells.shell_for(&pod, &ssh_key)?;
                for up in payload.uploads.iter().filter(|u| u.patchelf) {
                    let patch_cmd = crate::workflow::patch_command(&up.remote_path);
                    let fail_patch: Option<(i32, String)> = match shell.run(
                        PodOp::Exec { cmd: &patch_cmd },
                        self.clock.deadline(SHORT_OP_TIMEOUT),
                    ) {
                        Ok(PodReply::Exec(run)) if !run.ok() => Some((run.code, run.stderr)),
                        Ok(_) => None,
                        Err(PodError::CommandFailed { code, stderr }) => Some((code, stderr)),
                        Err(err) => {
                            return self
                                .handle_exec_transport_error(pod_id, job_id, token, err, now_s);
                        }
                    };
                    if let Some((code, stderr)) = fail_patch {
                        let rm_cmd = format!("rm -f {}", shell_quote(&up.remote_path));
                        let _ = shell.run(
                            PodOp::Exec { cmd: &rm_cmd },
                            self.clock.deadline(SHORT_OP_TIMEOUT),
                        );
                        let reason = format!(
                            "patchelf failed on {} (rc={code}): {}",
                            up.remote_path,
                            stderr.trim()
                        );
                        return self.finish_exec_and_return_pod(ExecFinish {
                            pod: &pod,
                            job: &job,
                            local_log_path: &payload.log_path,
                            remote_log: &remote_log,
                            token,
                            ssh_key: &ssh_key,
                            final_state: JobState::Failed,
                            exit_code: Some(code),
                            reason: Some(&reason),
                            now_s,
                        });
                    }
                }

                let mut full_cmd = String::new();
                full_cmd.push_str(&format!(
                    "export POOT_BENCH_IMAGE_DIGEST={}; ",
                    shell_quote(&payload.image_digest)
                ));
                full_cmd.push_str(&format!(
                    "export POOT_KERNEL_CACHE_DIR=$(mkdir -p -m 0700 /tmp/poot-exec-{token} && printf '%s' /tmp/poot-exec-{token}); "
                ));
                if let Some(setup) = &payload.setup {
                    full_cmd.push_str(&format!("( {setup} ) && "));
                }
                full_cmd.push_str(&payload.cmd);

                match shell.run(
                    PodOp::StartDetached {
                        session: &session_name,
                        job: Detached::Exec {
                            cmd: &full_cmd,
                            log_file: &remote_log,
                        },
                    },
                    self.clock.deadline(SHORT_OP_TIMEOUT),
                ) {
                    Ok(_) => {
                        self.db.insert_operation(&NewOperation {
                            kind: OperationKind::Detached,
                            pod_id,
                            job_id,
                            lease_token: token,
                            local_path: None,
                            remote_path: Some(&remote_log),
                            sha256: None,
                            session_name: Some(&session_name),
                            started_at: now_s,
                            deadline_at: lease.granted_at + job.budget_s,
                            total_bytes: 0,
                        })?;
                        self.db.update_leased_job_state(
                            job_id,
                            pod_id,
                            token,
                            JobState::Running,
                            now_s,
                        )?;
                        log(format!(
                            "scheduler: started detached exec session {session_name} for job {job_id} on pod {pod_id}"
                        ));
                    }
                    Err(PodError::CommandFailed { code, stderr }) => {
                        let reason = format!("StartDetached failed (rc={code}): {}", stderr.trim());
                        self.finish_exec_and_return_pod(ExecFinish {
                            pod: &pod,
                            job: &job,
                            local_log_path: &payload.log_path,
                            remote_log: &remote_log,
                            token,
                            ssh_key: &ssh_key,
                            final_state: JobState::Failed,
                            exit_code: Some(code),
                            reason: Some(&reason),
                            now_s,
                        })?;
                    }
                    Err(err) => {
                        self.handle_exec_transport_error(pod_id, job_id, token, err, now_s)?;
                    }
                }
            }
            JobState::Running => {
                let shell = self.shells.shell_for(&pod, &ssh_key)?;
                match shell.run(
                    PodOp::SessionStatus(&session_name),
                    self.clock.deadline(SHORT_OP_TIMEOUT),
                ) {
                    Ok(PodReply::SessionStatus(SessionState::Running)) => {
                        let _ = super::super::exec_log::pull_exec_log_once(
                            &*shell,
                            &*self.clock,
                            &remote_log,
                            std::path::Path::new(&payload.log_path),
                        );
                        if now_s >= lease.granted_at + job.budget_s {
                            let _ = shell.run(
                                PodOp::StopSession(&session_name),
                                self.clock.deadline(SHORT_OP_TIMEOUT),
                            );
                            let reason = format!("exec exceeded --max-cmd ({}s)", job.budget_s);
                            self.finish_exec_and_return_pod(ExecFinish {
                                pod: &pod,
                                job: &job,
                                local_log_path: &payload.log_path,
                                remote_log: &remote_log,
                                token,
                                ssh_key: &ssh_key,
                                final_state: JobState::Failed,
                                exit_code: Some(124),
                                reason: Some(&reason),
                                now_s,
                            })?;
                        } else if !lease.extended
                            && lease.deadline_at - now_s <= 5 * 60
                            && lease.deadline_at < pod.max_age_at
                        {
                            // Single allowed mid-lease deadline extension through SpendGuard (design 4.5).
                            let target = (lease.deadline_at + job.budget_s / 2).min(pod.max_age_at);
                            let clock_for_guard = Arc::clone(&self.clock);
                            let guard = SpendGuard::new(
                                self.rp.clone(),
                                self.db,
                                SpendPolicy {
                                    budget_usd: job.budget_usd,
                                    max_burn_usd_per_hour: job.max_burn_usd_per_hour,
                                    max_pod_age: Duration::from_secs(
                                        (pod.max_age_at - pod.created_at).max(60) as u64,
                                    ),
                                },
                                self.cfg.spend_limits,
                                move || clock_for_guard.now().as_secs(),
                            );
                            if let Ok(Ok(admitted)) = guard.admit_pool_deadline(
                                pod_id,
                                &job.plan_id,
                                target,
                                pod.max_age_at,
                            ) && shell
                                .run(
                                    PodOp::WriteDeadline(Timestamp::from_secs(admitted)),
                                    self.clock.deadline(SHORT_OP_TIMEOUT),
                                )
                                .is_ok()
                            {
                                let _ = self
                                    .db
                                    .extend_lease_deadline(pod_id, token, admitted, now_s);
                            }
                        }
                    }
                    Ok(PodReply::SessionStatus(SessionState::Exited(code))) => {
                        let final_state = if code == 0 {
                            JobState::Done
                        } else {
                            JobState::Failed
                        };
                        let reason = (code != 0).then(|| format!("command exited with rc={code}"));
                        self.finish_exec_and_return_pod(ExecFinish {
                            pod: &pod,
                            job: &job,
                            local_log_path: &payload.log_path,
                            remote_log: &remote_log,
                            token,
                            ssh_key: &ssh_key,
                            final_state,
                            exit_code: Some(code),
                            reason: reason.as_deref(),
                            now_s,
                        })?;
                    }
                    Ok(PodReply::SessionStatus(SessionState::Missing)) => {
                        self.handle_terminate_pod(
                            pod_id,
                            &format!("PodLost: detached session {session_name} disappeared"),
                            now_s,
                        )?;
                    }
                    Ok(_) => {}
                    Err(err) => {
                        self.handle_exec_transport_error(pod_id, job_id, token, err, now_s)?;
                    }
                }
            }
            _ => {
                // Defensive guard if job transitioned to terminal (e.g. Cancelled) between Observe and Act.
                let idle_ttl = self
                    .db
                    .gpu_classes()?
                    .get(&pod.class_id)
                    .map_or(super::super::decide::DEFAULT_IDLE_TTL_SECS, |c| {
                        c.idle_ttl_secs
                    });
                let idle_dl = idle_pod_deadline(now_s, idle_ttl, pod.max_age_at);
                return self.handle_release_cancelled_exec(
                    pod_id,
                    job_id,
                    token,
                    idle_dl,
                    "exec job terminal during advance",
                    now_s,
                );
            }
        }
        Ok(())
    }

    fn finish_exec_and_return_pod(&mut self, finish: ExecFinish<'_>) -> Result<()> {
        let ExecFinish {
            pod,
            job,
            local_log_path,
            remote_log,
            token,
            ssh_key,
            final_state,
            exit_code,
            reason,
            now_s,
        } = finish;
        // Fetch captured output log and clean up exec scratch dirs (owner Q6) before returning pod to IDLE.
        if let Ok(shell) = self.shells.shell_for(pod, ssh_key) {
            super::super::exec_log::drain_exec_log(
                &*shell,
                &*self.clock,
                remote_log,
                std::path::Path::new(local_log_path),
            );
            // Owner Q6: remove exec scratch dirs on pod return.
            let cleanup_cmd = exec_scratch_cleanup_cmd(token, remote_log);
            let _ = shell.run(
                PodOp::Exec { cmd: &cleanup_cmd },
                self.clock.deadline(SHORT_OP_TIMEOUT),
            );
        }

        // Complete detached operation row(s) and release lease.
        for op in self.db.operations_for_lease(&job.id, token)? {
            if op.kind == OperationKind::Detached
                && matches!(op.state, OperationState::Queued | OperationState::Running)
            {
                let op_st = if exit_code == Some(0) {
                    OperationState::Completed
                } else {
                    OperationState::Failed
                };
                self.db
                    .update_operation(op.id, op_st, 0, false, reason, now_s)?;
            }
        }
        self.db.end_lease(
            &pod.id,
            token,
            LeaseState::Released,
            reason.unwrap_or("exec completed"),
            now_s,
        )?;
        self.db
            .update_job_state(&job.id, final_state, exit_code, reason, now_s)?;
        log(format!(
            "scheduler: exec job {} finished ({:?}, rc={:?}) on pod {}",
            job.id, final_state, exit_code, pod.id
        ));

        // Return pod to IDLE (re-probe + write IDLE deadline).
        let idle_ttl = self
            .db
            .gpu_classes()?
            .get(&pod.class_id)
            .map_or(super::super::decide::DEFAULT_IDLE_TTL_SECS, |c| {
                c.idle_ttl_secs
            });
        let idle_dl = idle_pod_deadline(now_s, idle_ttl, pod.max_age_at);
        self.return_pod_to_idle_or_terminate(pod, idle_dl, ssh_key, now_s)
    }

    fn handle_exec_transport_error(
        &mut self,
        pod_id: &str,
        job_id: &str,
        token: i64,
        err: PodError,
        now_s: i64,
    ) -> Result<()> {
        match err {
            PodError::HostFault(why) => {
                self.handle_terminate_pod(pod_id, &format!("HostFault: {why}"), now_s)
            }
            PodError::Unreachable(why) => {
                self.handle_terminate_pod(pod_id, &format!("PodLost: {why}"), now_s)
            }
            other => {
                log(format!(
                    "scheduler: exec job {job_id} (lease {token}) step error on pod {pod_id}: {other}"
                ));
                Ok(())
            }
        }
    }
}

fn exec_scratch_cleanup_cmd(token: i64, remote_log: &str) -> String {
    format!(
        "rm -rf /tmp/poot-exec-{token} {} /tmp/poot-session-exec-{token}.rc 2>/dev/null || true",
        shell_quote(remote_log)
    )
}

struct ExecFinish<'a> {
    pod: &'a PoolPod,
    job: &'a PoolJob,
    local_log_path: &'a str,
    remote_log: &'a str,
    token: i64,
    ssh_key: &'a str,
    final_state: JobState,
    exit_code: Option<i32>,
    reason: Option<&'a str>,
    now_s: i64,
}
