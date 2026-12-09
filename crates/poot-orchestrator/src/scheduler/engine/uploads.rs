//! Driving the uploads of a leased job without blocking the tick: each upload is a tracked `operations` row and a
//! job of the background [`TransferPool`](super::super::transfers::TransferPool) (design 5 step 3, SC-015). Shared
//! by `exec` and `bench` jobs.

use std::path::PathBuf;
use std::time::Duration;

use anyhow::Result;

use crate::db::pool::{NewOperation, UploadSpec};
use crate::db::{OperationKind, OperationState, PoolJob, PoolPod};

use super::super::transfers::UploadJob;
use super::Scheduler;

/// Where a job's uploads stand after this tick.
pub(super) enum UploadProgress {
    /// Some upload is still queued or running (or just got queued).
    Pending,
    /// Every upload is on the pod.
    Done,
    /// An upload failed or hit its deadline; its siblings were cancelled.
    Failed(String),
}

impl Scheduler<'_> {
    /// Make every upload of `uploads` a tracked, enqueued transfer for the lease `token`, and report how far they
    /// are. Called once per tick while the job is in setup: it never waits for a transfer.
    pub(super) fn drive_uploads(
        &mut self,
        pod: &PoolPod,
        job: &PoolJob,
        token: i64,
        uploads: &[UploadSpec],
        ssh_key: &str,
        now_s: i64,
    ) -> Result<UploadProgress> {
        let job_id = job.id.as_str();
        let existing_ops = self.db.operations_for_lease(job_id, token)?;
        let mut all_done = true;
        let mut failed_detail: Option<String> = None;

        for up in uploads {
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
                        pod_id: &pod.id,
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
                                pod_id: pod.id.clone(),
                                endpoint: self.shells.transfer_endpoint(pod, ssh_key),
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
            for op_id in self
                .db
                .cancel_operations_for_lease(job_id, token, &detail, now_s)?
            {
                self.transfers.cancel(op_id);
            }
            return Ok(UploadProgress::Failed(detail));
        }
        Ok(if all_done {
            UploadProgress::Done
        } else {
            UploadProgress::Pending
        })
    }
}
