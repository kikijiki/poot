//! Job attempts and the failure taxonomy they record (ADR-0121 stage 3, design 4.2, 5.4, 6.3, 8.3).
//!
//! An attempt is one lease of a pod to a job, or one pod rented for a job that failed before a lease was granted
//! (a boot fault, a failed probe, a capacity pass). Every attempt records its pod, host identity, start, end,
//! repeats gathered, the cause it ended with and whether it counts against the job's budget.

use anyhow::Result;
use rusqlite::params;
use serde::{Deserialize, Serialize};

use crate::db::pool::JobKind;
use crate::db::{Db, JobState, LeaseState, PoolJob};
use crate::hardware::Hardware;

/// Failures charged to a job: at most this many per repeat (design 6.3).
pub(crate) const MAX_CHARGED_PER_REPEAT: u32 = 3;

/// Failures charged to a job in total (design 6.3).
pub(crate) const MAX_CHARGED_PER_JOB: u32 = 6;

/// Typed failure taxonomy of `job_attempts.cause` (design 6.3, SC-017).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) enum FailureCause {
    /// The pass over a class's candidates found no capacity (creates nothing, costs nothing).
    Capacity,
    /// No ssh endpoint by the boot deadline, ssh never answered, or the pod exited or errored while booting.
    BootFault,
    /// A probe before a lease found no GPU, held VRAM, a short disk, a leftover session or a slow uplink.
    Unhealthy,
    /// The GPU is unusable: driver markers, `gpu=None`, the GPU vanished mid-run, `ERROR` while leased.
    HostFault,
    /// The pod is gone or stopped, or stayed unreachable beyond the ssh grace.
    PodLost,
    /// A model is missing after setup, or a download failed.
    SetupFault,
    /// A hiccup with the pod answering: ssh, an HF 5xx or 429, a failed copy.
    Transient,
    /// A repeat failed and the same failure key has not repeated.
    BenchFlaky,
    /// The same failure key on two distinct healthy hosts, or three times on one host.
    BenchDeterministic,
    /// This machine failed (disk, parse, permission); the results may exist only on the pod.
    LocalFault,
    /// The runner on the pod differs from the plan's pinned runner.
    StaleBinary,
    /// The scheduler restarted and the job's session was not found on the pod.
    Orphaned,
    /// The user cancelled the job while it held a pod.
    Cancelled,
    /// The pod was retired by policy (halt, maximum age, price cap, shape change) while the job held it.
    Retired,
}

impl FailureCause {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Capacity => "Capacity",
            Self::BootFault => "BootFault",
            Self::Unhealthy => "Unhealthy",
            Self::HostFault => "HostFault",
            Self::PodLost => "PodLost",
            Self::SetupFault => "SetupFault",
            Self::Transient => "Transient",
            Self::BenchFlaky => "BenchFlaky",
            Self::BenchDeterministic => "BenchDeterministic",
            Self::LocalFault => "LocalFault",
            Self::StaleBinary => "StaleBinary",
            Self::Orphaned => "Orphaned",
            Self::Cancelled => "Cancelled",
            Self::Retired => "Retired",
        }
    }

    pub(crate) fn from_stored(s: &str) -> Option<Self> {
        Some(match s {
            "Capacity" => Self::Capacity,
            "BootFault" => Self::BootFault,
            "Unhealthy" => Self::Unhealthy,
            "HostFault" => Self::HostFault,
            "PodLost" => Self::PodLost,
            "SetupFault" => Self::SetupFault,
            "Transient" => Self::Transient,
            "BenchFlaky" => Self::BenchFlaky,
            "BenchDeterministic" => Self::BenchDeterministic,
            "LocalFault" => Self::LocalFault,
            "StaleBinary" => Self::StaleBinary,
            "Orphaned" => Self::Orphaned,
            "Cancelled" => Self::Cancelled,
            "Retired" => Self::Retired,
            _ => return None,
        })
    }

    /// Whether the cause counts against the job's attempt budget by itself (design 6.3). `SetupFault` is charged
    /// only on the second distinct pod, which the caller decides.
    pub(crate) fn is_charged(self) -> bool {
        matches!(self, Self::BenchFlaky | Self::BenchDeterministic)
    }
}

impl std::fmt::Display for FailureCause {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// One row of `job_attempts`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct JobAttempt {
    pub(crate) id: i64,
    pub(crate) job_id: String,
    pub(crate) attempt_n: u32,
    pub(crate) pod_id: Option<String>,
    pub(crate) lease_token: Option<i64>,
    pub(crate) host_identity: Option<Hardware>,
    pub(crate) started_at: i64,
    pub(crate) ended_at: Option<i64>,
    pub(crate) repeats_gathered: u32,
    pub(crate) cause: Option<FailureCause>,
    pub(crate) detail: Option<String>,
    pub(crate) charged: bool,
    pub(crate) failure_key: Option<String>,
}

/// Parameters for opening a row of `job_attempts`.
pub(crate) struct NewAttempt<'a> {
    pub(crate) job_id: &'a str,
    pub(crate) pod_id: Option<&'a str>,
    pub(crate) lease_token: Option<i64>,
    pub(crate) host_identity: Option<&'a Hardware>,
    pub(crate) started_at: i64,
}

/// How an attempt ended.
pub(crate) struct AttemptEnd<'a> {
    pub(crate) ended_at: i64,
    pub(crate) repeats_gathered: u32,
    /// `None`: the attempt did what it was for.
    pub(crate) cause: Option<FailureCause>,
    pub(crate) detail: Option<&'a str>,
    pub(crate) charged: bool,
    pub(crate) failure_key: Option<&'a str>,
}

/// Why a pod's leases end: the cause every leased job's attempt records.
#[derive(Debug, Clone, Copy)]
pub(crate) struct LeaseEnd<'a> {
    pub(crate) cause: FailureCause,
    pub(crate) detail: &'a str,
}

const ATTEMPT_COLUMNS: &str =
    "id, job_id, attempt_n, pod_id, lease_token, host_identity, started_at, ended_at,
    repeats_gathered, cause, detail, charged, failure_key";

impl Db {
    /// Open a `job_attempts` row for `new.job_id`, numbering `attempt_n` after the job's last attempt.
    pub(crate) fn open_job_attempt(&self, new: &NewAttempt<'_>) -> Result<i64> {
        let host_json = new.host_identity.map(serde_json::to_string).transpose()?;
        self.conn.execute(
            "INSERT INTO job_attempts (job_id, attempt_n, pod_id, lease_token, host_identity, started_at)
             VALUES (?1,
                     (SELECT COALESCE(MAX(attempt_n), 0) + 1 FROM job_attempts WHERE job_id = ?1),
                     ?2, ?3, ?4, ?5)",
            params![
                new.job_id,
                new.pod_id,
                new.lease_token,
                host_json,
                new.started_at
            ],
        )?;
        Ok(self.conn.last_insert_rowid())
    }

    /// Close the open attempt `attempt_id`.
    pub(crate) fn close_job_attempt(&self, attempt_id: i64, end: &AttemptEnd<'_>) -> Result<()> {
        self.conn.execute(
            "UPDATE job_attempts
             SET ended_at = ?2, repeats_gathered = ?3, cause = ?4, detail = ?5, charged = ?6, failure_key = ?7
             WHERE id = ?1 AND ended_at IS NULL",
            params![
                attempt_id,
                end.ended_at,
                end.repeats_gathered,
                end.cause.map(FailureCause::as_str),
                end.detail,
                i64::from(end.charged),
                end.failure_key,
            ],
        )?;
        Ok(())
    }

    /// The still-open attempt of the lease `(job_id, lease_token)`, if any.
    pub(crate) fn open_attempt_for_lease(
        &self,
        job_id: &str,
        lease_token: i64,
    ) -> Result<Option<JobAttempt>> {
        Ok(self
            .attempts_where(
                "job_id = ?1 AND lease_token = ?2 AND ended_at IS NULL",
                params![job_id, lease_token],
            )?
            .into_iter()
            .next())
    }

    /// Record an attempt that began and ended at `at` without a lease: a pod that failed boot or a pre-lease
    /// probe for `job_id`, or a capacity pass (SC-017: every cause is durable in `job_attempts`).
    pub(crate) fn record_instant_attempt(
        &self,
        job_id: &str,
        pod_id: Option<&str>,
        at: i64,
        cause: FailureCause,
        detail: &str,
    ) -> Result<()> {
        let id = self.open_job_attempt(&NewAttempt {
            job_id,
            pod_id,
            lease_token: None,
            host_identity: None,
            started_at: at,
        })?;
        self.close_job_attempt(
            id,
            &AttemptEnd {
                ended_at: at,
                repeats_gathered: 0,
                cause: Some(cause),
                detail: Some(detail),
                charged: cause.is_charged(),
                failure_key: None,
            },
        )
    }

    /// Record `cause` as an attempt of the job `pod_id` was rented for, when that job still waits. A pod that
    /// held a lease records the cause through that lease instead ([`Self::revoke_pod_leases_and_requeue`]).
    pub(crate) fn record_pod_fault_for_rented_job(
        &self,
        pod_id: &str,
        cause: FailureCause,
        detail: &str,
        now: i64,
    ) -> Result<()> {
        let Some(job_id) = self.pool_pod(pod_id)?.and_then(|pod| pod.created_for_job) else {
            return Ok(());
        };
        let still_waiting = self
            .job(&job_id)?
            .is_some_and(|job| matches!(job.state, JobState::Queued | JobState::RetryWait));
        if still_waiting {
            self.record_instant_attempt(&job_id, Some(pod_id), now, cause, detail)?;
        }
        Ok(())
    }

    /// Revoke every active lease on `pod_id`, cancel its in-flight operations, close each leased job's attempt
    /// with `end.cause` (not charged: a pod fault is not the job's) and move the job on: `Hold` jobs fail,
    /// `Exec` and `Bench` jobs return to `queued` with their history. A no-op when no lease is active.
    pub(crate) fn revoke_pod_leases_and_requeue(
        &self,
        pod_id: &str,
        end: &LeaseEnd<'_>,
        now: i64,
    ) -> Result<usize> {
        let mut stmt = self.conn.prepare(
            "SELECT token, job_id, kind FROM leases
             WHERE pod_id = ?1 AND state IN ('granted', 'active') ORDER BY token",
        )?;
        let active: Vec<(i64, String, String)> = stmt
            .query_map(params![pod_id], |row| {
                Ok((row.get(0)?, row.get(1)?, row.get(2)?))
            })?
            .collect::<rusqlite::Result<_>>()?;
        drop(stmt);

        self.conn.execute(
            "UPDATE operations SET state = 'cancelled', detail = ?2, updated_at = ?3
             WHERE pod_id = ?1 AND state IN ('queued', 'running')",
            params![pod_id, end.detail, now],
        )?;

        let mut revoked = 0usize;
        for (token, job_id, kind) in active {
            if self.end_lease(pod_id, token, LeaseState::Revoked, end.detail, now)? {
                revoked += 1;
            }
            self.close_open_attempt_for_lease(&job_id, token, end, now)?;
            if let Some(job) = self.job(&job_id)?
                && !job.state.is_terminal()
            {
                match JobKind::from_stored(&kind) {
                    JobKind::Hold => self.update_job_state(
                        &job.id,
                        JobState::Failed,
                        Some(1),
                        Some(end.detail),
                        now,
                    )?,
                    JobKind::Exec | JobKind::Bench => {
                        self.requeue_job(&job.id, end.detail, now)?;
                    }
                }
            }
        }
        Ok(revoked)
    }

    /// Close any still-open attempt of the lease `(job_id, lease_token)` with `end.cause`, not charged.
    pub(crate) fn close_open_attempt_for_lease(
        &self,
        job_id: &str,
        lease_token: i64,
        end: &LeaseEnd<'_>,
        now: i64,
    ) -> Result<()> {
        if let Some(attempt) = self.open_attempt_for_lease(job_id, lease_token)? {
            self.close_job_attempt(
                attempt.id,
                &AttemptEnd {
                    ended_at: now,
                    repeats_gathered: attempt.repeats_gathered,
                    cause: Some(end.cause),
                    detail: Some(end.detail),
                    charged: end.cause.is_charged(),
                    failure_key: None,
                },
            )?;
        }
        Ok(())
    }

    /// All attempts of `job_id`, oldest first.
    pub(crate) fn job_attempts(&self, job_id: &str) -> Result<Vec<JobAttempt>> {
        self.attempts_where("job_id = ?1", params![job_id])
    }

    /// The newest attempts across all jobs (capped at `limit`), newest first.
    pub(crate) fn recent_attempts(&self, limit: i64) -> Result<Vec<JobAttempt>> {
        let mut stmt = self.conn.prepare(&format!(
            "SELECT {ATTEMPT_COLUMNS} FROM job_attempts ORDER BY id DESC LIMIT ?1"
        ))?;
        let rows = stmt
            .query_map(params![limit], Self::row_to_attempt)?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(rows)
    }

    fn attempts_where(
        &self,
        condition: &str,
        args: impl rusqlite::Params,
    ) -> Result<Vec<JobAttempt>> {
        let mut stmt = self.conn.prepare(&format!(
            "SELECT {ATTEMPT_COLUMNS} FROM job_attempts WHERE {condition} ORDER BY attempt_n, id"
        ))?;
        let rows = stmt
            .query_map(args, Self::row_to_attempt)?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(rows)
    }

    fn row_to_attempt(row: &rusqlite::Row) -> rusqlite::Result<JobAttempt> {
        let host_json: Option<String> = row.get(5)?;
        let cause: Option<String> = row.get(9)?;
        Ok(JobAttempt {
            id: row.get(0)?,
            job_id: row.get(1)?,
            attempt_n: row.get(2)?,
            pod_id: row.get(3)?,
            lease_token: row.get(4)?,
            host_identity: host_json.and_then(|json| serde_json::from_str(&json).ok()),
            started_at: row.get(6)?,
            ended_at: row.get(7)?,
            repeats_gathered: row.get(8)?,
            cause: cause.as_deref().and_then(FailureCause::from_stored),
            detail: row.get(10)?,
            charged: row.get::<_, i64>(11)? != 0,
            failure_key: row.get(12)?,
        })
    }

    /// The failures charged against one repeat so far: those charged at the same `repeats_gathered` count as the
    /// attempt being judged (design 6.3: at most [`MAX_CHARGED_PER_REPEAT`] per repeat).
    pub(crate) fn charged_for_repeat(&self, job_id: &str, repeats_gathered: u32) -> Result<u32> {
        let n: i64 = self.conn.query_row(
            "SELECT COUNT(*) FROM job_attempts
             WHERE job_id = ?1 AND charged = 1 AND repeats_gathered = ?2",
            params![job_id, repeats_gathered],
            |row| row.get(0),
        )?;
        Ok(n as u32)
    }

    /// Charge one failure to the job's attempt budget and return the total charged so far.
    pub(crate) fn charge_job(&self, job_id: &str, now: i64) -> Result<u32> {
        self.conn.execute(
            "UPDATE jobs SET attempts_charged = attempts_charged + 1, updated_at = ?2 WHERE id = ?1",
            params![job_id, now],
        )?;
        Ok(self.conn.query_row(
            "SELECT attempts_charged FROM jobs WHERE id = ?1",
            params![job_id],
            |row| row.get(0),
        )?)
    }

    /// Release a job's pod and lease binding and hold it in `retry_wait` until `retry_after` (a backoff after a
    /// failure that moves the job to another pod).
    pub(crate) fn set_job_retry_wait(
        &self,
        job_id: &str,
        retry_after: i64,
        reason: &str,
        now: i64,
    ) -> Result<()> {
        self.conn.execute(
            "UPDATE jobs
             SET state = 'retry_wait', pod_id = NULL, lease_token = NULL, retry_after = ?2, reason = ?3,
                 updated_at = ?4
             WHERE id = ?1 AND state NOT IN ('done', 'failed', 'cancelled')",
            params![job_id, retry_after, reason, now],
        )?;
        Ok(())
    }

    /// Return every `retry_wait` job whose backoff has elapsed to `queued`; how many woke.
    pub(crate) fn wake_due_retry_waits(&self, now: i64) -> Result<usize> {
        Ok(self.conn.execute(
            "UPDATE jobs SET state = 'queued', retry_after = NULL, updated_at = ?1
             WHERE state = 'retry_wait' AND COALESCE(retry_after, 0) <= ?1",
            params![now],
        )?)
    }

    /// Completed per-repeat durations in seconds of `model` on `class_id`, newest first (design 7: the median of
    /// the last ten seeds the job budget).
    pub(crate) fn completed_repeat_durations(
        &self,
        model: &str,
        class_id: &str,
        limit: usize,
    ) -> Result<Vec<i64>> {
        let mut stmt = self.conn.prepare(
            "SELECT (a.ended_at - a.started_at), a.repeats_gathered
             FROM job_attempts a JOIN jobs j ON j.id = a.job_id
             WHERE j.model = ?1 AND j.class_id = ?2 AND a.cause IS NULL
               AND a.ended_at IS NOT NULL AND a.repeats_gathered > 0
             ORDER BY a.id DESC LIMIT ?3",
        )?;
        let rows = stmt
            .query_map(params![model, class_id, limit as i64], |row| {
                let seconds: i64 = row.get(0)?;
                let repeats: i64 = row.get(1)?;
                Ok((seconds.max(1) / repeats.max(1)).max(1))
            })?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(rows)
    }
}

impl PoolJob {
    /// The failures charged to this job have used its whole budget (design 6.3).
    pub(crate) fn budget_exhausted(&self) -> bool {
        self.attempts_charged >= MAX_CHARGED_PER_JOB
    }
}
