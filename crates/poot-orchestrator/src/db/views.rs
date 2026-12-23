//! What the web dashboard reads of the jobs: a plan (the jobs `run` or `exec` submitted together) as one run row
//! with per-model progress, and the facts the overview adds (design 8.4). The dashboard JSON keeps the shape its page
//! and the external status board read (`runs[].id/status/models[].model`).

use std::collections::HashSet;

use rusqlite::params;

use crate::clock::iso_from_secs;
use crate::db::attempts::FailureCause;
use crate::db::{Db, JobKind, JobState, PoolJob, PoolPod, Result};

/// A plan as the dashboard shows a run: its jobs summed up.
#[derive(Debug, Clone, serde::Serialize)]
pub(crate) struct RunView {
    pub id: String,
    pub kind: String,
    pub created_at: String,
    pub updated_at: String,
    pub git_ref: String,
    pub scenario: String,
    pub gpu_types: String,
    pub image: String,
    pub status: String,
    /// Every job of the plan, oldest first. The pool names the job it leases in `pods.current_run`, so this is
    /// how the dashboard joins a pod to the plan it is working on.
    pub job_ids: Vec<String>,
    pub pod_id: Option<String>,
    pub ssh_host: Option<String>,
    pub ssh_port: Option<u16>,
    /// How many times each model's sweep is repeated.
    pub repeats: u32,
    pub models: Vec<ModelView>,
}

/// One bench job of a plan.
#[derive(Debug, Clone, serde::Serialize)]
pub(crate) struct ModelView {
    pub model: String,
    pub setup_done: bool,
    pub sweep_done: bool,
    pub gathered: bool,
    pub pod_run_id: Option<String>,
}

/// A plan waiting for capacity: what its class's backoff says (`{pass, waited_min, retry_secs, price_cap}`).
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub(crate) struct CapacityWait {
    pub pass: u32,
    pub waited_min: u64,
    pub retry_secs: u64,
    pub price_cap: Option<f64>,
}

/// One timeline event recorded for a pool pod (excluding internal `pod_shape` snapshots).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PodEventRow {
    pub at: i64,
    pub kind: String,
    pub detail: Option<String>,
}

impl Db {
    /// The most recent plans (by when their first job was created), newest first, with per-model progress.
    pub(crate) fn dashboard(&self, limit: usize) -> Result<Vec<RunView>> {
        let mut plans: Vec<String> = Vec::new();
        let mut stmt = self.conn.prepare(
            "SELECT plan_id FROM jobs GROUP BY plan_id ORDER BY MIN(created_at) DESC, plan_id DESC LIMIT ?1",
        )?;
        for plan in stmt.query_map(params![limit as i64], |row| row.get::<_, String>(0))? {
            plans.push(plan?);
        }
        drop(stmt);
        plans
            .iter()
            .filter_map(|plan| self.dashboard_run(plan).transpose())
            .collect()
    }

    /// One plan as the dashboard shows it, whatever its age, or `None` for an id the DB does not know.
    pub(crate) fn dashboard_run(&self, plan_id: &str) -> Result<Option<RunView>> {
        let jobs = self.plan_jobs(plan_id)?;
        let Some(first) = jobs.first() else {
            return Ok(None);
        };
        let classes = self.gpu_classes()?;
        let class = classes.get(&first.class_id);
        let payload = jobs.iter().find_map(|job| job.bench_payload().ok());
        let exec_cmd = jobs
            .iter()
            .find_map(|job| job.exec_payload().ok())
            .map(|p| p.cmd);
        let live = jobs.iter().find(|job| job.pod_id.is_some());
        let pod = match live.and_then(|job| job.pod_id.as_deref()) {
            Some(id) => self.pool_pod(id)?,
            None => None,
        };
        let models = jobs
            .iter()
            .filter(|job| job.kind == JobKind::Bench)
            .map(|job| ModelView {
                model: job.model.clone().unwrap_or_default(),
                setup_done: matches!(job.state, JobState::Running | JobState::Done),
                sweep_done: job.state == JobState::Done,
                gathered: job.repeats_gathered >= job.repeats,
                pod_run_id: job.set_id.clone(),
            })
            .collect();
        let backoff_waiting = jobs.iter().any(|job| {
            job.state == JobState::Queued
                && self
                    .backoffs()
                    .is_ok_and(|b| b.keys().any(|(class, _)| *class == job.class_id))
        });
        Ok(Some(RunView {
            id: plan_id.to_string(),
            kind: match first.kind {
                JobKind::Bench => "sweep",
                JobKind::Exec => "exec",
                JobKind::Hold => "hold",
            }
            .to_string(),
            created_at: iso_from_secs(jobs.iter().map(|j| j.created_at).min().unwrap_or(0)),
            updated_at: iso_from_secs(jobs.iter().map(|j| j.updated_at).max().unwrap_or(0)),
            git_ref: payload
                .as_ref()
                .map(|p| p.git_ref.clone())
                .unwrap_or_default(),
            scenario: payload
                .as_ref()
                .map(|p| p.scenario.clone())
                .or(exec_cmd)
                .unwrap_or_default(),
            gpu_types: class.map(|c| c.gpu_types.join(",")).unwrap_or_else(|| {
                if first.class_id == "local" {
                    first
                        .host_identity
                        .as_ref()
                        .map(|h| h.gpu_name.clone())
                        .filter(|s| !s.is_empty())
                        .unwrap_or_else(|| "Local host GPU".to_string())
                } else {
                    String::new()
                }
            }),
            image: class.map(|c| c.image.clone()).unwrap_or_default(),
            status: plan_status(&jobs, backoff_waiting),
            job_ids: jobs.iter().map(|job| job.id.clone()).collect(),
            pod_id: pod.as_ref().map(|p| p.id.clone()),
            ssh_host: pod.as_ref().and_then(|p| p.ssh_host.clone()),
            ssh_port: pod.as_ref().and_then(|p| p.ssh_port),
            repeats: first.repeats,
            models,
        }))
    }

    /// The jobs of one plan, oldest first.
    fn plan_jobs(&self, plan_id: &str) -> Result<Vec<PoolJob>> {
        Ok(self
            .all_jobs()?
            .into_iter()
            .filter(|job| job.plan_id == plan_id)
            .collect())
    }

    /// The result-set directories a plan's bench jobs write: each job's repeats under its set stem.
    pub(crate) fn snapshot_dirs(&self, plan_id: &str) -> Result<Vec<String>> {
        Ok(self
            .plan_jobs(plan_id)?
            .iter()
            .filter(|job| job.kind == JobKind::Bench)
            .filter_map(|job| {
                job.set_id
                    .as_deref()
                    .map(|stem| crate::db::bench::repeat_dirs(stem, job.repeats))
            })
            .flatten()
            .collect())
    }

    /// The ids of the plans that still have a job that has not ended.
    pub(crate) fn unfinished_run_ids(&self) -> Result<HashSet<String>> {
        let mut stmt = self.conn.prepare(
            "SELECT DISTINCT plan_id FROM jobs WHERE state NOT IN ('done', 'failed', 'cancelled')",
        )?;
        Ok(stmt
            .query_map([], |row| row.get(0))?
            .collect::<rusqlite::Result<_>>()?)
    }

    /// What the plan's class backoff says while its jobs wait for a pod.
    pub(crate) fn capacity_wait(&self, plan_id: &str, now: i64) -> Result<Option<CapacityWait>> {
        let jobs = self.plan_jobs(plan_id)?;
        let Some(job) = jobs.iter().find(|job| job.state == JobState::Queued) else {
            return Ok(None);
        };
        let backoffs = self.backoffs()?;
        let rows: Vec<_> = backoffs
            .iter()
            .filter(|((class, _), _)| *class == job.class_id)
            .map(|(_, row)| row)
            .collect();
        let Some(next) = rows.iter().map(|row| row.next_try_at).min() else {
            return Ok(None);
        };
        Ok(Some(CapacityWait {
            pass: rows.iter().map(|row| row.pass).max().unwrap_or(0) + 1,
            waited_min: ((now - job.created_at).max(0) / 60) as u64,
            retry_secs: (next - now).max(0) as u64,
            price_cap: self
                .gpu_classes()?
                .get(&job.class_id)
                .and_then(|c| c.max_price_per_hour),
        }))
    }

    /// Pods replaced after a fault since `since`: attempts that ended with a pod's fault.
    pub(crate) fn replacements_since(&self, since: i64) -> Result<usize> {
        self.pod_fault_attempts("a.ended_at >= ?1", since)
    }

    /// Pods replaced after a fault under the plan `plan_id`.
    pub(crate) fn replacements_of_plan(&self, plan_id: &str) -> Result<usize> {
        self.pod_fault_attempts("j.plan_id = ?1", plan_id)
    }

    /// Historical expected start time `E[S_c]` for `class_id` from `pods` and `pod_events` (design 7), or
    /// `None` when no pods of this class have been recorded yet.
    pub(crate) fn class_expected_start_secs(&self, class_id: &str) -> Result<Option<i64>> {
        let mut stmt = self.conn.prepare(
            "SELECT p.id, p.created_at,
                    (SELECT MIN(e.at) FROM pod_events e
                     WHERE e.pod_id = p.id AND e.kind IN ('probe_ok', 'idle')) AS ready_at
             FROM pods p
             WHERE p.managed_by = 'pool' AND p.class_id = ?1",
        )?;
        let rows: Vec<(String, String, Option<i64>)> = stmt
            .query_map(params![class_id], |row| {
                Ok((row.get(0)?, row.get(1)?, row.get(2)?))
            })?
            .collect::<rusqlite::Result<_>>()?;
        if rows.is_empty() {
            return Ok(None);
        }
        let mut boot_ok = Vec::new();
        let mut reached_idle = 0usize;
        for (_, created_iso, ready_at) in &rows {
            if let Some(ready) = ready_at {
                reached_idle += 1;
                if let Some(created) = crate::clock::secs_from_iso(created_iso) {
                    let delta = (*ready - created).max(60);
                    boot_ok.push(delta);
                }
            }
        }
        let fallback = self
            .gpu_classes()?
            .get(class_id)
            .map(|c| c.boot_deadline_secs)
            .unwrap_or(1200);
        Ok(Some(crate::plan::expected_start_secs_formula(
            &boot_ok,
            rows.len(),
            reached_idle,
            fallback,
        )))
    }

    /// Pool pods (`managed_by = 'pool'`), live first then newest terminated, up to `limit`.
    pub(crate) fn all_pool_pods(&self, limit: usize) -> Result<Vec<PoolPod>> {
        self.query_pool_pods(&format!(
            "WHERE managed_by = 'pool'
             ORDER BY CASE WHEN pool_state = 'terminated' THEN 1 ELSE 0 END,
                      created_at DESC, id DESC
             LIMIT {}",
            limit as i64
        ))
    }

    /// The latest `limit` events recorded for `pod_id` (excluding internal `pod_shape` snapshots),
    /// returned oldest first.
    pub(crate) fn pod_events_of(&self, pod_id: &str, limit: usize) -> Result<Vec<PodEventRow>> {
        let mut stmt = self.conn.prepare(
            "SELECT at, kind, detail FROM pod_events
             WHERE pod_id = ?1 AND kind != 'pod_shape'
             ORDER BY at DESC, id DESC LIMIT ?2",
        )?;
        let mut rows: Vec<PodEventRow> = stmt
            .query_map(params![pod_id, limit as i64], |row| {
                Ok(PodEventRow {
                    at: row.get(0)?,
                    kind: row.get(1)?,
                    detail: row.get(2)?,
                })
            })?
            .collect::<rusqlite::Result<_>>()?;
        rows.reverse();
        Ok(rows)
    }

    /// Distinct plan ids with spend or job records, newest activity first.
    pub(crate) fn budget_plan_ids(&self, limit: usize) -> Result<Vec<String>> {
        let mut stmt = self.conn.prepare(
            "SELECT plan_id FROM (
                 SELECT plan_id, MAX(created_at) AS ts FROM budgets GROUP BY plan_id
                 UNION ALL
                 SELECT plan_id, MAX(updated_at) AS ts FROM jobs GROUP BY plan_id
                 UNION ALL
                 SELECT run_id AS plan_id, MAX(held_from) AS ts FROM pod_holders GROUP BY run_id
                 UNION ALL
                 SELECT plan_id, MAX(sent_at) AS ts FROM create_intents GROUP BY plan_id
             )
             GROUP BY plan_id
             ORDER BY MAX(ts) DESC, plan_id DESC
             LIMIT ?1",
        )?;
        let rows = stmt
            .query_map(params![limit as i64], |row| row.get::<_, String>(0))?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(rows)
    }

    /// Remaining USD liability of `plan_id` at `now`: open holder spans on live ledger pods plus open create intents.
    pub(crate) fn plan_liability(&self, plan_id: &str, now: i64) -> Result<f64> {
        let holds_liability: f64 = self
            .spend_holds(Some(plan_id), None)?
            .iter()
            .filter(|h| h.held_until.is_none() && h.deleted_at.is_none())
            .map(|h| h.remaining_commitment(now))
            .sum();
        let intents_liability: f64 = self
            .open_intents()?
            .iter()
            .filter(|i| i.plan_id == plan_id)
            .map(|i| i.liability())
            .sum();
        Ok(holds_liability + intents_liability)
    }

    /// Total remaining USD liability across all live ledger pods and open create intents at `now`.
    pub(crate) fn total_live_liability(&self, now: i64) -> Result<f64> {
        let live: f64 = self
            .spend_live_pods()?
            .iter()
            .map(|pod| pod.remaining_commitment(now))
            .sum();
        let open: f64 = self.open_intents()?.iter().map(|i| i.liability()).sum();
        Ok(live + open)
    }

    fn pod_fault_attempts(&self, condition: &str, arg: impl rusqlite::ToSql) -> Result<usize> {
        let [boot, unhealthy, host, lost] = [
            FailureCause::BootFault,
            FailureCause::Unhealthy,
            FailureCause::HostFault,
            FailureCause::PodLost,
        ]
        .map(FailureCause::as_str);
        let count: i64 = self.conn.query_row(
            &format!(
                "SELECT COUNT(*) FROM job_attempts a JOIN jobs j ON j.id = a.job_id
                 WHERE {condition} AND a.cause IN ('{boot}', '{unhealthy}', '{host}', '{lost}')"
            ),
            params![arg],
            |row| row.get(0),
        )?;
        Ok(count.max(0) as usize)
    }
}

/// A plan's status string, from its jobs (the strings the dashboard page knows).
fn plan_status(jobs: &[PoolJob], waiting_for_capacity: bool) -> String {
    let live = |state: JobState| jobs.iter().any(|job| job.state == state);
    if live(JobState::Running) {
        return if jobs.iter().all(|job| job.kind == JobKind::Exec) {
            "running".into()
        } else {
            "sweeping".into()
        };
    }
    if live(JobState::Setup) {
        return "setup".into();
    }
    if live(JobState::Blocked) {
        return "blocked".into();
    }
    if live(JobState::RetryWait) {
        return "provisioning (replacing a pod)".into();
    }
    if live(JobState::Queued) {
        return if waiting_for_capacity {
            "provisioning (waiting for capacity)".into()
        } else {
            "provisioning".into()
        };
    }
    let done = jobs.iter().filter(|j| j.state == JobState::Done).count();
    if done == jobs.len() {
        return "done".into();
    }
    if jobs.iter().all(|j| j.state == JobState::Cancelled) {
        return "cancelled".into();
    }
    if done > 0 {
        let missing: Vec<String> = jobs
            .iter()
            .filter(|j| j.state != JobState::Done)
            .map(|j| j.model.clone().unwrap_or_else(|| j.id.clone()))
            .collect();
        return format!("incomplete: {}", missing.join(", "));
    }
    "failed".into()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::db::{BackoffRow, GpuClassConfig};

    fn queued_job(id: &str, plan_id: &str, class_id: &str, created_at: i64) -> PoolJob {
        PoolJob {
            id: id.to_string(),
            plan_id: plan_id.to_string(),
            kind: JobKind::Bench,
            class_id: class_id.to_string(),
            state: JobState::Queued,
            budget_usd: 5.0,
            max_burn_usd_per_hour: 2.0,
            max_price_per_hour: Some(0.40),
            est_s: 600,
            budget_s: 900,
            give_up_at: None,
            payload_json: "{}".to_string(),
            pod_id: None,
            lease_token: None,
            exit_code: None,
            reason: None,
            created_at,
            updated_at: created_at,
            started_at: None,
            ended_at: None,
            model: Some("dense".to_string()),
            set_id: Some(format!("{plan_id}-dense")),
            host_identity: None,
            repeats: 1,
            repeats_gathered: 0,
            attempts_charged: 0,
            retry_after: None,
        }
    }

    fn class(max_price_per_hour: Option<f64>) -> GpuClassConfig {
        GpuClassConfig {
            id: "rtx3090".to_string(),
            gpu_types: vec!["NVIDIA GeForce RTX 3090".to_string()],
            clouds: vec!["SECURE".to_string(), "COMMUNITY".to_string()],
            image: "ghcr.io/kikijiki/poot-bench@sha256:abc".to_string(),
            container_disk_gb: 40,
            gpu_count: 1,
            min_cuda: None,
            max_price_per_hour,
            idle_ttl_secs: 900,
            boot_deadline_secs: 1200,
            max_age_secs: 43_200,
            data_centers: vec![],
            env: std::collections::HashMap::new(),
            min_uplink_mbps: 1.0,
        }
    }

    fn backoff(class_id: &str, cloud: &str, next_try_at: i64, pass: u32) -> BackoffRow {
        BackoffRow {
            class_id: class_id.to_string(),
            cloud: cloud.to_string(),
            next_try_at,
            pass,
            same_400_detail: None,
            same_400_passes: 0,
        }
    }

    /// The dashboard's "waiting for capacity" is read from the class's `backoff` row (the pass it is on, how
    /// long the plan has waited, the soonest retry, and the class's price cap), not from a log line. Mutation:
    /// take `pass` from the wrong row or the soonest `next_try_at` from the latest, and the numbers go red.
    #[test]
    fn a_capacity_wait_is_read_from_the_class_backoff_row() {
        let db = Db::open(":memory:").unwrap();
        db.admit_gpu_class(&class(Some(0.40)), 900).unwrap();
        db.insert_job(&queued_job("job-a", "run-1", "rtx3090", 900))
            .unwrap();
        db.upsert_backoff(&backoff("rtx3090", "COMMUNITY", 1_140, 2))
            .unwrap();
        db.upsert_backoff(&backoff("rtx3090", "SECURE", 1_060, 1))
            .unwrap();

        let wait = db
            .capacity_wait("run-1", 1_000)
            .unwrap()
            .expect("a queued class with a backoff is waiting");
        assert_eq!(wait.pass, 3, "one past the highest recorded pass");
        assert_eq!(wait.waited_min, 1, "the plan has waited one minute");
        assert_eq!(wait.retry_secs, 60, "the soonest of the class's clouds");
        assert_eq!(wait.price_cap, Some(0.40), "a price-cap miss names the cap");
    }

    /// With no backoff recorded for the class, or with no queued job left, there is nothing to say: the page
    /// shows "provisioning", never a wait it cannot read.
    #[test]
    fn a_plan_without_a_wait_row_or_a_queued_job_has_none() {
        let db = Db::open(":memory:").unwrap();
        db.admit_gpu_class(&class(Some(0.40)), 900).unwrap();
        db.insert_job(&queued_job("job-a", "run-1", "rtx3090", 900))
            .unwrap();
        assert_eq!(
            db.capacity_wait("run-1", 1_000).unwrap(),
            None,
            "no backoff row: nothing is being waited out"
        );

        db.upsert_backoff(&backoff("rtx3090", "COMMUNITY", 1_060, 1))
            .unwrap();
        db.update_job_state("job-a", JobState::Running, None, None, 1_000)
            .unwrap();
        assert_eq!(
            db.capacity_wait("run-1", 1_000).unwrap(),
            None,
            "backoff of a class no queued job waits on is not the plan's wait"
        );
    }

    /// A class with no price cap reports none (the dashboard then names no cap).
    #[test]
    fn a_class_without_a_price_cap_reports_none() {
        let db = Db::open(":memory:").unwrap();
        db.admit_gpu_class(&class(None), 900).unwrap();
        db.insert_job(&queued_job("job-a", "run-1", "rtx3090", 900))
            .unwrap();
        db.upsert_backoff(&backoff("rtx3090", "COMMUNITY", 1_060, 1))
            .unwrap();
        assert_eq!(
            db.capacity_wait("run-1", 1_000).unwrap().unwrap().price_cap,
            None
        );
    }

    /// Replacement counts come from `job_attempts`: only attempts that ended with a pod's fault (boot,
    /// unhealthy, host, lost) count, `replacements_since` is bounded by the attempt's `ended_at`, and other
    /// causes (a flaky bench retry, a capacity pass) never count as a replacement. Mutation: count every
    /// attempt with a cause, or the attempts of another plan, and the numbers go red.
    #[test]
    fn replacements_are_counted_from_job_attempts() {
        let db = Db::open(":memory:").unwrap();
        db.insert_job(&queued_job("job-a", "run-1", "rtx3090", 900))
            .unwrap();
        db.insert_job(&queued_job("job-b", "run-2", "rtx3090", 900))
            .unwrap();
        db.record_instant_attempt(
            "job-a",
            Some("pod-1"),
            1_100,
            FailureCause::HostFault,
            "gpu died mid-run",
        )
        .unwrap();
        db.record_instant_attempt(
            "job-a",
            Some("pod-2"),
            1_200,
            FailureCause::BootFault,
            "ssh never published",
        )
        .unwrap();
        db.record_instant_attempt(
            "job-a",
            Some("pod-3"),
            1_300,
            FailureCause::BenchFlaky,
            "a repeat hiccup, retried on the same pod",
        )
        .unwrap();
        db.record_instant_attempt(
            "job-b",
            Some("pod-4"),
            1_150,
            FailureCause::Capacity,
            "no capacity in COMMUNITY",
        )
        .unwrap();

        assert_eq!(
            db.replacements_of_plan("run-1").unwrap(),
            2,
            "only pod faults of this plan count"
        );
        assert_eq!(db.replacements_of_plan("run-2").unwrap(), 0);
        assert_eq!(
            db.replacements_since(1_150).unwrap(),
            1,
            "bounded by each attempt's ended_at"
        );
        assert_eq!(db.replacements_since(1_000).unwrap(), 2);
        assert_eq!(db.replacements_since(1_400).unwrap(), 0);
    }

    /// An exec plan carries its command in `scenario` and reports `"running"` (not `"sweeping"`) while
    /// executing, so the dashboard and status board name and track exec jobs properly. Mutation: drop the
    /// `exec_payload` fallback in `dashboard_run` and `scenario` becomes empty.
    #[test]
    fn exec_plan_dashboard_view_exposes_command_and_running_status() {
        let db = Db::open(":memory:").unwrap();
        let mut job = queued_job("exec-1", "exec-1", "sm120-wave4-batch", 1_000);
        job.kind = JobKind::Exec;
        job.state = JobState::Running;
        job.payload_json = serde_json::json!({
            "cmd": "bash /root/run-sm120-phase5b.sh",
            "setup": null,
            "uploads": [],
            "ssh_key": "~/.ssh/id_ed25519",
            "log_path": "/tmp/exec-1.log",
            "image_digest": "sha256:abc",
        })
        .to_string();
        db.insert_job(&job).unwrap();

        let view = db.dashboard_run("exec-1").unwrap().expect("exec run view");
        assert_eq!(view.kind, "exec");
        assert_eq!(view.scenario, "bash /root/run-sm120-phase5b.sh");
        assert_eq!(view.status, "running");
    }
}
