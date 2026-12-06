use super::{Context, Db, ErrorKind, OptionalExtension, Result, bail, now_iso, params};
use crate::runpod::SpendRefusal;

/// The SQL condition for a run that has not reached a terminal status. Every query that means "nonterminal" uses
/// this one list, so a new terminal status is added in one place.
macro_rules! unfinished {
    () => {
        "(status NOT IN ('done','failed','aborted','cancelled','abandoned') AND status NOT LIKE 'incomplete%')"
    };
}

/// A run record. `status` drives resume/teardown. `kind` is the resumable bench `sweep` (the `run`
/// command) or a one-off `exec`; both are recorded so every pod is tracked, but only `sweep` rows are
/// eligible for resume (see `resumable_runs`).
#[derive(Debug, Clone)]
pub(crate) struct Run {
    pub id: String,
    pub kind: String, // sweep | exec
    pub git_ref: String,
    pub scenario: String,
    /// Runs of the whole matrix per model, one results directory each. Fixed when the run is created: a
    /// resumed run sweeps, gathers and reports the number it started with, whatever the new command line says.
    pub repeats: u32,
    pub models: Vec<String>,
    pub gpu_types: String,
    pub image: String,
    pub status: String, // new | provisioned | setup | sweeping | gathering | running | done | failed | aborted
    pub pod_id: Option<String>,
}

impl Run {
    /// The results directories one model's sweep wrote, given the `bench run --run-id` it recorded: the run
    /// itself for one repeat, else `<run_id>-r1` .. `-rN`, each a valid `bench compare` input.
    pub(crate) fn model_snapshot_dirs(&self, run_id: &str) -> Vec<String> {
        repeat_dirs(run_id, self.repeats)
    }
}

fn repeat_dirs(run_id: &str, repeats: u32) -> Vec<String> {
    if repeats == 1 {
        vec![run_id.to_string()]
    } else {
        (1..=repeats).map(|n| format!("{run_id}-r{n}")).collect()
    }
}

/// A kept-warm exec pod a later exec may adopt (see [`Db::find_warm_execs`]).
#[derive(Debug, Clone)]
pub(crate) struct WarmExec {
    pub run_id: String,
    pub image: String,
    pub pod_id: String,
    pub host: String,
    pub port: u16,
    pub warm_until: String, // UTC ISO; expired once <= now_iso()
}

/// A kept-warm exec run whose window has ended (see [`Db::expired_warm_execs`]).
#[derive(Debug, Clone)]
pub(crate) struct ExpiredWarm {
    pub run_id: String,
    pub pod_id: String,
    pub warm_until: String,
    /// The spend ledger holds a create of `pod_id`: this database can show it rented the pod, which an automatic
    /// delete requires (POOT-ADR-0121 Q9).
    pub created_here: bool,
}

/// A run's claim on a pod another run left (see [`Db::claim_pod`]).
#[derive(Debug, Clone, Copy)]
pub(crate) struct PodClaim<'a> {
    pub run_id: &'a str,
    /// The owner the claiming run is recorded with, as the caller read it: the claiming process's own, or for a
    /// resume the gone process the run is taken from.
    pub recorded: &'a ExecOwner,
    /// The claiming process, which the claim records as the run's owner.
    pub owner: &'a ExecOwner,
    pub pod_id: &'a str,
    /// The pod's ssh host and port; `None` while it is still booting.
    pub endpoint: Option<(&'a str, u16)>,
    /// For an `exec` adopting a warm pod: the warm row it probed, which must still be the one on the pod.
    pub warm: Option<&'a WarmExec>,
}

/// What [`ClaimAdmission`] runs once [`Db::claim_pod`] has committed the claim.
pub(crate) type OnClaimCommitted<'a> = Box<dyn FnOnce() + 'a>;

/// The spend half of a claim: what whoever pays for it decides inside [`Db::claim_pod`]'s transaction, and records
/// there when it admits the claim.
pub(crate) type ClaimAdmission<'a> = Box<
    dyn FnOnce(&PodClaim<'_>) -> Result<std::result::Result<OnClaimCommitted<'a>, ClaimRefused>>
        + 'a,
>;

/// Why [`Db::claim_pod`] refused a claim. Nothing was changed.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub(crate) enum ClaimRefused {
    #[error("the window it was kept warm for has ended, so it is due to be deleted")]
    WindowEnded,
    #[error("run {0} is still driving it")]
    Held(String),
    #[error("the pod or the claiming run changed meanwhile")]
    Changed,
    #[error("it has reached the end of the time it may live, so it is due to be deleted")]
    PastLimit,
    #[error("the spend ledger holds no live create of it, so no limit would hold it")]
    Unrecorded,
    #[error("spend guard refused the takeover: {0}")]
    Spend(#[source] SpendRefusal),
}

/// Identity of the local process that owns a nonterminal `exec` row. A PID can be reused, so the
/// process start tick and boot id must also match before the owner counts as live. `/proc/<pid>` only shows
/// the processes of the reader's own pid namespace, so a pid is evidence of death only inside the namespace
/// the owner was recorded in.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ExecOwner {
    pub hostname: String,
    pub pid: i64,
    pub boot_id: String,
    pub start_ticks: String,
    /// Identity of the pid namespace the owner runs in (`pid:[inode]`, the `/proc/self/ns/pid` link).
    pub pid_ns: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum OwnerLiveness {
    /// The recorded owner is still the same local process.
    Live,
    /// The recorded owner is provably gone, or the PID now names a different process.
    Dead,
    /// Reap cannot prove dead safely, so normal reap must keep the row protected.
    Unknown,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct ExecReapReport {
    pub aborted: usize,
    pub kept_live: usize,
    pub kept_unknown: usize,
}

/// Final DB-side protection snapshot for one normal reap pass.
///
/// A pod of this database is an orphan unless an unfinished run records it (`pod_ids`, which also holds the
/// idle pods) or an open create intent names it (`open_intent_names`): until the intent resolves, nobody
/// knows whose pod it is. A create that answered makes its pod the run's in the same transaction that closes
/// the intent, so no pod is ever between the two.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct ReapProtection {
    pub pod_ids: Vec<String>,
    pub open_intent_names: Vec<String>,
}

#[derive(Debug, Clone)]
struct ExecReapCandidate {
    id: String,
    status: String,
    warm_until: Option<String>,
    owner_hostname: Option<String>,
    owner_pid: Option<i64>,
    owner_boot_id: Option<String>,
    owner_start_ticks: Option<String>,
    owner_pid_ns: Option<String>,
}

impl ExecReapCandidate {
    fn owner(&self) -> Option<ExecOwner> {
        match (
            self.owner_hostname.clone(),
            self.owner_pid,
            self.owner_boot_id.clone(),
            self.owner_start_ticks.clone(),
            self.owner_pid_ns.clone(),
        ) {
            (Some(hostname), Some(pid), Some(boot_id), Some(start_ticks), Some(pid_ns)) => {
                Some(ExecOwner {
                    hostname,
                    pid,
                    boot_id,
                    start_ticks,
                    pid_ns,
                })
            }
            _ => None,
        }
    }
}

impl ExecOwner {
    pub(crate) fn current() -> Result<Self> {
        let pid = std::process::id() as i64;
        Ok(Self {
            hostname: local_hostname(),
            pid,
            boot_id: local_boot_id().context("read local boot id")?,
            start_ticks: process_start_ticks(pid)
                .context("read current process start ticks")?
                .context("current process disappeared while reading start ticks")?,
            pid_ns: local_pid_ns().context("read local pid namespace")?,
        })
    }

    pub(crate) fn local_liveness(&self) -> OwnerLiveness {
        let hostname = local_hostname();
        if self.hostname != hostname {
            return OwnerLiveness::Unknown;
        }
        let boot_id = match local_boot_id() {
            Ok(id) => id,
            Err(_) => return OwnerLiveness::Unknown,
        };
        if self.boot_id != boot_id {
            return OwnerLiveness::Dead;
        }
        // A pid missing from /proc proves death only where the pid is visible: another or unreadable pid
        // namespace (a sandbox that keeps the host's hostname and boot id) can hide a live owner.
        match local_pid_ns() {
            Ok(ns) if ns == self.pid_ns => {}
            _ => return OwnerLiveness::Unknown,
        }
        process_start_liveness(process_start_ticks(self.pid), &self.start_ticks)
    }
}

fn local_pid_ns() -> Result<String> {
    Ok(std::fs::read_link("/proc/self/ns/pid")?
        .to_string_lossy()
        .into_owned())
}

fn local_hostname() -> String {
    std::fs::read_to_string("/proc/sys/kernel/hostname")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .or_else(|| std::env::var("HOSTNAME").ok())
        .unwrap_or_else(|| "unknown".to_string())
}

fn local_boot_id() -> Result<String> {
    Ok(std::fs::read_to_string("/proc/sys/kernel/random/boot_id")?
        .trim()
        .to_string())
}

fn process_start_ticks(pid: i64) -> Result<Option<String>> {
    if pid <= 0 {
        bail!("invalid pid {pid}");
    }
    let stat = match std::fs::read_to_string(format!("/proc/{pid}/stat")) {
        Ok(stat) => stat,
        Err(e) if e.kind() == ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e.into()),
    };
    let (_, rest) = stat
        .rsplit_once(") ")
        .ok_or_else(|| anyhow::anyhow!("malformed /proc/{pid}/stat"))?;
    let Some(start) = rest.split_whitespace().nth(19) else {
        bail!("missing starttime in /proc/{pid}/stat");
    };
    Ok(Some(start.to_string()))
}

pub(crate) fn process_start_liveness(
    observed: Result<Option<String>>,
    expected_start_ticks: &str,
) -> OwnerLiveness {
    match observed {
        Ok(Some(ticks)) if ticks == expected_start_ticks => OwnerLiveness::Live,
        Ok(Some(_)) | Ok(None) => OwnerLiveness::Dead,
        Err(_) => OwnerLiveness::Unknown,
    }
}

/// Per-model progress inside a run.
#[derive(Debug, Clone, Default)]
pub(crate) struct ModelState {
    pub setup_done: bool,
    pub sweep_done: bool,
    pub pod_run_id: Option<String>, // the harness results dir the sweep wrote on the pod
    pub gathered: bool,
}

/// A run plus its per-model progress, serialized to JSON for the web dashboard.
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
    pub pod_id: Option<String>,
    pub ssh_host: Option<String>,
    pub ssh_port: Option<u16>,
    /// How many times each model's sweep is repeated.
    pub repeats: u32,
    pub models: Vec<ModelView>,
}

#[derive(Debug, Clone, serde::Serialize)]
pub(crate) struct ModelView {
    pub model: String,
    pub setup_done: bool,
    pub sweep_done: bool,
    pub gathered: bool,
    pub pod_run_id: Option<String>,
}

impl Db {
    pub(crate) fn create_run_with_owner(&self, r: &Run, owner: Option<&ExecOwner>) -> Result<()> {
        let now = now_iso();
        self.conn.execute(
            "INSERT INTO runs (
                id, created_at, updated_at, git_ref, scenario, models, gpu_types, image, status, kind,
                owner_hostname, owner_pid, owner_boot_id, owner_start_ticks, owner_pid_ns, repeats
             )
             VALUES (?1, ?2, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15)",
            params![
                r.id,
                now,
                r.git_ref,
                r.scenario,
                r.models.join(","),
                r.gpu_types,
                r.image,
                r.status,
                r.kind,
                owner.map(|o| o.hostname.as_str()),
                owner.map(|o| o.pid),
                owner.map(|o| o.boot_id.as_str()),
                owner.map(|o| o.start_ticks.as_str()),
                owner.map(|o| o.pid_ns.as_str()),
                r.repeats,
            ],
        )?;
        for m in &r.models {
            self.conn.execute(
                "INSERT OR IGNORE INTO model_runs (run_id, model) VALUES (?1, ?2)",
                params![r.id, m],
            )?;
        }
        Ok(())
    }

    /// The unfinished sweeps `req` may resume: the same request (ref, scenario, models, gpu types, image,
    /// repeats), newest first, and no live owner, each with the gone owner it would be taken from. A run whose
    /// owner is alive, cannot be proven dead (another host) or was never recorded belongs to another process and
    /// is never returned: that process still drives its pod.
    pub(crate) fn resumable_runs(
        &self,
        req: &Run,
        liveness: impl Fn(&ExecOwner) -> OwnerLiveness,
    ) -> Result<Vec<(Run, ExecOwner)>> {
        let mut stmt = self.conn.prepare(
            concat!("SELECT id, git_ref, scenario, models, gpu_types, image, status, pod_id, kind, repeats,
                    owner_hostname, owner_pid, owner_boot_id, owner_start_ticks, owner_pid_ns
             FROM runs
             WHERE ", unfinished!(), " AND kind='sweep' AND id<>?1
               AND git_ref=?2 AND scenario=?3 AND models=?4 AND gpu_types=?5 AND image=?6 AND repeats=?7
             ORDER BY created_at DESC"),
        )?;
        let rows = stmt
            .query_map(
                params![
                    req.id,
                    req.git_ref,
                    req.scenario,
                    req.models.join(","),
                    req.gpu_types,
                    req.image,
                    req.repeats
                ],
                |row| {
                    let owner = match (
                        row.get::<_, Option<String>>(10)?,
                        row.get::<_, Option<i64>>(11)?,
                        row.get::<_, Option<String>>(12)?,
                        row.get::<_, Option<String>>(13)?,
                        row.get::<_, Option<String>>(14)?,
                    ) {
                        (
                            Some(hostname),
                            Some(pid),
                            Some(boot_id),
                            Some(start_ticks),
                            Some(pid_ns),
                        ) => Some(ExecOwner {
                            hostname,
                            pid,
                            boot_id,
                            start_ticks,
                            pid_ns,
                        }),
                        _ => None,
                    };
                    Ok((Self::row_to_run(row)?, owner))
                },
            )?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(rows
            .into_iter()
            .filter_map(|(run, owner)| {
                owner
                    .filter(|o| liveness(o) == OwnerLiveness::Dead)
                    .map(|o| (run, o))
            })
            .collect())
    }

    /// The process recorded as driving `run_id`, if one was.
    pub(crate) fn run_owner(&self, run_id: &str) -> Result<Option<ExecOwner>> {
        let row = self
            .conn
            .query_row(
                "SELECT owner_hostname, owner_pid, owner_boot_id, owner_start_ticks, owner_pid_ns FROM runs WHERE id=?1",
                params![run_id],
                |row| {
                    Ok((
                        row.get::<_, Option<String>>(0)?,
                        row.get::<_, Option<i64>>(1)?,
                        row.get::<_, Option<String>>(2)?,
                        row.get::<_, Option<String>>(3)?,
                        row.get::<_, Option<String>>(4)?,
                    ))
                },
            )
            .optional()?;
        Ok(match row {
            Some((Some(hostname), Some(pid), Some(boot_id), Some(start_ticks), Some(pid_ns))) => {
                Some(ExecOwner {
                    hostname,
                    pid,
                    boot_id,
                    start_ticks,
                    pid_ns,
                })
            }
            _ => None,
        })
    }

    /// Every unfinished sweep with the owner it recorded (`None` for a run that never recorded one).
    pub(crate) fn unfinished_sweeps(&self) -> Result<Vec<(Run, Option<ExecOwner>)>> {
        let mut stmt = self.conn.prepare(
            concat!("SELECT id, git_ref, scenario, models, gpu_types, image, status, pod_id, kind, repeats, id
             FROM runs
             WHERE kind='sweep' AND ", unfinished!(), "
             ORDER BY created_at"),
        )?;
        let runs = stmt
            .query_map([], Self::row_to_run)?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        runs.into_iter()
            .map(|run| {
                let owner = self.run_owner(&run.id)?;
                Ok((run, owner))
            })
            .collect()
    }

    /// Every unfinished run, sweep or exec, with the process recorded as its owner.
    pub(crate) fn unfinished_run_owners(&self) -> Result<Vec<(String, Option<ExecOwner>)>> {
        let ids = {
            let mut stmt = self.conn.prepare(concat!(
                "SELECT id FROM runs WHERE ",
                unfinished!(),
                " ORDER BY id"
            ))?;
            stmt.query_map([], |row| row.get::<_, String>(0))?
                .collect::<rusqlite::Result<Vec<_>>>()?
        };
        ids.into_iter()
            .map(|id| {
                let owner = self.run_owner(&id)?;
                Ok((id, owner))
            })
            .collect()
    }

    /// Make `to` the process that drives `run_id`, an unfinished run recorded as `from`'s with the pod `pod_id`
    /// (`None`: with none). False, with nothing changed, when the row no longer records that: another process took the
    /// run, finished it, or put a pod on it since the caller read it. This is how a run without a pod is resumed, and
    /// how a run another process left is taken before its pod is deleted or it is closed. A run that goes on using a
    /// pod is taken through [`Db::claim_pod`], which also holds the pod for its new time.
    pub(crate) fn swap_run_owner(
        &self,
        run_id: &str,
        pod_id: Option<&str>,
        from: &ExecOwner,
        to: &ExecOwner,
    ) -> Result<bool> {
        let swapped = self.conn.execute(
            concat!(
                "UPDATE runs
                 SET owner_hostname=?3, owner_pid=?4, owner_boot_id=?5, owner_start_ticks=?6, owner_pid_ns=?7,
                     updated_at=?8
                 WHERE id=?1 AND pod_id IS ?2 AND ",
                unfinished!(),
                "
                   AND owner_hostname IS ?9
                   AND owner_pid IS ?10
                   AND owner_boot_id IS ?11
                   AND owner_start_ticks IS ?12
                   AND owner_pid_ns IS ?13"
            ),
            params![
                run_id,
                pod_id,
                to.hostname,
                to.pid,
                to.boot_id,
                to.start_ticks,
                to.pid_ns,
                now_iso(),
                from.hostname,
                from.pid,
                from.boot_id,
                from.start_ticks,
                from.pid_ns,
            ],
        )?;
        Ok(swapped == 1)
    }

    /// Forget the run's pod (it is gone and a replacement is coming); the run stays unfinished.
    pub(crate) fn clear_run_pod(&self, run_id: &str) -> Result<()> {
        self.conn.execute(
            "UPDATE runs SET pod_id=NULL, ssh_host=NULL, ssh_port=NULL, updated_at=?2 WHERE id=?1",
            params![run_id, now_iso()],
        )?;
        Ok(())
    }

    /// When the pod was recorded as created (UTC ISO, comparable with [`now_iso`]).
    pub(crate) fn pod_created_at(&self, pod_id: &str) -> Result<Option<String>> {
        Ok(self
            .conn
            .query_row(
                "SELECT created_at FROM pods WHERE id=?1",
                params![pod_id],
                |row| row.get(0),
            )
            .optional()?)
    }

    fn row_to_run(row: &rusqlite::Row) -> rusqlite::Result<Run> {
        let models: String = row.get(3)?;
        Ok(Run {
            id: row.get(0)?,
            git_ref: row.get(1)?,
            scenario: row.get(2)?,
            models: models
                .split(',')
                .filter(|s| !s.is_empty())
                .map(String::from)
                .collect(),
            gpu_types: row.get(4)?,
            image: row.get(5)?,
            status: row.get(6)?,
            pod_id: row.get(7)?,
            kind: row.get(8)?,
            repeats: row.get(9)?,
        })
    }

    /// Card 437: refuses to overwrite a row still inside its keep-warm window. [`Self::set_warm`] stores
    /// warm-ness in `status`, so an unguarded write would leave a terminal status with `warm_until` in the
    /// future: unadoptable ([`Self::find_warm_execs`] filters `status='warm'`) and reapable
    /// ([`Self::reap_protection`] treats terminal statuses as reapable), destroying a deliberately kept pod.
    ///
    /// Legitimate exits from 'warm' use their own guarded SQL ([`Self::claim_pod`],
    /// [`Self::try_abort_warm_exec`], [`Self::close_expired_warm`], and `abort_exec_candidate` under `reap --all`).
    /// This write does not refuse an expired warm row.
    pub(crate) fn set_status(&self, run_id: &str, status: &str) -> Result<()> {
        let now = now_iso();
        self.conn.execute(
            "UPDATE runs SET status=?2, updated_at=?3
             WHERE id=?1
               AND NOT (status='warm' AND warm_until IS NOT NULL AND warm_until > ?3)",
            params![run_id, status, now],
        )?;
        Ok(())
    }

    pub(crate) fn set_pod(
        &self,
        run_id: &str,
        pod_id: &str,
        host: Option<&str>,
        port: Option<u16>,
    ) -> Result<()> {
        self.conn.execute(
            "UPDATE runs SET pod_id=?2, ssh_host=?3, ssh_port=?4, updated_at=?5 WHERE id=?1",
            params![run_id, pod_id, host, port.map(|p| p as i64), now_iso()],
        )?;
        Ok(())
    }

    pub(crate) fn model_state(&self, run_id: &str, model: &str) -> Result<ModelState> {
        self.conn
            .query_row(
                "SELECT setup_done, sweep_done, pod_run_id, gathered FROM model_runs WHERE run_id=?1 AND model=?2",
                params![run_id, model],
                |row| {
                    Ok(ModelState {
                        setup_done: row.get::<_, i64>(0)? != 0,
                        sweep_done: row.get::<_, i64>(1)? != 0,
                        pod_run_id: row.get(2)?,
                        gathered: row.get::<_, i64>(3)? != 0,
                    })
                },
            )
            .optional()
            .map(|o| o.unwrap_or_default())
            .map_err(Into::into)
    }

    pub(crate) fn set_model_setup(&self, run_id: &str, model: &str, done: bool) -> Result<()> {
        self.conn.execute(
            "UPDATE model_runs SET setup_done=?3 WHERE run_id=?1 AND model=?2",
            params![run_id, model, done as i64],
        )?;
        Ok(())
    }

    pub(crate) fn set_model_sweep(
        &self,
        run_id: &str,
        model: &str,
        done: bool,
        pod_run_id: Option<&str>,
    ) -> Result<()> {
        self.conn.execute(
            "UPDATE model_runs SET sweep_done=?3, pod_run_id=COALESCE(?4, pod_run_id) WHERE run_id=?1 AND model=?2",
            params![run_id, model, done as i64, pod_run_id],
        )?;
        Ok(())
    }

    pub(crate) fn set_model_gathered(&self, run_id: &str, model: &str) -> Result<()> {
        self.conn.execute(
            "UPDATE model_runs SET gathered=1 WHERE run_id=?1 AND model=?2",
            params![run_id, model],
        )?;
        Ok(())
    }

    /// The results-snapshot dirs this run produced, each a `<dir>` of the results root: every repeat of every
    /// model's sweep (see [`Run::model_snapshot_dirs`]). Used by the dashboard's Results tab.
    pub(crate) fn snapshot_dirs(&self, run_id: &str) -> Result<Vec<String>> {
        let repeats: u32 = self
            .conn
            .query_row(
                "SELECT repeats FROM runs WHERE id=?1",
                params![run_id],
                |row| row.get(0),
            )
            .optional()?
            .unwrap_or(1);
        let mut stmt = self.conn.prepare(
            "SELECT DISTINCT pod_run_id FROM model_runs WHERE run_id=?1 AND pod_run_id IS NOT NULL ORDER BY model",
        )?;
        let recorded = stmt
            .query_map(params![run_id], |row| row.get::<_, String>(0))?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(recorded
            .iter()
            .flat_map(|base| repeat_dirs(base, repeats))
            .collect())
    }

    /// The name this run's result sets carry: its own id, or the id of the failed run it resumes (see
    /// [`Db::resumable_set_id`]), so the repeats of both runs are one `<set>-<model>-rN` set.
    pub(crate) fn set_id(&self, run_id: &str) -> Result<String> {
        let recorded: Option<Option<String>> = self
            .conn
            .query_row(
                "SELECT set_id FROM runs WHERE id=?1",
                params![run_id],
                |row| row.get(0),
            )
            .optional()?;
        Ok(recorded.flatten().unwrap_or_else(|| run_id.to_string()))
    }

    pub(crate) fn set_set_id(&self, run_id: &str, set_id: &str) -> Result<()> {
        self.conn.execute(
            "UPDATE runs SET set_id=?2 WHERE id=?1",
            params![run_id, set_id],
        )?;
        Ok(())
    }

    /// The result-set name of the newest failed or aborted sweep that asked for what `r` asks for (same ref,
    /// scenario, models and repeats) and started within `max_age_s` of `now_epoch_s`: the run `r` resumes.
    /// Run ids are `run-<epoch seconds>`; an id that is not one is never resumed.
    pub(crate) fn resumable_set_id(
        &self,
        r: &Run,
        now_epoch_s: u64,
        max_age_s: u64,
    ) -> Result<Option<String>> {
        let mut stmt = self.conn.prepare(
            "SELECT id, COALESCE(set_id, id) FROM runs
             WHERE kind='sweep' AND (status IN ('failed','aborted','cancelled','abandoned') OR status LIKE 'incomplete%') AND id<>?1
               AND git_ref=?2 AND scenario=?3 AND models=?4 AND repeats=?5
             ORDER BY created_at DESC",
        )?;
        let candidates = stmt
            .query_map(
                params![r.id, r.git_ref, r.scenario, r.models.join(","), r.repeats],
                |row| Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?)),
            )?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(candidates.into_iter().find_map(|(id, set_id)| {
            let started: u64 = id.strip_prefix("run-")?.split('-').next()?.parse().ok()?;
            (now_epoch_s.saturating_sub(started) <= max_age_s).then_some(set_id)
        }))
    }

    /// Finalize nonterminal `exec` rows only when their owner is gone. An `exec` is non-resumable, but
    /// another process may be running it, so normal reap checks the owner identity before releasing its
    /// pod from `live_pod_ids`. A kept-warm row is left to its window, whoever owned it: while the window
    /// runs the pod is kept on purpose, and once it ends only the delete of the pod closes the row
    /// ([`Self::close_expired_warm`]), so a refused delete is tried again. `force` is the `reap --all`
    /// override.
    pub(crate) fn abort_stale_execs(&self, force: bool) -> Result<ExecReapReport> {
        self.abort_stale_execs_with(force, |owner| owner.local_liveness())
    }

    pub(crate) fn abort_stale_execs_with(
        &self,
        force: bool,
        liveness: impl Fn(&ExecOwner) -> OwnerLiveness,
    ) -> Result<ExecReapReport> {
        let now = now_iso();
        let candidates = {
            let mut stmt = self.conn.prepare(
                concat!("SELECT id, status, warm_until, owner_hostname, owner_pid, owner_boot_id, owner_start_ticks, owner_pid_ns
                 FROM runs
                 WHERE kind='exec' AND ", unfinished!()),
            )?;
            stmt.query_map([], Self::row_to_candidate)?
                .collect::<rusqlite::Result<Vec<_>>>()?
        };

        let mut report = ExecReapReport::default();
        for candidate in candidates {
            if !force && candidate.status == "warm" {
                report.kept_live += 1;
                continue;
            }

            let abort = if force {
                true
            } else {
                match candidate.owner().as_ref().map(&liveness) {
                    Some(OwnerLiveness::Live) => {
                        report.kept_live += 1;
                        false
                    }
                    Some(OwnerLiveness::Dead) => true,
                    Some(OwnerLiveness::Unknown) | None => {
                        report.kept_unknown += 1;
                        false
                    }
                }
            };

            if abort {
                let n = self.abort_exec_candidate(&candidate, &now)?;
                report.aborted += n;
            }
        }
        Ok(report)
    }

    /// `id, status, warm_until` and the five owner columns.
    fn row_to_candidate(row: &rusqlite::Row) -> rusqlite::Result<ExecReapCandidate> {
        Ok(ExecReapCandidate {
            id: row.get(0)?,
            status: row.get(1)?,
            warm_until: row.get(2)?,
            owner_hostname: row.get(3)?,
            owner_pid: row.get(4)?,
            owner_boot_id: row.get(5)?,
            owner_start_ticks: row.get(6)?,
            owner_pid_ns: row.get(7)?,
        })
    }

    fn abort_exec_candidate(&self, candidate: &ExecReapCandidate, now: &str) -> Result<usize> {
        self.conn
            .execute(
                concat!(
                    "UPDATE runs
                 SET status='aborted', updated_at=?2
                 WHERE id=?1
                   AND kind='exec'
                   AND ",
                    unfinished!(),
                    "
                   AND status IS ?3
                   AND warm_until IS ?4
                   AND owner_hostname IS ?5
                   AND owner_pid IS ?6
                   AND owner_boot_id IS ?7
                   AND owner_start_ticks IS ?8
                   AND owner_pid_ns IS ?9"
                ),
                params![
                    candidate.id.as_str(),
                    now,
                    candidate.status.as_str(),
                    candidate.warm_until.as_deref(),
                    candidate.owner_hostname.as_deref(),
                    candidate.owner_pid,
                    candidate.owner_boot_id.as_deref(),
                    candidate.owner_start_ticks.as_deref(),
                    candidate.owner_pid_ns.as_deref(),
                ],
            )
            .map_err(Into::into)
    }

    /// Keep a finished exec's pod warm until `warm_until` (UTC ISO); a later exec with the same image
    /// adopts it via [`find_warm_execs`].
    pub(crate) fn set_warm(&self, run_id: &str, warm_until: &str) -> Result<()> {
        self.conn.execute(
            "UPDATE runs SET status='warm', warm_until=?2, updated_at=?3 WHERE id=?1",
            params![run_id, warm_until, now_iso()],
        )?;
        Ok(())
    }

    /// Give the run `claim.run_id` a pod another process left. This is the one way a run takes a pod its own process
    /// did not rent: an `exec` adopting a warm pod, a `run` reusing a pod, and a resume taking over a dead sweep and
    /// its pod. In one `IMMEDIATE` transaction it records `claim.owner` as the run's process, the pod and its
    /// endpoint on the run, and the run as the pod record's holder; and it ends every other unfinished run that
    /// records the pod (a keep-warm row becomes `done`, the row of a gone process `aborted`), so no later pass
    /// deletes the pod under the claimant and nothing resumes onto it. Returns the runs it aborted.
    ///
    /// Refused, changing nothing, when a warm window on the pod has ended, also while the pod was being looked at
    /// (the pod is then the deleter's); when another unfinished run whose owner is not provably dead records it;
    /// when `reap` has taken the pod or its record is `terminated`; or when the pod, the claiming run or `claim.warm`
    /// is no longer as the caller saw it; and when `admit`, run inside the transaction once the claim is otherwise
    /// good, refuses it. The time is read under the write lock that [`Self::expired_warm_execs`] reads under too, so a
    /// pod it returned is never claimed afterwards.
    pub(crate) fn claim_pod(
        &self,
        claim: &PodClaim<'_>,
        admit: ClaimAdmission<'_>,
    ) -> Result<std::result::Result<Vec<String>, ClaimRefused>> {
        let tx = rusqlite::Transaction::new_unchecked(
            &self.conn,
            rusqlite::TransactionBehavior::Immediate,
        )?;
        let now = now_iso();
        let others = tx
            .prepare(concat!(
                "SELECT id, status, warm_until, owner_hostname, owner_pid, owner_boot_id, owner_start_ticks,
                        owner_pid_ns
                 FROM runs WHERE pod_id=?1 AND id<>?2 AND ",
                unfinished!()
            ))?
            .query_map(params![claim.pod_id, claim.run_id], Self::row_to_candidate)?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        let mut probed_row_stands = claim.warm.is_none();
        for other in &others {
            if other.status == "warm" {
                let until = other.warm_until.as_deref();
                if until.is_none_or(|until| until <= now.as_str()) {
                    return Ok(Err(ClaimRefused::WindowEnded));
                }
                probed_row_stands |= claim.warm.is_some_and(|warm| {
                    warm.run_id == other.id && Some(warm.warm_until.as_str()) == until
                });
            } else if other
                .owner()
                .is_none_or(|owner| owner.local_liveness() != OwnerLiveness::Dead)
            {
                return Ok(Err(ClaimRefused::Held(other.id.clone())));
            }
        }
        let ended: bool = tx.query_row(
            "SELECT EXISTS (SELECT 1 FROM pods WHERE id=?1 AND status IN ('terminated', 'reaping'))",
            params![claim.pod_id],
            |row| row.get(0),
        )?;
        if !probed_row_stands || ended {
            return Ok(Err(ClaimRefused::Changed));
        }
        let on_commit = match admit(claim)? {
            Ok(on_commit) => on_commit,
            Err(refused) => return Ok(Err(refused)),
        };
        tx.execute(
            "UPDATE runs SET status='done', updated_at=?3 WHERE pod_id=?1 AND id<>?2 AND status='warm'",
            params![claim.pod_id, claim.run_id, now],
        )?;
        // What is left unfinished on the pod belongs to a gone process: a live or unprovable one was refused above.
        let aborted = others
            .iter()
            .filter(|other| other.status != "warm")
            .map(|other| other.id.clone())
            .collect::<Vec<_>>();
        tx.execute(
            concat!(
                "UPDATE runs SET status='aborted', updated_at=?3 WHERE pod_id=?1 AND id<>?2 AND ",
                unfinished!()
            ),
            params![claim.pod_id, claim.run_id, now],
        )?;
        let claimed = tx.execute(
            concat!(
                "UPDATE runs
             SET pod_id=?2, ssh_host=?3, ssh_port=?4, updated_at=?5,
                 status=CASE kind WHEN 'exec' THEN 'running' ELSE status END,
                 owner_hostname=?6, owner_pid=?7, owner_boot_id=?8, owner_start_ticks=?9, owner_pid_ns=?10
             WHERE id=?1
               AND ",
                unfinished!(),
                "
               AND owner_hostname IS ?11
               AND owner_pid IS ?12
               AND owner_boot_id IS ?13
               AND owner_start_ticks IS ?14
               AND owner_pid_ns IS ?15"
            ),
            params![
                claim.run_id,
                claim.pod_id,
                claim.endpoint.map(|(host, _)| host),
                claim.endpoint.map(|(_, port)| i64::from(port)),
                now,
                claim.owner.hostname.as_str(),
                claim.owner.pid,
                claim.owner.boot_id.as_str(),
                claim.owner.start_ticks.as_str(),
                claim.owner.pid_ns.as_str(),
                claim.recorded.hostname.as_str(),
                claim.recorded.pid,
                claim.recorded.boot_id.as_str(),
                claim.recorded.start_ticks.as_str(),
                claim.recorded.pid_ns.as_str(),
            ],
        )?;
        if claimed == 0 {
            return Ok(Err(ClaimRefused::Changed));
        }
        tx.execute(
            "UPDATE pods SET status='busy', current_run=?2, updated_at=?3 WHERE id=?1",
            params![claim.pod_id, claim.run_id, now],
        )?;
        tx.commit()?;
        on_commit();
        Ok(Ok(aborted))
    }

    /// Close a still-matching warm row whose pod cannot be adopted any more because it is gone. False when
    /// another process changed the row first.
    pub(crate) fn try_abort_warm_exec(&self, warm: &WarmExec) -> Result<bool> {
        let n = self.conn.execute(
            "UPDATE runs
             SET status='aborted', updated_at=?7
             WHERE id=?1
               AND kind='exec'
               AND status='warm'
               AND image=?2
               AND pod_id=?3
               AND ssh_host=?4
               AND ssh_port IS ?5
               AND warm_until IS ?6",
            params![
                warm.run_id.as_str(),
                warm.image.as_str(),
                warm.pod_id.as_str(),
                warm.host.as_str(),
                warm.port as i64,
                warm.warm_until.as_str(),
                now_iso(),
            ],
        )?;
        Ok(n > 0)
    }

    /// Kept-warm exec rows whose window has ended by `now` (UTC ISO), whatever their image, owner or endpoint.
    /// Read under the write lock, so an adoption in flight is either seen or reads a later time and refuses
    /// ([`Self::claim_pod`]).
    pub(crate) fn expired_warm_execs(&self, now: &str) -> Result<Vec<ExpiredWarm>> {
        let tx = rusqlite::Transaction::new_unchecked(
            &self.conn,
            rusqlite::TransactionBehavior::Immediate,
        )?;
        let rows = tx
            .prepare(
                "SELECT id, pod_id, warm_until,
                        EXISTS (SELECT 1 FROM ledger WHERE ledger.pod_id = runs.pod_id)
                 FROM runs
                 WHERE kind='exec' AND status='warm' AND warm_until IS NOT NULL AND warm_until <= ?1
                   AND pod_id IS NOT NULL
                 ORDER BY warm_until, id",
            )?
            .query_map(params![now], |row| {
                Ok(ExpiredWarm {
                    run_id: row.get(0)?,
                    pod_id: row.get(1)?,
                    warm_until: row.get(2)?,
                    created_here: row.get(3)?,
                })
            })?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        tx.commit()?;
        Ok(rows)
    }

    /// Record an expired warm row `aborted`: its pod is deleted, or the row is handed to `reap`.
    pub(crate) fn close_expired_warm(&self, warm: &ExpiredWarm) -> Result<()> {
        self.conn.execute(
            "UPDATE runs SET status='aborted', updated_at=?4
             WHERE id=?1 AND kind='exec' AND status='warm' AND pod_id=?2 AND warm_until IS ?3",
            params![
                warm.run_id.as_str(),
                warm.pod_id.as_str(),
                warm.warm_until.as_str(),
                now_iso()
            ],
        )?;
        Ok(())
    }

    /// The kept-warm exec pods for `image` with a recorded endpoint, newest first (a tie in `updated_at` goes to
    /// the later row). The caller checks expiry and SSH reachability.
    pub(crate) fn find_warm_execs(&self, image: &str) -> Result<Vec<WarmExec>> {
        let mut stmt = self.conn.prepare(
            "SELECT id, image, pod_id, ssh_host, ssh_port, warm_until FROM runs
             WHERE kind='exec' AND status='warm' AND image=?1 AND pod_id IS NOT NULL
               AND ssh_host IS NOT NULL AND ssh_port IS NOT NULL
             ORDER BY updated_at DESC, rowid DESC",
        )?;
        let rows = stmt
            .query_map(params![image], |row| {
                Ok(WarmExec {
                    run_id: row.get(0)?,
                    image: row.get(1)?,
                    pod_id: row.get(2)?,
                    host: row.get(3)?,
                    port: row.get::<_, i64>(4)? as u16,
                    warm_until: row.get(5)?,
                })
            })?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(rows)
    }

    /// Make `pod_id` the pod of `run_id` while the run is unfinished; no run of that id changes nothing.
    pub(crate) fn attach_pod_to_unfinished_run(&self, run_id: &str, pod_id: &str) -> Result<()> {
        self.conn.execute(
            concat!(
                "UPDATE runs SET pod_id=?2, ssh_host=NULL, ssh_port=NULL, updated_at=?3
                 WHERE id=?1 AND ",
                unfinished!()
            ),
            params![run_id, pod_id, now_iso()],
        )?;
        Ok(())
    }

    /// Whether `run_id` in `runs` is an active (nonterminal, non-`warm`) run without another live pod whose
    /// recorded owner is not provably dead (`None` when `runs` holds no row for `run_id`). When `Some(false)`,
    /// the creator ended, already holds another live pod, or died before learning of `pod_id`, so nothing will
    /// arm a pod-side TTL on it.
    pub(super) fn run_can_take_created_pod(
        &self,
        run_id: &str,
        pod_id: &str,
    ) -> Result<Option<bool>> {
        let state: Option<(bool, bool)> = self
            .conn
            .query_row(
                concat!(
                    "SELECT (",
                    unfinished!(),
                    " AND status != 'warm'),
                     EXISTS (
                         SELECT 1 FROM pods p
                         WHERE p.id = runs.pod_id AND p.id != ?2 AND p.status != 'terminated'
                     )
                     FROM runs WHERE id = ?1"
                ),
                params![run_id, pod_id],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )
            .optional()?;
        let Some((active, holds_other_live_pod)) = state else {
            return Ok(None);
        };
        if !active || holds_other_live_pod {
            return Ok(Some(false));
        }
        let dead = self
            .run_owner(run_id)?
            .is_some_and(|owner| owner.local_liveness() == OwnerLiveness::Dead);
        Ok(Some(!dead))
    }

    /// Snapshot what protects a pod from a normal reap, after the cloud pod list has been read (the caller
    /// owns that ordering). Both reads are one transaction: an intent that closes between them has also made
    /// its pod the run's, so the snapshot sees it one way or the other.
    pub(crate) fn reap_protection(&self) -> Result<ReapProtection> {
        let owner = self.pod_owner_prefix()?;
        let snapshot = self.conn.unchecked_transaction()?;
        let mut protection = ReapProtection {
            open_intent_names: self
                .open_intents()?
                .iter()
                .map(|intent| owner.intent_name(intent.id))
                .collect(),
            ..ReapProtection::default()
        };
        {
            let mut stmt = self.conn.prepare(concat!(
                "SELECT pod_id FROM runs WHERE pod_id IS NOT NULL AND ",
                unfinished!()
            ))?;
            for id in stmt.query_map([], |row| row.get::<_, String>(0))? {
                protection.pod_ids.push(id?);
            }
            // A pod released to `idle` (`--keep-pod`) belongs to no unfinished run, yet it is kept on purpose:
            // the next `run` adopts it (`--reuse-pod`, or the same image). Reaping it first would delete what
            // that run is about to use. Its pod-side TTL ends it if nobody comes.
            let mut idle = self
                .conn
                .prepare("SELECT id FROM pods WHERE status = 'idle'")?;
            for id in idle.query_map([], |row| row.get::<_, String>(0))? {
                protection.pod_ids.push(id?);
            }
        }
        snapshot.commit()?;
        Ok(protection)
    }

    /// Take a listed orphan pod (`pod_id`, already past [`reap_targets`](crate::workflow::reap_targets) so no open
    /// create intent names it) before `reap` deletes it: in one `IMMEDIATE` transaction, check again that no
    /// unfinished run records `pod_id` and its pod record is not `idle`, and mark the pod record `reaping`
    /// ([`Self::fence_pod_reaping`]) so no concurrent [`Self::claim_pod`] can take it while the delete is at RunPod.
    /// False, changing nothing, when another process claimed or released the pod since the protection list was read.
    pub(crate) fn take_orphan_pod(&self, pod_id: &str) -> Result<bool> {
        let tx = rusqlite::Transaction::new_unchecked(
            &self.conn,
            rusqlite::TransactionBehavior::Immediate,
        )?;
        let protected: bool = tx.query_row(
            concat!(
                "SELECT EXISTS (SELECT 1 FROM runs WHERE pod_id=?1 AND ",
                unfinished!(),
                ") OR EXISTS (SELECT 1 FROM pods WHERE id=?1 AND status='idle')"
            ),
            params![pod_id],
            |row| row.get(0),
        )?;
        if protected {
            return Ok(false);
        }
        self.fence_pod_reaping(pod_id)?;
        tx.commit()?;
        Ok(true)
    }

    /// True when at least one unfinished run holds `pod_id` and its recorded owner process is provably
    /// [`OwnerLiveness::Live`] according to `liveness`. Used by `watchdog` rule (b) when no scheduler heartbeat
    /// row exists in `state_meta`.
    pub(crate) fn pod_has_live_holder(
        &self,
        pod_id: &str,
        liveness: impl Fn(&ExecOwner) -> OwnerLiveness,
    ) -> Result<bool> {
        let mut stmt = self.conn.prepare(concat!(
            "SELECT owner_hostname, owner_pid, owner_boot_id, owner_start_ticks, owner_pid_ns
             FROM runs WHERE pod_id = ?1 AND ",
            unfinished!()
        ))?;
        let owners = stmt
            .query_map(params![pod_id], |row| {
                Ok((
                    row.get::<_, Option<String>>(0)?,
                    row.get::<_, Option<i64>>(1)?,
                    row.get::<_, Option<String>>(2)?,
                    row.get::<_, Option<String>>(3)?,
                    row.get::<_, Option<String>>(4)?,
                ))
            })?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        for (hostname, pid, boot_id, start_ticks, pid_ns) in owners {
            if let (Some(hostname), Some(pid), Some(boot_id), Some(start_ticks), Some(pid_ns)) =
                (hostname, pid, boot_id, start_ticks, pid_ns)
            {
                let owner = ExecOwner {
                    hostname,
                    pid,
                    boot_id,
                    start_ticks,
                    pid_ns,
                };
                if liveness(&owner) == OwnerLiveness::Live {
                    return Ok(true);
                }
            }
        }
        Ok(false)
    }

    /// The pod_id recorded for a run, if any (card 230). The SIGINT/SIGTERM handler calls this on a fresh
    /// connection because the main thread's `Connection` is not `Sync`. `Ok(None)` when there is no pod
    /// or row; an error makes the handler skip teardown.
    pub(crate) fn pod_id_for_run(&self, run_id: &str) -> Result<Option<String>> {
        Ok(self
            .conn
            .query_row(
                "SELECT pod_id FROM runs WHERE id = ?",
                params![run_id],
                |row| row.get::<_, Option<String>>(0),
            )
            .optional()?
            .flatten())
    }

    /// Recent runs with per-model progress for the web dashboard: one query for runs, one per run for models.
    pub(crate) fn dashboard(&self, limit: i64) -> Result<Vec<RunView>> {
        self.run_views("ORDER BY created_at DESC LIMIT ?1", params![limit])
    }

    /// One run as the dashboard shows it, whatever its age, or `None` for an id the DB does not know.
    pub(crate) fn dashboard_run(&self, run_id: &str) -> Result<Option<RunView>> {
        Ok(self.run_views("WHERE id=?1", params![run_id])?.pop())
    }

    /// The runs that `tail` (a `WHERE`/`ORDER BY`/`LIMIT` clause of the `runs` table) selects, with their models.
    fn run_views(&self, tail: &str, args: impl rusqlite::Params) -> Result<Vec<RunView>> {
        let mut stmt = self.conn.prepare(&format!(
            "SELECT id, created_at, updated_at, git_ref, scenario, gpu_types, image, status, pod_id, ssh_host, ssh_port, kind, repeats
             FROM runs {tail}"
        ))?;
        let mut runs = stmt
            .query_map(args, |row| {
                Ok(RunView {
                    id: row.get(0)?,
                    created_at: row.get(1)?,
                    updated_at: row.get(2)?,
                    git_ref: row.get(3)?,
                    scenario: row.get(4)?,
                    gpu_types: row.get(5)?,
                    image: row.get(6)?,
                    status: row.get(7)?,
                    pod_id: row.get(8)?,
                    ssh_host: row.get(9)?,
                    ssh_port: row.get::<_, Option<i64>>(10)?.map(|p| p as u16),
                    kind: row.get(11)?,
                    repeats: row.get(12)?,
                    models: Vec::new(),
                })
            })?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        for r in &mut runs {
            let mut ms = self.conn.prepare(
                "SELECT model, setup_done, sweep_done, gathered, pod_run_id
                 FROM model_runs WHERE run_id=?1 ORDER BY model",
            )?;
            r.models = ms
                .query_map([&r.id], |row| {
                    Ok(ModelView {
                        model: row.get(0)?,
                        setup_done: row.get::<_, i64>(1)? != 0,
                        sweep_done: row.get::<_, i64>(2)? != 0,
                        gathered: row.get::<_, i64>(3)? != 0,
                        pod_run_id: row.get(4)?,
                    })
                })?
                .collect::<rusqlite::Result<Vec<_>>>()?;
        }
        Ok(runs)
    }

    /// The ids of the runs that have not reached a terminal status.
    pub(crate) fn unfinished_run_ids(&self) -> Result<std::collections::HashSet<String>> {
        let mut stmt = self
            .conn
            .prepare(concat!("SELECT id FROM runs WHERE ", unfinished!()))?;
        let ids = stmt
            .query_map([], |row| row.get::<_, String>(0))?
            .collect::<rusqlite::Result<_>>()?;
        Ok(ids)
    }

    /// All recent runs for the `status` command.
    pub(crate) fn recent_runs(&self, limit: i64) -> Result<Vec<(Run, String)>> {
        let mut stmt = self.conn.prepare(
            "SELECT id, git_ref, scenario, models, gpu_types, image, status, pod_id, kind, repeats, updated_at
             FROM runs ORDER BY created_at DESC LIMIT ?1",
        )?;
        let rows = stmt
            .query_map([limit], |row| {
                let run = Self::row_to_run(row)?;
                let updated: String = row.get(10)?;
                Ok((run, updated))
            })?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(rows)
    }
}

#[cfg(test)]
pub(crate) mod test_only {
    use super::*;

    impl Db {
        /// A run with no recorded owner (the orchestrator always records one).
        pub(crate) fn create_run(&self, r: &Run) -> Result<()> {
            self.create_run_with_owner(r, None)
        }

        pub(crate) fn set_exec_owner(&self, run_id: &str, owner: &ExecOwner) -> Result<()> {
            self.conn.execute(
                "UPDATE runs
                 SET owner_hostname=?2, owner_pid=?3, owner_boot_id=?4, owner_start_ticks=?5, owner_pid_ns=?6, updated_at=?7
                 WHERE id=?1 AND kind='exec'",
                params![
                    run_id,
                    owner.hostname.as_str(),
                    owner.pid,
                    owner.boot_id.as_str(),
                    owner.start_ticks.as_str(),
                    owner.pid_ns.as_str(),
                    now_iso()
                ],
            )?;
            Ok(())
        }

        /// Test-only view of recorded pod ids of nonterminal runs. Production reap uses [`Self::reap_protection`].
        pub(crate) fn live_pod_ids(&self) -> Result<Vec<String>> {
            let mut stmt = self.conn.prepare(concat!(
                "SELECT pod_id FROM runs WHERE pod_id IS NOT NULL AND ",
                unfinished!()
            ))?;
            let ids = stmt
                .query_map([], |row| row.get::<_, String>(0))?
                .collect::<rusqlite::Result<Vec<_>>>()?;
            Ok(ids)
        }

        pub(crate) fn run_status(&self, run_id: &str) -> Result<Option<String>> {
            self.conn
                .query_row(
                    "SELECT status FROM runs WHERE id=?1",
                    params![run_id],
                    |row| row.get(0),
                )
                .optional()
                .map_err(Into::into)
        }

        /// Backdate a pod record's timestamps, to age it past the listing grace.
        pub(crate) fn set_pod_times(
            &self,
            id: &str,
            created_at: &str,
            updated_at: &str,
        ) -> Result<()> {
            self.conn.execute(
                "UPDATE pods SET created_at=?2, updated_at=?3 WHERE id=?1",
                params![id, created_at, updated_at],
            )?;
            Ok(())
        }

        /// Record `owner` on a run whatever it records, to stage what another process left or did.
        pub(crate) fn set_owner(&self, run_id: &str, owner: &ExecOwner) -> Result<()> {
            self.conn.execute(
                "UPDATE runs SET owner_hostname=?2, owner_pid=?3, owner_boot_id=?4, owner_start_ticks=?5, owner_pid_ns=?6
                 WHERE id=?1",
                params![run_id, owner.hostname, owner.pid, owner.boot_id, owner.start_ticks, owner.pid_ns],
            )?;
            Ok(())
        }

        /// Backdate a run, to place it behind the runs the dashboard lists.
        pub(crate) fn set_created_at(&self, run_id: &str, created_at: &str) -> Result<()> {
            self.conn.execute(
                "UPDATE runs SET created_at=?2 WHERE id=?1",
                params![run_id, created_at],
            )?;
            Ok(())
        }
    }
}
