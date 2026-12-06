//! `state reset`: switch an older state database to this build's schema (design 8.3).
//!
//! The order is the safety property. Every refusal is decided before anything is touched, and decided again
//! under the database's write lock: the schema is not older than this build's, a create intent is open, a pod is
//! too young for the list to show, a run's process is alive, or Runpod's list shows a pod of this database. The
//! database's own reasons come first, so Runpod is asked only about a database that could be reset. A create of
//! schema 4 that got no answer is the one thing the reset resolves itself, by two lists a minute apart with no
//! lock held between them. Only then are the dashboard units stopped (an old binary among them would otherwise
//! open the file in the middle of the switch), the file backed up, the schema rebuilt, this binary installed as
//! the dashboard's copy and the units started again.

#[cfg(test)]
mod tests;

use std::path::{Path, PathBuf};
use std::time::Duration;

use crate::db::{ResetFacts, ResetSource, SCHEMA_VERSION, SchemaFound, Unanswered, stored_schema};
use crate::runpod::{MISS_SPACING_SECS, RESOLVE_AFTER_SECS};

use super::{
    Clock, Context, PodApi, Result, RunPod, SystemClock, anyhow, bail, iso_from_secs, log,
    now_secs, runpod_api_key,
};

/// The units that run the dashboard's copy of the binary on this box, in the order they are stopped: the
/// timers first, so they cannot start the reconcile or watchdog services again, then the scheduler and dashboard.
pub(super) const DASHBOARD_UNITS: [&str; 6] = [
    "poot-reconcile.timer",
    "poot-reconcile.service",
    "poot-watchdog.timer",
    "poot-watchdog.service",
    "poot-scheduler.service",
    "poot-dashboard.service",
];

/// What is started again, in this order, of what was stopped. The reconcile and watchdog services are oneshots:
/// their timers start them.
const STARTED_AGAIN: [&str; 4] = [
    "poot-dashboard.service",
    "poot-scheduler.service",
    "poot-reconcile.timer",
    "poot-watchdog.timer",
];

/// How much later than `spend_creates.created_at` a schema-4 create could send its POST: that build read the
/// clock before fetching the GPU catalog and balance (60 s client timeout each) and before taking the 10 s
/// database write lock.
pub(super) const SCHEMA_4_PRE_POST_SECS: i64 = 130;

/// Minimum age of a schema-4 unanswered create before a pod list may judge it (`120 + 130 = 250` s).
pub(super) const UNANSWERED_RESOLVE_AFTER_SECS: i64 = RESOLVE_AFTER_SECS + SCHEMA_4_PRE_POST_SECS;

/// How long after the switch the version is read again. A writer that was waiting for the write lock tries
/// again only when SQLite's busy handler wakes it, and that sleeps up to 100 ms between tries; this is well past
/// that, and the read takes the write lock, so it waits for that writer's commit. A process that reaches its
/// stamp later still is not seen.
const STAMP_SETTLE: Duration = Duration::from_secs(1);

/// The service manager the dashboard units run under.
pub(super) trait Services {
    /// Whether the unit is running or starting. A unit that does not exist is not; a manager that cannot be
    /// asked is an error.
    fn is_running(&self, unit: &str) -> Result<bool>;
    fn stop(&self, unit: &str) -> Result<()>;
    fn start(&self, unit: &str) -> Result<()>;
}

/// `systemctl --user`.
struct SystemdUser;

impl SystemdUser {
    fn systemctl(&self, args: &[&str]) -> Result<String> {
        super::sh(
            std::process::Command::new("systemctl")
                .arg("--user")
                .args(args),
            &format!("systemctl --user {}", args.join(" ")),
        )
    }
}

impl Services for SystemdUser {
    fn is_running(&self, unit: &str) -> Result<bool> {
        let state = self.systemctl(&["show", "--property=ActiveState", "--value", unit])?;
        Ok(matches!(
            state.trim(),
            "active" | "activating" | "reloading" | "deactivating"
        ))
    }

    fn stop(&self, unit: &str) -> Result<()> {
        self.systemctl(&["stop", unit]).map(drop)
    }

    fn start(&self, unit: &str) -> Result<()> {
        self.systemctl(&["start", unit]).map(drop)
    }
}

/// The dashboard that reads the database being reset.
pub(super) struct Dashboard<'a> {
    pub(super) services: &'a dyn Services,
    /// The binary of the new schema: this process's own.
    pub(super) new_binary: PathBuf,
    /// The dashboard's own copy, which its units run.
    pub(super) installed_binary: PathBuf,
}

/// Why a `state reset` changed nothing.
#[derive(Debug, thiserror::Error)]
pub(super) enum ResetRefusal {
    #[error("there is no state database at {0}: a first run creates one")]
    NoDatabase(String),
    #[error(
        "the state database already has schema version {SCHEMA_VERSION}: there is nothing to reset"
    )]
    AlreadyCurrent,
    #[error(
        "the state database has schema version {0}, newer than this build ({SCHEMA_VERSION}): an older binary does \
         not reset it. Rebuild poot-orchestrator from current master"
    )]
    Newer(i64),
    #[error("{0} is not a state database (tables, but no schema version)")]
    NotAStateDatabase(String),
    #[error(
        "Runpod lists pods of this state database: {}. Delete them first (on the RunPod dashboard, or with \
         `reap --all` of the binary that made them; neither latches a halt)",
        .0.join(", ")
    )]
    OwnedPodsListed(Vec<String>),
    #[error(
        "these create intents are open, so each may have rented a pod: {}. Resolve them first: run `reap` with the \
         binary that made them two minutes or more after the create, and again a minute later",
        .0.join(", ")
    )]
    OpenCreates(Vec<String>),
    #[error(
        "these pods were rented too recently for Runpod's list to prove them gone: {}. Try again in two minutes",
        .0.join(", ")
    )]
    YoungPods(Vec<String>),
    #[error("these runs have a live process: {}. Stop it first", .0.join(", "))]
    LiveRuns(Vec<String>),
    #[error(
        "these creates of the old database got no answer, and Runpod's list cannot judge one until \
         {UNANSWERED_RESOLVE_AFTER_SECS} s after it was recorded: {}. Run `state reset` again then",
        .0.join(", ")
    )]
    UnansweredTooRecent(Vec<String>),
}

/// What a `state reset` did.
#[derive(Debug)]
pub(super) struct ResetReport {
    pub(super) backup: PathBuf,
    /// Unanswered creates of the old schema that two lists did not show: taken as having rented nothing.
    pub(super) unanswered_dropped: usize,
    pub(super) halts_carried: usize,
    pub(super) started: Vec<&'static str>,
}

/// What the database refuses on its own. Checked before Runpod is asked for anything: the write lock is held
/// from this check to the commit, and a slow list would make a running command's commits fail.
fn refuse_by_database(facts: &ResetFacts) -> Result<()> {
    if !facts.open_creates.is_empty() {
        return Err(ResetRefusal::OpenCreates(facts.open_creates.clone()).into());
    }
    if !facts.young_pods.is_empty() {
        return Err(ResetRefusal::YoungPods(facts.young_pods.clone()).into());
    }
    if !facts.live_runs.is_empty() {
        return Err(ResetRefusal::LiveRuns(facts.live_runs.clone()).into());
    }
    Ok(())
}

/// Read Runpod's list and refuse while it shows a pod of this database, by its owner prefix or by the name of
/// an unanswered create.
fn refuse_listed<P: PodApi + ?Sized>(facts: &ResetFacts, pods: &P) -> Result<()> {
    let listed = pods
        .list_pods()
        .context("state reset could not list RunPod pods, so it changed nothing")?;
    let owned: Vec<String> = listed
        .iter()
        .filter(|pod| {
            facts.owner.as_ref().is_some_and(|o| o.owns(&pod.name))
                || facts.unanswered.iter().any(|u| u.name == pod.name)
        })
        .map(|pod| format!("{} ({})", pod.id, pod.name))
        .collect();
    if !owned.is_empty() {
        return Err(ResetRefusal::OwnedPodsListed(owned).into());
    }
    Ok(())
}

/// Refuse the unanswered creates `refused` picks out, by pod name.
fn refuse_unanswered(facts: &ResetFacts, refused: impl Fn(&Unanswered) -> bool) -> Result<()> {
    let names: Vec<String> = facts
        .unanswered
        .iter()
        .filter(|u| refused(u))
        .map(|u| u.name.clone())
        .collect();
    if names.is_empty() {
        Ok(())
    } else {
        Err(ResetRefusal::UnansweredTooRecent(names).into())
    }
}

/// Lock the database at `path` when it is one of an older schema.
fn lock_older(path: &Path) -> Result<ResetSource> {
    if !path.exists() {
        return Err(ResetRefusal::NoDatabase(path.display().to_string()).into());
    }
    let source = ResetSource::lock(path)?;
    match source.schema()? {
        SchemaFound::Fresh => Err(ResetRefusal::NoDatabase(path.display().to_string()).into()),
        SchemaFound::Version(0) => {
            Err(ResetRefusal::NotAStateDatabase(path.display().to_string()).into())
        }
        SchemaFound::Version(SCHEMA_VERSION) => Err(ResetRefusal::AlreadyCurrent.into()),
        SchemaFound::Version(found) if found > SCHEMA_VERSION => {
            Err(ResetRefusal::Newer(found).into())
        }
        SchemaFound::Version(_) => Ok(source),
    }
}

/// The first of the two looks at the unanswered creates of the old schema (design 5.7), then the wait between
/// them. Each must be old enough for the list to judge it, and the list must not show it. Returns the ones that
/// passed; the second look is the reset's own list, read under the write lock at least
/// [`MISS_SPACING_SECS`] later. The wait holds no lock: another process must be able to write meanwhile.
/// Without unanswered creates there is nothing to wait for.
fn first_look<P: PodApi + ?Sized>(
    path: &Path,
    pods: &P,
    now: i64,
    clock: &dyn Clock,
) -> Result<Vec<Unanswered>> {
    // The lock is dropped with `source` at the end of this block.
    let facts = {
        let source = lock_older(path)?;
        source.facts(now)?
    };
    refuse_by_database(&facts)?;
    if facts.unanswered.is_empty() {
        return Ok(Vec::new());
    }
    refuse_unanswered(&facts, |u| u.sent_at > now - UNANSWERED_RESOLVE_AFTER_SECS)?;
    refuse_listed(&facts, pods)?;
    log(format!(
        "{} create(s) of the old database got no answer and no list shows them; looking again in \
         {MISS_SPACING_SECS}s",
        facts.unanswered.len()
    ));
    clock.sleep(Duration::from_secs(MISS_SPACING_SECS.unsigned_abs()));
    Ok(facts.unanswered)
}

/// Start again what was stopped. Every unit is tried; the first failure is returned.
fn start_again(services: &dyn Services, stopped: &[&'static str]) -> Result<Vec<&'static str>> {
    let mut started = Vec::new();
    let mut failure = None;
    for unit in STARTED_AGAIN {
        if !stopped.contains(&unit) {
            continue;
        }
        match services.start(unit) {
            Ok(()) => started.push(unit),
            Err(e) => {
                failure.get_or_insert(e.context(format!("start {unit} again")));
            }
        }
    }
    match failure {
        Some(e) => Err(e),
        None => Ok(started),
    }
}

/// Replace `installed` with `binary`. A rename, so a process still running the old copy keeps its file.
fn install(binary: &Path, installed: &Path) -> Result<()> {
    let dir = installed
        .parent()
        .ok_or_else(|| anyhow!("{} has no parent directory", installed.display()))?;
    std::fs::create_dir_all(dir).with_context(|| format!("create {}", dir.display()))?;
    let staged = installed.with_extension("new");
    std::fs::copy(binary, &staged)
        .with_context(|| format!("copy {} to {}", binary.display(), staged.display()))?;
    std::fs::rename(&staged, installed).with_context(|| format!("replace {}", installed.display()))
}

/// Reset the state database at `path`. `dashboard` is `None` for a database no dashboard reads.
pub(super) fn reset_state<P: PodApi + ?Sized>(
    path: &Path,
    pods: &P,
    dashboard: Option<&Dashboard<'_>>,
    now: i64,
    clock: &dyn Clock,
) -> Result<ResetReport> {
    let looked_at = first_look(path, pods, now, clock)?;
    // From here to the commit the write lock is held, and everything is checked again under it.
    let source = lock_older(path)?;
    let now = now + i64::try_from(clock.elapsed().as_secs()).unwrap_or(i64::MAX - now);
    let facts = source.facts(now)?;
    refuse_by_database(&facts)?;
    // One that appeared during the wait has had no first look.
    refuse_unanswered(&facts, |u| !looked_at.contains(u))?;
    refuse_listed(&facts, pods)?;

    let mut stopped = Vec::new();
    // Everything up to the rebuild's commit leaves the old database as it was, so a failure there starts the
    // stopped units again.
    let switched = (|| -> Result<PathBuf> {
        if let Some(dashboard) = dashboard {
            for unit in DASHBOARD_UNITS {
                if dashboard.services.is_running(unit)? {
                    log(format!("stopping {unit}"));
                    dashboard.services.stop(unit)?;
                    stopped.push(unit);
                }
            }
        }
        let stamp = iso_from_secs(now).replace(['-', ':'], "");
        let backup = PathBuf::from(format!("{}.bak-{stamp}", path.display()));
        source
            .backup(&backup)
            .with_context(|| format!("back the state database up to {}", backup.display()))?;
        source.rebuild(&facts)?;
        Ok(backup)
    })();
    let backup = match switched {
        Ok(backup) => backup,
        Err(e) => {
            if let Some(dashboard) = dashboard
                && let Err(start) = start_again(dashboard.services, &stopped)
            {
                log(format!("  {start:#}"));
            }
            return Err(e.context("the state database was not changed"));
        }
    };
    let mut started = Vec::new();
    if let Some(dashboard) = dashboard {
        // From here the database has the new schema. An old copy of the dashboard refuses it, so a failed
        // install leaves the units stopped.
        install(&dashboard.new_binary, &dashboard.installed_binary).with_context(|| {
            format!(
                "the state database was reset (backup {}), but the dashboard's binary was not installed, so its \
                 units stay stopped: copy this binary to {} and start them",
                backup.display(),
                dashboard.installed_binary.display()
            )
        })?;
        started = start_again(dashboard.services, &stopped).with_context(|| {
            format!("the state database was reset (backup {})", backup.display())
        })?;
    }
    // A process of an older build that had passed its version check before the switch runs the rest of its
    // open after the commit, and that ends by stamping its own version.
    clock.sleep(STAMP_SETTLE);
    let after = stored_schema(path).with_context(|| {
        format!(
            "the state database was reset (backup {}), but its version could not be read again afterwards, so an \
             older process may have stamped over it. Stop every orchestrator process, then run `halt --list` of \
             this build: it refuses a stamped file. Do not delete the file",
            backup.display()
        )
    })?;
    if let SchemaFound::Version(found) = after
        && found != SCHEMA_VERSION
    {
        bail!(
            "the state database was reset (backup {}), but its user_version is {found} now, not {SCHEMA_VERSION}: \
             an orchestrator process of an older build ran during the reset and stamped its version over the new \
             tables. Stop every orchestrator process, then run `state reset` again. Do not delete the file",
            backup.display()
        );
    }
    Ok(ResetReport {
        backup,
        unanswered_dropped: facts.unanswered.len(),
        halts_carried: facts.halts.len(),
        started,
    })
}

/// Whether the dashboard reads the database at `state_db`: its unit serves the default one under `$HOME`.
/// Any other file (a test's, a lane's own) leaves the units and the installed binary alone.
pub(super) fn dashboard_reads(state_db: &Path, home: &Path) -> bool {
    let served = home.join(".local/state/poot-orchestrator/state.db");
    match (state_db.canonicalize(), served.canonicalize()) {
        (Ok(asked), Ok(served)) => asked == served,
        _ => false,
    }
}

/// The `state reset` command.
pub(crate) fn cmd_state_reset(state_db: &str) -> Result<()> {
    let rp = RunPod::new(runpod_api_key()?)?;
    let Some(home) = std::env::var_os("HOME").map(PathBuf::from) else {
        bail!("HOME is not set, so the dashboard's database cannot be told from any other");
    };
    let path = Path::new(state_db);
    let services = SystemdUser;
    let dashboard = if dashboard_reads(path, &home) {
        Some(Dashboard {
            services: &services,
            new_binary: std::env::current_exe().context("find this binary")?,
            installed_binary: home.join(".local/bin/poot-orchestrator-dash"),
        })
    } else {
        log(format!(
            "{state_db} is not the database the dashboard serves: its units and binary are left alone"
        ));
        None
    };
    let report = reset_state(
        path,
        &rp,
        dashboard.as_ref(),
        now_secs(),
        &SystemClock::start(),
    )?;
    log(format!(
        "{state_db} now has schema version {SCHEMA_VERSION}; the old file is at {}",
        report.backup.display()
    ));
    log(format!(
        "carried over: the owner prefix, the create numbering and {} latched halt(s)",
        report.halts_carried
    ));
    if report.unanswered_dropped > 0 {
        log(format!(
            "{} create(s) of the old database got no answer: two lists showed no pod of theirs (they remain in \
             the backup)",
            report.unanswered_dropped
        ));
    }
    if !report.started.is_empty() {
        log(format!("started again: {}", report.started.join(", ")));
    }
    Ok(())
}
