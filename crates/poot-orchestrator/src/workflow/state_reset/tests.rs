//! SC-007: `state reset`, against a state database of the schema it replaces, a fake pod list and a fake
//! service manager (the real `systemctl` is never run).

use std::cell::{Cell, RefCell};
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::time::Duration;

use rusqlite::{Connection, params};

use super::*;
use crate::db::{Db, ExecOwner, HaltKind, NewIntent};
use crate::runpod::{MISS_SPACING_SECS, Pod, PodStatus, RESOLVE_AFTER_SECS};

/// The tables of schema 4, as the last build of it created them (`spend_creates` held the creates, a NULL
/// `pod_id` being one with no answer, and `spend_halt` the one halt).
const SCHEMA_4: &str = "
    CREATE TABLE runs (
        id TEXT PRIMARY KEY, created_at TEXT NOT NULL, updated_at TEXT NOT NULL, git_ref TEXT NOT NULL,
        scenario TEXT NOT NULL, models TEXT NOT NULL, gpu_types TEXT NOT NULL, image TEXT NOT NULL,
        status TEXT NOT NULL, pod_id TEXT, ssh_host TEXT, ssh_port INTEGER,
        kind TEXT NOT NULL DEFAULT 'sweep', warm_until TEXT, owner_hostname TEXT, owner_pid INTEGER,
        owner_boot_id TEXT, owner_start_ticks TEXT, owner_pid_ns TEXT,
        repeats INTEGER NOT NULL DEFAULT 1, set_id TEXT);
    CREATE TABLE model_runs (run_id TEXT NOT NULL, model TEXT NOT NULL,
        setup_done INTEGER NOT NULL DEFAULT 0, sweep_done INTEGER NOT NULL DEFAULT 0, pod_run_id TEXT,
        gathered INTEGER NOT NULL DEFAULT 0, PRIMARY KEY (run_id, model));
    CREATE TABLE pods (id TEXT PRIMARY KEY, gpu_type TEXT NOT NULL, cloud TEXT NOT NULL, cost_per_hr REAL,
        image TEXT NOT NULL, status TEXT NOT NULL, ssh_host TEXT, ssh_port INTEGER, current_run TEXT,
        created_at TEXT NOT NULL, updated_at TEXT NOT NULL);
    CREATE TABLE spend_creates (id INTEGER PRIMARY KEY AUTOINCREMENT, plan_id TEXT NOT NULL,
        pod_name TEXT NOT NULL, created_at INTEGER NOT NULL, pod_id TEXT, price_per_hr REAL NOT NULL,
        deleted_at INTEGER);
    CREATE TABLE spend_halt (id INTEGER PRIMARY KEY CHECK (id = 1), kind TEXT NOT NULL, reason TEXT NOT NULL,
        at INTEGER NOT NULL);
    CREATE TABLE state_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
    INSERT INTO state_meta (key, value) VALUES ('state_id', '0badcafe');
    PRAGMA user_version = 4;
";

/// The spend tables a schema-4 open creates when the file lacks them.
const OLD_OPEN_TABLES: &str = "
    CREATE TABLE IF NOT EXISTS spend_creates (id INTEGER PRIMARY KEY AUTOINCREMENT, plan_id TEXT NOT NULL,
        pod_name TEXT NOT NULL, created_at INTEGER NOT NULL, pod_id TEXT, price_per_hr REAL NOT NULL,
        deleted_at INTEGER);
    CREATE TABLE IF NOT EXISTS spend_halt (id INTEGER PRIMARY KEY CHECK (id = 1), kind TEXT NOT NULL,
        reason TEXT NOT NULL, at INTEGER NOT NULL);
";

const OLD_PREFIX: &str = "poot-orch-0badcafe-";
const NOW: i64 = 2_000_000_000;

/// A directory with a schema-4 database in WAL mode, as the live one is: one finished run, and its pod billed
/// and deleted.
struct Old {
    dir: PathBuf,
    path: PathBuf,
    /// Held open, so what it committed is still in the write-ahead log when the reset backs the file up.
    writer: Connection,
}

impl Old {
    fn new(tag: &str) -> Old {
        let dir =
            std::env::temp_dir().join(format!("poot-orch-reset-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("state.db");
        let writer = Connection::open(&path).unwrap();
        writer
            .execute_batch(&format!(
                "PRAGMA journal_mode=WAL; PRAGMA wal_autocheckpoint=0; {SCHEMA_4}
                 INSERT INTO runs (id, created_at, updated_at, git_ref, scenario, models, gpu_types, image, status)
                 VALUES ('run-old', 't', 't', 'r', 's', '', 'g', 'i', 'done');
                 INSERT INTO spend_creates (plan_id, pod_name, created_at, pod_id, price_per_hr, deleted_at)
                 VALUES ('run-old', '{OLD_PREFIX}run-old-a1', 100, 'pod-old', 0.22, 200);"
            ))
            .unwrap();
        Old { dir, path, writer }
    }

    fn sql(&self, sql: &str) {
        self.writer.execute_batch(sql).unwrap();
    }

    /// The version and the run ids: what a refused reset must leave as it was.
    fn contents(&self) -> (i64, Vec<String>) {
        contents_of(&self.path)
    }

    fn backups(&self) -> Vec<PathBuf> {
        std::fs::read_dir(&self.dir)
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .filter(|path| path.to_string_lossy().contains(".bak-"))
            .collect()
    }
}

impl Drop for Old {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

fn contents_of(path: &Path) -> (i64, Vec<String>) {
    let conn = Connection::open(path).unwrap();
    let version = conn
        .query_row("PRAGMA user_version", [], |row| row.get(0))
        .unwrap();
    // Schema 11 dropped `runs`; an old-schema file still lists its run ids, a new one has none.
    let runs = match conn.prepare("SELECT id FROM runs ORDER BY id") {
        Ok(mut statement) => statement
            .query_map([], |row| row.get(0))
            .unwrap()
            .collect::<std::result::Result<_, _>>()
            .unwrap(),
        Err(_) => Vec::new(),
    };
    (version, runs)
}

/// The reset's waits: no real time passes. Each wait is recorded and runs `during`.
#[derive(Default)]
struct Waits<'a> {
    waited: RefCell<Vec<Duration>>,
    during: Option<&'a dyn Fn()>,
}

impl Clock for Waits<'_> {
    fn now(&self) -> crate::clock::Timestamp {
        crate::clock::Timestamp::from_secs(self.elapsed().as_secs() as i64)
    }
    fn monotonic(&self) -> crate::clock::Tick {
        let sum: Duration = self.waited.borrow().iter().sum();
        crate::clock::Tick::from_millis(u64::try_from(sum.as_millis()).unwrap_or(u64::MAX))
    }
    fn sleep_until(&self, target: crate::clock::Tick) {
        let d = target.saturating_duration_since(self.monotonic());
        self.waited.borrow_mut().push(d);
        if let Some(during) = self.during {
            during();
        }
    }
}

/// Runpod's list: the `(id, name)` pods, or an outage.
#[derive(Default)]
struct Listed {
    pods: Vec<(String, String)>,
    fails: bool,
    /// From this list call on, `pods_later` are listed too.
    later_from_call: u32,
    pods_later: Vec<(String, String)>,
    /// This list call, counted from 1, fails.
    fails_on_call: u32,
    calls: Cell<u32>,
}

impl PodApi for Listed {
    fn list_pods(&self) -> Result<Vec<Pod>> {
        let call = self.calls.get() + 1;
        self.calls.set(call);
        if self.fails || self.fails_on_call == call {
            bail!("list_pods failed (503)");
        }
        let later =
            (self.later_from_call > 0 && call >= self.later_from_call).then_some(&self.pods_later);
        Ok(self
            .pods
            .iter()
            .chain(later.into_iter().flatten())
            .map(|(id, name)| Pod {
                id: id.clone(),
                name: name.clone(),
                status: PodStatus::Running,
                ssh: Default::default(),
                cuda_version: None,
                cost_per_hr: None,
                created_at: None,
            })
            .collect())
    }
    fn delete_pod(&self, _id: &str) -> Result<()> {
        unimplemented!("a reset deletes nothing")
    }
}

/// A service manager that records what it is told. It checks, at each stop, that the database has not been
/// switched yet, and at each start which schema the unit would find.
struct FakeServices {
    db: PathBuf,
    running: RefCell<BTreeSet<&'static str>>,
    calls: RefCell<Vec<String>>,
    stop_fails: Cell<bool>,
    /// A schema-4 process that opened the file before the switch finishes its open as a unit is started.
    old_binary_stamps: Cell<bool>,
    /// The database path stops being a readable file once the last unit is started again.
    loses_the_database: Cell<bool>,
}

impl FakeServices {
    /// The dashboard and the reconcile timer run; the oneshot reconcile service does not.
    fn running(db: &Path) -> FakeServices {
        FakeServices {
            db: db.to_path_buf(),
            running: RefCell::new(
                ["poot-dashboard.service", "poot-reconcile.timer"]
                    .into_iter()
                    .collect(),
            ),
            calls: RefCell::new(Vec::new()),
            stop_fails: Cell::new(false),
            old_binary_stamps: Cell::new(false),
            loses_the_database: Cell::new(false),
        }
    }

    fn record(&self, verb: &str, unit: &str) {
        self.calls
            .borrow_mut()
            .push(format!("{verb} {unit} v{}", contents_of(&self.db).0));
    }
}

impl Services for FakeServices {
    fn is_running(&self, unit: &str) -> Result<bool> {
        Ok(self.running.borrow().contains(unit))
    }
    fn stop(&self, unit: &str) -> Result<()> {
        if self.stop_fails.get() && unit == "poot-dashboard.service" {
            bail!("stop failed");
        }
        self.record("stop", unit);
        self.running.borrow_mut().remove(unit);
        Ok(())
    }
    fn start(&self, unit: &str) -> Result<()> {
        self.record("start", unit);
        if self.old_binary_stamps.replace(false) {
            // The end of a schema-4 open: it creates the tables it misses and stamps its version.
            Connection::open(&self.db)?
                .execute_batch(&format!("{OLD_OPEN_TABLES} PRAGMA user_version = 4;"))?;
        }
        if unit == "poot-reconcile.timer" && self.loses_the_database.get() {
            // A directory in its place: opening it fails.
            std::fs::remove_file(&self.db)?;
            std::fs::create_dir(&self.db)?;
        }
        let unit = DASHBOARD_UNITS
            .into_iter()
            .find(|known| *known == unit)
            .unwrap();
        self.running.borrow_mut().insert(unit);
        Ok(())
    }
}

fn dashboard<'a>(old: &Old, services: &'a FakeServices) -> Dashboard<'a> {
    let new_binary = old.dir.join("this-binary");
    std::fs::write(&new_binary, format!("schema {SCHEMA_VERSION} build")).unwrap();
    Dashboard {
        services,
        new_binary,
        installed_binary: old.dir.join("bin/poot-orchestrator-dash"),
    }
}

fn refusal(result: Result<ResetReport>) -> ResetRefusal {
    let error = result.expect_err("the reset is refused");
    error
        .downcast::<ResetRefusal>()
        .unwrap_or_else(|other| panic!("not a refusal: {other:#}"))
}

/// A reset that proceeds: the old file is backed up with what was still in its log, the new one has this
/// schema, the same state id (so a pod the old database made is still its own), the latched halt and no run
/// history; the dashboard units are stopped before the switch, the new binary is installed and the units that
/// ran are started again. Mutations: skip carrying the state id (a new one is minted); skip carrying the halt;
/// copy the database file alone as the backup; rebuild before stopping the units.
#[test]
fn a_reset_backs_up_keeps_the_state_id_and_the_halt_and_restarts_the_dashboard() {
    let old = Old::new("proceeds");
    old.sql("INSERT INTO spend_halt (id, kind, reason, at) VALUES (1, 'mismatch', 'balance', 77)");
    let services = FakeServices::running(&old.path);
    let dashboard = dashboard(&old, &services);
    let listed = Listed {
        pods: vec![("pod-x".into(), "poot-orch-11111111-i1".into())],
        ..Listed::default()
    };

    let report = reset_state(&old.path, &listed, Some(&dashboard), NOW, &Waits::default()).unwrap();

    assert_eq!(report.halts_carried, 1);
    let db = Db::open(old.path.to_str().unwrap()).unwrap();
    assert_eq!(
        db.pod_owner_prefix().unwrap().intent_name(1),
        format!("{OLD_PREFIX}i1")
    );
    let halt = db.spend_halt().unwrap().expect("the halt stays latched");
    assert_eq!(
        (halt.kind, halt.reason.as_str(), halt.at),
        (HaltKind::Mismatch, "balance", 77)
    );
    assert_eq!(old.contents(), (SCHEMA_VERSION, vec![]));

    assert_eq!(report.backup, old.dir.join("state.db.bak-20330518T033320Z"));
    assert_eq!(
        contents_of(&report.backup),
        (4, vec!["run-old".to_string()])
    );

    assert_eq!(
        std::fs::read_to_string(&dashboard.installed_binary).unwrap(),
        format!("schema {SCHEMA_VERSION} build")
    );
    assert_eq!(
        *services.calls.borrow(),
        [
            "stop poot-reconcile.timer v4".to_string(),
            "stop poot-dashboard.service v4".to_string(),
            format!("start poot-dashboard.service v{SCHEMA_VERSION}"),
            format!("start poot-reconcile.timer v{SCHEMA_VERSION}"),
        ]
    );
    assert_eq!(
        report.started,
        ["poot-dashboard.service", "poot-reconcile.timer"]
    );
}

/// A database that no dashboard reads is switched without touching any unit or binary.
#[test]
fn a_reset_without_a_dashboard_only_switches_the_database() {
    let old = Old::new("plain");
    let report = reset_state(&old.path, &Listed::default(), None, NOW, &Waits::default()).unwrap();
    assert!(report.started.is_empty());
    assert_eq!(old.contents().0, SCHEMA_VERSION);
}

/// Each reason to refuse leaves the database as it was, writes no backup and touches no unit. Mutations: drop
/// any one check from `refuse_by_database` or `refuse_listed` and its row switches the database.
#[test]
fn a_refused_reset_changes_nothing() {
    type Case = (
        &'static str,
        fn(&Old, &mut Listed),
        fn(&ResetRefusal) -> bool,
    );
    let cases: [Case; 4] = [
        (
            "an owned pod is listed",
            |_, listed| {
                listed
                    .pods
                    .push(("pod-live".into(), format!("{OLD_PREFIX}run-x-a1")));
            },
            |r| matches!(r, ResetRefusal::OwnedPodsListed(pods) if pods[0].starts_with("pod-live")),
        ),
        (
            "a create has no answer yet",
            |old, _| {
                unanswered(old, "run-x", 60);
            },
            |r| matches!(r, ResetRefusal::UnansweredTooRecent(names) if names[0].ends_with("run-x-a1")),
        ),
        (
            "a pod too young to be listed",
            |old, _| {
                old.sql(&format!(
                    "INSERT INTO spend_creates (plan_id, pod_name, created_at, pod_id, price_per_hr)
                     VALUES ('run-x', 'n', {}, 'pod-young', 0.22)",
                    NOW - 30
                ));
            },
            |r| matches!(r, ResetRefusal::YoungPods(pods) if *pods == ["pod-young"]),
        ),
        (
            "a run with a live process",
            |old, _| insert_live_run(old),
            |r| matches!(r, ResetRefusal::LiveRuns(runs) if *runs == ["exec-live"]),
        ),
    ];
    for (case, setup, expected) in cases {
        let old = Old::new(&case.replace(' ', "-"));
        let mut listed = Listed::default();
        setup(&old, &mut listed);
        let before = old.contents();
        let services = FakeServices::running(&old.path);
        let dashboard = dashboard(&old, &services);

        let why = refusal(reset_state(
            &old.path,
            &listed,
            Some(&dashboard),
            NOW,
            &Waits::default(),
        ));

        assert!(expected(&why), "{case}: {why}");
        assert_eq!(old.contents(), before, "{case}");
        assert!(services.calls.borrow().is_empty(), "{case}");
        assert!(old.backups().is_empty(), "{case}");
        assert!(!dashboard.installed_binary.exists(), "{case}");
    }
}

/// A schema-4 create that got no answer, sent `age` seconds before the reset. Its build resolved one only
/// from inside a `run` or `exec`, which then went on to rent, and `reap` and `halt --now` leave the row.
fn unanswered(old: &Old, run: &str, age: i64) -> String {
    let name = format!("{OLD_PREFIX}{run}-a1");
    old.sql(&format!(
        "INSERT INTO spend_creates (plan_id, pod_name, created_at, price_per_hr)
         VALUES ('{run}', '{name}', {}, 0.22)",
        NOW - age
    ));
    name
}

/// The reset resolves an unanswered create of the old schema itself, by the rule of design 5.7 plus the 130 s
/// schema-4 pre-POST margin (`UNANSWERED_RESOLVE_AFTER_SECS` = 250 s): two successful lists a minute apart
/// that do not show its name. It waits without the database's write lock, so another process can still write
/// meanwhile. Mutations: refuse such a row as an open create; take one list; wait while holding the lock.
#[test]
fn a_reset_resolves_an_old_unanswered_create_by_two_spaced_lists() {
    let old = Old::new("unanswered");
    unanswered(&old, "run-x", UNANSWERED_RESOLVE_AFTER_SECS);
    unanswered(&old, "run-y", 1000);
    let writes_while_waiting = RefCell::new(Vec::new());
    let write = || {
        let other = Connection::open(&old.path).unwrap();
        let wrote = other.execute_batch("BEGIN IMMEDIATE; ROLLBACK");
        writes_while_waiting.borrow_mut().push(wrote.is_ok());
    };
    let clock = Waits {
        during: Some(&write),
        ..Waits::default()
    };
    let listed = Listed::default();

    let report = reset_state(&old.path, &listed, None, NOW, &clock).unwrap();

    assert_eq!(report.unanswered_dropped, 2);
    assert_eq!(listed.calls.get(), 2);
    // The wait between the lists, then the one before the version is read again.
    assert_eq!(
        *clock.waited.borrow(),
        [
            Duration::from_secs(MISS_SPACING_SECS.unsigned_abs()),
            STAMP_SETTLE
        ]
    );
    assert_eq!(*writes_while_waiting.borrow(), [true, true]);
    assert_eq!(old.contents().0, SCHEMA_VERSION);
    assert_eq!(contents_of(&report.backup).0, 4);
}

/// The reset does not drop an unanswered create it cannot rule out: one a list shows (the first or the
/// second), one too recent to be judged, one that appears while it waits, or any when the second list fails.
/// Each leaves the old database as it was.
#[test]
fn a_reset_keeps_an_unanswered_create_it_cannot_rule_out() {
    for shown_from in [1, 2] {
        let old = Old::new(&format!("unanswered-listed-{shown_from}"));
        let name = unanswered(&old, "run-x", 1000);
        let before = old.contents();
        let listed = Listed {
            later_from_call: shown_from,
            pods_later: vec![("pod-rented".into(), name.clone())],
            ..Listed::default()
        };
        let why = refusal(reset_state(
            &old.path,
            &listed,
            None,
            NOW,
            &Waits::default(),
        ));
        assert!(
            matches!(&why, ResetRefusal::OwnedPodsListed(pods) if pods[0].starts_with("pod-rented")),
            "listed from call {shown_from}: {why}"
        );
        assert_eq!(listed.calls.get(), shown_from);
        assert_eq!(old.contents(), before);
        assert!(old.backups().is_empty());
    }

    for age in [RESOLVE_AFTER_SECS, UNANSWERED_RESOLVE_AFTER_SECS - 1] {
        let old = Old::new(&format!("unanswered-recent-{age}"));
        let name = unanswered(&old, "run-x", age);
        let listed = Listed::default();
        let why = refusal(reset_state(
            &old.path,
            &listed,
            None,
            NOW,
            &Waits::default(),
        ));
        assert!(
            matches!(&why, ResetRefusal::UnansweredTooRecent(names) if *names == [name.clone()]),
            "age {age}: {why}"
        );
        assert_eq!(listed.calls.get(), 0, "age {age}");
    }

    let old = Old::new("unanswered-appears");
    unanswered(&old, "run-x", 1000);
    let appear = || {
        unanswered(&old, "run-z", -30);
    };
    let clock = Waits {
        during: Some(&appear),
        ..Waits::default()
    };
    let why = refusal(reset_state(
        &old.path,
        &Listed::default(),
        None,
        NOW,
        &clock,
    ));
    assert!(
        matches!(&why, ResetRefusal::UnansweredTooRecent(names) if names[0].ends_with("run-z-a1")),
        "{why}"
    );
    assert_eq!(old.contents().0, 4);

    let old = Old::new("unanswered-outage");
    unanswered(&old, "run-x", 1000);
    let listed = Listed {
        fails_on_call: 2,
        ..Listed::default()
    };
    let error = reset_state(&old.path, &listed, None, NOW, &Waits::default()).unwrap_err();
    assert!(format!("{error:#}").contains("503"), "{error:#}");
    assert_eq!(old.contents().0, 4);
    assert!(old.backups().is_empty());
}

/// What the database alone refuses is refused before Runpod is asked for its list: the write lock is held
/// from the check on, and a slow list would make a running command's commits fail. Mutation: list first.
#[test]
fn a_reset_the_database_refuses_never_lists_pods() {
    type Setup = fn(&Old);
    let cases: [(&str, Setup); 3] = [
        ("a young pod", |old| {
            old.sql(&format!(
                "INSERT INTO spend_creates (plan_id, pod_name, created_at, pod_id, price_per_hr)
                 VALUES ('run-x', 'n', {}, 'pod-young', 0.22)",
                NOW - 30
            ));
        }),
        ("a live run", |old| insert_live_run(old)),
        ("an open intent", |old| {
            old.sql(&format!(
                "DROP TABLE spend_creates;
                 CREATE TABLE create_intents (id INTEGER PRIMARY KEY AUTOINCREMENT, state TEXT, sent_at INTEGER,
                     resolved_at INTEGER);
                 CREATE TABLE ledger (intent INTEGER PRIMARY KEY, pod_id TEXT, deleted_at INTEGER);
                 INSERT INTO create_intents (state, sent_at) VALUES ('open', {});",
                NOW - 1000
            ));
        }),
    ];
    for (case, setup) in cases {
        let old = Old::new(&format!("nolist-{}", case.replace(' ', "-")));
        setup(&old);
        let listed = Listed::default();
        refusal(reset_state(
            &old.path,
            &listed,
            None,
            NOW,
            &Waits::default(),
        ));
        assert_eq!(listed.calls.get(), 0, "{case}: the pod list was read");
    }
}

/// An unfinished run owned by this test process, which is alive.
fn insert_live_run(old: &Old) {
    let me = ExecOwner::current().unwrap();
    old.writer
        .execute(
            "INSERT INTO runs (id, created_at, updated_at, git_ref, scenario, models, gpu_types, image,
                 status, kind, owner_hostname, owner_pid, owner_boot_id, owner_start_ticks, owner_pid_ns)
             VALUES ('exec-live', 't', 't', 'r', 's', '', 'g', 'i', 'running', 'exec', ?1, ?2, ?3, ?4, ?5)",
            params![me.hostname, me.pid, me.boot_id, me.start_ticks, me.pid_ns],
        )
        .unwrap();
}

/// A pod list that cannot be read refuses the reset: an outage is not "no pods".
#[test]
fn a_reset_without_a_pod_list_changes_nothing() {
    let old = Old::new("outage");
    let before = old.contents();
    let listed = Listed {
        fails: true,
        ..Listed::default()
    };
    let error = reset_state(&old.path, &listed, None, NOW, &Waits::default()).unwrap_err();
    assert!(format!("{error:#}").contains("503"), "{error:#}");
    assert_eq!(old.contents(), before);
    assert!(old.backups().is_empty());
}

/// Only an older schema is reset: a newer one belongs to a newer binary, this build's has nothing to switch,
/// and a missing file is not created. Mutation: reset whatever differs from this build's version and the newer
/// database is rebuilt, which is an older binary undoing a schema.
#[test]
fn only_an_older_schema_is_reset() {
    let newer = SCHEMA_VERSION + 1;
    let old = Old::new("newer");
    old.sql(&format!("PRAGMA user_version = {newer}"));
    let before = old.contents();
    let why = refusal(reset_state(
        &old.path,
        &Listed::default(),
        None,
        NOW,
        &Waits::default(),
    ));
    assert!(matches!(why, ResetRefusal::Newer(v) if v == newer), "{why}");
    assert_eq!(old.contents(), before);

    let current = old.dir.join("current.db");
    drop(Db::open(current.to_str().unwrap()).unwrap());
    let why = refusal(reset_state(
        &current,
        &Listed::default(),
        None,
        NOW,
        &Waits::default(),
    ));
    assert!(matches!(why, ResetRefusal::AlreadyCurrent), "{why}");

    let missing = old.dir.join("missing.db");
    let why = refusal(reset_state(
        &missing,
        &Listed::default(),
        None,
        NOW,
        &Waits::default(),
    ));
    assert!(matches!(why, ResetRefusal::NoDatabase(_)), "{why}");
    assert!(!missing.exists());
}

/// A later schema's reset of a database with this build's tables (stood in for by an older version stamp):
/// an open intent refuses it under its pod name, and once resolved the latched halt and the intent numbering
/// carry over, so no pod name is handed out twice. Mutation: do not carry the sequence and the first new
/// intent is 1 again.
#[test]
fn a_database_with_intents_refuses_while_one_is_open_and_never_reuses_a_name() {
    let old = Old::new("intents");
    let path = old.dir.join("five.db");
    let new_intent = NewIntent {
        plan_id: "run-1",
        class: "c",
        gpu: "g",
        cloud: "SECURE",
        rate: 0.22,
        expires_at: 100 + 3 * 3600,
    };
    let (open, name) = {
        let db = Db::open(path.to_str().unwrap()).unwrap();
        let name = db.pod_owner_prefix().unwrap().intent_name(2);
        let first = db.insert_intent(&new_intent, 100).unwrap();
        db.intent_refused(first, 101).unwrap();
        let open = db.insert_intent(&new_intent, 100).unwrap();
        db.latch_halt(HaltKind::Burn, "burn", 5).unwrap();
        db.latch_halt(HaltKind::Now, "cleared later", 6).unwrap();
        db.clear_halt_by_id(2, "lifted", 7).unwrap();
        db.latch_halt(HaltKind::Drain, "drain", 8).unwrap();
        db.stamp_schema(SCHEMA_VERSION - 1);
        (open, name)
    };

    let why = refusal(reset_state(
        &path,
        &Listed::default(),
        None,
        NOW,
        &Waits::default(),
    ));
    assert!(
        matches!(&why, ResetRefusal::OpenCreates(names) if *names == [name.clone()]),
        "{why}"
    );

    Connection::open(&path)
        .unwrap()
        .execute(
            "UPDATE create_intents SET state = 'absent' WHERE id = ?1",
            params![open],
        )
        .unwrap();
    let report = reset_state(&path, &Listed::default(), None, NOW, &Waits::default()).unwrap();
    assert_eq!(
        report.halts_carried, 2,
        "only the two latched halts survive"
    );
    let db = Db::open(path.to_str().unwrap()).unwrap();
    assert_eq!(db.spend_halt().unwrap().unwrap().kind, HaltKind::Burn);
    assert_eq!(db.insert_intent(&new_intent, 200).unwrap(), open + 1);
}

/// A pod whose create was sent long ago but adopted moments ago is too young for Runpod's list to prove it
/// gone: the age that counts is the time it has been known. Mutation: judge it by the create's `sent_at` and
/// the database is switched.
#[test]
fn a_pod_adopted_moments_ago_is_too_young_to_reset() {
    let old = Old::new("young-adopted");
    let path = old.dir.join("five.db");
    {
        let db = Db::open(path.to_str().unwrap()).unwrap();
        let intent = db
            .insert_intent(
                &NewIntent {
                    plan_id: "run-1",
                    class: "c",
                    gpu: "g",
                    cloud: "SECURE",
                    rate: 0.22,
                    expires_at: NOW - 1000 + 3 * 3600,
                },
                NOW - 1000,
            )
            .unwrap();
        db.intent_created(intent, "pod-adopted", 0.22, NOW - 10)
            .unwrap();
        db.stamp_schema(SCHEMA_VERSION - 1);
    }
    let why = refusal(reset_state(
        &path,
        &Listed::default(),
        None,
        NOW,
        &Waits::default(),
    ));
    assert!(
        matches!(&why, ResetRefusal::YoungPods(pods) if *pods == ["pod-adopted"]),
        "{why}"
    );
}

/// A failure before the switch commits (here the backup cannot be written) leaves the old database and starts
/// the stopped units again.
#[test]
fn a_failure_before_the_switch_starts_the_units_again() {
    let old = Old::new("no-backup");
    // `VACUUM INTO` refuses a file that exists.
    std::fs::write(old.dir.join("state.db.bak-20330518T033320Z"), "taken").unwrap();
    let before = old.contents();
    let services = FakeServices::running(&old.path);
    let dashboard = dashboard(&old, &services);

    let error = reset_state(
        &old.path,
        &Listed::default(),
        Some(&dashboard),
        NOW,
        &Waits::default(),
    )
    .unwrap_err();

    assert!(
        format!("{error:#}").contains("was not changed"),
        "{error:#}"
    );
    assert_eq!(old.contents(), before);
    assert_eq!(
        services.calls.borrow()[2..],
        [
            "start poot-dashboard.service v4",
            "start poot-reconcile.timer v4"
        ]
    );
    assert!(!dashboard.installed_binary.exists());
}

/// A unit that will not stop ends the reset before anything changes, and what was stopped runs again.
#[test]
fn a_unit_that_will_not_stop_ends_the_reset() {
    let old = Old::new("no-stop");
    let before = old.contents();
    let services = FakeServices::running(&old.path);
    services.stop_fails.set(true);
    let dashboard = dashboard(&old, &services);

    reset_state(
        &old.path,
        &Listed::default(),
        Some(&dashboard),
        NOW,
        &Waits::default(),
    )
    .unwrap_err();

    assert_eq!(old.contents(), before);
    assert!(old.backups().is_empty());
    assert_eq!(
        *services.calls.borrow(),
        [
            "stop poot-reconcile.timer v4",
            "start poot-reconcile.timer v4"
        ]
    );
}

/// When the new binary cannot be installed the database is already switched, so the units stay stopped (the
/// dashboard's old copy would only refuse it) and the error says what is left to do.
#[test]
fn a_failed_install_leaves_the_units_stopped() {
    let old = Old::new("no-install");
    let services = FakeServices::running(&old.path);
    let mut dashboard = dashboard(&old, &services);
    dashboard.new_binary = old.dir.join("no-such-binary");

    let error = reset_state(
        &old.path,
        &Listed::default(),
        Some(&dashboard),
        NOW,
        &Waits::default(),
    )
    .unwrap_err();

    let text = format!("{error:#}");
    assert!(
        text.contains("was reset") && text.contains("units stay stopped"),
        "{text}"
    );
    assert_eq!(old.contents().0, SCHEMA_VERSION);
    assert!(services.running.borrow().is_empty());
}

/// An older process that had opened the file before the switch stamps its own version over the new tables as it
/// finishes. The reset reads the version again after restarting the units and fails, saying so, instead of
/// reporting a switch that did not hold. Mutation: report success without reading the version again.
#[test]
fn a_version_stamped_over_by_an_older_process_fails_the_reset_loudly() {
    let old = Old::new("stamped-over");
    let services = FakeServices::running(&old.path);
    services.old_binary_stamps.set(true);
    let dashboard = dashboard(&old, &services);

    let error = reset_state(
        &old.path,
        &Listed::default(),
        Some(&dashboard),
        NOW,
        &Waits::default(),
    )
    .unwrap_err();

    let text = format!("{error:#}");
    for part in [
        "user_version is 4",
        "an older build",
        "state.db.bak-20330518T033320Z",
        "Do not delete",
    ] {
        assert!(text.contains(part), "no {part:?} in: {text}");
    }
}

/// A schema-4 process that is waiting for the write lock while the reset holds it: it passed its gate before,
/// and its last statement stamps its version. It is started from inside the reset's pod list (so under the
/// lock) and left to wait there, with the busy timeout that build sets.
struct WaitingOldWriter {
    db: PathBuf,
    writer: RefCell<Option<std::thread::JoinHandle<rusqlite::Result<()>>>>,
}

/// How long the reset is held under the lock once the old writer is about to write. SQLite's busy handler backs
/// off to 100 ms between tries within its first 330 ms, so by now the writer sleeps its longest.
const WRITER_SETTLES: Duration = Duration::from_millis(500);

impl PodApi for WaitingOldWriter {
    fn list_pods(&self) -> Result<Vec<Pod>> {
        let (writing, about_to_write) = std::sync::mpsc::channel();
        let db = self.db.clone();
        let writer = std::thread::spawn(move || {
            let conn = Connection::open(db)?;
            conn.execute_batch("PRAGMA busy_timeout=10000")?;
            writing.send(()).expect("the reset waits for this");
            conn.execute_batch("PRAGMA user_version = 4")
        });
        about_to_write.recv()?;
        #[expect(
            clippy::disallowed_methods,
            reason = "state_reset lock contention test waits briefly for background SQLite writer thread"
        )]
        std::thread::sleep(WRITER_SETTLES);
        assert!(
            !writer.is_finished(),
            "the old writer is waiting for the lock the reset holds"
        );
        *self.writer.borrow_mut() = Some(writer);
        Ok(Vec::new())
    }
    fn delete_pod(&self, _id: &str) -> Result<()> {
        unimplemented!("a reset deletes nothing")
    }
}

/// The race the version re-check exists for, with a real waiting writer and the real clock: the old process
/// stamps only when SQLite's busy handler next tries, up to 100 ms after the reset's commit. The reset waits
/// past that before it reads the version, so it sees the stamp and fails. Mutation: read the version straight
/// after the commit and the reset reports success over a file stamped 4 a moment later.
#[test]
fn a_writer_waiting_on_the_lock_is_seen_by_the_version_check() {
    let old = Old::new("waiting-writer");
    let pods = WaitingOldWriter {
        db: old.path.clone(),
        writer: RefCell::new(None),
    };

    let outcome = reset_state(&old.path, &pods, None, NOW, &SystemClock::start());

    let writer = pods.writer.borrow_mut().take().expect("the writer ran");
    writer.join().unwrap().expect("the old writer stamped");
    assert_eq!(old.contents().0, 4, "the stamp landed over the new tables");
    let error = outcome.expect_err("the reset reported success over the old writer's stamp");
    assert!(
        format!("{error:#}").contains("user_version is 4"),
        "{error:#}"
    );
}

/// A version check that itself fails says what has happened by then: the database was already switched, and
/// where the old one is. Mutation: pass the check's error through bare.
#[test]
fn a_failed_version_check_says_the_reset_already_happened() {
    let old = Old::new("check-fails");
    let services = FakeServices::running(&old.path);
    services.loses_the_database.set(true);
    let dashboard = dashboard(&old, &services);

    let error = reset_state(
        &old.path,
        &Listed::default(),
        Some(&dashboard),
        NOW,
        &Waits::default(),
    )
    .unwrap_err();

    let text = format!("{error:#}");
    for part in [
        "the state database was reset",
        "state.db.bak-20330518T033320Z",
        "could not be read",
        "unable to open",
    ] {
        assert!(text.contains(part), "no {part:?} in: {text}");
    }
}

/// Running the reset again after that finds both builds' tables: a halt latched in either is carried over, and
/// a pod too young in either still refuses. Mutation: read one set of tables over the other and the halt the
/// older build latched is lost.
#[test]
fn a_reset_after_a_stamp_over_carries_the_halts_of_both_builds() {
    let old = Old::new("both-builds");
    let path = old.dir.join("mixed.db");
    {
        let db = Db::open(path.to_str().unwrap()).unwrap();
        db.latch_halt(HaltKind::Drain, "latched by the new build", 8)
            .unwrap();
    }
    Connection::open(&path)
        .unwrap()
        .execute_batch(&format!(
            "{OLD_OPEN_TABLES}
             INSERT INTO spend_halt (id, kind, reason, at) VALUES (1, 'now', 'latched by the old build', 9);
             INSERT INTO spend_creates (plan_id, pod_name, created_at, pod_id, price_per_hr)
             VALUES ('r', 'n', {}, 'pod-of-the-old-build', 0.22);
             PRAGMA user_version = 4;",
            NOW - 30
        ))
        .unwrap();

    let why = refusal(reset_state(
        &path,
        &Listed::default(),
        None,
        NOW,
        &Waits::default(),
    ));
    assert!(
        matches!(&why, ResetRefusal::YoungPods(pods) if *pods == ["pod-of-the-old-build"]),
        "{why}"
    );

    let report = reset_state(&path, &Listed::default(), None, NOW + 60, &Waits::default()).unwrap();

    assert_eq!(report.halts_carried, 2);
    let db = Db::open(path.to_str().unwrap()).unwrap();
    let carried: Vec<String> = db
        .halt_history()
        .unwrap()
        .into_iter()
        .map(|row| row.halt.reason)
        .collect();
    assert_eq!(
        carried,
        ["latched by the new build", "latched by the old build"],
        "in the order they were latched"
    );
}

/// Only the database under `$HOME` that the dashboard unit serves brings the units and the installed binary
/// into a reset. Mutation: answer true for any path and a reset of a test's database would stop the real
/// dashboard and overwrite its binary.
#[test]
fn only_the_served_database_involves_the_dashboard() {
    let old = Old::new("home");
    let home = old.dir.join("home");
    let served = home.join(".local/state/poot-orchestrator/state.db");
    assert!(!dashboard_reads(&served, &home), "no such file yet");
    std::fs::create_dir_all(served.parent().unwrap()).unwrap();
    std::fs::write(&served, "").unwrap();
    assert!(dashboard_reads(&served, &home));
    assert!(dashboard_reads(
        &home.join(".local/state/../state/poot-orchestrator/state.db"),
        &home
    ));
    assert!(!dashboard_reads(&old.path, &home));
}

/// POOT-1720: a real schema-5 database (with `create_intents.liability`, `ledger` without `expires_at`, and no
/// `pod_holders`) is refused by `Db::open` with the `state reset` message and left untouched; `reset_state`
/// refuses it while an intent is open or a pod is young, then backs it up and rebuilds schema 6 carrying
/// `state_id`, latched halts and the `create_intents` sequence.
#[test]
fn a_schema_5_database_is_refused_until_state_reset_switches_it_to_schema_6() {
    const SCHEMA_5: &str = "
        CREATE TABLE runs (
            id TEXT PRIMARY KEY, created_at TEXT NOT NULL, updated_at TEXT NOT NULL, git_ref TEXT NOT NULL,
            scenario TEXT NOT NULL, models TEXT NOT NULL, gpu_types TEXT NOT NULL, image TEXT NOT NULL,
            status TEXT NOT NULL, pod_id TEXT, ssh_host TEXT, ssh_port INTEGER,
            kind TEXT NOT NULL DEFAULT 'sweep', warm_until TEXT, owner_hostname TEXT, owner_pid INTEGER,
            owner_boot_id TEXT, owner_start_ticks TEXT, owner_pid_ns TEXT,
            repeats INTEGER NOT NULL DEFAULT 1, set_id TEXT);
        CREATE TABLE model_runs (run_id TEXT NOT NULL, model TEXT NOT NULL,
            setup_done INTEGER NOT NULL DEFAULT 0, sweep_done INTEGER NOT NULL DEFAULT 0, pod_run_id TEXT,
            gathered INTEGER NOT NULL DEFAULT 0, PRIMARY KEY (run_id, model));
        CREATE TABLE pods (id TEXT PRIMARY KEY, gpu_type TEXT NOT NULL, cloud TEXT NOT NULL, cost_per_hr REAL,
            image TEXT NOT NULL, status TEXT NOT NULL, ssh_host TEXT, ssh_port INTEGER, current_run TEXT,
            created_at TEXT NOT NULL, updated_at TEXT NOT NULL);
        CREATE TABLE state_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        CREATE TABLE create_intents (
            id INTEGER PRIMARY KEY AUTOINCREMENT, plan_id TEXT NOT NULL, class TEXT NOT NULL,
            gpu TEXT NOT NULL, cloud TEXT NOT NULL, rate REAL NOT NULL, liability REAL NOT NULL,
            state TEXT NOT NULL CHECK (state IN ('open', 'created', 'refused', 'absent')),
            sent_at INTEGER NOT NULL, missed_at INTEGER, resolved_at INTEGER);
        CREATE TABLE ledger (
            intent INTEGER PRIMARY KEY, pod_id TEXT NOT NULL UNIQUE,
            price_per_hr REAL NOT NULL, deleted_at INTEGER);
        CREATE TABLE halts (
            id INTEGER PRIMARY KEY AUTOINCREMENT, kind TEXT NOT NULL, reason TEXT NOT NULL,
            set_at INTEGER NOT NULL, cleared_at INTEGER);
        INSERT INTO state_meta (key, value) VALUES ('state_id', '5cafef00');
        INSERT INTO create_intents (plan_id, class, gpu, cloud, rate, liability, state, sent_at, resolved_at)
        VALUES ('run-v5', 'c', 'g', 'SECURE', 0.22, 0.66, 'created', 100, 101);
        INSERT INTO ledger (intent, pod_id, price_per_hr, deleted_at) VALUES (1, 'pod-v5', 0.22, 500);
        INSERT INTO create_intents (plan_id, class, gpu, cloud, rate, liability, state, sent_at)
        VALUES ('run-v5-open', 'c', 'g', 'SECURE', 0.22, 0.66, 'open', 600);
        INSERT INTO halts (kind, reason, set_at) VALUES ('drain', 'v5 drain', 700);
        PRAGMA user_version = 5;
    ";

    let old = Old::new("from-v5");
    let path = old.dir.join("v5.db");
    Connection::open(&path)
        .unwrap()
        .execute_batch(&format!("PRAGMA journal_mode=WAL; {SCHEMA_5}"))
        .unwrap();

    let open_err = Db::open(path.to_str().unwrap())
        .err()
        .expect("schema 5 must be refused");
    let msg = format!("{open_err:#}");
    assert!(
        msg.contains(&format!(
            "has schema version 5, this build needs {SCHEMA_VERSION}"
        )),
        "{msg}"
    );
    assert!(msg.contains("poot-orchestrator state reset"), "{msg}");
    assert_eq!(contents_of(&path).0, 5, "refused open must not write");

    let why = refusal(reset_state(
        &path,
        &Listed::default(),
        None,
        NOW,
        &Waits::default(),
    ));
    assert!(
        matches!(&why, ResetRefusal::OpenCreates(names) if *names == ["poot-orch-5cafef00-i2"]),
        "{why}"
    );

    Connection::open(&path)
        .unwrap()
        .execute_batch("UPDATE create_intents SET state = 'absent', resolved_at = 900 WHERE id = 2")
        .unwrap();

    let report = reset_state(&path, &Listed::default(), None, NOW, &Waits::default()).unwrap();
    assert_eq!(report.halts_carried, 1);
    assert_eq!(contents_of(&report.backup).0, 5);

    let db = Db::open(path.to_str().unwrap()).unwrap();
    assert_eq!(
        db.pod_owner_prefix().unwrap().intent_name(1),
        "poot-orch-5cafef00-i1"
    );
    assert_eq!(db.spend_halt().unwrap().unwrap().reason, "v5 drain");
    assert_eq!(
        db.insert_intent(
            &NewIntent {
                plan_id: "run-v6",
                class: "c",
                gpu: "g",
                cloud: "SECURE",
                rate: 0.22,
                expires_at: NOW + 3600,
            },
            NOW,
        )
        .unwrap(),
        3
    );
}

/// POOT-1719 (acceptance d): a real schema-6 database (with `pod_holders` and `expires_at`, but without
/// `plan_limits`) is refused by `Db::open` with the `state reset` message and left untouched; `reset_state`
/// refuses it while an intent is open, then backs it up and rebuilds schema 7 carrying `state_id`, latched
/// halts and the `create_intents` sequence, with `plan_limits` ready for concurrent-plan burn caps.
#[test]
fn a_schema_6_database_is_refused_until_state_reset_switches_it_to_schema_7() {
    const SCHEMA_6: &str = "
        CREATE TABLE runs (
            id TEXT PRIMARY KEY, created_at TEXT NOT NULL, updated_at TEXT NOT NULL, git_ref TEXT NOT NULL,
            scenario TEXT NOT NULL, models TEXT NOT NULL, gpu_types TEXT NOT NULL, image TEXT NOT NULL,
            status TEXT NOT NULL, pod_id TEXT, ssh_host TEXT, ssh_port INTEGER,
            kind TEXT NOT NULL DEFAULT 'sweep', warm_until TEXT, owner_hostname TEXT, owner_pid INTEGER,
            owner_boot_id TEXT, owner_start_ticks TEXT, owner_pid_ns TEXT,
            repeats INTEGER NOT NULL DEFAULT 1, set_id TEXT);
        CREATE TABLE model_runs (run_id TEXT NOT NULL, model TEXT NOT NULL,
            setup_done INTEGER NOT NULL DEFAULT 0, sweep_done INTEGER NOT NULL DEFAULT 0, pod_run_id TEXT,
            gathered INTEGER NOT NULL DEFAULT 0, PRIMARY KEY (run_id, model));
        CREATE TABLE pods (id TEXT PRIMARY KEY, gpu_type TEXT NOT NULL, cloud TEXT NOT NULL, cost_per_hr REAL,
            image TEXT NOT NULL, status TEXT NOT NULL, ssh_host TEXT, ssh_port INTEGER, current_run TEXT,
            created_at TEXT NOT NULL, updated_at TEXT NOT NULL);
        CREATE TABLE state_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        CREATE TABLE create_intents (
            id INTEGER PRIMARY KEY AUTOINCREMENT, plan_id TEXT NOT NULL, class TEXT NOT NULL,
            gpu TEXT NOT NULL, cloud TEXT NOT NULL, rate REAL NOT NULL, expires_at INTEGER NOT NULL,
            state TEXT NOT NULL CHECK (state IN ('open', 'created', 'refused', 'absent')),
            sent_at INTEGER NOT NULL, missed_at INTEGER, resolved_at INTEGER);
        CREATE TABLE ledger (
            intent INTEGER PRIMARY KEY, pod_id TEXT NOT NULL UNIQUE,
            price_per_hr REAL NOT NULL, expires_at INTEGER NOT NULL, deleted_at INTEGER);
        CREATE TABLE pod_holders (
            id INTEGER PRIMARY KEY AUTOINCREMENT, pod_id TEXT NOT NULL,
            run_id TEXT NOT NULL, held_from INTEGER NOT NULL, held_until INTEGER);
        CREATE UNIQUE INDEX pod_holders_current ON pod_holders (pod_id) WHERE held_until IS NULL;
        CREATE TABLE halts (
            id INTEGER PRIMARY KEY AUTOINCREMENT, kind TEXT NOT NULL, reason TEXT NOT NULL,
            set_at INTEGER NOT NULL, cleared_at INTEGER);
        INSERT INTO state_meta (key, value) VALUES ('state_id', '6cafef00');
        INSERT INTO create_intents (plan_id, class, gpu, cloud, rate, expires_at, state, sent_at, resolved_at)
        VALUES ('run-v6', 'c', 'g', 'SECURE', 0.30, 3700, 'created', 100, 101);
        INSERT INTO ledger (intent, pod_id, price_per_hr, expires_at, deleted_at)
        VALUES (1, 'pod-v6', 0.30, 3700, 500);
        INSERT INTO pod_holders (pod_id, run_id, held_from) VALUES ('pod-v6', 'run-v6', 100);
        INSERT INTO create_intents (plan_id, class, gpu, cloud, rate, expires_at, state, sent_at)
        VALUES ('run-v6-open', 'c', 'g', 'SECURE', 0.30, 4200, 'open', 600);
        INSERT INTO halts (kind, reason, set_at) VALUES ('drain', 'v6 drain', 700);
        PRAGMA user_version = 6;
    ";

    let old = Old::new("from-v6");
    let path = old.dir.join("v6.db");
    Connection::open(&path)
        .unwrap()
        .execute_batch(&format!("PRAGMA journal_mode=WAL; {SCHEMA_6}"))
        .unwrap();

    let open_err = Db::open(path.to_str().unwrap())
        .err()
        .expect("schema 6 must be refused");
    let msg = format!("{open_err:#}");
    assert!(
        msg.contains(&format!(
            "has schema version 6, this build needs {SCHEMA_VERSION}"
        )),
        "{msg}"
    );
    assert!(msg.contains("poot-orchestrator state reset"), "{msg}");
    assert_eq!(contents_of(&path).0, 6, "refused open must not write");

    let why = refusal(reset_state(
        &path,
        &Listed::default(),
        None,
        NOW,
        &Waits::default(),
    ));
    assert!(
        matches!(&why, ResetRefusal::OpenCreates(names) if *names == ["poot-orch-6cafef00-i2"]),
        "{why}"
    );

    Connection::open(&path)
        .unwrap()
        .execute_batch("UPDATE create_intents SET state = 'absent', resolved_at = 900 WHERE id = 2")
        .unwrap();

    let report = reset_state(&path, &Listed::default(), None, NOW, &Waits::default()).unwrap();
    assert_eq!(report.halts_carried, 1);
    assert_eq!(contents_of(&report.backup).0, 6);

    let db = Db::open(path.to_str().unwrap()).unwrap();
    assert_eq!(
        db.pod_owner_prefix().unwrap().intent_name(1),
        "poot-orch-6cafef00-i1"
    );
    assert_eq!(db.spend_halt().unwrap().unwrap().reason, "v6 drain");
    db.upsert_plan_limit("run-v7", 1.2, NOW).unwrap();
    let intent = db
        .insert_intent(
            &NewIntent {
                plan_id: "run-v7",
                class: "c",
                gpu: "g",
                cloud: "SECURE",
                rate: 0.70,
                expires_at: NOW + 3600,
            },
            NOW,
        )
        .unwrap();
    assert_eq!(intent, 3);
    assert_eq!(
        db.spend_plan_burns().unwrap(),
        [crate::db::PlanBurn {
            plan_id: "run-v7".to_string(),
            live_rate: 0.70,
            max_burn: 1.2,
        }]
    );
}

/// POOT-1683 (item 3): a schema-7 state database (`plan_limits`, no `budgets`, `denied_candidates` or
/// `halts.clear_reason`) is refused by `Db::open` until `state reset` switches it to schema 8 while carrying
/// `state_id`, latched halts, and the `create_intents` sequence.
#[test]
fn a_schema_7_database_is_refused_until_state_reset_switches_it_to_schema_8() {
    const SCHEMA_7: &str = "
        CREATE TABLE runs (
            id TEXT PRIMARY KEY, created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
            git_ref TEXT NOT NULL, scenario TEXT NOT NULL, models TEXT NOT NULL,
            gpu_types TEXT NOT NULL, image TEXT NOT NULL, status TEXT NOT NULL,
            pod_id TEXT, ssh_host TEXT, ssh_port INTEGER,
            kind TEXT NOT NULL DEFAULT 'sweep', warm_until TEXT,
            owner_hostname TEXT, owner_pid INTEGER, owner_boot_id TEXT,
            owner_start_ticks TEXT, owner_pid_ns TEXT,
            repeats INTEGER NOT NULL DEFAULT 1, set_id TEXT
        );
        CREATE TABLE state_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        CREATE TABLE create_intents (
            id INTEGER PRIMARY KEY AUTOINCREMENT, plan_id TEXT NOT NULL, class TEXT NOT NULL,
            gpu TEXT NOT NULL, cloud TEXT NOT NULL, rate REAL NOT NULL, expires_at INTEGER NOT NULL,
            state TEXT NOT NULL, sent_at INTEGER NOT NULL, missed_at INTEGER, resolved_at INTEGER
        );
        CREATE TABLE ledger (
            intent INTEGER PRIMARY KEY, pod_id TEXT NOT NULL UNIQUE,
            price_per_hr REAL NOT NULL, expires_at INTEGER NOT NULL, deleted_at INTEGER
        );
        CREATE TABLE pod_holders (
            id INTEGER PRIMARY KEY AUTOINCREMENT, pod_id TEXT NOT NULL, run_id TEXT NOT NULL,
            held_from INTEGER NOT NULL, held_until INTEGER
        );
        CREATE TABLE plan_limits (
            plan_id TEXT PRIMARY KEY, max_burn REAL NOT NULL, updated_at INTEGER NOT NULL
        );
        CREATE TABLE halts (
            id INTEGER PRIMARY KEY AUTOINCREMENT, kind TEXT NOT NULL, reason TEXT NOT NULL,
            set_at INTEGER NOT NULL, cleared_at INTEGER
        );
        INSERT INTO state_meta (key, value) VALUES ('state_id', '7007c168');
        INSERT INTO create_intents (plan_id, class, gpu, cloud, rate, expires_at, state, sent_at, resolved_at)
        VALUES ('run-v7', 'c', 'g', 'SECURE', 0.22, 3700, 'created', 100, 101);
        INSERT INTO ledger (intent, pod_id, price_per_hr, expires_at, deleted_at)
        VALUES (1, 'pod-v7', 0.22, 3700, 500);
        INSERT INTO pod_holders (pod_id, run_id, held_from) VALUES ('pod-v7', 'run-v7', 100);
        INSERT INTO halts (kind, reason, set_at) VALUES ('drain', 'v7 drain', 700);
        INSERT INTO halts (kind, reason, set_at, cleared_at) VALUES ('burn', 'old cleared', 650, 660);
        PRAGMA user_version = 7;
    ";

    let old = Old::new("from-v7");
    let path = old.dir.join("v7.db");
    Connection::open(&path)
        .unwrap()
        .execute_batch(&format!("PRAGMA journal_mode=WAL; {SCHEMA_7}"))
        .unwrap();

    let open_err = Db::open(path.to_str().unwrap())
        .err()
        .expect("schema 7 must be refused");
    let msg = format!("{open_err:#}");
    assert!(
        msg.contains(&format!(
            "has schema version 7, this build needs {SCHEMA_VERSION}"
        )),
        "{msg}"
    );
    assert_eq!(contents_of(&path).0, 7, "refused open must not write");

    let report = reset_state(&path, &Listed::default(), None, NOW, &Waits::default()).unwrap();
    assert_eq!(report.halts_carried, 1, "only latched halts survive");
    assert_eq!(contents_of(&report.backup).0, 7);

    let db = Db::open(path.to_str().unwrap()).unwrap();
    assert_eq!(
        db.pod_owner_prefix().unwrap().intent_name(1),
        "poot-orch-7007c168-i1"
    );
    assert_eq!(db.spend_halt().unwrap().unwrap().reason, "v7 drain");
    db.insert_budget("run-v8", 5.0, 1.5, NOW, None).unwrap();
    assert_eq!(
        db.latest_budget("run-v8").unwrap().map(|b| b.budget_usd),
        Some(5.0)
    );
    let next_intent = db
        .insert_intent(
            &NewIntent {
                plan_id: "run-v8",
                class: "c",
                gpu: "g",
                cloud: "SECURE",
                rate: 0.22,
                expires_at: NOW + 3600,
            },
            NOW,
        )
        .unwrap();
    assert_eq!(next_intent, 2);
}

/// POOT-1684 (item 9, R7): when a schema-4 database holds an unanswered `spend_creates` row whose `pod_name`
/// does not share `state_meta`'s `PodOwnerPrefix` (so the prefix check alone would miss it), `refuse_listed`
/// still refuses the reset as `OwnedPodsListed` when Runpod lists a pod of that unanswered create's name.
/// Mutation: drop `|| facts.unanswered.iter().any(|u| u.name == pod.name)` in `refuse_listed`.
#[test]
fn a_listed_unanswered_create_without_a_matching_state_prefix_still_refuses_reset() {
    let old = Old::new("unanswered-non-prefix");
    let legacy_name = "poot-bench-legacy-run-1-a1";
    old.sql(&format!(
        "INSERT INTO spend_creates (plan_id, pod_name, created_at, price_per_hr)
         VALUES ('run-legacy', '{legacy_name}', {}, 0.22)",
        NOW - 1000
    ));
    let before = old.contents();
    let listed = Listed {
        pods: vec![("pod-legacy".into(), legacy_name.into())],
        ..Listed::default()
    };

    let why = refusal(reset_state(
        &old.path,
        &listed,
        None,
        NOW,
        &Waits::default(),
    ));

    assert!(
        matches!(&why, ResetRefusal::OwnedPodsListed(pods) if pods == &["pod-legacy (poot-bench-legacy-run-1-a1)"]),
        "{why}"
    );
    assert_eq!(old.contents(), before);
    assert!(old.backups().is_empty());
}

/// POOT-1684 (item 10): a schema-8 state database (`ledger` without `delete_confirmed`, `halts` without
/// `pod_id`) is refused by `Db::open` without writing, and `state reset` switches it to schema 9 while
/// carrying `state_id`, the `create_intents` sequence, and all latched halts -- extracting `halts.pod_id`
/// onto carried `teardown` halts so later `latch_teardown_halt` calls for the same pod deduplicate cleanly.
#[test]
fn a_schema_8_database_is_refused_until_state_reset_switches_it_to_schema_9() {
    const SCHEMA_8: &str = "
        CREATE TABLE runs (
            id TEXT PRIMARY KEY, created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
            git_ref TEXT NOT NULL, scenario TEXT NOT NULL, models TEXT NOT NULL,
            gpu_types TEXT NOT NULL, image TEXT NOT NULL, status TEXT NOT NULL,
            pod_id TEXT, ssh_host TEXT, ssh_port INTEGER,
            kind TEXT NOT NULL DEFAULT 'sweep', warm_until TEXT,
            owner_hostname TEXT, owner_pid INTEGER, owner_boot_id TEXT,
            owner_start_ticks TEXT, owner_pid_ns TEXT,
            repeats INTEGER NOT NULL DEFAULT 1, set_id TEXT
        );
        CREATE TABLE state_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        CREATE TABLE create_intents (
            id INTEGER PRIMARY KEY AUTOINCREMENT, plan_id TEXT NOT NULL, class TEXT NOT NULL,
            gpu TEXT NOT NULL, cloud TEXT NOT NULL, rate REAL NOT NULL, expires_at INTEGER NOT NULL,
            state TEXT NOT NULL, sent_at INTEGER NOT NULL, missed_at INTEGER, resolved_at INTEGER
        );
        CREATE TABLE ledger (
            intent INTEGER PRIMARY KEY, pod_id TEXT NOT NULL UNIQUE,
            price_per_hr REAL NOT NULL, expires_at INTEGER NOT NULL, deleted_at INTEGER
        );
        CREATE TABLE pod_holders (
            id INTEGER PRIMARY KEY AUTOINCREMENT, pod_id TEXT NOT NULL, run_id TEXT NOT NULL,
            held_from INTEGER NOT NULL, held_until INTEGER
        );
        CREATE TABLE budgets (
            id INTEGER PRIMARY KEY AUTOINCREMENT, plan_id TEXT NOT NULL,
            budget_usd REAL NOT NULL, max_burn REAL NOT NULL, created_at INTEGER NOT NULL
        );
        CREATE TABLE plan_limits (
            plan_id TEXT PRIMARY KEY, max_burn REAL NOT NULL, updated_at INTEGER NOT NULL
        );
        CREATE TABLE denied_candidates (
            gpu TEXT NOT NULL, cloud TEXT NOT NULL, denied_until INTEGER NOT NULL,
            reason TEXT NOT NULL, PRIMARY KEY (gpu, cloud)
        );
        CREATE TABLE halts (
            id INTEGER PRIMARY KEY AUTOINCREMENT, kind TEXT NOT NULL, reason TEXT NOT NULL,
            set_at INTEGER NOT NULL, cleared_at INTEGER, clear_reason TEXT
        );
        INSERT INTO state_meta (key, value) VALUES ('state_id', '8008c168');
        INSERT INTO create_intents (plan_id, class, gpu, cloud, rate, expires_at, state, sent_at, resolved_at)
        VALUES ('run-v8', 'c', 'g', 'SECURE', 0.22, 3700, 'created', 100, 101);
        INSERT INTO ledger (intent, pod_id, price_per_hr, expires_at, deleted_at)
        VALUES (1, 'pod-v8', 0.22, 3700, 500);
        INSERT INTO pod_holders (pod_id, run_id, held_from) VALUES ('pod-v8', 'run-v8', 100);
        INSERT INTO halts (kind, reason, set_at) VALUES ('drain', 'v8 drain', 700);
        INSERT INTO halts (kind, reason, set_at)
        VALUES ('teardown', 'pod pod-v8-stuck could not be deleted: gateway 502', 710);
        INSERT INTO halts (kind, reason, set_at, cleared_at, clear_reason)
        VALUES ('burn', 'old cleared', 650, 660, 'investigated');
        PRAGMA user_version = 8;
    ";

    let old = Old::new("from-v8");
    let path = old.dir.join("v8.db");
    Connection::open(&path)
        .unwrap()
        .execute_batch(&format!("PRAGMA journal_mode=WAL; {SCHEMA_8}"))
        .unwrap();

    let open_err = Db::open(path.to_str().unwrap())
        .err()
        .expect("schema 8 must be refused");
    let msg = format!("{open_err:#}");
    assert!(
        msg.contains(&format!(
            "has schema version 8, this build needs {SCHEMA_VERSION}"
        )),
        "{msg}"
    );
    assert_eq!(contents_of(&path).0, 8, "refused open must not write");

    let report = reset_state(&path, &Listed::default(), None, NOW, &Waits::default()).unwrap();
    assert_eq!(report.halts_carried, 2, "only latched halts survive");
    assert_eq!(contents_of(&report.backup).0, 8);

    let db = Db::open(path.to_str().unwrap()).unwrap();
    assert_eq!(
        db.pod_owner_prefix().unwrap().intent_name(1),
        "poot-orch-8008c168-i1"
    );
    let halts = db.spend_halts().unwrap();
    assert_eq!(halts.len(), 2);
    assert_eq!(
        (
            halts[0].kind,
            halts[0].pod_id.as_deref(),
            halts[0].reason.as_str()
        ),
        (HaltKind::Drain, None, "v8 drain")
    );
    assert_eq!(
        (
            halts[1].kind,
            halts[1].pod_id.as_deref(),
            halts[1].reason.as_str()
        ),
        (
            HaltKind::Teardown,
            Some("pod-v8-stuck"),
            "pod pod-v8-stuck could not be deleted: gateway 502"
        )
    );
    db.latch_teardown_halt("pod-v8-stuck", "retry with different wording", NOW + 10)
        .unwrap();
    assert_eq!(
        db.spend_halts().unwrap().len(),
        2,
        "carried teardown halt must deduplicate by pod_id"
    );
    let next_intent = db
        .insert_intent(
            &NewIntent {
                plan_id: "run-v9",
                class: "c",
                gpu: "g",
                cloud: "SECURE",
                rate: 0.22,
                expires_at: NOW + 3600,
            },
            NOW,
        )
        .unwrap();
    assert_eq!(next_intent, 2);
}

/// POOT-1679: a schema 9 database is refused without writing until `state reset` switches it to schema 10,
/// carrying `state_id`, latched halts (with `pod_id`), and `create_intents` numbering, and stopping/restarting
/// `poot-scheduler.service` alongside the other dashboard units.
#[test]
fn a_schema_9_database_is_refused_until_state_reset_switches_it_to_schema_10() {
    const SCHEMA_9: &str = "
        CREATE TABLE state_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        CREATE TABLE runs (
            id TEXT PRIMARY KEY,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            git_ref TEXT NOT NULL,
            scenario TEXT NOT NULL,
            models TEXT NOT NULL,
            gpu_types TEXT NOT NULL,
            image TEXT NOT NULL,
            status TEXT NOT NULL,
            pod_id TEXT,
            ssh_host TEXT,
            ssh_port INTEGER,
            kind TEXT NOT NULL DEFAULT 'sweep',
            owner_hostname TEXT,
            owner_pid INTEGER,
            owner_boot_id TEXT,
            owner_start_ticks TEXT,
            owner_pid_ns TEXT,
            warm_until TEXT,
            repeats INTEGER NOT NULL DEFAULT 1,
            set_id TEXT
        );
        CREATE TABLE pods (
            id TEXT PRIMARY KEY,
            gpu_type TEXT NOT NULL,
            cloud TEXT NOT NULL,
            cost_per_hr REAL,
            image TEXT NOT NULL,
            status TEXT NOT NULL,
            ssh_host TEXT,
            ssh_port INTEGER,
            current_run TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        CREATE TABLE halts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            kind TEXT NOT NULL,
            pod_id TEXT,
            reason TEXT NOT NULL,
            set_at INTEGER NOT NULL,
            cleared_at INTEGER,
            clear_reason TEXT
        );
        CREATE TABLE create_intents (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            plan_id TEXT NOT NULL,
            class TEXT NOT NULL,
            gpu TEXT NOT NULL,
            cloud TEXT NOT NULL,
            rate REAL NOT NULL,
            expires_at INTEGER NOT NULL,
            state TEXT NOT NULL,
            sent_at INTEGER NOT NULL,
            missed_at INTEGER,
            resolved_at INTEGER
        );
        CREATE TABLE ledger (
            intent INTEGER PRIMARY KEY,
            pod_id TEXT NOT NULL UNIQUE,
            price_per_hr REAL NOT NULL,
            expires_at INTEGER NOT NULL,
            deleted_at INTEGER,
            delete_confirmed INTEGER NOT NULL DEFAULT 0
        );
        INSERT INTO state_meta (key, value) VALUES ('state_id', '9009c167');
        INSERT INTO create_intents (id, plan_id, class, gpu, cloud, rate, expires_at, state, sent_at, resolved_at)
        VALUES (7, 'run-old', 'c', 'g', 'SECURE', 0.22, 1000, 'absent', 100, 101);
        INSERT INTO halts (kind, pod_id, reason, set_at)
        VALUES ('drain', NULL, 'v9 drain', 800);
        PRAGMA user_version = 9;
    ";

    let old = Old::new("from-v9");
    let path = old.dir.join("v9.db");
    Connection::open(&path)
        .unwrap()
        .execute_batch(&format!("PRAGMA journal_mode=WAL; {SCHEMA_9}"))
        .unwrap();

    let open_err = Db::open(path.to_str().unwrap())
        .err()
        .expect("schema 9 must be refused");
    assert!(
        format!("{open_err:#}").contains(&format!(
            "has schema version 9, this build needs {SCHEMA_VERSION}"
        )),
        "{open_err:#}"
    );
    assert_eq!(contents_of(&path).0, 9, "refused open must not write");

    let services = FakeServices::running(&path);
    services
        .running
        .borrow_mut()
        .insert("poot-scheduler.service");
    let dash = dashboard(&old, &services);
    let report = reset_state(
        &path,
        &Listed::default(),
        Some(&dash),
        NOW,
        &Waits::default(),
    )
    .unwrap();
    assert_eq!(report.halts_carried, 1);
    assert_eq!(contents_of(&report.backup).0, 9);

    let db = Db::open(path.to_str().unwrap()).unwrap();
    assert_eq!(
        db.pod_owner_prefix().unwrap().intent_name(1),
        "poot-orch-9009c167-i1"
    );
    assert!(
        services
            .calls
            .borrow()
            .iter()
            .any(|e| e == "stop poot-scheduler.service v9"),
        "state reset must stop poot-scheduler.service before switch: {:?}",
        services.calls.borrow()
    );
    assert!(
        services
            .calls
            .borrow()
            .iter()
            .any(|e| e == &format!("start poot-scheduler.service v{SCHEMA_VERSION}")),
        "state reset must restart poot-scheduler.service after switch: {:?}",
        services.calls.borrow()
    );
    let next_intent = db
        .insert_intent(
            &NewIntent {
                plan_id: "run-v10",
                class: "c",
                gpu: "g",
                cloud: "SECURE",
                rate: 0.22,
                expires_at: NOW + 3600,
            },
            NOW,
        )
        .unwrap();
    assert_eq!(next_intent, 8, "create numbering carries across 9 -> 10");
}

/// POOT-1680 (stage 3): a schema-10 database - the `runs`/`model_runs` tables this card deletes, and no
/// `job_attempts` - is refused by `Db::open` without writing; `state reset` first refuses it while an
/// unfinished run's owner process is alive on this machine (`LiveRuns`), and after that process is gone it
/// backs the file up and rebuilds schema 11 carrying `state_id`, the latched halt and the `create_intents`
/// sequence, with `jobs`/`job_attempts` in place of the run history.
/// Mutations shown RED and restored GREEN: mint a new `state_id` (the owner prefix assertion is red), skip the
/// sequence (the next intent is 1 again), or keep the old tables (the table assertions are red).
#[test]
fn a_schema_10_database_is_refused_until_state_reset_switches_it_to_schema_11() {
    const SCHEMA_10: &str = "
        CREATE TABLE state_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        CREATE TABLE runs (
            id TEXT PRIMARY KEY, created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
            git_ref TEXT NOT NULL, scenario TEXT NOT NULL, models TEXT NOT NULL,
            gpu_types TEXT NOT NULL, image TEXT NOT NULL, status TEXT NOT NULL,
            pod_id TEXT, ssh_host TEXT, ssh_port INTEGER,
            kind TEXT NOT NULL DEFAULT 'sweep',
            owner_hostname TEXT, owner_pid INTEGER, owner_boot_id TEXT,
            owner_start_ticks TEXT, owner_pid_ns TEXT,
            repeats INTEGER NOT NULL DEFAULT 1, set_id TEXT
        );
        CREATE TABLE model_runs (run_id TEXT NOT NULL, model TEXT NOT NULL,
            setup_done INTEGER NOT NULL DEFAULT 0, sweep_done INTEGER NOT NULL DEFAULT 0, pod_run_id TEXT,
            gathered INTEGER NOT NULL DEFAULT 0, PRIMARY KEY (run_id, model));
        CREATE TABLE pods (id TEXT PRIMARY KEY, gpu_type TEXT NOT NULL, cloud TEXT NOT NULL, cost_per_hr REAL,
            image TEXT NOT NULL, status TEXT NOT NULL, ssh_host TEXT, ssh_port INTEGER, current_run TEXT,
            created_at TEXT NOT NULL, updated_at TEXT NOT NULL);
        CREATE TABLE create_intents (
            id INTEGER PRIMARY KEY AUTOINCREMENT, plan_id TEXT NOT NULL, class TEXT NOT NULL,
            gpu TEXT NOT NULL, cloud TEXT NOT NULL, rate REAL NOT NULL, expires_at INTEGER NOT NULL,
            state TEXT NOT NULL, sent_at INTEGER NOT NULL, missed_at INTEGER, resolved_at INTEGER
        );
        CREATE TABLE ledger (
            intent INTEGER PRIMARY KEY, pod_id TEXT NOT NULL UNIQUE,
            price_per_hr REAL NOT NULL, expires_at INTEGER NOT NULL, deleted_at INTEGER
        );
        CREATE TABLE halts (
            id INTEGER PRIMARY KEY AUTOINCREMENT, kind TEXT NOT NULL, pod_id TEXT, reason TEXT NOT NULL,
            set_at INTEGER NOT NULL, cleared_at INTEGER, clear_reason TEXT
        );
        INSERT INTO state_meta (key, value) VALUES ('state_id', 'a0c10110');
        INSERT INTO create_intents (id, plan_id, class, gpu, cloud, rate, expires_at, state, sent_at, resolved_at)
        VALUES (1, 'run-v10', 'c', 'g', 'SECURE', 0.22, 4000, 'created', 100, 101);
        INSERT INTO halts (kind, pod_id, reason, set_at) VALUES ('burn', NULL, 'v10 burn', 700);
        INSERT INTO runs (id, created_at, updated_at, git_ref, scenario, models, gpu_types, image, status, kind)
        VALUES ('run-v10', 't', 't', 'r', 's', '', 'g', 'i', 'done', 'sweep');
        INSERT INTO model_runs (run_id, model, setup_done, sweep_done, gathered)
        VALUES ('run-v10', 'dense', 1, 1, 1);
        PRAGMA user_version = 10;
    ";

    let old = Old::new("from-v10");
    let path = old.dir.join("v10.db");
    Connection::open(&path)
        .unwrap()
        .execute_batch(&format!("PRAGMA journal_mode=WAL; {SCHEMA_10}"))
        .unwrap();
    // An unfinished run driven by this process: the reset must refuse until that process is gone.
    let me = ExecOwner::current().unwrap();
    Connection::open(&path)
        .unwrap()
        .execute(
            "INSERT INTO runs (id, created_at, updated_at, git_ref, scenario, models, gpu_types, image,
                 status, kind, owner_hostname, owner_pid, owner_boot_id, owner_start_ticks, owner_pid_ns)
             VALUES ('run-live', 't', 't', 'r', 's', '', 'g', 'i', 'running', 'exec', ?1, ?2, ?3, ?4, ?5)",
            params![me.hostname, me.pid, me.boot_id, me.start_ticks, me.pid_ns],
        )
        .unwrap();

    let open_err = Db::open(path.to_str().unwrap())
        .err()
        .expect("schema 10 must be refused");
    let msg = format!("{open_err:#}");
    assert!(
        msg.contains(&format!(
            "has schema version 10, this build needs {SCHEMA_VERSION}"
        )),
        "{msg}"
    );
    assert_eq!(contents_of(&path).0, 10, "refused open must not write");

    let services = FakeServices::running(&path);
    services
        .running
        .borrow_mut()
        .insert("poot-scheduler.service");
    let dash = dashboard(&old, &services);
    let why = refusal(reset_state(
        &path,
        &Listed::default(),
        Some(&dash),
        NOW,
        &Waits::default(),
    ));
    assert!(
        matches!(&why, ResetRefusal::LiveRuns(runs) if *runs == ["run-live"]),
        "{why}"
    );
    assert_eq!(contents_of(&path).0, 10, "a refused reset writes nothing");
    assert!(services.calls.borrow().is_empty(), "{why}");

    // The old run's process is gone (same host, namespace and boot id, a PID no longer there).
    Connection::open(&path)
        .unwrap()
        .execute("UPDATE runs SET owner_pid = 999999", [])
        .unwrap();

    let report = reset_state(
        &path,
        &Listed::default(),
        Some(&dash),
        NOW,
        &Waits::default(),
    )
    .unwrap();
    assert_eq!(report.halts_carried, 1, "the latched halt survives");
    assert_eq!(contents_of(&report.backup).0, 10, "the backup keeps v10");
    assert!(
        services
            .calls
            .borrow()
            .iter()
            .any(|e| e == "stop poot-scheduler.service v10"),
        "state reset must stop poot-scheduler.service before the switch: {:?}",
        services.calls.borrow()
    );
    assert!(
        services
            .calls
            .borrow()
            .iter()
            .any(|e| e == &format!("start poot-scheduler.service v{SCHEMA_VERSION}")),
        "state reset must restart poot-scheduler.service after the switch: {:?}",
        services.calls.borrow()
    );

    let db = Db::open(path.to_str().unwrap()).unwrap();
    assert_eq!(
        db.pod_owner_prefix().unwrap().intent_name(1),
        "poot-orch-a0c10110-i1",
        "the state id, and so the pod owner prefix, carries across 10 -> 11"
    );
    assert_eq!(db.spend_halt().unwrap().unwrap().reason, "v10 burn");
    assert_eq!(db.spend_halts().unwrap().len(), 1);
    let next_intent = db
        .insert_intent(
            &NewIntent {
                plan_id: "run-v11",
                class: "c",
                gpu: "g",
                cloud: "SECURE",
                rate: 0.22,
                expires_at: NOW + 3600,
            },
            NOW,
        )
        .unwrap();
    assert_eq!(next_intent, 2, "create numbering carries across 10 -> 11");

    let conn = Connection::open(&path).unwrap();
    let table = |name: &str| {
        conn.query_row(
            "SELECT EXISTS (SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?1)",
            params![name],
            |row| row.get::<_, bool>(0),
        )
        .unwrap()
    };
    assert!(!table("runs"), "the run history is not carried");
    assert!(
        !table("model_runs"),
        "the per-model run rows are not carried"
    );
    assert!(table("job_attempts"), "attempts replace the run history");
    assert!(table("jobs"), "the pool's jobs table exists");
}

/// POOT-1681 (stage 4): a schema-11 database - this build's schema without the `host_keys` table this stage
/// adds - is refused by `Db::open` without writing; `state reset` backs it up and rebuilds schema 12 carrying
/// `state_id`, the latched halt and the `create_intents` sequence, and `host_keys` exists afterwards.
/// Mutations shown RED and restored GREEN: skip the intent sequence (the next intent is 1 again), or create the
/// new schema without `host_keys` (the table assertion is red).
#[test]
fn a_schema_11_database_is_refused_until_state_reset_switches_it_to_schema_12() {
    let old = Old::new("from-v11");
    let path = old.dir.join("v11.db");
    // Schema 12 is schema 11 plus `host_keys` (this stage's only table), so a schema-11 file is this build's own
    // schema with that table dropped and the version stamped back.
    Db::open(path.to_str().unwrap()).unwrap();
    {
        let conn = Connection::open(&path).unwrap();
        conn.execute_batch("DROP TABLE host_keys; PRAGMA user_version = 11;")
            .unwrap();
        conn.execute(
            "INSERT INTO state_meta (key, value) VALUES ('state_id', 'b1c20220')",
            [],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO halts (kind, reason, set_at) VALUES ('burn', 'v11 burn', 700)",
            [],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO create_intents (id, plan_id, class, gpu, cloud, rate, expires_at, state, sent_at,
                 resolved_at)
             VALUES (1, 'run-v11', 'c', 'g', 'SECURE', 0.22, 4000, 'created', 100, 101)",
            [],
        )
        .unwrap();
    }
    assert_eq!(contents_of(&path).0, 11, "the fixture is a schema-11 file");

    let open_err = Db::open(path.to_str().unwrap())
        .err()
        .expect("schema 11 must be refused");
    let msg = format!("{open_err:#}");
    assert!(
        msg.contains(&format!(
            "has schema version 11, this build needs {SCHEMA_VERSION}"
        )),
        "{msg}"
    );
    assert_eq!(contents_of(&path).0, 11, "refused open must not write");

    let services = FakeServices::running(&path);
    services
        .running
        .borrow_mut()
        .insert("poot-scheduler.service");
    let dash = dashboard(&old, &services);
    let report = reset_state(
        &path,
        &Listed::default(),
        Some(&dash),
        NOW,
        &Waits::default(),
    )
    .unwrap();
    assert_eq!(report.halts_carried, 1, "the latched halt survives");
    assert_eq!(contents_of(&report.backup).0, 11, "the backup keeps v11");
    assert!(
        services
            .calls
            .borrow()
            .iter()
            .any(|e| e == "stop poot-scheduler.service v11"),
        "state reset must stop poot-scheduler.service before the switch: {:?}",
        services.calls.borrow()
    );
    assert!(
        services
            .calls
            .borrow()
            .iter()
            .any(|e| e == &format!("start poot-scheduler.service v{SCHEMA_VERSION}")),
        "state reset must restart poot-scheduler.service after the switch: {:?}",
        services.calls.borrow()
    );

    let db = Db::open(path.to_str().unwrap()).unwrap();
    assert_eq!(
        db.pod_owner_prefix().unwrap().intent_name(1),
        "poot-orch-b1c20220-i1",
        "the state id, and so the pod owner prefix, carries across 11 -> 12"
    );
    assert_eq!(db.spend_halt().unwrap().unwrap().reason, "v11 burn");
    let next_intent = db
        .insert_intent(
            &NewIntent {
                plan_id: "run-v12",
                class: "c",
                gpu: "g",
                cloud: "SECURE",
                rate: 0.22,
                expires_at: NOW + 3600,
            },
            NOW,
        )
        .unwrap();
    assert_eq!(next_intent, 2, "create numbering carries across 11 -> 12");

    let conn = Connection::open(&path).unwrap();
    let table = |name: &str| {
        conn.query_row(
            "SELECT EXISTS (SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?1)",
            params![name],
            |row| row.get::<_, bool>(0),
        )
        .unwrap()
    };
    assert!(
        table("host_keys"),
        "the host-key table this stage adds exists"
    );
    assert!(
        table("jobs") && table("job_attempts"),
        "the stage-3 tables survive the rebuild"
    );
}
