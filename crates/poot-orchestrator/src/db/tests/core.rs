use super::*;

/// Faults the spend guard's tests put into a database.
impl Db {
    /// Make every ledger insert fail, as a full disk or a lock held past the busy timeout would.
    pub(crate) fn refuse_ledger_inserts(&self) {
        self.conn
            .execute_batch(
                "CREATE TRIGGER refuse_ledger BEFORE INSERT ON ledger
                 BEGIN SELECT RAISE(ABORT, 'ledger refused'); END",
            )
            .unwrap();
    }

    /// Make every read of the runs fail, or (`broken` false) work again.
    pub(crate) fn break_run_reads(&self, broken: bool) {
        let (from, to) = if broken {
            ("runs", "runs_away")
        } else {
            ("runs_away", "runs")
        };
        self.conn
            .execute_batch(&format!("ALTER TABLE {from} RENAME TO {to}"))
            .unwrap();
    }

    /// Make every read of the create intents fail.
    pub(crate) fn break_intent_reads(&self) {
        self.conn
            .execute_batch("ALTER TABLE create_intents RENAME TO create_intents_away")
            .unwrap();
    }

    /// Stamp another schema version on the file, as a `state reset` under a running process would.
    pub(crate) fn stamp_schema(&self, version: i64) {
        self.conn
            .execute_batch(&format!("PRAGMA user_version = {version}"))
            .unwrap();
    }
}

/// The state DB is shared across worktrees, so concurrent writers need a busy timeout to avoid an
/// instant "database is locked"; assert the connection carries it.
#[test]
fn open_sets_busy_timeout_and_wal() {
    let tmp = std::env::temp_dir().join("poot-orch-busy-timeout-test.db");
    let _ = std::fs::remove_file(&tmp);
    let db = Db::open(tmp.to_str().unwrap()).unwrap();
    let ms: i64 = db
        .conn
        .query_row("PRAGMA busy_timeout", [], |r| r.get(0))
        .unwrap();
    assert_eq!(ms, 10_000);
    let mode: String = db
        .conn
        .query_row("PRAGMA journal_mode", [], |r| r.get(0))
        .unwrap();
    assert_eq!(mode, "wal"); // a file-backed db keeps WAL; :memory: cannot
    drop(db);
    let _ = std::fs::remove_file(&tmp);
}

/// The tables of a file and its `user_version`.
fn shape(path: &std::path::Path) -> (i64, Vec<String>) {
    let conn = Connection::open(path).unwrap();
    let version = conn
        .query_row("PRAGMA user_version", [], |row| row.get(0))
        .unwrap();
    let mut statement = conn
        .prepare("SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY name")
        .unwrap();
    let tables = statement
        .query_map([], |row| row.get(0))
        .unwrap()
        .collect::<std::result::Result<_, _>>()
        .unwrap();
    (version, tables)
}

/// SC-007, the gate: `user_version` alone decides. A fresh file gets the schema and reopens; any other
/// version, older or newer and whatever its tables, is refused and left as it was. No error says to delete
/// the file. Mutation: gate only a file that has a `runs` table (the old check) and the newer schema without
/// one opens, gets this build's tables and is stamped back to this version.
#[test]
fn the_version_gate_refuses_every_other_schema_without_writing_to_it() {
    let dir = std::env::temp_dir().join(format!("poot-orch-gate-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let newer = SCHEMA_VERSION + 1;
    for (case, version, table, says) in [
        (
            "newer without runs",
            newer,
            "leases",
            "newer than this build",
        ),
        ("newer with runs", newer, "runs", "newer than this build"),
        ("older with runs", SCHEMA_VERSION - 1, "runs", "state reset"),
        ("older without runs", 1, "pods", "state reset"),
        ("tables but no version", 0, "other", "state reset"),
    ] {
        let path = dir.join(format!("{}.db", case.replace(' ', "-")));
        Connection::open(&path)
            .unwrap()
            .execute_batch(&format!(
                "CREATE TABLE {table} (id TEXT PRIMARY KEY); PRAGMA user_version = {version};"
            ))
            .unwrap();
        let before = shape(&path);
        let error = Db::open(path.to_str().unwrap())
            .err()
            .unwrap_or_else(|| panic!("{case}: opened"));
        let text = format!("{error:#}");
        assert!(text.contains(says), "{case}: {text}");
        assert!(
            text.contains(&format!("version {version}")),
            "{case}: {text}"
        );
        assert!(!text.contains("run history"), "{case}: {text}");
        assert_eq!(shape(&path), before, "{case}: the file was written to");
    }

    let fresh = dir.join("fresh.db");
    drop(Db::open(fresh.to_str().unwrap()).unwrap());
    let made = shape(&fresh);
    assert_eq!(made.0, SCHEMA_VERSION);
    for table in [
        "create_intents",
        "halts",
        "ledger",
        "pod_holders",
        "runs",
        "state_meta",
    ] {
        assert!(made.1.iter().any(|t| t == table), "{table}: {made:?}");
    }
    drop(Db::open(fresh.to_str().unwrap()).unwrap());
    assert_eq!(shape(&fresh), made, "reopening changes nothing");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Processes that all found one file fresh get the schema, created once. The file starts in WAL mode so that
/// they meet at the write lock (switching a new file to WAL is not covered by the busy timeout). Mutation:
/// create the tables without looking again under the lock and a loser fails with "table runs already exists".
#[test]
fn concurrent_opens_of_a_fresh_file_all_succeed() {
    let dir = std::env::temp_dir().join(format!("poot-orch-open-race-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    for round in 0..20 {
        let path = dir.join(format!("{round}.db"));
        Connection::open(&path)
            .unwrap()
            .execute_batch("PRAGMA journal_mode=WAL")
            .unwrap();
        let gate = std::sync::Barrier::new(4);
        let failures: Vec<String> = std::thread::scope(|scope| {
            let workers: Vec<_> = (0..4)
                .map(|_| {
                    scope.spawn(|| {
                        gate.wait();
                        Db::open(path.to_str().unwrap())
                            .err()
                            .map(|e| format!("{e:#}"))
                    })
                })
                .collect();
            workers
                .into_iter()
                .filter_map(|w| w.join().unwrap())
                .collect()
        });
        assert!(failures.is_empty(), "round {round}: {failures:?}");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// The state id is minted once per database file, committed, and different per database. Returning
/// a fresh id on every call, or one shared id, turns this red.
#[test]
fn state_id_is_stable_per_database_and_distinct_between_databases() {
    let dir = std::env::temp_dir().join(format!("poot-orch-state-id-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path_a = dir.join("a.db");
    let path_b = dir.join("b.db");
    let first = Db::open(path_a.to_str().unwrap())
        .unwrap()
        .state_id()
        .unwrap();
    let db_a = Db::open(path_a.to_str().unwrap()).unwrap();
    assert_eq!(db_a.state_id().unwrap(), first, "reopening keeps the id");
    assert_eq!(db_a.state_id().unwrap(), first, "asking twice keeps the id");
    assert!(
        first.len() == 8
            && first
                .bytes()
                .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase()),
        "eight lowercase hex digits, got {first:?}"
    );
    let other = Db::open(path_b.to_str().unwrap())
        .unwrap()
        .state_id()
        .unwrap();
    // Two 32-bit ids collide with probability 2^-32.
    assert_ne!(other, first, "another database has its own id");
    assert_eq!(
        db_a.pod_owner_prefix().unwrap(),
        db_a.pod_owner_prefix().unwrap(),
        "the prefix is the same on every ask"
    );
    std::fs::remove_dir_all(&dir).unwrap();
}
