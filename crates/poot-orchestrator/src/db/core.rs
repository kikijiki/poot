use std::time::{Duration, Instant};

use super::{Connection, Result, SCHEMA_VERSION};

const OPEN_BUSY_TIMEOUT: Duration = Duration::from_secs(10);

fn is_sqlite_busy(error: &anyhow::Error) -> bool {
    matches!(
        error.downcast_ref::<rusqlite::Error>(),
        Some(rusqlite::Error::SqliteFailure(ffi, _))
            if matches!(
                ffi.code,
                rusqlite::ErrorCode::DatabaseBusy | rusqlite::ErrorCode::DatabaseLocked
            )
    )
}

/// Retry transient `SQLITE_BUSY` / `SQLITE_LOCKED` during initial WAL / schema open up to
/// [`OPEN_BUSY_TIMEOUT`]: SQLite's `PRAGMA journal_mode = WAL` and initial WAL-index recovery bypass the
/// connection's `busy_timeout` handler when processes create a brand-new database concurrently.
#[expect(
    clippy::disallowed_methods,
    reason = "SQLite WAL open busy-retry runs outside the scheduler loop"
)]
fn with_busy_retry<T>(mut op: impl FnMut() -> Result<T>) -> Result<T> {
    let start = Instant::now();
    let mut pause = Duration::from_millis(1);
    loop {
        match op() {
            Ok(value) => return Ok(value),
            Err(e) if is_sqlite_busy(&e) && start.elapsed() < OPEN_BUSY_TIMEOUT => {
                std::thread::sleep(pause);
                pause = (pause * 2).min(Duration::from_millis(10));
            }
            Err(e) => return Err(e),
        }
    }
}

/// Ensure `conn` at `path` runs in WAL mode without racing another process switching a fresh file to WAL,
/// and without taking a write lock when the file is already in WAL mode.
fn ensure_wal(path: &str, conn: &Connection) -> Result<()> {
    let mode: String =
        with_busy_retry(|| Ok(conn.query_row("PRAGMA journal_mode", [], |r| r.get(0))?))?;
    if mode.eq_ignore_ascii_case("wal") {
        return Ok(());
    }
    if path.is_empty() || path == ":memory:" || path.starts_with("file:") {
        conn.execute_batch("PRAGMA journal_mode=WAL")?;
        return Ok(());
    }
    let lock_file = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(path)?;
    lock_file.lock()?;
    let mode: String =
        with_busy_retry(|| Ok(conn.query_row("PRAGMA journal_mode", [], |r| r.get(0))?))?;
    if !mode.eq_ignore_ascii_case("wal") {
        with_busy_retry(|| Ok(conn.execute_batch("PRAGMA journal_mode=WAL")?))?;
    }
    Ok(())
}

pub(crate) struct Db {
    pub(super) conn: Connection,
}

/// What a state database file is, read from `PRAGMA user_version` alone (and, for version 0, whether the file
/// holds anything at all).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SchemaFound {
    /// No tables and version 0: a new file.
    Fresh,
    Version(i64),
}

/// A state database this build must not open. There are no migrations, and the file is never deleted: it holds
/// the pod owner prefix, the spend ledger and any latched halt.
#[derive(Debug, thiserror::Error)]
pub(crate) enum SchemaMismatch {
    #[error(
        "state database {path} has schema version {found}, this build needs {SCHEMA_VERSION}. It is not migrated, \
         and it must not be deleted: it holds the pod owner prefix, the spend ledger and any halt. Run \
         `poot-orchestrator state reset` (it refuses while owned pods are listed or a create is unresolved, backs \
         the file up and keeps the owner prefix)"
    )]
    Older { path: String, found: i64 },
    #[error(
        "state database {path} has schema version {found}, newer than this build ({SCHEMA_VERSION}): this binary \
         is too old for it. Rebuild poot-orchestrator from current master. Do not delete the file"
    )]
    Newer { path: String, found: i64 },
}

/// Read [`SchemaFound`] in one statement, so a process creating the schema at the same moment is seen either
/// before or after it, never halfway.
pub(super) fn schema_found(conn: &Connection) -> Result<SchemaFound> {
    let (version, objects): (i64, i64) = conn.query_row(
        "SELECT (SELECT user_version FROM pragma_user_version), (SELECT COUNT(*) FROM sqlite_master)",
        [],
        |row| Ok((row.get(0)?, row.get(1)?)),
    )?;
    Ok(if version == 0 && objects == 0 {
        SchemaFound::Fresh
    } else {
        SchemaFound::Version(version)
    })
}

/// Every table of schema [`SCHEMA_VERSION`]. Run once, on a fresh file or by `state reset`, inside a
/// transaction that also stamps the version.
pub(super) fn create_schema(conn: &Connection) -> Result<()> {
    conn.execute_batch(
        r#"
        -- Pods (pool workers; `run` moved onto the pool in ADR-0121 stage 3).
        CREATE TABLE pods (
            id                TEXT PRIMARY KEY,
            gpu_type          TEXT NOT NULL,
            cloud             TEXT NOT NULL,
            cost_per_hr       REAL,            -- USD per hour as RunPod reported it at create; NULL if it did not
            image             TEXT NOT NULL,
            status            TEXT NOT NULL,   -- provisioning | idle | busy | unresponsive | reaping | terminated
            ssh_host          TEXT,
            ssh_port          INTEGER,
            current_run       TEXT,
            created_at        TEXT NOT NULL,
            updated_at        TEXT NOT NULL,
            -- Pool fields (ADR-0121 stage 2, schema 10):
            managed_by        TEXT NOT NULL DEFAULT 'legacy' CHECK (managed_by IN ('legacy', 'pool')),
            intent_id         INTEGER,
            class_id          TEXT,
            data_center       TEXT,
            pool_state        TEXT CHECK (pool_state IS NULL OR pool_state IN ('booting', 'idle', 'leased', 'terminating', 'terminated')),
            deadline_at       INTEGER,
            max_age_at        INTEGER,
            idle_since        INTEGER,
            boot_deadline_at  INTEGER,
            terminate_since   INTEGER,
            runner_sha        TEXT,
            models_json       TEXT NOT NULL DEFAULT '[]',
            hardware_json     TEXT,
            host_key          TEXT,
            uplink_mbps       REAL,
            probed            INTEGER NOT NULL DEFAULT 0 CHECK (probed IN (0, 1)),
            ssh_fail_count    INTEGER NOT NULL DEFAULT 0,
            terminated_reason TEXT,
            created_for_job   TEXT             -- the queued job this pod was rented for
        );
        CREATE INDEX pods_pool_class_state ON pods (managed_by, class_id, pool_state);
        -- The owner prefix of every pod name (`state_id`) and `scheduler_heartbeat_unix`. `state reset` carries `state_id`.
        CREATE TABLE state_meta (
            key   TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );
        -- Singleton leader row for `poot-scheduler.service` (design 4.4).
        CREATE TABLE scheduler (
            id                INTEGER PRIMARY KEY CHECK (id = 1),
            owner_hostname    TEXT NOT NULL,
            owner_pid         INTEGER NOT NULL,
            owner_boot_id     TEXT NOT NULL,
            owner_start_ticks TEXT NOT NULL,
            owner_pid_ns      TEXT NOT NULL,
            started_at        INTEGER NOT NULL,
            heartbeat_at      INTEGER NOT NULL
        );
        -- Configured GPU class definitions submitted by plans / `exec` / `hold` (design 8.1, 8.3).
        CREATE TABLE gpu_classes (
            id                 TEXT PRIMARY KEY,
            gpu_types_json     TEXT NOT NULL,
            clouds_json        TEXT NOT NULL,
            image              TEXT NOT NULL,
            container_disk_gb  INTEGER NOT NULL,
            gpu_count          INTEGER NOT NULL DEFAULT 1,
            min_cuda           TEXT,
            max_price_per_hour REAL,
            idle_ttl_secs      INTEGER NOT NULL DEFAULT 900,
            boot_deadline_secs INTEGER NOT NULL DEFAULT 1200,
            max_age_secs       INTEGER NOT NULL DEFAULT 43200,
            data_centers_json  TEXT NOT NULL DEFAULT '[]',
            env_json           TEXT NOT NULL DEFAULT '{}',
            min_uplink_mbps    REAL NOT NULL DEFAULT 1.0,
            updated_at         INTEGER NOT NULL
        );
        -- Pool jobs (`exec`, `hold`, and `bench` in stage 3; design 4.2, 8.3).
        CREATE TABLE jobs (
            id                    TEXT PRIMARY KEY,
            plan_id               TEXT NOT NULL,
            kind                  TEXT NOT NULL CHECK (kind IN ('exec', 'hold', 'bench')),
            class_id              TEXT NOT NULL,
            state                 TEXT NOT NULL CHECK (state IN ('queued', 'setup', 'running', 'retry_wait', 'done', 'failed', 'cancelled', 'blocked')),
            budget_usd            REAL NOT NULL,
            max_burn_usd_per_hour REAL NOT NULL,
            max_price_per_hour    REAL,
            est_s                 INTEGER NOT NULL,
            budget_s              INTEGER NOT NULL,
            give_up_at            INTEGER,
            payload_json          TEXT NOT NULL,
            pod_id                TEXT,
            lease_token           INTEGER,
            exit_code             INTEGER,
            reason                TEXT,
            created_at            INTEGER NOT NULL,
            updated_at            INTEGER NOT NULL,
            started_at            INTEGER,
            ended_at              INTEGER,
            model                 TEXT,             -- bench: the one model of the job (NULL for exec and hold)
            set_id                TEXT,             -- bench: the result-set stem `<set id>-<model>`
            host_identity         TEXT,             -- bench: JSON `Hardware` pinned by the first gathered repeat
            repeats               INTEGER NOT NULL DEFAULT 1,
            repeats_gathered      INTEGER NOT NULL DEFAULT 0,
            attempts_charged      INTEGER NOT NULL DEFAULT 0,  -- failures charged to the job's budget (design 6.3)
            retry_after           INTEGER           -- a retry_wait job returns to queued at this instant
        );
        CREATE INDEX jobs_class_state ON jobs (class_id, state, created_at);
        -- One row per attempt of a job: a lease of a pod to the job, or a pod that failed before any lease was
        -- granted for it. Every failure cause is recorded here (design 4.2, 6.3, SC-017).
        CREATE TABLE job_attempts (
            id               INTEGER PRIMARY KEY AUTOINCREMENT,
            job_id           TEXT NOT NULL,
            attempt_n        INTEGER NOT NULL,
            pod_id           TEXT,
            lease_token      INTEGER,
            host_identity    TEXT,
            started_at       INTEGER NOT NULL,
            ended_at         INTEGER,
            repeats_gathered INTEGER NOT NULL DEFAULT 0,
            cause            TEXT,             -- NULL while open or when the attempt succeeded
            detail           TEXT,
            charged          INTEGER NOT NULL DEFAULT 0 CHECK (charged IN (0, 1)),
            failure_key      TEXT,
            UNIQUE (job_id, attempt_n)
        );
        CREATE INDEX job_attempts_job ON job_attempts (job_id, attempt_n);
        -- Monotonic fenced leases (design 4.3, 8.3). At most one active lease per pod (invariant 1).
        CREATE TABLE leases (
            token              INTEGER PRIMARY KEY AUTOINCREMENT,
            pod_id             TEXT NOT NULL,
            job_id             TEXT NOT NULL,
            kind               TEXT NOT NULL CHECK (kind IN ('exec', 'hold', 'bench')),
            holder_hostname    TEXT,
            holder_pid         INTEGER,
            holder_boot_id     TEXT,
            holder_start_ticks TEXT,
            holder_pid_ns      TEXT,
            state              TEXT NOT NULL CHECK (state IN ('granted', 'active', 'released', 'revoked', 'expired')),
            granted_at         INTEGER NOT NULL,
            heartbeat_at       INTEGER NOT NULL,
            expires_at         INTEGER NOT NULL,
            deadline_at        INTEGER NOT NULL,
            extended           INTEGER NOT NULL DEFAULT 0 CHECK (extended IN (0, 1)),
            ended_at           INTEGER,
            end_reason         TEXT
        );
        CREATE UNIQUE INDEX leases_active_pod ON leases (pod_id) WHERE state IN ('granted', 'active');
        -- Tracked background operations: uploads, fetches, mirrors, detached pod sessions (design 5, 8.3).
        CREATE TABLE operations (
            id                INTEGER PRIMARY KEY AUTOINCREMENT,
            kind              TEXT NOT NULL CHECK (kind IN ('upload', 'fetch', 'mirror', 'detached')),
            pod_id            TEXT NOT NULL,
            job_id            TEXT NOT NULL,
            lease_token       INTEGER NOT NULL,
            local_path        TEXT,
            remote_path       TEXT,
            sha256            TEXT,
            session_name      TEXT,
            started_at        INTEGER NOT NULL,
            deadline_at       INTEGER NOT NULL,
            total_bytes       INTEGER NOT NULL DEFAULT 0,
            transferred_bytes INTEGER NOT NULL DEFAULT 0,
            cached            INTEGER NOT NULL DEFAULT 0 CHECK (cached IN (0, 1)),
            state             TEXT NOT NULL CHECK (state IN ('queued', 'running', 'completed', 'failed', 'cancelled')),
            detail            TEXT,
            updated_at        INTEGER NOT NULL
        );
        CREATE INDEX operations_job_lease ON operations (job_id, lease_token, state);
        -- Pod lifecycle event log for start-cost estimation and auditing (design 7, 8.3).
        CREATE TABLE pod_events (
            id     INTEGER PRIMARY KEY AUTOINCREMENT,
            pod_id TEXT NOT NULL,
            at     INTEGER NOT NULL,
            kind   TEXT NOT NULL,
            detail TEXT
        );
        CREATE INDEX pod_events_pod ON pod_events (pod_id, at);
        -- Per-(class, cloud) capacity backoff (design 5, 8.3).
        CREATE TABLE backoff (
            class_id        TEXT NOT NULL,
            cloud           TEXT NOT NULL,
            next_try_at     INTEGER NOT NULL,
            pass            INTEGER NOT NULL DEFAULT 0,
            same_400_detail TEXT,
            same_400_passes INTEGER NOT NULL DEFAULT 0,
            PRIMARY KEY (class_id, cloud)
        );
        -- One row per create call, committed before the POST (unix seconds). The pod's name is
        -- `<owner prefix>i<id>`; AUTOINCREMENT never hands an id out twice, and `state reset` carries the
        -- sequence on. An `open` row is a pod that may exist.
        CREATE TABLE create_intents (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            plan_id     TEXT NOT NULL,
            class       TEXT NOT NULL,   -- the plan's candidate GPU types: no create of a class with an open row
            gpu         TEXT NOT NULL,
            cloud       TEXT NOT NULL,
            rate        REAL NOT NULL,   -- catalog USD per hour of the pod asked for
            expires_at  INTEGER NOT NULL, -- unix seconds the pod may live to if created (sent_at + max_pod_age)
            state       TEXT NOT NULL CHECK (state IN ('open', 'created', 'refused', 'absent')),
            sent_at     INTEGER NOT NULL,
            missed_at   INTEGER,         -- the first resolving list that did not show the pod
            resolved_at INTEGER
        );
        -- The SpendGuard's ledger: one row per pod a create is known to have rented, with its explicit limit.
        -- `deleted_at` stops accrual once a DELETE succeeds or a list past the grace omits the pod;
        -- `delete_confirmed` is 1 only once Runpod accepted `DELETE /v2/pods/{id}` (2xx or 404), so `halt --now`
        -- keeps sending DELETE by id across runs and list omissions until confirmed.
        CREATE TABLE ledger (
            intent           INTEGER PRIMARY KEY,
            pod_id           TEXT NOT NULL UNIQUE,
            price_per_hr     REAL NOT NULL,
            expires_at       INTEGER NOT NULL,
            deleted_at       INTEGER,
            delete_confirmed INTEGER NOT NULL DEFAULT 0 CHECK (delete_confirmed IN (0, 1))
        );
        -- Who held each ledger pod, and over which span (unix seconds). `intent_created` opens the creator's row
        -- at `sent_at`; each admitted lease closes the open row at the handover time and opens the leaseholder's. An
        -- open row (`held_until IS NULL`) runs until `ledger.deleted_at` or `now`.
        CREATE TABLE pod_holders (
            id         INTEGER PRIMARY KEY AUTOINCREMENT,
            pod_id     TEXT NOT NULL,
            run_id     TEXT NOT NULL,
            held_from  INTEGER NOT NULL,
            held_until INTEGER
        );
        CREATE UNIQUE INDEX pod_holders_current ON pod_holders (pod_id) WHERE held_until IS NULL;
        -- One row per invocation of a spending command (`run`, `exec`), recording the budget and maximum burn
        -- rate the human passed on the command line. Never renews automatically.
        -- The balance the plan's first create was made against (`baseline_*`, design 5.5: `settle` diffs the
        -- balance against the ledger from it) is recorded with the first row and never rewritten.
        CREATE TABLE budgets (
            id               INTEGER PRIMARY KEY AUTOINCREMENT,
            plan_id          TEXT NOT NULL,
            budget_usd       REAL NOT NULL,
            max_burn         REAL NOT NULL,
            created_at       INTEGER NOT NULL,
            baseline_balance REAL,
            baseline_mode    TEXT,             -- PREPAID | POSTPAID (the wire spelling of BillingMode)
            baseline_at      INTEGER
        );
        CREATE INDEX budgets_plan_id ON budgets (plan_id, id);
        -- Each plan's burn limit (`--max-burn-usd-per-hour`, or `--max-price-per-hour` + margin). Lets a
        -- concurrent plan credit other plans up to `min(db_live_rate(P), max_burn(P))` without multiplying
        -- outside-spend slack; an unrecorded holder receives zero credit.
        CREATE TABLE plan_limits (
            plan_id    TEXT PRIMARY KEY,
            max_burn   REAL NOT NULL,
            updated_at INTEGER NOT NULL
        );
        -- Candidates `(gpu, cloud)` Runpod answered 403 (`CandidateDenied`) to: skipped until `until` (unix
        -- seconds, 24 h from the refusal).
        CREATE TABLE denied_candidates (
            gpu    TEXT NOT NULL,
            cloud  TEXT NOT NULL,
            until  INTEGER NOT NULL,
            reason TEXT NOT NULL,
            PRIMARY KEY (gpu, cloud)
        );
        -- Every halt ever latched. A row with no `cleared_at` is latched; only a human clears one, by id, with
        -- a clear reason. `pod_id` identifies the stuck pod of a `teardown` halt (`NULL` for every other kind).
        CREATE TABLE halts (
            id           INTEGER PRIMARY KEY AUTOINCREMENT,
            kind         TEXT NOT NULL,
            pod_id       TEXT,
            reason       TEXT NOT NULL,
            set_at       INTEGER NOT NULL,
            cleared_at   INTEGER,
            clear_reason TEXT,
            CHECK (pod_id IS NULL OR kind = 'teardown'),
            CHECK ((cleared_at IS NULL) = (clear_reason IS NULL))
        );
        -- Hosts a probe failure or a host fault recorded (design 4.6, stage 4): a new pod that lands on a
        -- live key is discarded at its first probe. `until` is the 24-hour window's end; expired rows are
        -- pruned by the next record.
        CREATE TABLE host_keys (
            key    TEXT PRIMARY KEY,
            until  INTEGER NOT NULL,
            reason TEXT NOT NULL
        );
        "#,
    )?;
    conn.execute_batch(&format!("PRAGMA user_version = {SCHEMA_VERSION}"))?;
    Ok(())
}

impl Db {
    /// Open the state database: a fresh file gets the schema, a file of this schema is used as it is, and any
    /// other version, older or newer, is refused without writing to it. An existing database is never
    /// re-stamped.
    pub(crate) fn open(path: &str) -> Result<Db> {
        Self::open_with(path, false)
    }

    /// Open a scratch simulation state database with `PRAGMA synchronous = OFF` so crash-matrix reopen tests
    /// preserve SQLite WAL process-crash semantics without disk `fsync` stalls on non-tmpfs `/tmp`.
    pub(crate) fn open_sim(path: &str) -> Result<Db> {
        Self::open_with(path, true)
    }

    fn open_with(path: &str, synchronous_off: bool) -> Result<Db> {
        let conn = Connection::open(path)?;
        // The default state DB is machine-wide shared (see logging.rs `state_dir_from`), so several
        // orchestrator processes from different git worktrees write concurrently. WAL lets readers run during
        // a write, but two writers still serialize on the write lock; without a busy timeout the loser fails
        // instantly with "database is locked". Wait instead - our writes are tiny single-row commits, so 10s
        // is far more than enough. Set before journal_mode: taking WAL needs an exclusive lock itself, so it
        // is the first statement that can hit SQLITE_BUSY.
        conn.execute_batch("PRAGMA busy_timeout=10000")?;
        if synchronous_off {
            conn.execute_batch("PRAGMA synchronous=OFF")?;
        }
        let refuse = |found: i64| -> anyhow::Error {
            let path = path.to_string();
            if found > SCHEMA_VERSION {
                SchemaMismatch::Newer { path, found }.into()
            } else {
                SchemaMismatch::Older { path, found }.into()
            }
        };
        match with_busy_retry(|| schema_found(&conn))? {
            SchemaFound::Version(SCHEMA_VERSION) => {}
            SchemaFound::Version(found) => return Err(refuse(found)),
            SchemaFound::Fresh => {
                ensure_wal(path, &conn)?;
                let tx = with_busy_retry(|| {
                    Ok(rusqlite::Transaction::new_unchecked(
                        &conn,
                        rusqlite::TransactionBehavior::Immediate,
                    )?)
                })?;
                // Looked at again under the write lock: another process may have created it meanwhile.
                match schema_found(&conn)? {
                    SchemaFound::Fresh => create_schema(&conn)?,
                    SchemaFound::Version(SCHEMA_VERSION) => {}
                    SchemaFound::Version(found) => return Err(refuse(found)),
                }
                tx.commit()?;
            }
        }
        ensure_wal(path, &conn)?;
        Ok(Db { conn })
    }

    /// Whether the file still has this build's schema. A `state reset` under a running process changes it, and
    /// that process must not rent a pod against tables it no longer understands.
    pub(crate) fn schema_is_current(&self) -> Result<bool> {
        Ok(schema_found(&self.conn)? == SchemaFound::Version(SCHEMA_VERSION))
    }
}
