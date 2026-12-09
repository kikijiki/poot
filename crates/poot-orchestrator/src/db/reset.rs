//! The database half of `state reset`, the one way to change schema (design 8.3). No data is migrated, but
//! three things survive, because losing them is not safe: the state id (the owner prefix, so a pod the old
//! database made is still recognised as this database's), every latched halt (a reset must not lift one) and
//! the create-intent sequence (a pod name is never reused).
//!
//! The old database is read and rebuilt in place inside one transaction that holds the write lock from the
//! first check to the commit: no process can commit a create in between, and a crash leaves either the old
//! database or the new one.

use std::path::{Path, PathBuf};

use rusqlite::OpenFlags;

use super::core::{create_schema, schema_found};
use super::owner::{ExecOwner, OwnerLiveness};
use super::{Connection, Db, Halt, HaltKind, PodOwnerPrefix, Result, SchemaFound, params};
use crate::clock::LISTING_GRACE_SECS;

/// An existing state database, write-locked until it is rebuilt or dropped. Dropping it changes nothing.
pub(crate) struct ResetSource {
    /// Opened without the version gate: its schema is whatever the file has.
    old: Db,
    path: PathBuf,
}

/// A create of schema 4 that got no answer (a `spend_creates` row with no pod). That build resolved one only
/// from inside a `run` or `exec`, which then went on to rent, so the reset resolves it itself.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Unanswered {
    row: i64,
    /// The pod name the create asked for. One name can repeat across rows.
    pub(crate) name: String,
    /// Unix seconds `spend_creates.created_at` recorded: schema 4 read the clock before fetching the GPU
    /// catalog and the balance (60 s client timeout each) and before taking the 10 s database write lock, so the
    /// POST could leave up to 130 s after this timestamp.
    pub(crate) sent_at: i64,
}

/// What an old database says that decides whether it may be replaced, and what is carried over.
#[derive(Debug)]
pub(crate) struct ResetFacts {
    /// `None` when the database never named a pod.
    state_id: Option<String>,
    /// The prefix of the pods this database made.
    pub(crate) owner: Option<PodOwnerPrefix>,
    /// The pod names of the open create intents (a schema that has intents resolves them itself).
    pub(crate) open_creates: Vec<String>,
    /// The unanswered creates of schema 4.
    pub(crate) unanswered: Vec<Unanswered>,
    /// Pods rented too recently for their absence from Runpod's list to prove them gone.
    pub(crate) young_pods: Vec<String>,
    /// Unfinished runs whose owner process is alive on this machine.
    pub(crate) live_runs: Vec<String>,
    /// The latched halts, carried over.
    pub(crate) halts: Vec<Halt>,
    intent_sequence: i64,
}

/// Extract `pod_id` from a schema-4..8 `teardown` halt's `reason` (`"pod <id> could not be deleted: ..."`).
fn teardown_pod_from_reason(reason: &str) -> Option<String> {
    let rest = reason.strip_prefix("pod ")?;
    let (pod_id, _) = rest.split_once(" could not be deleted: ")?;
    (!pod_id.is_empty()).then(|| pod_id.to_string())
}

/// The schema the file at `path` has now, read under the write lock: a commit in progress is waited for, not
/// read past. Dropping the connection ends the transaction; nothing is written.
pub(crate) fn stored_schema(path: &Path) -> Result<SchemaFound> {
    let conn = Connection::open_with_flags(path, OpenFlags::SQLITE_OPEN_READ_WRITE)?;
    conn.execute_batch("PRAGMA busy_timeout=10000; BEGIN IMMEDIATE")?;
    schema_found(&conn)
}

impl ResetSource {
    /// Open the existing file at `path` and take its write lock.
    pub(crate) fn lock(path: &Path) -> Result<ResetSource> {
        let conn = Connection::open_with_flags(path, OpenFlags::SQLITE_OPEN_READ_WRITE)?;
        conn.execute_batch("PRAGMA busy_timeout=10000; BEGIN IMMEDIATE")?;
        Ok(ResetSource {
            old: Db { conn },
            path: path.to_path_buf(),
        })
    }

    pub(crate) fn schema(&self) -> Result<SchemaFound> {
        schema_found(&self.old.conn)
    }

    fn has_column(&self, table: &str, column: &str) -> Result<bool> {
        Ok(self.old.conn.query_row(
            "SELECT EXISTS (SELECT 1 FROM pragma_table_info(?1) WHERE name = ?2)",
            params![table, column],
            |row| row.get(0),
        )?)
    }

    fn texts(&self, sql: &str, args: impl rusqlite::Params) -> Result<Vec<String>> {
        let mut statement = self.old.conn.prepare(sql)?;
        let rows = statement.query_map(args, |row| row.get(0))?;
        Ok(rows.collect::<std::result::Result<_, _>>()?)
    }

    fn halts_from(&self, sql: &str, has_pod_id: bool) -> Result<Vec<Halt>> {
        let mut statement = self.old.conn.prepare(sql)?;
        if has_pod_id {
            let rows = statement.query_map([], |row| {
                Ok((
                    row.get::<_, String>(0)?,
                    row.get::<_, Option<String>>(1)?,
                    row.get::<_, String>(2)?,
                    row.get::<_, i64>(3)?,
                ))
            })?;
            rows.map(|row| {
                let (kind, pod_id, reason, at) = row?;
                let kind = HaltKind::from_stored(&kind);
                let pod_id = pod_id.or_else(|| {
                    (kind == HaltKind::Teardown)
                        .then(|| teardown_pod_from_reason(&reason))
                        .flatten()
                });
                Ok(Halt {
                    kind,
                    pod_id,
                    reason,
                    at,
                })
            })
            .collect()
        } else {
            let rows = statement.query_map([], |row| {
                Ok((
                    row.get::<_, String>(0)?,
                    row.get::<_, String>(1)?,
                    row.get::<_, i64>(2)?,
                ))
            })?;
            rows.map(|row| {
                let (kind, reason, at) = row?;
                let kind = HaltKind::from_stored(&kind);
                let pod_id = (kind == HaltKind::Teardown)
                    .then(|| teardown_pod_from_reason(&reason))
                    .flatten();
                Ok(Halt {
                    kind,
                    pod_id,
                    reason,
                    at,
                })
            })
            .collect()
        }
    }

    /// The unfinished `runs` of an old schema whose recorded owner process is alive on this machine.
    fn live_run_owners(&self) -> Result<Vec<String>> {
        let mut statement = self.old.conn.prepare(
            "SELECT id, owner_hostname, owner_pid, owner_boot_id, owner_start_ticks, owner_pid_ns FROM runs
             WHERE status NOT IN ('done','failed','aborted','cancelled','abandoned')
               AND status NOT LIKE 'incomplete%'",
        )?;
        let rows = statement.query_map([], |row| {
            let owner = match (
                row.get::<_, Option<String>>(1)?,
                row.get::<_, Option<i64>>(2)?,
                row.get::<_, Option<String>>(3)?,
                row.get::<_, Option<String>>(4)?,
                row.get::<_, Option<String>>(5)?,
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
            };
            Ok((row.get::<_, String>(0)?, owner))
        })?;
        let mut live = Vec::new();
        for row in rows {
            let (run, owner) = row?;
            if owner.is_some_and(|o| o.local_liveness() == OwnerLiveness::Live) {
                live.push(run);
            }
        }
        Ok(live)
    }

    /// Read what decides the reset. A table an old schema does not have holds nothing: schema 4 kept creates
    /// in `spend_creates` (a NULL `pod_id` was a create with no answer) and its one halt in `spend_halt`.
    /// Both sets of tables are read when a file has both (an older build opened it again after a switch), and
    /// neither hides the other's pods or halts.
    pub(crate) fn facts(&self, now: i64) -> Result<ResetFacts> {
        let state_id = if self.has_column("state_meta", "value")? {
            self.texts("SELECT value FROM state_meta WHERE key = 'state_id'", [])?
                .pop()
        } else {
            None
        };
        let owner = state_id.as_deref().map(PodOwnerPrefix::of_state_id);
        let young_since = now - LISTING_GRACE_SECS;
        let mut open_creates = Vec::new();
        let mut unanswered = Vec::new();
        let mut young_pods = Vec::new();
        let mut halts = Vec::new();
        let mut intent_sequence = 0;
        if self.has_column("spend_creates", "pod_id")? {
            unanswered = {
                let mut statement = self.old.conn.prepare(
                    "SELECT id, pod_name, created_at FROM spend_creates
                     WHERE pod_id IS NULL AND deleted_at IS NULL ORDER BY id",
                )?;
                let rows = statement.query_map([], |row| {
                    Ok(Unanswered {
                        row: row.get(0)?,
                        name: row.get(1)?,
                        sent_at: row.get(2)?,
                    })
                })?;
                rows.collect::<std::result::Result<_, _>>()?
            };
            young_pods.extend(self.texts(
                "SELECT pod_id FROM spend_creates
                 WHERE pod_id IS NOT NULL AND deleted_at IS NULL AND created_at > ?1 ORDER BY id",
                params![young_since],
            )?);
        }
        if self.has_column("spend_halt", "kind")? {
            halts.extend(self.halts_from("SELECT kind, reason, at FROM spend_halt", false)?);
        }
        if self.has_column("create_intents", "state")? {
            let ids: Vec<i64> = {
                let mut statement = self
                    .old
                    .conn
                    .prepare("SELECT id FROM create_intents WHERE state = 'open' ORDER BY id")?;
                let rows = statement.query_map([], |row| row.get(0))?;
                rows.collect::<std::result::Result<_, _>>()?
            };
            for id in ids {
                open_creates.push(match &owner {
                    Some(owner) => owner.intent_name(id),
                    None => format!("create intent {id}"),
                });
            }
            // Aged from when the pod was recorded, as `reconcile` does: an adopted pod is older than that.
            young_pods.extend(self.texts(
                "SELECT l.pod_id FROM ledger l JOIN create_intents i ON i.id = l.intent
                 WHERE l.deleted_at IS NULL AND i.resolved_at > ?1 ORDER BY i.id",
                params![young_since],
            )?);
            intent_sequence = self.old.conn.query_row(
                "SELECT COALESCE(MAX(seq), 0) FROM sqlite_sequence WHERE name = 'create_intents'",
                [],
                |row| row.get(0),
            )?;
        }
        if self.has_column("halts", "cleared_at")? {
            if self.has_column("halts", "pod_id")? {
                halts.extend(self.halts_from(
                    "SELECT kind, pod_id, reason, set_at FROM halts WHERE cleared_at IS NULL ORDER BY id",
                    true,
                )?);
            } else {
                halts.extend(self.halts_from(
                    "SELECT kind, reason, set_at FROM halts WHERE cleared_at IS NULL ORDER BY id",
                    false,
                )?);
            }
        }
        // Carried in the order they were latched.
        halts.sort_by_key(|halt| halt.at);
        // Schemas up to 10 kept one `runs` row per sweep or exec, with the local process that drove it.
        let mut live_runs = if self.has_column("runs", "owner_pid_ns")? {
            self.live_run_owners()?
        } else {
            Vec::new()
        };
        if self.has_column("leases", "state")? {
            live_runs.extend(self.texts(
                "SELECT 'lease:' || token || ':' || job_id FROM leases WHERE state IN ('granted', 'active') ORDER BY token",
                [],
            )?);
        }
        Ok(ResetFacts {
            state_id,
            owner,
            open_creates,
            unanswered,
            young_pods,
            live_runs,
            halts,
            intent_sequence,
        })
    }

    /// Copy the committed database, write-ahead log included, into the new file `to`. A second connection
    /// reads it: nothing has been changed under the lock yet.
    pub(crate) fn backup(&self, to: &Path) -> Result<()> {
        let reader = Connection::open_with_flags(&self.path, OpenFlags::SQLITE_OPEN_READ_WRITE)?;
        reader.execute_batch("PRAGMA busy_timeout=10000")?;
        reader.execute("VACUUM INTO ?1", params![to.to_string_lossy()])?;
        Ok(())
    }

    /// Replace every table with this build's schema, carry the state id, the latched halts and the intent
    /// sequence over, and commit.
    pub(crate) fn rebuild(self, facts: &ResetFacts) -> Result<()> {
        let conn = &self.old.conn;
        for table in self.texts(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite\\_%' ESCAPE '\\'",
            [],
        )? {
            conn.execute_batch(&format!("DROP TABLE \"{}\"", table.replace('"', "\"\"")))?;
        }
        create_schema(conn)?;
        if let Some(state_id) = &facts.state_id {
            conn.execute(
                "INSERT INTO state_meta (key, value) VALUES ('state_id', ?1)",
                params![state_id],
            )?;
        }
        for halt in &facts.halts {
            let pod_id = halt
                .pod_id
                .as_deref()
                .filter(|_| halt.kind == HaltKind::Teardown);
            conn.execute(
                "INSERT INTO halts (kind, pod_id, reason, set_at) VALUES (?1, ?2, ?3, ?4)",
                params![halt.kind.as_str(), pod_id, halt.reason, halt.at],
            )?;
        }
        conn.execute(
            "INSERT INTO sqlite_sequence (name, seq) VALUES ('create_intents', ?1)",
            params![facts.intent_sequence],
        )?;
        conn.execute_batch("COMMIT")?;
        Ok(())
    }
}
