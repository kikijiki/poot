//! The spend ledger and the halt latch (the durable half of the `SpendGuard`).
//!
//! `spend_creates` holds one row per create call that may have rented a pod: written before the call, completed
//! with the pod id and price when Runpod answers, and removed again when Runpod definitely refused. `spend_halt`
//! holds at most one row: the latch every create checks, which only a human clears.

use super::{Db, OptionalExtension, Result, params};

/// Why creates are stopped, and how hard.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum HaltKind {
    /// A human asked to stop creating; running work finishes.
    Drain,
    /// A human asked to stop everything: live pods are deleted at once.
    Now,
    /// Runpod answered 402: the account cannot pay.
    Payment,
    /// `spendRate.current` rose above the plan's maximum burn.
    Burn,
    /// A runaway breaker (creates per plan or per hour) tripped.
    Breaker,
    /// The balance delta after a drain did not match the ledger.
    Mismatch,
}

impl HaltKind {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            HaltKind::Drain => "drain",
            HaltKind::Now => "now",
            HaltKind::Payment => "payment",
            HaltKind::Burn => "burn",
            HaltKind::Breaker => "breaker",
            HaltKind::Mismatch => "mismatch",
        }
    }

    fn parse(text: &str) -> Option<HaltKind> {
        [
            HaltKind::Drain,
            HaltKind::Now,
            HaltKind::Payment,
            HaltKind::Burn,
            HaltKind::Breaker,
            HaltKind::Mismatch,
        ]
        .into_iter()
        .find(|kind| kind.as_str() == text)
    }
}

impl std::fmt::Display for HaltKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// The latched halt.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Halt {
    pub(crate) kind: HaltKind,
    pub(crate) reason: String,
    /// Unix seconds the latch was set.
    pub(crate) at: i64,
}

/// One ledger row: a pod, or a create whose outcome is not known yet.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct LedgerPod {
    /// The intent id: the row's identity, which a name is not (one name repeats across clouds and resumes).
    pub(crate) id: i64,
    pub(crate) plan_id: String,
    /// The cloud name the create asked for; the key `tick` uses to find an ambiguous create in Runpod's list.
    pub(crate) pod_name: String,
    /// `None` for an ambiguous create: the call was made and no HTTP answer came back, so a pod may exist.
    pub(crate) pod_id: Option<String>,
    /// USD per hour: the catalog price when the row was written, then the create answer's price.
    pub(crate) price_per_hr: f64,
    pub(crate) created_at: i64,
    /// `None` while the pod is live.
    pub(crate) deleted_at: Option<i64>,
}

impl Db {
    /// The latched halt, if any.
    pub(crate) fn spend_halt(&self) -> Result<Option<Halt>> {
        let row = self
            .conn
            .query_row("SELECT kind, reason, at FROM spend_halt", [], |row| {
                Ok((
                    row.get::<_, String>(0)?,
                    row.get::<_, String>(1)?,
                    row.get::<_, i64>(2)?,
                ))
            })
            .optional()?;
        Ok(row.map(|(kind, reason, at)| Halt {
            // An unknown kind is the strictest one: only a human clears it either way.
            kind: HaltKind::parse(&kind).unwrap_or(HaltKind::Now),
            reason,
            at,
        }))
    }

    /// Latch a halt. The first latch stays: a later one never weakens or re-dates it, except that `Now` replaces
    /// any other kind (the human asked for more).
    pub(crate) fn latch_halt(&self, kind: HaltKind, reason: &str, at: i64) -> Result<()> {
        self.conn.execute(
            "INSERT INTO spend_halt (id, kind, reason, at) VALUES (1, ?1, ?2, ?3)
             ON CONFLICT(id) DO UPDATE SET kind = excluded.kind, reason = excluded.reason, at = excluded.at
             WHERE excluded.kind = 'now' AND spend_halt.kind <> 'now'",
            params![kind.as_str(), reason, at],
        )?;
        Ok(())
    }

    /// Lift the halt. Called only by `halt --clear`, which a human types.
    pub(crate) fn clear_halt(&self) -> Result<bool> {
        Ok(self.conn.execute("DELETE FROM spend_halt", [])? > 0)
    }

    /// Record that a create call is about to be made for `plan_id`, at the catalog price of the pod it asks for.
    pub(crate) fn spend_intent(
        &self,
        plan_id: &str,
        pod_name: &str,
        price_per_hr: f64,
        at: i64,
    ) -> Result<i64> {
        self.conn.execute(
            "INSERT INTO spend_creates (plan_id, pod_name, price_per_hr, created_at) VALUES (?1, ?2, ?3, ?4)",
            params![plan_id, pod_name, price_per_hr, at],
        )?;
        Ok(self.conn.last_insert_rowid())
    }

    /// Runpod definitely refused the create: nothing was rented, so the intent no longer counts.
    pub(crate) fn spend_intent_refused(&self, intent: i64) -> Result<()> {
        self.conn
            .execute("DELETE FROM spend_creates WHERE id = ?1", params![intent])?;
        Ok(())
    }

    /// The create answered with a pod.
    pub(crate) fn spend_intent_created(
        &self,
        intent: i64,
        pod_id: &str,
        price_per_hr: f64,
    ) -> Result<()> {
        self.conn.execute(
            "UPDATE spend_creates SET pod_id = ?2, price_per_hr = ?3 WHERE id = ?1",
            params![intent, pod_id, price_per_hr],
        )?;
        Ok(())
    }

    /// Runpod confirmed the pod is gone.
    pub(crate) fn spend_pod_deleted(&self, pod_id: &str, at: i64) -> Result<()> {
        self.conn.execute(
            "UPDATE spend_creates SET deleted_at = ?2 WHERE pod_id = ?1 AND deleted_at IS NULL",
            params![pod_id, at],
        )?;
        Ok(())
    }

    /// Create calls of `plan_id` that may have rented a pod.
    pub(crate) fn spend_creates_of_plan(&self, plan_id: &str) -> Result<u32> {
        Ok(self.conn.query_row(
            "SELECT COUNT(*) FROM spend_creates WHERE plan_id = ?1",
            params![plan_id],
            |row| row.get(0),
        )?)
    }

    /// Create calls of every plan since `since` (unix seconds).
    pub(crate) fn spend_creates_since(&self, since: i64) -> Result<u32> {
        Ok(self.conn.query_row(
            "SELECT COUNT(*) FROM spend_creates WHERE created_at >= ?1",
            params![since],
            |row| row.get(0),
        )?)
    }

    /// Run `f` as one `BEGIN IMMEDIATE` transaction: it takes the database's write lock first, so two processes
    /// on one state database run their checks and intent inserts one after the other. `f` decides by its value,
    /// never by an error, what to keep: the transaction always commits unless `f` fails, so a latch `f` wrote
    /// while refusing is kept.
    pub(crate) fn spend_atomically<T>(&self, f: impl FnOnce() -> Result<T>) -> Result<T> {
        let tx = rusqlite::Transaction::new_unchecked(
            &self.conn,
            rusqlite::TransactionBehavior::Immediate,
        )?;
        let value = f()?;
        tx.commit()?;
        Ok(value)
    }

    /// Create calls of `plan_id` or any plan whose outcome is unknown and that are older than `before`.
    pub(crate) fn spend_ambiguous(&self, before: i64) -> Result<Vec<LedgerPod>> {
        Ok(self
            .spend_live_pods()?
            .into_iter()
            .filter(|row| row.pod_id.is_none() && row.created_at <= before)
            .collect())
    }

    /// The ambiguous create `intent` turned out to be this pod.
    pub(crate) fn spend_adopt(&self, intent: i64, pod_id: &str, price_per_hr: f64) -> Result<()> {
        self.conn.execute(
            "UPDATE spend_creates SET pod_id = ?2, price_per_hr = ?3 WHERE id = ?1 AND pod_id IS NULL",
            params![intent, pod_id, price_per_hr],
        )?;
        Ok(())
    }

    /// The ambiguous create `intent` never rented a pod.
    pub(crate) fn spend_drop_ambiguous(&self, intent: i64) -> Result<()> {
        self.conn.execute(
            "DELETE FROM spend_creates WHERE id = ?1 AND pod_id IS NULL",
            params![intent],
        )?;
        Ok(())
    }

    /// Every ledger row created at or after `since`, oldest first; `plan_id` narrows it to one plan.
    pub(crate) fn spend_pods(&self, plan_id: Option<&str>, since: i64) -> Result<Vec<LedgerPod>> {
        let mut statement = self.conn.prepare(
            "SELECT id, plan_id, pod_name, pod_id, price_per_hr, created_at, deleted_at FROM spend_creates
             WHERE created_at >= ?2
               AND (?1 IS NULL OR plan_id = ?1)
             ORDER BY created_at, id",
        )?;
        let rows = statement.query_map(params![plan_id, since], |row| {
            Ok(LedgerPod {
                id: row.get(0)?,
                plan_id: row.get(1)?,
                pod_name: row.get(2)?,
                pod_id: row.get(3)?,
                price_per_hr: row.get(4)?,
                created_at: row.get(5)?,
                deleted_at: row.get(6)?,
            })
        })?;
        Ok(rows.collect::<std::result::Result<_, _>>()?)
    }

    /// Ledger rows not yet confirmed gone, any plan; ambiguous creates included.
    pub(crate) fn spend_live_pods(&self) -> Result<Vec<LedgerPod>> {
        Ok(self
            .spend_pods(None, 0)?
            .into_iter()
            .filter(|pod| pod.deleted_at.is_none())
            .collect())
    }
}
