//! The spend ledger and the halt latch (the durable half of the `SpendGuard`).
//!
//! `ledger` holds one row per pod a create is known to have rented, with its explicit limit (`expires_at`), and
//! `pod_holders` records each run that held the pod and over which span; a create whose outcome is not known is an
//! open row of `create_intents` (the `intents` module). `halts` keeps every halt ever latched: a row with no
//! `cleared_at` is in force, every create is refused while one is, and only a human clears them.

use super::{Db, Result, params};

/// What a latched halt does to the pods already running; every halt refuses new creates. Ordered from the mildest.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum PodStop {
    /// Running pods are left alone.
    Never,
    /// Running pods have the gather window, then are deleted.
    AfterGather,
    /// Running pods are deleted at once.
    AtOnce,
}

/// Why creates are stopped.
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
    /// A created pod reported no price, so it cannot be budgeted.
    Price,
    /// Runpod answered 401: the API key is missing or revoked.
    Key,
    /// Runpod answered 413 or 422: the create request is wrong, and every create shares its shape.
    Contract,
    /// A pod due for an automatic delete, a kept-warm pod past its window, could not be deleted. That pod is
    /// retried by every pass; no other pod is touched for it.
    Teardown,
}

impl HaltKind {
    const ALL: [HaltKind; 10] = [
        HaltKind::Drain,
        HaltKind::Now,
        HaltKind::Payment,
        HaltKind::Burn,
        HaltKind::Breaker,
        HaltKind::Mismatch,
        HaltKind::Price,
        HaltKind::Key,
        HaltKind::Contract,
        HaltKind::Teardown,
    ];

    pub(crate) fn pod_stop(self) -> PodStop {
        match self {
            HaltKind::Drain | HaltKind::Teardown => PodStop::Never,
            HaltKind::Payment
            | HaltKind::Burn
            | HaltKind::Breaker
            | HaltKind::Mismatch
            | HaltKind::Price
            | HaltKind::Key
            | HaltKind::Contract => PodStop::AfterGather,
            HaltKind::Now => PodStop::AtOnce,
        }
    }

    pub(crate) fn as_str(self) -> &'static str {
        match self {
            HaltKind::Drain => "drain",
            HaltKind::Now => "now",
            HaltKind::Payment => "payment",
            HaltKind::Burn => "burn",
            HaltKind::Breaker => "breaker",
            HaltKind::Mismatch => "mismatch",
            HaltKind::Price => "price",
            HaltKind::Key => "key",
            HaltKind::Contract => "contract",
            HaltKind::Teardown => "teardown",
        }
    }

    /// An unknown kind reads as the strictest one: only a human clears it either way.
    pub(super) fn from_stored(text: &str) -> HaltKind {
        HaltKind::ALL
            .into_iter()
            .find(|kind| kind.as_str() == text)
            .unwrap_or(HaltKind::Now)
    }
}

impl std::fmt::Display for HaltKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// A latched halt.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Halt {
    pub(crate) kind: HaltKind,
    pub(crate) reason: String,
    /// Unix seconds the latch was set.
    pub(crate) at: i64,
}

/// One row of the halt history, as `halt --list` prints it.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct HaltRecord {
    pub(crate) id: i64,
    pub(crate) halt: Halt,
    /// Unix seconds a human cleared it; `None` while it is latched.
    pub(crate) cleared_at: Option<i64>,
}

/// One ledger row: a pod a create is known to have rented.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct LedgerPod {
    pub(crate) pod_id: String,
    /// The run that currently holds the pod (its open `pod_holders` row).
    pub(crate) holder: String,
    /// USD per hour: the create answer's price, else the catalog price the intent asked at.
    pub(crate) price_per_hr: f64,
    /// Unix seconds the create was sent: the pod bills from here.
    pub(crate) created_at: i64,
    /// Unix seconds the pod was first known: the create's answer, or the list that adopted it, which is at
    /// least two minutes after `created_at`.
    pub(crate) known_at: i64,
    /// `None` while the pod is live.
    pub(crate) deleted_at: Option<i64>,
    /// Unix seconds the pod may live to, stored explicitly in `ledger.expires_at`: the create sets it from its
    /// plan's maximum pod age, and a claim that gives the pod more time raises it ([`Db::spend_claim_pod`]).
    pub(crate) expires_at: i64,
}

/// One span a run held a rented pod for. The creator's span opens at `created_at` (`create_intents.sent_at`);
/// each admitted claim closes the open span at the claim time and opens the claimant's. An open span
/// (`held_until` `None`) runs until `deleted_at`, or `now` while the pod is live.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct PodHold {
    pub(crate) pod_id: String,
    pub(crate) run_id: String,
    pub(crate) price_per_hr: f64,
    pub(crate) held_from: i64,
    pub(crate) held_until: Option<i64>,
    pub(crate) deleted_at: Option<i64>,
    pub(crate) expires_at: i64,
}

impl Db {
    /// Every halt in force, the strictest first: by what it does to running pods, then the older.
    pub(crate) fn spend_halts(&self) -> Result<Vec<Halt>> {
        let mut statement = self.conn.prepare(
            "SELECT kind, reason, set_at FROM halts WHERE cleared_at IS NULL ORDER BY id",
        )?;
        let mut halts = statement
            .query_map([], |row| {
                Ok(Halt {
                    kind: HaltKind::from_stored(&row.get::<_, String>(0)?),
                    reason: row.get(1)?,
                    at: row.get(2)?,
                })
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        halts.sort_by_key(|halt| std::cmp::Reverse(halt.kind.pod_stop()));
        Ok(halts)
    }

    /// The strictest halt in force, if any: while there is one, nothing is created.
    pub(crate) fn spend_halt(&self) -> Result<Option<Halt>> {
        Ok(self.spend_halts()?.into_iter().next())
    }

    /// Every halt ever latched, oldest first.
    pub(crate) fn halt_history(&self) -> Result<Vec<HaltRecord>> {
        let mut statement = self
            .conn
            .prepare("SELECT id, kind, reason, set_at, cleared_at FROM halts ORDER BY id")?;
        let rows = statement.query_map([], |row| {
            Ok(HaltRecord {
                id: row.get(0)?,
                halt: Halt {
                    kind: HaltKind::from_stored(&row.get::<_, String>(1)?),
                    reason: row.get(2)?,
                    at: row.get(3)?,
                },
                cleared_at: row.get(4)?,
            })
        })?;
        Ok(rows.collect::<std::result::Result<_, _>>()?)
    }

    /// Latch a halt of `kind`. One halt of each kind is in force until a human clears them all: a kind already in
    /// force is neither added again nor re-dated, and no kind hides another.
    pub(crate) fn latch_halt(&self, kind: HaltKind, reason: &str, at: i64) -> Result<()> {
        self.conn.execute(
            "INSERT INTO halts (kind, reason, set_at)
             SELECT ?1, ?2, ?3 WHERE NOT EXISTS (SELECT 1 FROM halts WHERE cleared_at IS NULL AND kind = ?1)",
            params![kind.as_str(), reason, at],
        )?;
        Ok(())
    }

    /// Latch the `teardown` halt of `pod_id`, which could not be deleted. One is in force per pod, so every stuck pod
    /// is on record, once, with its first failure: the reason starts by naming the pod, and a reason that starts the
    /// same way is the same pod's.
    pub(crate) fn latch_teardown_halt(&self, pod_id: &str, detail: &str, at: i64) -> Result<()> {
        let subject = format!("pod {pod_id} could not be deleted: ");
        self.conn.execute(
            "INSERT INTO halts (kind, reason, set_at)
             SELECT ?1, ?2, ?3 WHERE NOT EXISTS (
                 SELECT 1 FROM halts WHERE cleared_at IS NULL AND kind = ?1 AND instr(reason, ?4) = 1)",
            params![
                HaltKind::Teardown.as_str(),
                format!("{subject}{detail}"),
                at,
                subject
            ],
        )?;
        Ok(())
    }

    /// Lift every latched halt. Called only by `halt --clear`, which a human types.
    pub(crate) fn clear_halt(&self, at: i64) -> Result<bool> {
        Ok(self.conn.execute(
            "UPDATE halts SET cleared_at = ?1 WHERE cleared_at IS NULL",
            params![at],
        )? > 0)
    }

    /// Whether the ledger already has `pod_id` as gone.
    pub(crate) fn spend_pod_is_gone(&self, pod_id: &str) -> Result<bool> {
        Ok(self.conn.query_row(
            "SELECT EXISTS (SELECT 1 FROM ledger WHERE pod_id = ?1 AND deleted_at IS NOT NULL)",
            params![pod_id],
            |row| row.get(0),
        )?)
    }

    /// Runpod confirmed the pod is gone, or a successful list no longer shows it: it stops accruing.
    pub(crate) fn spend_pod_deleted(&self, pod_id: &str, at: i64) -> Result<()> {
        self.conn.execute(
            "UPDATE ledger SET deleted_at = ?2 WHERE pod_id = ?1 AND deleted_at IS NULL",
            params![pod_id, at],
        )?;
        Ok(())
    }

    /// Create calls of `plan_id` that may have rented a pod: every one Runpod did not definitely refuse. One
    /// that resolved `absent` counts too, so a run of unanswered creates still trips the breaker.
    pub(crate) fn spend_creates_of_plan(&self, plan_id: &str) -> Result<u32> {
        Ok(self.conn.query_row(
            "SELECT COUNT(*) FROM create_intents WHERE plan_id = ?1 AND state <> 'refused'",
            params![plan_id],
            |row| row.get(0),
        )?)
    }

    /// The same count over every plan, since `since` (unix seconds).
    pub(crate) fn spend_creates_since(&self, since: i64) -> Result<u32> {
        Ok(self.conn.query_row(
            "SELECT COUNT(*) FROM create_intents WHERE sent_at >= ?1 AND state <> 'refused'",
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

    /// Every holder span active after `since` (unix seconds; `None` returns every span), oldest first; `run_id`
    /// narrows it to one holder.
    pub(crate) fn spend_holds(
        &self,
        run_id: Option<&str>,
        since: Option<i64>,
    ) -> Result<Vec<PodHold>> {
        let mut statement = self.conn.prepare(
            "SELECT h.pod_id, h.run_id, l.price_per_hr, h.held_from, h.held_until, l.deleted_at, l.expires_at
             FROM pod_holders h
             JOIN ledger l ON l.pod_id = h.pod_id
             WHERE (?2 IS NULL OR ((h.held_until IS NULL OR h.held_until > ?2)
                                   AND (l.deleted_at IS NULL OR l.deleted_at > ?2)))
               AND (?1 IS NULL OR h.run_id = ?1)
             ORDER BY h.held_from, h.id",
        )?;
        let rows = statement.query_map(params![run_id, since], |row| {
            Ok(PodHold {
                pod_id: row.get(0)?,
                run_id: row.get(1)?,
                price_per_hr: row.get(2)?,
                held_from: row.get(3)?,
                held_until: row.get(4)?,
                deleted_at: row.get(5)?,
                expires_at: row.get(6)?,
            })
        })?;
        Ok(rows.collect::<std::result::Result<_, _>>()?)
    }

    /// Record an admitted claim of `pod_id` by `run_id` at `at` (unix seconds) with wanted limit `until`: raise
    /// the pod's stored limit when `until` is later, close the previous open holder span at `at`, and open
    /// `run_id`'s span there. Only the spend guard calls this, inside the claim's transaction.
    pub(crate) fn spend_claim_pod(
        &self,
        pod_id: &str,
        run_id: &str,
        at: i64,
        until: i64,
    ) -> Result<()> {
        self.conn.execute(
            "UPDATE ledger SET expires_at = MAX(expires_at, ?2) WHERE pod_id = ?1",
            params![pod_id, until],
        )?;
        let prev_from: i64 = self.conn.query_row(
            "SELECT held_from FROM pod_holders WHERE pod_id = ?1 AND held_until IS NULL",
            params![pod_id],
            |row| row.get(0),
        )?;
        let start = at.max(prev_from);
        self.conn.execute(
            "UPDATE pod_holders SET held_until = ?2 WHERE pod_id = ?1 AND held_until IS NULL",
            params![pod_id, start],
        )?;
        self.conn.execute(
            "INSERT INTO pod_holders (pod_id, run_id, held_from) VALUES (?1, ?2, ?3)",
            params![pod_id, run_id, start],
        )?;
        Ok(())
    }

    /// Ledger pods not yet confirmed gone, any holder, oldest first.
    pub(crate) fn spend_live_pods(&self) -> Result<Vec<LedgerPod>> {
        let mut statement = self.conn.prepare(
            "SELECT l.pod_id, h.run_id, l.price_per_hr, i.sent_at, l.deleted_at, i.resolved_at, l.expires_at
             FROM ledger l
             JOIN create_intents i ON i.id = l.intent
             JOIN pod_holders h ON h.pod_id = l.pod_id AND h.held_until IS NULL
             WHERE l.deleted_at IS NULL
             ORDER BY i.sent_at, i.id",
        )?;
        let rows = statement.query_map([], |row| {
            Ok(LedgerPod {
                pod_id: row.get(0)?,
                holder: row.get(1)?,
                price_per_hr: row.get(2)?,
                created_at: row.get(3)?,
                deleted_at: row.get(4)?,
                known_at: row.get(5)?,
                expires_at: row.get(6)?,
            })
        })?;
        Ok(rows.collect::<std::result::Result<_, _>>()?)
    }

    /// The live ledger pod `pod_id`, if the ledger holds one.
    pub(crate) fn spend_live_pod(&self, pod_id: &str) -> Result<Option<LedgerPod>> {
        Ok(self
            .spend_live_pods()?
            .into_iter()
            .find(|pod| pod.pod_id == pod_id))
    }
}
