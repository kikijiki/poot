//! The spend ledger and the halt latch (the durable half of the `SpendGuard`).
//!
//! `ledger` holds one row per pod a create is known to have rented, with its explicit limit (`expires_at`),
//! `pod_holders` records each run that held the pod and over which span, `budgets` records one row per
//! invocation of a spending command, `plan_limits` records each plan's maximum burn rate, and
//! `denied_candidates` records `(gpu, cloud)` pairs skipped after HTTP 403; a create whose outcome is not
//! known is an open row of `create_intents` (the `intents` module). `halts` keeps every halt ever latched: a
//! row with no `cleared_at` is in force, every create is refused while one is, and only a human clears one by
//! id with a reason.

use super::{Db, OptionalExtension, Result, params};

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
    /// A plan's own live spend rate rose above its `max_burn`, or `spendRate.current` rose above the plan's
    /// effective burn limit (`max_burn(self) + sum_{P != self} min(db_live_rate(P), max_burn(P))`).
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
    /// A pod due for an automatic delete could not be deleted. That pod is retried by every pass; no other pod is
    /// touched for it.
    Teardown,
    /// A second scheduler found an existing leader row whose owner liveness is `Unknown` with a stale heartbeat
    /// (design 4.4, SC-016): never taken over; creates and extensions stay refused while existing pods are left
    /// to their deadlines and the watchdog until a human clears the halt.
    LeaderUnknown,
}

impl HaltKind {
    const ALL: [HaltKind; 11] = [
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
        HaltKind::LeaderUnknown,
    ];

    pub(crate) fn pod_stop(self) -> PodStop {
        match self {
            HaltKind::Drain | HaltKind::Teardown | HaltKind::LeaderUnknown => PodStop::Never,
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
            HaltKind::LeaderUnknown => "leader-unknown",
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
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Halt {
    pub(crate) kind: HaltKind,
    /// Stuck pod id for [`HaltKind::Teardown`]; `None` for every other kind.
    pub(crate) pod_id: Option<String>,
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
    /// Why a human cleared it; `None` while it is latched.
    pub(crate) clear_reason: Option<String>,
}

/// Outcome of clearing one halt row by id (`halt --clear <id> --reason <text>`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum ClearHaltOutcome {
    /// Row `id` was latched and is now cleared.
    Cleared(HaltKind),
    /// Row `id` exists and was already cleared earlier.
    AlreadyCleared {
        cleared_at: i64,
        clear_reason: String,
    },
    /// No row in `halts` has `id`.
    NotFound,
}

/// One row of `budgets`: the budget and burn ceiling passed to one invocation of a spending command.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct BudgetRow {
    pub(crate) id: i64,
    pub(crate) plan_id: String,
    pub(crate) budget_usd: f64,
    pub(crate) max_burn: f64,
    pub(crate) created_at: i64,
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
    /// plan's maximum pod age, and an admitted lease or extension that gives the pod more time raises it
    /// ([`Db::spend_lease_pod`], [`Db::spend_update_pod_deadline`]).
    pub(crate) expires_at: i64,
}

impl LedgerPod {
    /// What this live pod may still bill before its own limit.
    pub(crate) fn remaining_commitment(&self, now: i64) -> f64 {
        self.price_per_hr * (self.expires_at - now).max(0) as f64 / 3600.0
    }
}

/// Container-disk price the ledger models: RunPod bills a pod's container disk while it exists, at this
/// USD per GB per hour, over and above the compute rate the create reports (design 5.5; measured in the
/// 1679 canary receipt: 50 GB over 35 m 38 s was $0.0041 of the balance delta, i.e. $0.0001375/GB/h, and
/// the simulator models the same number independently).
pub(crate) const DISK_USD_PER_GB_HR: f64 = 0.00014;

/// What one pod's guard ledger and the simulator's independent ledger may differ by (SC-018, design 9.4): the
/// two are computed from different sources on purpose, so they are matched to one cent per pod - a tolerance
/// the container-disk term alone clears over a realistic pod life (see `db::tests::spend`). The scenario
/// harness applies this per owned pod.
pub(crate) const LEDGER_MATCH_TOLERANCE_USD: f64 = 0.01;

/// One span a run held a rented pod for. The creator's span opens at `created_at` (`create_intents.sent_at`);
/// each admitted lease closes the open span at the handover time and opens the leaseholder's. An open span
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
    /// The pod's container disk, in GB: RunPod bills it while the pod exists, over and above the compute
    /// rate the create reported (design 5.5).
    pub(crate) disk_gb: u32,
}

impl PodHold {
    /// Unix second this holder span stops accruing at, evaluated at `now`.
    pub(crate) fn end_at(&self, now: i64) -> i64 {
        match (self.held_until, self.deleted_at) {
            (Some(until), Some(deleted)) => until.min(deleted),
            (Some(until), None) => until,
            (None, Some(deleted)) => deleted,
            (None, None) => now,
        }
    }

    /// What this holder span has billed in `[since, now]`: the pod's compute rate plus its container disk,
    /// over the span (design 5.5).
    pub(crate) fn accrued_since(&self, since: i64, now: i64) -> f64 {
        let from = self.held_from.max(since);
        (self.price_per_hr + f64::from(self.disk_gb) * DISK_USD_PER_GB_HR)
            * (self.end_at(now) - from).max(0) as f64
            / 3600.0
    }

    /// What this holder span has billed over its whole span up to `now`, at the pod's price.
    pub(crate) fn accrued(&self, now: i64) -> f64 {
        self.accrued_since(self.held_from, now)
    }

    /// What an open holder span on a live pod may still bill before the pod's limit.
    pub(crate) fn remaining_commitment(&self, now: i64) -> f64 {
        self.price_per_hr * (self.expires_at - now).max(0) as f64 / 3600.0
    }
}

/// One plan's live hourly rate in the database (live `ledger` pods whose current open `pod_holders` row is
/// `plan_id`, plus open `create_intents` of `plan_id`) and its recorded `plan_limits.max_burn` (`0.0` when
/// `plan_limits` has no entry for `plan_id`, so unknown holders receive zero credit).
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct PlanBurn {
    pub(crate) plan_id: String,
    pub(crate) live_rate: f64,
    pub(crate) max_burn: f64,
}

impl Db {
    /// Every halt in force, the strictest first: by what it does to running pods, then the older.
    pub(crate) fn spend_halts(&self) -> Result<Vec<Halt>> {
        let mut statement = self.conn.prepare(
            "SELECT kind, pod_id, reason, set_at FROM halts WHERE cleared_at IS NULL ORDER BY id",
        )?;
        let mut halts = statement
            .query_map([], |row| {
                Ok(Halt {
                    kind: HaltKind::from_stored(&row.get::<_, String>(0)?),
                    pod_id: row.get(1)?,
                    reason: row.get(2)?,
                    at: row.get(3)?,
                })
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        halts.sort_by_key(|halt| std::cmp::Reverse(halt.kind.pod_stop()));
        Ok(halts)
    }

    /// Every halt ever latched, oldest first.
    pub(crate) fn halt_history(&self) -> Result<Vec<HaltRecord>> {
        let mut statement = self.conn.prepare(
            "SELECT id, kind, pod_id, reason, set_at, cleared_at, clear_reason FROM halts ORDER BY id",
        )?;
        let rows = statement.query_map([], |row| {
            Ok(HaltRecord {
                id: row.get(0)?,
                halt: Halt {
                    kind: HaltKind::from_stored(&row.get::<_, String>(1)?),
                    pod_id: row.get(2)?,
                    reason: row.get(3)?,
                    at: row.get(4)?,
                },
                cleared_at: row.get(5)?,
                clear_reason: row.get(6)?,
            })
        })?;
        Ok(rows.collect::<std::result::Result<_, _>>()?)
    }

    /// Read one halt row by `id`, whether latched or cleared.
    pub(crate) fn halt_by_id(&self, id: i64) -> Result<Option<HaltRecord>> {
        Ok(self
            .conn
            .query_row(
                "SELECT id, kind, pod_id, reason, set_at, cleared_at, clear_reason FROM halts WHERE id = ?1",
                params![id],
                |row| {
                    Ok(HaltRecord {
                        id: row.get(0)?,
                        halt: Halt {
                            kind: HaltKind::from_stored(&row.get::<_, String>(1)?),
                            pod_id: row.get(2)?,
                            reason: row.get(3)?,
                            at: row.get(4)?,
                        },
                        cleared_at: row.get(5)?,
                        clear_reason: row.get(6)?,
                    })
                },
            )
            .optional()?)
    }

    /// Latch a halt of `kind`. One halt of each kind is in force until a human clears it: a kind already in
    /// force is neither added again nor re-dated, and no kind hides another.
    pub(crate) fn latch_halt(&self, kind: HaltKind, reason: &str, at: i64) -> Result<()> {
        self.conn.execute(
            "INSERT INTO halts (kind, reason, set_at)
             SELECT ?1, ?2, ?3 WHERE NOT EXISTS (SELECT 1 FROM halts WHERE cleared_at IS NULL AND kind = ?1)",
            params![kind.as_str(), reason, at],
        )?;
        Ok(())
    }

    /// Latch the `teardown` halt of `pod_id`, which could not be deleted. One is in force per `pod_id` column, so
    /// every stuck pod is on record, once, with its first failure.
    pub(crate) fn latch_teardown_halt(&self, pod_id: &str, detail: &str, at: i64) -> Result<()> {
        let reason = format!("pod {pod_id} could not be deleted: {detail}");
        self.conn.execute(
            "INSERT INTO halts (kind, pod_id, reason, set_at)
             SELECT ?1, ?2, ?3, ?4 WHERE NOT EXISTS (
                 SELECT 1 FROM halts WHERE cleared_at IS NULL AND kind = ?1 AND pod_id = ?2)",
            params![HaltKind::Teardown.as_str(), pod_id, reason, at],
        )?;
        Ok(())
    }

    /// Lift one latched halt row `id` with `reason` at `at` (unix seconds). Other latched halts stay in force.
    /// Called only by `halt --clear <id> --reason <text>`, which a human types.
    pub(crate) fn clear_halt_by_id(
        &self,
        id: i64,
        reason: &str,
        at: i64,
    ) -> Result<ClearHaltOutcome> {
        let Some(record) = self.halt_by_id(id)? else {
            return Ok(ClearHaltOutcome::NotFound);
        };
        if let Some(cleared_at) = record.cleared_at {
            return Ok(ClearHaltOutcome::AlreadyCleared {
                cleared_at,
                clear_reason: record.clear_reason.unwrap_or_default(),
            });
        }
        self.conn.execute(
            "UPDATE halts SET cleared_at = ?2, clear_reason = ?3 WHERE id = ?1 AND cleared_at IS NULL",
            params![id, at, reason],
        )?;
        Ok(ClearHaltOutcome::Cleared(record.halt.kind))
    }

    /// Record one invocation's budget (`budget_usd`) and burn ceiling (`max_burn`, USD per hour) for `plan_id` at
    /// `created_at` (unix seconds).
    pub(crate) fn insert_budget(
        &self,
        plan_id: &str,
        budget_usd: f64,
        max_burn: f64,
        created_at: i64,
        baseline: Option<(&crate::runpod::BillingBalance, i64)>,
    ) -> Result<i64> {
        let (amount, mode, at) = match baseline {
            Some((balance, at)) => (
                Some(balance.amount),
                Some(match balance.mode {
                    crate::runpod::BillingMode::Prepaid => "PREPAID",
                    crate::runpod::BillingMode::Postpaid => "POSTPAID",
                }),
                Some(at),
            ),
            None => (None, None, None),
        };
        self.conn.execute(
            "INSERT INTO budgets (plan_id, budget_usd, max_burn, created_at, baseline_balance, baseline_mode,
                                  baseline_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
            params![plan_id, budget_usd, max_burn, created_at, amount, mode, at],
        )?;
        Ok(self.conn.last_insert_rowid())
    }

    /// The balance `plan_id`'s first create was made against and the instant it was read, when one was recorded:
    /// the baseline [`crate::runpod::SpendGuard::settle`] diffs the balance against (design 5.5).
    pub(crate) fn plan_baseline(
        &self,
        plan_id: &str,
    ) -> Result<Option<(crate::runpod::BillingBalance, i64)>> {
        use crate::runpod::{BillingBalance, BillingMode};
        let row: Option<(Option<f64>, Option<String>, Option<i64>)> = self
            .conn
            .query_row(
                "SELECT baseline_balance, baseline_mode, baseline_at FROM budgets
                 WHERE plan_id = ?1 AND baseline_balance IS NOT NULL ORDER BY id ASC LIMIT 1",
                params![plan_id],
                |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
            )
            .optional()?;
        Ok(row.and_then(|(amount, mode, at)| {
            let amount = amount?;
            let at = at?;
            let mode = match mode?.as_str() {
                "POSTPAID" => BillingMode::Postpaid,
                "PREPAID" => BillingMode::Prepaid,
                _ => return None,
            };
            Some((BillingBalance { amount, mode }, at))
        }))
    }

    /// `state_meta` key prefix under which a plan's concluded drain settlement (design 5.5) is recorded. A plan
    /// that carries this key is never settled a second time, by the client's `run` or by the scheduler.
    const SPEND_SETTLEMENT_KEY: &str = "spend-settlement:";

    fn spend_settlement_key(plan_id: &str) -> String {
        format!("{}{plan_id}", Self::SPEND_SETTLEMENT_KEY)
    }

    /// Whether `plan_id`'s drain settlement (design 5.5) has been concluded.
    pub(crate) fn spend_settlement_concluded(&self, plan_id: &str) -> Result<bool> {
        Ok(self
            .conn
            .query_row(
                "SELECT 1 FROM state_meta WHERE key = ?1",
                params![Self::spend_settlement_key(plan_id)],
                |_| Ok(()),
            )
            .optional()?
            .is_some())
    }

    /// Record that `plan_id`'s drain settlement is concluded at `at` (design 5.5). The first conclusion wins:
    /// the client's `run` and the scheduler may both reach it, and the loser changes nothing.
    pub(crate) fn conclude_spend_settlement(&self, plan_id: &str, at: i64) -> Result<()> {
        self.conn.execute(
            "INSERT OR IGNORE INTO state_meta (key, value) VALUES (?1, ?2)",
            params![Self::spend_settlement_key(plan_id), at.to_string()],
        )?;
        Ok(())
    }

    /// The plans the scheduler reconciles (design 5.5): every job has ended, the plan holds no live pod and no
    /// open create, it recorded a balance baseline, and its settlement has not been concluded. Taking a
    /// concluded plan out here is what keeps the scheduler from settling a plan `run` already settled.
    pub(crate) fn drained_plans(&self) -> Result<Vec<String>> {
        let mut statement = self.conn.prepare(
            "SELECT j.plan_id FROM jobs j
             GROUP BY j.plan_id
             HAVING COUNT(*) = SUM(CASE WHEN j.state IN ('done', 'failed', 'cancelled') THEN 1 ELSE 0 END)
                AND EXISTS (SELECT 1 FROM budgets b
                            WHERE b.plan_id = j.plan_id AND b.baseline_balance IS NOT NULL)
                AND NOT EXISTS (SELECT 1 FROM state_meta m WHERE m.key = ?1 || j.plan_id)
                AND NOT EXISTS (SELECT 1 FROM pod_holders h JOIN ledger l ON l.pod_id = h.pod_id
                                WHERE h.run_id = j.plan_id AND h.held_until IS NULL
                                  AND l.deleted_at IS NULL)
                AND NOT EXISTS (SELECT 1 FROM create_intents i
                                WHERE i.plan_id = j.plan_id AND i.state = 'open')
             ORDER BY MIN(j.created_at), j.plan_id",
        )?;
        let rows = statement.query_map(params![Self::SPEND_SETTLEMENT_KEY], |row| row.get(0))?;
        Ok(rows.collect::<std::result::Result<_, _>>()?)
    }

    /// The newest `budgets` row of `plan_id`, if any.
    pub(crate) fn latest_budget(&self, plan_id: &str) -> Result<Option<BudgetRow>> {
        Ok(self
            .conn
            .query_row(
                "SELECT id, plan_id, budget_usd, max_burn, created_at FROM budgets
                 WHERE plan_id = ?1 ORDER BY id DESC LIMIT 1",
                params![plan_id],
                |row| {
                    Ok(BudgetRow {
                        id: row.get(0)?,
                        plan_id: row.get(1)?,
                        budget_usd: row.get(2)?,
                        max_burn: row.get(3)?,
                        created_at: row.get(4)?,
                    })
                },
            )
            .optional()?)
    }

    /// Record that candidate `(gpu, cloud)` was denied with 403 until `until` (unix seconds).
    pub(crate) fn record_candidate_denied(
        &self,
        gpu: &str,
        cloud: &str,
        until: i64,
        reason: &str,
    ) -> Result<()> {
        self.conn.execute(
            "INSERT INTO denied_candidates (gpu, cloud, until, reason) VALUES (?1, ?2, ?3, ?4)
             ON CONFLICT(gpu, cloud) DO UPDATE SET until = excluded.until, reason = excluded.reason",
            params![gpu, cloud, until, reason],
        )?;
        Ok(())
    }

    /// Active `(until, reason)` 403 denial for `(gpu, cloud)` at `now`, if `now < until`.
    pub(crate) fn candidate_denial(
        &self,
        gpu: &str,
        cloud: &str,
        now: i64,
    ) -> Result<Option<(i64, String)>> {
        Ok(self
            .conn
            .query_row(
                "SELECT until, reason FROM denied_candidates WHERE gpu = ?1 AND cloud = ?2 AND until > ?3",
                params![gpu, cloud, now],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )
            .optional()?)
    }

    /// Whether the ledger already has `pod_id` as gone.
    pub(crate) fn spend_pod_is_gone(&self, pod_id: &str) -> Result<bool> {
        Ok(self.conn.query_row(
            "SELECT EXISTS (SELECT 1 FROM ledger WHERE pod_id = ?1 AND deleted_at IS NOT NULL)",
            params![pod_id],
            |row| row.get(0),
        )?)
    }

    /// A successful pod list past the grace no longer shows `pod_id`: it stops accruing in the ledger, while
    /// `delete_confirmed` stays `0` until a `DELETE /v2/pods/{id}` succeeds.
    pub(crate) fn spend_pod_deleted(&self, pod_id: &str, at: i64) -> Result<()> {
        self.conn.execute(
            "UPDATE ledger SET deleted_at = ?2 WHERE pod_id = ?1 AND deleted_at IS NULL",
            params![pod_id, at],
        )?;
        Ok(())
    }

    /// Runpod accepted `DELETE /v2/pods/{pod_id}` (2xx or 404): mark `delete_confirmed = 1` and end accrual if it
    /// had not ended already.
    pub(crate) fn spend_confirm_pod_deleted(&self, pod_id: &str, at: i64) -> Result<()> {
        self.conn.execute(
            "UPDATE ledger SET deleted_at = COALESCE(deleted_at, ?2), delete_confirmed = 1 WHERE pod_id = ?1",
            params![pod_id, at],
        )?;
        Ok(())
    }

    /// Every pod id this database's ledger created for which no `DELETE /v2/pods/{id}` has yet been confirmed,
    /// oldest first, including pods a list omission already marked gone (`deleted_at IS NOT NULL`).
    pub(crate) fn spend_unconfirmed_pods(&self) -> Result<Vec<String>> {
        let mut statement = self.conn.prepare(
            "SELECT l.pod_id
             FROM ledger l
             JOIN create_intents i ON i.id = l.intent
             WHERE l.delete_confirmed = 0
             ORDER BY i.sent_at, i.id",
        )?;
        let rows = statement.query_map([], |row| row.get(0))?;
        Ok(rows.collect::<std::result::Result<_, _>>()?)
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
        self.spend_atomically_with(f)
    }

    pub(crate) fn spend_atomically_with<T, E: From<super::DbError>>(
        &self,
        f: impl FnOnce() -> std::result::Result<T, E>,
    ) -> std::result::Result<T, E> {
        let tx = rusqlite::Transaction::new_unchecked(
            &self.conn,
            rusqlite::TransactionBehavior::Immediate,
        )
        .map_err(super::DbError::from)?;
        let value = f()?;
        tx.commit().map_err(super::DbError::from)?;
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
            "SELECT h.pod_id, h.run_id, l.price_per_hr, h.held_from, h.held_until, l.deleted_at, l.expires_at,
                    COALESCE(c.container_disk_gb, 0)
             FROM pod_holders h
             JOIN ledger l ON l.pod_id = h.pod_id
             LEFT JOIN pods p ON p.id = h.pod_id
             LEFT JOIN gpu_classes c ON c.id = p.class_id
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
                disk_gb: row.get(7)?,
            })
        })?;
        Ok(rows.collect::<std::result::Result<_, _>>()?)
    }

    /// Update a pool pod's stored `ledger.expires_at` to match its per-state deadline (for example when entering
    /// `IDLE`, shortening liability to `now + idle_ttl + 5 min`, or extending on an admitted lease/extension).
    pub(crate) fn spend_update_pod_deadline(&self, pod_id: &str, deadline_at: i64) -> Result<()> {
        self.conn.execute(
            "UPDATE ledger SET expires_at = ?2 WHERE pod_id = ?1 AND deleted_at IS NULL",
            params![pod_id, deadline_at],
        )?;
        Ok(())
    }

    /// Record an admitted pool lease on `pod_id` for `plan_id` at `at` with per-state deadline `deadline_at`:
    /// sets `ledger.expires_at = deadline_at`, closes the previous open holder span at `at`, and opens `plan_id`'s
    /// holder span. Only `SpendGuard` calls this inside its `IMMEDIATE` transaction.
    pub(crate) fn spend_lease_pod(
        &self,
        pod_id: &str,
        plan_id: &str,
        at: i64,
        deadline_at: i64,
    ) -> Result<()> {
        self.conn.execute(
            "UPDATE ledger SET expires_at = ?2 WHERE pod_id = ?1 AND deleted_at IS NULL",
            params![pod_id, deadline_at],
        )?;
        let prev: Option<(String, i64)> = self
            .conn
            .query_row(
                "SELECT run_id, held_from FROM pod_holders WHERE pod_id = ?1 AND held_until IS NULL",
                params![pod_id],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )
            .optional()?;
        match prev {
            Some((ref prev_plan, _)) if prev_plan == plan_id => {}
            Some((_, prev_from)) => {
                let start = at.max(prev_from);
                self.conn.execute(
                    "UPDATE pod_holders SET held_until = ?2 WHERE pod_id = ?1 AND held_until IS NULL",
                    params![pod_id, start],
                )?;
                self.conn.execute(
                    "INSERT INTO pod_holders (pod_id, run_id, held_from) VALUES (?1, ?2, ?3)",
                    params![pod_id, plan_id, start],
                )?;
            }
            None => {
                self.conn.execute(
                    "INSERT INTO pod_holders (pod_id, run_id, held_from) VALUES (?1, ?2, ?3)",
                    params![pod_id, plan_id, at],
                )?;
            }
        }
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

    /// Ledger pods whose `DELETE` has not been confirmed (`delete_confirmed = 0`), oldest first. Used by
    /// `watchdog` so even a pod transiently omitted from an earlier list (`deleted_at IS NOT NULL`) keeps its
    /// recorded `created_at` and `expires_at` if RunPod still lists it.
    pub(crate) fn watchdog_ledger_pods(&self) -> Result<Vec<LedgerPod>> {
        let mut statement = self.conn.prepare(
            "SELECT l.pod_id, COALESCE(h.run_id, i.plan_id), l.price_per_hr, i.sent_at, l.deleted_at, i.resolved_at, l.expires_at
             FROM ledger l
             JOIN create_intents i ON i.id = l.intent
             LEFT JOIN pod_holders h ON h.pod_id = l.pod_id AND h.held_until IS NULL
             WHERE l.delete_confirmed = 0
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

    /// Record or update `plan_id`'s burn limit (`max_burn`, USD per hour) at `updated_at` (unix seconds).
    pub(crate) fn upsert_plan_limit(
        &self,
        plan_id: &str,
        max_burn: f64,
        updated_at: i64,
    ) -> Result<()> {
        self.conn.execute(
            "INSERT INTO plan_limits (plan_id, max_burn, updated_at) VALUES (?1, ?2, ?3)
             ON CONFLICT(plan_id) DO UPDATE SET max_burn = excluded.max_burn, updated_at = excluded.updated_at",
            params![plan_id, max_burn, updated_at],
        )?;
        Ok(())
    }

    /// Every plan with at least one live pod in `ledger` (`deleted_at IS NULL`, attributed to its current open
    /// `pod_holders` holder) or open `create_intents` row, paired with its summed live rate and recorded
    /// `plan_limits.max_burn` (`0.0` when unrecorded). Read in one `SELECT` so a concurrent `intent_created` or
    /// `spend_lease_pod` commit is observed atomically before or after, never halfway.
    pub(crate) fn spend_plan_burns(&self) -> Result<Vec<PlanBurn>> {
        let mut statement = self.conn.prepare(
            "SELECT active.plan_id,
                    SUM(active.rate) AS live_rate,
                    COALESCE(p.max_burn, 0.0) AS max_burn
             FROM (
                 SELECT COALESCE(h.run_id, i.plan_id) AS plan_id, l.price_per_hr AS rate
                 FROM ledger l
                 JOIN create_intents i ON i.id = l.intent
                 LEFT JOIN pod_holders h ON h.pod_id = l.pod_id AND h.held_until IS NULL
                 WHERE l.deleted_at IS NULL
                 UNION ALL
                 SELECT plan_id, rate
                 FROM create_intents
                 WHERE state = 'open'
             ) active
             LEFT JOIN plan_limits p ON p.plan_id = active.plan_id
             GROUP BY active.plan_id
             ORDER BY active.plan_id",
        )?;
        let rows = statement.query_map([], |row| {
            Ok(PlanBurn {
                plan_id: row.get(0)?,
                live_rate: row.get(1)?,
                max_burn: row.get(2)?,
            })
        })?;
        Ok(rows.collect::<std::result::Result<_, _>>()?)
    }

    /// What the guard's ledger says was spent in `[since, now]` across active holder spans and open create intents
    /// (each capped at its own limit). Shared by [`crate::runpod::SpendGuard::settle`] and the dashboard's
    /// `/api/overview`.
    pub(crate) fn ledger_spend_since(&self, since: i64, now: i64) -> Result<f64> {
        Ok(self
            .spend_holds(None, Some(since))?
            .iter()
            .map(|hold| hold.accrued_since(since, now))
            .chain(
                self.open_intents()?
                    .iter()
                    .filter(|intent| intent.expires_at > since)
                    .map(|intent| intent.accrued_since(since, now)),
            )
            .fold(0.0, |total, cost| total + cost))
    }

    /// Current hourly burn rate (USD per hour) and count of billing pods/intents in the guard's ledger.
    pub(crate) fn ledger_burn_and_pods(&self) -> Result<(f64, usize)> {
        let live = self.spend_live_pods()?;
        let open = self.open_intents()?;
        let burn = live
            .iter()
            .map(|pod| pod.price_per_hr)
            .chain(open.iter().map(|intent| intent.rate))
            .fold(0.0, |total, rate| total + rate);
        Ok((burn, live.len() + open.len()))
    }

    /// Total USD accrued by `plan_id` in the guard's ledger up to `now` (`None` when `plan_id` has neither holder
    /// spans nor open intents).
    pub(crate) fn plan_ledger_spend(&self, plan_id: &str, now: i64) -> Result<Option<f64>> {
        let holds = self.spend_holds(Some(plan_id), None)?;
        let open: Vec<_> = self
            .open_intents()?
            .into_iter()
            .filter(|intent| intent.plan_id == plan_id)
            .collect();
        if holds.is_empty() && open.is_empty() {
            return Ok(None);
        }
        let total = holds
            .iter()
            .map(|hold| hold.accrued(now))
            .chain(
                open.iter()
                    .map(|intent| intent.accrued_since(intent.sent_at, now)),
            )
            .fold(0.0, |sum, cost| sum + cost);
        Ok(Some(total))
    }

    /// `(uptime_secs, accrued_usd)` of `pod_id` in the guard's ledger at `now` (`None` when `pod_id` is not in
    /// `ledger`).
    pub(crate) fn pod_ledger_meter(&self, pod_id: &str, now: i64) -> Result<Option<(i64, f64)>> {
        let row: Option<(f64, i64, Option<i64>)> = self
            .conn
            .query_row(
                "SELECT l.price_per_hr, i.sent_at, l.deleted_at
                 FROM ledger l
                 JOIN create_intents i ON i.id = l.intent
                 WHERE l.pod_id = ?1",
                params![pod_id],
                |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
            )
            .optional()?;
        Ok(row.map(|(price_per_hr, sent_at, deleted_at)| {
            let end = deleted_at.unwrap_or(now);
            let uptime_secs = (end - sent_at).max(0);
            (uptime_secs, price_per_hr * uptime_secs as f64 / 3600.0)
        }))
    }
}
