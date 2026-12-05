//! The `SpendGuard`: the one way to create a pod, or to give one more time to live.
//!
//! The raw `POST /v2/pods` is private to the `runpod` module tree, so every create goes through [`SpendGuard`].
//! Before a create the guard refuses when
//!
//! - a halt is latched (the durable latch in the state database, set by `poot-orchestrator halt`, by a refusal
//!   that every create would get (401, 402, 413, 422), by a pod without a price, by a breaker or by a burn above
//!   the plan's maximum), or
//! - an earlier create of the plan's GPU class has no known outcome, or
//! - the catalog does not price the GPU (a pod without a price cannot be budgeted), or
//! - a breaker (creates per plan, creates per hour) is spent, or
//! - the per-plan budget cannot cover the pod's worst case (its price over the plan's maximum pod age), or
//! - the balance cannot be read, or `balance - committed` is below the reserve that pays for gathering and deleting
//!   every live pod plus a margin.
//!
//! It then commits a create intent carrying that liability, and only then sends the POST, with the intent's id
//! in the pod's name. An answer that does not prove the outcome ([`CreateHold::Ambiguous`]) leaves the intent
//! open and its liability committed until a pod list resolves it (`intents` module).
//!
//! After a create it refuses a pod whose answer carries no price (it deletes it and latches a halt).
//!
//! A pod's limit is its own: the create records it explicitly (`ledger.expires_at`) from its plan's maximum pod
//! age, and every process judges the pod, and counts what it may still bill, by that record, never by its own
//! plan. Each pod also records who holds it and over which span (`pod_holders`): the creating plan holds it from
//! the create until another run claims it, and every admitted claim closes the open span at the claim time and
//! opens the claimant's. When a claim's wanted end (`now + max_pod_age`) is later than the pod's limit, the claim
//! moves the limit and is admitted like spending: no halt latched, the claiming plan's budget covers what the
//! claim gives it, and the balance keeps the reserve. A claim never moves the limit earlier, and neither a pod
//! past it nor one the ledger does not hold is claimed. Both per-plan budgets and [`SpendGuard::settle`] count pod
//! spend by holder span.
//!
//! [`SpendGuard::tick`] reads the account's spend rate, latches a halt above the plan's maximum burn, resolves
//! due intents, deletes pods past their limit and runs the hard stop of the latched halts that have one
//! ([`PodStop`]): creates stopped, a bounded time to gather (none for `halt --now`), then every live pod
//! deleted. [`SpendGuard::settle`] compares the balance delta with the ledger once work is drained, waiting up
//! to a bounded posting window when a lagging billing step leaves the delta short of the ledger.
//!
//! Design: POOT-ADR-0121, design sections 5.5 to 5.7.

use std::cell::Cell;
use std::sync::mpsc;
use std::thread::JoinHandle;
use std::time::Duration;

use anyhow::{Context, Result};

use super::intents::{CreateHold, is_due, resolve_intents};
use super::{CatalogPrice, CreateError, CreateSpec, GpuCatalog, Pod, RunPod};
use crate::clock::Clock;
use crate::db::{
    ClaimAdmission, ClaimRefused, Db, Halt, HaltKind, IntentOutcome, LedgerPod, NewIntent,
    OnClaimCommitted, OpenIntent, PodClaim, PodHold, PodStop,
};
use crate::logging::log;
use crate::workflow::{PodApi, PodCreate};

/// What one plan may spend.
#[derive(Debug, Clone, Copy)]
pub(crate) struct SpendPolicy {
    /// The most this plan may spend in total (USD), across the pods it creates and the holder spans of pods it
    /// takes over. Mandatory, no default, never renews.
    pub(crate) budget_usd: f64,
    /// A spend rate above this (USD per hour, account-wide) latches a halt.
    pub(crate) max_burn_usd_per_hour: f64,
    /// The longest this plan may hold a pod, from the create that rents it or the claim that takes it over. It is
    /// recorded with the pod ([`LedgerPod::expires_at`]); no process judges another plan's pod by it.
    pub(crate) max_pod_age: Duration,
}

/// The fixed knobs of the guard. [`SpendLimits::STANDARD`] is what production runs with.
#[derive(Debug, Clone, Copy)]
pub(crate) struct SpendLimits {
    /// USD kept beyond the cost of gathering and deleting every live pod.
    pub(crate) reserve_margin_usd: f64,
    /// How long gathering and deleting a pod may take; the reserve pays for it, and a halt that stops running pods
    /// after a gather waits this long before it deletes.
    pub(crate) gather_window: Duration,
    /// Most creates one plan may make.
    pub(crate) max_creates_per_plan: u32,
    /// Most creates all plans together may make in one hour.
    pub(crate) max_creates_per_hour: u32,
    /// A balance delta may differ from the ledger by this fraction of the ledger (or `settle_floor_usd`).
    pub(crate) settle_tolerance: f64,
    pub(crate) settle_floor_usd: f64,
    /// How long [`SpendGuard::settle`] waits for a lagging balance to catch up to the ledger before latching a
    /// mismatch, and how often it looks. Runpod posts pod charges in steps about every five minutes.
    pub(crate) settle_window: Duration,
    pub(crate) settle_poll: Duration,
}

impl SpendLimits {
    pub(crate) const STANDARD: SpendLimits = SpendLimits {
        reserve_margin_usd: 1.0,
        gather_window: Duration::from_secs(30 * 60),
        max_creates_per_plan: 8,
        max_creates_per_hour: 6,
        settle_tolerance: 0.25,
        settle_floor_usd: 0.25,
        settle_window: Duration::from_secs(8 * 60),
        settle_poll: Duration::from_secs(15),
    };
}

/// Why the guard refused to spend. Never a capacity miss: waiting does not fix it.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub(crate) enum SpendRefusal {
    #[error(
        "spend halt latched ({kind}: {reason}); nothing more is spent until a human runs `poot-orchestrator halt --clear`"
    )]
    Halted { kind: HaltKind, reason: String },
    #[error(
        "the state database changed schema under this process (`state reset`), so it spends nothing"
    )]
    SchemaChanged,
    #[error("{gpu} in {cloud} has no catalog price, so the pod cannot be budgeted")]
    NoCatalogPrice { gpu: String, cloud: String },
    #[error("the created pod {pod_id} reported no price, so it cannot be budgeted: it was deleted")]
    NoPodPrice { pod_id: String },
    #[error("the balance could not be read, so nothing is spent: {0}")]
    BalanceUnreadable(String),
    #[error(
        "balance {balance:.2} USD minus committed {committed:.2} USD leaves less than the reserve {reserve:.2} USD"
    )]
    BelowReserve {
        balance: f64,
        committed: f64,
        reserve: f64,
    },
    #[error(
        "plan budget {budget:.2} USD would be exceeded: spent {spent:.2} + committed {committed:.2} + this pod {pod:.2}"
    )]
    OverBudget {
        budget: f64,
        spent: f64,
        committed: f64,
        pod: f64,
    },
    #[error("create breaker: {0}")]
    Breaker(String),
}

pub(crate) struct SpendGuard<'a> {
    rp: RunPod,
    db: &'a Db,
    policy: SpendPolicy,
    limits: SpendLimits,
    now: Box<dyn Fn() -> i64 + 'a>,
    /// The balance first read when this guard committed a create or admitted a pod claim, and the unix second it
    /// was read at: the baseline of [`SpendGuard::settle`].
    baseline: Cell<Option<(f64, i64)>>,
}

/// Unix second a holder span stops accruing at, evaluated at `now`.
fn hold_end(hold: &PodHold, now: i64) -> i64 {
    match (hold.held_until, hold.deleted_at) {
        (Some(until), Some(deleted)) => until.min(deleted),
        (Some(until), None) => until,
        (None, Some(deleted)) => deleted,
        (None, None) => now,
    }
}

/// What one holder span of a rented pod has billed, at the pod's price.
fn accrued(hold: &PodHold, now: i64) -> f64 {
    accrued_since(hold, hold.held_from, now)
}

/// What one holder span of a rented pod has billed in `[since, now]`, at the pod's price.
fn accrued_since(hold: &PodHold, since: i64, now: i64) -> f64 {
    let from = hold.held_from.max(since);
    hold.price_per_hr * (hold_end(hold, now) - from).max(0) as f64 / 3600.0
}

/// What the pod an open intent may have rented has billed in `[since, now]`: it is charged as if it lived from
/// the POST, to at most the intent's own limit, because nothing else says whether or when it ended.
fn accrued_open_since(intent: &OpenIntent, since: i64, now: i64) -> f64 {
    let from = intent.sent_at.max(since);
    intent.rate * (now.min(intent.expires_at) - from).max(0) as f64 / 3600.0
}

/// What a live pod may still bill before its own limit.
fn remaining_commitment(pod: &LedgerPod, now: i64) -> f64 {
    pod.price_per_hr * (pod.expires_at - now).max(0) as f64 / 3600.0
}

/// What an open holder span on a live pod may still bill before the pod's limit.
fn remaining_hold_commitment(hold: &PodHold, now: i64) -> f64 {
    hold.price_per_hr * (hold.expires_at - now).max(0) as f64 / 3600.0
}

/// The halt a definite refusal latches: the ones no other candidate could escape.
fn refusal_halt(status: u16) -> Option<HaltKind> {
    match status {
        401 => Some(HaltKind::Key),
        402 => Some(HaltKind::Payment),
        413 | 422 => Some(HaltKind::Contract),
        _ => None,
    }
}

impl<'a> SpendGuard<'a> {
    pub(crate) fn new(
        rp: RunPod,
        db: &'a Db,
        policy: SpendPolicy,
        limits: SpendLimits,
        now: impl Fn() -> i64 + 'a,
    ) -> SpendGuard<'a> {
        SpendGuard {
            rp,
            db,
            policy,
            limits,
            now: Box::new(now),
            baseline: Cell::new(None),
        }
    }

    fn now(&self) -> i64 {
        (self.now)()
    }

    fn latch(&self, kind: HaltKind, reason: &str) -> Result<()> {
        log(format!("SPEND HALT ({kind}): {reason}"));
        self.db.latch_halt(kind, reason, self.now())
    }

    fn refuse_if_halted(&self) -> Result<()> {
        match self.db.spend_halt()? {
            Some(Halt { kind, reason, .. }) => Err(SpendRefusal::Halted { kind, reason }.into()),
            None => Ok(()),
        }
    }

    fn catalog_price(&self, spec: &CreateSpec<'_>) -> Result<f64> {
        let catalog: GpuCatalog = self
            .rp
            .gpu_catalog()
            .context("gpu catalog for the budget")?;
        match catalog.price(spec.gpu_type_id, spec.cloud_type, spec.gpu_count) {
            CatalogPrice::PerHour(price) => Ok(price),
            CatalogPrice::Unlisted | CatalogPrice::NotOffered => {
                Err(SpendRefusal::NoCatalogPrice {
                    gpu: spec.gpu_type_id.to_string(),
                    cloud: spec.cloud_type.to_string(),
                }
                .into())
            }
        }
    }

    fn check_breakers(&self, plan: &str, now: i64) -> Result<Result<(), SpendRefusal>> {
        let per_plan = self.db.spend_creates_of_plan(plan)?;
        let per_hour = self.db.spend_creates_since(now - 3600)?;
        let tripped = if per_plan >= self.limits.max_creates_per_plan {
            Some(format!(
                "plan {plan} already made {per_plan} creates (limit {})",
                self.limits.max_creates_per_plan
            ))
        } else if per_hour >= self.limits.max_creates_per_hour {
            Some(format!(
                "{per_hour} creates in the last hour (limit {})",
                self.limits.max_creates_per_hour
            ))
        } else {
            None
        };
        match tripped {
            Some(why) => {
                self.latch(HaltKind::Breaker, &why)?;
                Ok(Err(SpendRefusal::Breaker(why)))
            }
            None => Ok(Ok(())),
        }
    }

    /// The balance, or a refusal: a read that fails must not let money be spent.
    fn balance(&self) -> Result<f64, SpendRefusal> {
        self.rp
            .balance()
            .map_err(|e| SpendRefusal::BalanceUnreadable(format!("{e:#}")))
    }

    /// Record `(balance, at)` as the baseline of [`SpendGuard::settle`] if this guard has none yet.
    fn record_baseline(&self, balance: f64, at: i64) {
        self.baseline
            .set(self.baseline.get().or(Some((balance, at))));
    }

    /// The checks that read the ledger (schema, halt, class, breakers, budget, reserve) and, when they pass, the
    /// intent insert, as one atomic step on the state database: two processes on one database cannot both pass
    /// the same room. `price` is what the new pod bills per hour, `balance` the account balance read just
    /// before.
    ///
    /// The intent is committed here, before the POST, with the pod's limit (`expires_at`). Until the create's
    /// outcome is known that stays committed against the budget and the reserve, and no other create of the class
    /// is sent.
    fn reserve(
        &self,
        spec: &CreateSpec<'_>,
        price: f64,
        balance: f64,
    ) -> Result<Result<i64, SpendRefusal>> {
        if !self.db.schema_is_current()? {
            return Ok(Err(SpendRefusal::SchemaChanged));
        }
        let now = self.now();
        let ttl_secs = self.policy.max_pod_age.as_secs() as i64;
        let expires_at = now + ttl_secs;
        let liability = price * ttl_secs as f64 / 3600.0;
        if let Err(refusal) = self.check_before_create(spec, price, liability, balance, now)? {
            return Ok(Err(refusal));
        }
        let cloud = spec.cloud_type.to_string();
        Ok(Ok(self.db.insert_intent(
            &NewIntent {
                plan_id: spec.run_id,
                class: spec.class,
                gpu: spec.gpu_type_id,
                cloud: &cloud,
                rate: price,
                expires_at,
            },
            now,
        )?))
    }

    /// The refusals of [`SpendGuard::reserve`]. An unresolved create of the class is the one error here: it is
    /// a wait, not a refusal, and nothing has been written when it is found.
    fn check_before_create(
        &self,
        spec: &CreateSpec<'_>,
        price: f64,
        liability: f64,
        balance: f64,
        now: i64,
    ) -> Result<Result<(), SpendRefusal>> {
        if let Some(Halt { kind, reason, .. }) = self.db.spend_halt()? {
            return Ok(Err(SpendRefusal::Halted { kind, reason }));
        }
        let open = self.db.open_intents()?;
        if let Some(intent) = open.iter().find(|intent| intent.class == spec.class) {
            return Err(CreateHold::Blocked { intent: intent.id }.into());
        }
        if let Err(refusal) = self.check_breakers(spec.run_id, now)? {
            return Ok(Err(refusal));
        }
        if let Err(refusal) = self.check_budget(spec.run_id, &open, liability, now)? {
            return Ok(Err(refusal));
        }
        let live = self.db.spend_live_pods()?;
        Ok(self.check_reserve(&live, &open, balance, liability, price, now))
    }

    /// Whether `plan`'s budget covers `added` USD on top of what its holder spans have billed and what its open
    /// holder spans and open creates may still bill.
    fn check_budget(
        &self,
        plan: &str,
        open: &[OpenIntent],
        added: f64,
        now: i64,
    ) -> Result<Result<(), SpendRefusal>> {
        let mine = self.db.spend_holds(Some(plan), None)?;
        let spent: f64 = mine
            .iter()
            .map(|hold| accrued(hold, now))
            .fold(0.0, |total, cost| total + cost);
        let committed: f64 = mine
            .iter()
            .filter(|hold| hold.held_until.is_none() && hold.deleted_at.is_none())
            .map(|hold| remaining_hold_commitment(hold, now))
            .chain(
                open.iter()
                    .filter(|intent| intent.plan_id == plan)
                    .map(OpenIntent::liability),
            )
            .fold(0.0, |total, cost| total + cost);
        Ok(if spent + committed + added > self.policy.budget_usd {
            Err(SpendRefusal::OverBudget {
                budget: self.policy.budget_usd,
                spent,
                committed,
                pod: added,
            })
        } else {
            Ok(())
        })
    }

    /// Whether `balance`, less what every live pod and open create may still bill and `added` USD more, keeps the
    /// reserve that gathers and deletes them all, `added_rate` USD per hour of new pods included.
    fn check_reserve(
        &self,
        live: &[LedgerPod],
        open: &[OpenIntent],
        balance: f64,
        added: f64,
        added_rate: f64,
        now: i64,
    ) -> Result<(), SpendRefusal> {
        let committed: f64 = live
            .iter()
            .map(|pod| remaining_commitment(pod, now))
            .chain(open.iter().map(OpenIntent::liability))
            .fold(0.0, |total, cost| total + cost)
            + added;
        let rates: f64 = live
            .iter()
            .map(|pod| pod.price_per_hr)
            .chain(open.iter().map(|intent| intent.rate))
            .fold(0.0, |total, rate| total + rate)
            + added_rate;
        let reserve = self.limits.reserve_margin_usd
            + rates * (self.limits.gather_window.as_secs_f64() / 3600.0);
        if balance - committed < reserve {
            return Err(SpendRefusal::BelowReserve {
                balance,
                committed,
                reserve,
            });
        }
        Ok(())
    }

    /// The spend half of a claim of a pod another process left, run inside the claim's transaction. The claiming
    /// plan holds the pod for its maximum pod age from now. When that is past the pod's limit the claim extends
    /// it, a spending decision (POOT-ADR-0121): refused under a latched halt, when the plan's budget does not
    /// cover what the claim gives it, or when the balance would not keep the reserve; admitted, the limit moves.
    /// Every admitted claim closes the previous holder's span at `now` and opens `claim.run_id`'s span so later
    /// budget checks and [`SpendGuard::settle`] count the pod by holder. `balance` was read at `balance_at` before
    /// the transaction.
    fn admit_claim<'s>(
        &'s self,
        claim: &PodClaim<'_>,
        balance: Result<f64, SpendRefusal>,
        balance_at: i64,
    ) -> Result<Result<OnClaimCommitted<'s>, ClaimRefused>> {
        if !self.db.schema_is_current()? {
            return Ok(Err(ClaimRefused::Spend(SpendRefusal::SchemaChanged)));
        }
        let live = self.db.spend_live_pods()?;
        let Some(pod) = live.iter().find(|pod| pod.pod_id == claim.pod_id) else {
            return Ok(Err(ClaimRefused::Unrecorded));
        };
        let now = self.now();
        if now >= pod.expires_at {
            return Ok(Err(ClaimRefused::PastLimit));
        }
        let until = now + self.policy.max_pod_age.as_secs() as i64;
        if until > pod.expires_at {
            if let Some(Halt { kind, reason, .. }) = self.db.spend_halt()? {
                return Ok(Err(ClaimRefused::Spend(SpendRefusal::Halted {
                    kind,
                    reason,
                })));
            }
            let open = self.db.open_intents()?;
            let costs = |from: i64| pod.price_per_hr * (until - from) as f64 / 3600.0;
            // The account's commitments already count the pod up to its limit, and its rate.
            let added = costs(pod.expires_at);
            // So does the budget of the plan that currently holds it (a resumed run's own pod); any other plan has
            // no open commitment on the pod, and takes it for all the time from now.
            let own = pod.holder == claim.run_id;
            let new_to_plan = if own { added } else { costs(now) };
            if let Err(refusal) = self.check_budget(claim.run_id, &open, new_to_plan, now)? {
                return Ok(Err(ClaimRefused::Spend(refusal)));
            }
            let reserve = balance
                .as_ref()
                .map_err(Clone::clone)
                .and_then(|&balance| self.check_reserve(&live, &open, balance, added, 0.0, now));
            if let Err(refusal) = reserve {
                return Ok(Err(ClaimRefused::Spend(refusal)));
            }
        }
        self.db
            .spend_claim_pod(claim.pod_id, claim.run_id, now, until)?;
        let recorded = balance.ok();
        Ok(Ok(Box::new(move || {
            if let Some(balance) = recorded {
                self.record_baseline(balance, balance_at);
            }
        })))
    }

    /// Delete one ledger pod at Runpod and record it gone. A failed delete leaves it live in the ledger.
    fn delete_ledger_pod(&self, pod_id: &str) -> Result<()> {
        self.rp.delete_pod(pod_id)?;
        self.db.pod_confirmed_deleted(pod_id, self.now())
    }

    /// One look at the account, called from the provisioning and sweep loops: latch a halt above the maximum burn,
    /// resolve due create intents, delete pods past their limit, and run the hard stop of any latched halt that
    /// has one ([`PodStop`]).
    pub(crate) fn tick(&self) -> Result<()> {
        let now = self.now();
        match self.rp.spend_rate() {
            Ok(rate) if rate > self.policy.max_burn_usd_per_hour => self.latch(
                HaltKind::Burn,
                &format!(
                    "the account spends {rate:.2} USD per hour, above this plan's maximum {:.2}",
                    self.policy.max_burn_usd_per_hour
                ),
            )?,
            Ok(_) => {}
            Err(e) => log(format!("  spend rate unreadable this tick: {e:#}")),
        }
        let gathered_after = self.limits.gather_window.as_secs() as i64;
        let hard_stop = self
            .db
            .spend_halts()?
            .iter()
            .any(|halt| match halt.kind.pod_stop() {
                PodStop::Never => false,
                PodStop::AfterGather => now >= halt.at + gathered_after,
                PodStop::AtOnce => true,
            });
        self.resolve_due_intents()?;
        for pod in self.pods_to_delete(hard_stop)? {
            let why = if hard_stop {
                "the halt's gather window is over"
            } else {
                "it passed the time it may live to"
            };
            let pod_id = pod.pod_id;
            log(format!("  deleting pod {pod_id}: {why}"));
            if let Err(e) = self.delete_ledger_pod(&pod_id) {
                log(format!(
                    "  pod {pod_id} was not deleted and may still be billing: {e:#}"
                ));
            }
        }
        Ok(())
    }

    /// The live pods a tick deletes: all of them on a hard stop, else those past their own limit. Read under the
    /// write lock a claim moves a limit under, with the time read inside it, so a claim in flight is either seen
    /// or reads a later time and finds the pod past its limit.
    fn pods_to_delete(&self, hard_stop: bool) -> Result<Vec<LedgerPod>> {
        self.db.spend_atomically(|| {
            let now = self.now();
            let mut pods = self.db.spend_live_pods()?;
            pods.retain(|pod| hard_stop || now >= pod.expires_at);
            Ok(pods)
        })
    }

    /// Read Runpod's list when an open intent is old enough to be judged by it, and judge them. The list is
    /// dated by the clock read just before its request: an earlier reading would date it back, and two lists of
    /// one moment would pass for two spaced observations. A list that fails changes nothing: the intents stay
    /// open and their classes blocked.
    fn resolve_due_intents(&self) -> Result<()> {
        let open = self.db.open_intents()?;
        let listed_at = self.now();
        if !open.iter().any(|intent| is_due(intent, listed_at)) {
            return Ok(());
        }
        match self.rp.list_pods() {
            Ok(listed) => resolve_intents(self.db, &listed, listed_at),
            Err(e) => {
                log(format!(
                    "  unresolved creates stay open, the pod list failed: {e:#}"
                ));
                Ok(())
            }
        }
    }

    /// What the ledger says was spent in `[since, now]`, across active holder spans and open create intents (each
    /// capped at its own limit).
    fn ledger_since(&self, since: i64, now: i64) -> Result<f64> {
        Ok(self
            .db
            .spend_holds(None, Some(since))?
            .iter()
            .map(|hold| accrued_since(hold, since, now))
            .chain(
                self.db
                    .open_intents()?
                    .iter()
                    .filter(|intent| intent.expires_at > since)
                    .map(|intent| accrued_open_since(intent, since, now)),
            )
            .fold(0.0, |total, cost| total + cost))
    }

    /// After a plan drains, compare what the balance lost with what the ledger says was spent since this guard's
    /// first create or admitted claim, and latch a halt when they differ by more than the tolerance. Runpod posts
    /// pod charges to the balance in steps about every five minutes, so an early read that falls short of
    /// `ledger - tolerance` (or a transient read failure) is retried up to [`SpendLimits::settle_window`]; an
    /// overspend past `ledger + tolerance` latches at once. Returns the two figures `(balance delta, ledger)`.
    pub(crate) fn settle(&self, clock: &dyn Clock) -> Result<(f64, f64)> {
        let Some((first, since)) = self.baseline.get() else {
            return Ok((0.0, 0.0));
        };
        let started = clock.elapsed();
        let mut slept = Duration::ZERO;
        let mut logged_wait = false;
        let (delta, ledger, tolerance) = loop {
            let result = self.rp.balance();
            let waited = clock.elapsed().saturating_sub(started).max(slept);
            let pause = self
                .limits
                .settle_poll
                .min(self.limits.settle_window.saturating_sub(waited));
            let last = match result {
                Ok(last) => last,
                Err(e) => {
                    if waited >= self.limits.settle_window || pause.is_zero() {
                        return Err(e).context("balance after the drain");
                    }
                    log(format!(
                        "  balance unreadable after the drain, retrying in {}s: {e:#}",
                        pause.as_secs()
                    ));
                    clock.sleep(pause);
                    slept += pause;
                    continue;
                }
            };
            let now = self.now();
            let delta = first - last;
            let ledger = self.ledger_since(since, now)?;
            let tolerance =
                (ledger * self.limits.settle_tolerance).max(self.limits.settle_floor_usd);
            if ledger - delta <= tolerance || waited >= self.limits.settle_window || pause.is_zero()
            {
                break (delta, ledger, tolerance);
            }
            if !logged_wait {
                log(format!(
                    "  balance fell {delta:.2} USD so far against {ledger:.2} USD in the ledger; \
                     waiting up to {}s for charges to post",
                    self.limits.settle_window.as_secs()
                ));
                logged_wait = true;
            }
            clock.sleep(pause);
            slept += pause;
        };
        if (delta - ledger).abs() > tolerance {
            self.latch(
                HaltKind::Mismatch,
                &format!(
                    "the balance fell by {delta:.2} USD but the ledger accounts for {ledger:.2} (tolerance {tolerance:.2})"
                ),
            )?;
        }
        Ok((delta, ledger))
    }
}

impl PodCreate for SpendGuard<'_> {
    fn create_pod(&self, spec: &CreateSpec<'_>) -> Result<Pod> {
        self.refuse_if_halted()?;
        let price = self.catalog_price(spec)?;
        let read_at = self.now();
        let balance = self.balance()?;
        let intent = self
            .db
            .spend_atomically(|| self.reserve(spec, price, balance))?
            .map_err(anyhow::Error::new)?;
        self.record_baseline(balance, read_at);
        let pod = match self.rp.post_pod(spec, &spec.owner.intent_name(intent)) {
            Ok(pod) => pod,
            Err(e) => {
                let Some(refusal) = e
                    .downcast_ref::<CreateError>()
                    .filter(|answer| answer.refused_for_certain())
                else {
                    // Nothing says whether a pod was rented: the intent stays open.
                    return Err(CreateHold::Ambiguous {
                        intent,
                        cause: format!("{e:#}"),
                    }
                    .into());
                };
                self.db.intent_refused(intent, self.now())?;
                if let Some(kind) = refusal_halt(refusal.status) {
                    self.latch(
                        kind,
                        &format!("Runpod answered {}: {}", refusal.status, refusal.body),
                    )?;
                }
                return Err(e);
            }
        };
        // A pod that cannot be recorded is as unaccounted for as an unanswered create: its intent is still
        // open, and the pod list finds it by name. Anything else would let the caller buy another.
        let record = |price_per_hr: f64| {
            self.db
                .intent_created(intent, &pod.id, price_per_hr, self.now())
                .map_err(|e| CreateHold::Ambiguous {
                    intent,
                    cause: format!("pod {} was rented but could not be recorded: {e:#}", pod.id),
                })
        };
        let Some(reported) = pod.cost_per_hr.filter(|cost| *cost > 0.0) else {
            // The ledger keeps the catalog price until the delete is confirmed, so the pod stays budgeted.
            record(price)?;
            self.latch(
                HaltKind::Price,
                &format!("the created pod {} reported no price", pod.id),
            )?;
            self.delete_ledger_pod(&pod.id).with_context(|| {
                format!(
                    "pod {} reported no price and could not be deleted; it may be billing",
                    pod.id
                )
            })?;
            return Err(SpendRefusal::NoPodPrice { pod_id: pod.id }.into());
        };
        record(reported)?;
        Ok(pod)
    }

    fn tick(&self) -> Result<()> {
        SpendGuard::tick(self)
    }

    fn intent_outcome(&self, intent: i64) -> Result<IntentOutcome> {
        self.resolve_due_intents()?;
        self.db.intent_outcome(intent)
    }

    fn claim_admission(&self) -> ClaimAdmission<'_> {
        // The network read happens before the claim's transaction, never inside it.
        let balance_at = self.now();
        let balance = self.balance();
        Box::new(move |claim| self.admit_claim(claim, balance, balance_at))
    }
}

impl PodApi for SpendGuard<'_> {
    fn get_pod(&self, id: &str) -> Result<Pod> {
        self.rp.get_pod(id)
    }
    fn list_pods(&self) -> Result<Vec<Pod>> {
        self.rp.list_pods()
    }
    fn gpu_catalog(&self) -> Result<GpuCatalog> {
        self.rp.gpu_catalog()
    }
    fn delete_pod(&self, id: &str) -> Result<()> {
        self.delete_ledger_pod(id)
    }
}

/// How often the [`Ticker`] looks at the account while a command runs: well inside the gather window and the
/// minute-level granularity of Runpod's spend rate.
pub(crate) const TICK_INTERVAL: Duration = Duration::from_secs(60);

/// A background thread that calls [`SpendGuard::tick`] every `interval` until it is dropped, so the burn latch, the
/// delete of pods past their limit and the hard stop of a latched halt keep running while the main thread is blocked in a
/// long command (`exec`'s `--cmd`, a model download). It builds its own guard over its own state database
/// connection and API client: the main guard is not `Sync`.
pub(crate) struct Ticker {
    stop: Option<mpsc::Sender<()>>,
    handle: Option<JoinHandle<()>>,
}

impl Ticker {
    /// `state_db` must be a file path: the thread opens its own connection, so `":memory:"` would give it a
    /// private empty database (only tests that never read the ledger could use that).
    pub(crate) fn start(
        state_db: String,
        rp: RunPod,
        policy: SpendPolicy,
        limits: SpendLimits,
        interval: Duration,
        now: impl Fn() -> i64 + Send + 'static,
    ) -> Ticker {
        let (stop, stopped) = mpsc::channel::<()>();
        let handle = std::thread::spawn(move || {
            let db = match Db::open(&state_db) {
                Ok(db) => db,
                Err(e) => {
                    log(format!(
                        "spend ticker could not open the state database: {e:#}"
                    ));
                    return;
                }
            };
            let guard = SpendGuard::new(rp, &db, policy, limits, now);
            // Anything but a timeout (the sender dropped) ends the thread.
            while let Err(mpsc::RecvTimeoutError::Timeout) = stopped.recv_timeout(interval) {
                if let Err(e) = guard.tick() {
                    log(format!("spend tick failed: {e:#}"));
                }
            }
        });
        Ticker {
            stop: Some(stop),
            handle: Some(handle),
        }
    }
}

impl Drop for Ticker {
    fn drop(&mut self) {
        drop(self.stop.take());
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicI64, Ordering};

    use super::*;
    use crate::clock::{SystemClock, iso_from_secs};
    use crate::db::Run;
    use crate::runpod::intents::{MISS_SPACING_SECS, RESOLVE_AFTER_SECS};
    use crate::runpod::mock::{Mock, POD_WITHOUT_PRICE, pod_page};
    use crate::runpod::{CloudType, RunPod};
    use crate::workflow::{delete_expired_warm_pods, halt_now, record_gone_pods};

    const POST: &str = "POST /v2/pods";
    const LIST: &str = "GET /v2/pods";
    const DELETE_POD_1: &str = "DELETE /v2/pods/pod-1";
    const HOUR: i64 = 3600;

    /// The plan: 5 USD, a burn limit of 3 USD per hour, pods that live at most 3 h. The 3090 costs 0.22 per hour
    /// in the mock, so one pod commits 0.66 USD and its gather window costs 0.11.
    fn policy() -> SpendPolicy {
        SpendPolicy {
            budget_usd: 5.0,
            max_burn_usd_per_hour: 3.0,
            max_pod_age: Duration::from_secs(3 * 3600),
        }
    }

    /// Standard limits with room for the tests that are not about a breaker.
    fn roomy() -> SpendLimits {
        SpendLimits {
            max_creates_per_plan: 50,
            max_creates_per_hour: 50,
            ..SpendLimits::STANDARD
        }
    }

    #[derive(Clone)]
    struct TestClock(Arc<AtomicI64>);

    impl TestClock {
        fn new() -> TestClock {
            TestClock(Arc::new(AtomicI64::new(1_000_000)))
        }

        fn get(&self) -> i64 {
            self.0.load(Ordering::SeqCst)
        }

        fn set(&self, secs: i64) {
            self.0.store(secs, Ordering::SeqCst);
        }

        fn secs(&self) -> i64 {
            self.get() - 1_000_000
        }
    }

    struct Rig {
        mock: Mock,
        db: Db,
        clock: TestClock,
    }

    impl Rig {
        fn new() -> Rig {
            Rig {
                mock: Mock::start(),
                db: Db::open(":memory:").unwrap(),
                clock: TestClock::new(),
            }
        }

        fn guard(&self, policy: SpendPolicy, limits: SpendLimits) -> SpendGuard<'_> {
            let clock = self.clock.clone();
            SpendGuard::new(
                RunPod::with_base("key".into(), self.mock.base.clone()).unwrap(),
                &self.db,
                policy,
                limits,
                move || clock.get(),
            )
        }

        fn create(&self, guard: &SpendGuard<'_>, run: &str) -> Result<Pod> {
            create_for(&self.db, guard, run, CLASS)
        }

        fn at(&self, secs: i64) {
            self.clock.set(1_000_000 + secs);
        }

        /// The pod name of create intent `intent`.
        fn name(&self, intent: i64) -> String {
            self.db.pod_owner_prefix().unwrap().intent_name(intent)
        }

        fn open_ids(&self) -> Vec<i64> {
            self.db
                .open_intents()
                .unwrap()
                .iter()
                .map(|intent| intent.id)
                .collect()
        }

        fn live_pod_ids(&self) -> Vec<String> {
            self.db
                .spend_live_pods()
                .unwrap()
                .into_iter()
                .map(|pod| pod.pod_id)
                .collect()
        }
    }

    impl Clock for Rig {
        fn elapsed(&self) -> Duration {
            Duration::from_secs(self.clock.secs().max(0) as u64)
        }

        fn sleep(&self, d: Duration) {
            self.clock.0.fetch_add(d.as_secs() as i64, Ordering::SeqCst);
        }
    }

    const CLASS: &str = "NVIDIA GeForce RTX 3090";

    /// One 3090 create of plan `run` in GPU class `class`.
    fn create_for(db: &Db, guard: &SpendGuard<'_>, run: &str, class: &str) -> Result<Pod> {
        let owner = db.pod_owner_prefix().unwrap();
        let env = HashMap::new();
        guard.create_pod(&CreateSpec {
            owner: &owner,
            run_id: run,
            class,
            image: "img",
            gpu_type_id: "NVIDIA GeForce RTX 3090",
            cloud_type: CloudType::Community,
            gpu_count: 1,
            container_disk_gb: 10,
            ports: &["22/tcp"],
            env: &env,
            network_volume_id: None,
            data_center_ids: &[],
        })
    }

    fn hold(error: &anyhow::Error) -> &CreateHold {
        error
            .downcast_ref::<CreateHold>()
            .unwrap_or_else(|| panic!("not a CreateHold: {error:#}"))
    }

    fn problem(status: u16, detail: &str) -> (u16, String) {
        (
            status,
            format!(r#"{{"title":"t","status":{status},"detail":"{detail}"}}"#),
        )
    }

    fn refusal(error: &anyhow::Error) -> &SpendRefusal {
        error
            .downcast_ref::<SpendRefusal>()
            .unwrap_or_else(|| panic!("not a SpendRefusal: {error:#}"))
    }

    /// A create below the reserve is refused before Runpod is asked to create anything; with the balance
    /// raised the same create goes through. The reserve is `balance - committed < margin + gather cost`.
    #[test]
    fn a_create_below_the_reserve_is_refused_and_one_above_it_is_not() {
        let rig = Rig::new();
        let guard = rig.guard(policy(), roomy());
        rig.mock.state.lock().unwrap().balance = Some(1.5);
        let error = rig.create(&guard, "run-1").unwrap_err();
        assert!(
            matches!(refusal(&error), SpendRefusal::BelowReserve { .. }),
            "{error:#}"
        );
        assert_eq!(rig.mock.count(POST), 0, "nothing was created");

        rig.mock.state.lock().unwrap().balance = Some(10.0);
        let pod = rig.create(&guard, "run-1").unwrap();
        assert_eq!(pod.id, "pod-1");
        assert_eq!(rig.mock.count(POST), 1);
        assert_eq!(
            rig.mock.count("GET /v2/billing/balance"),
            2,
            "read before each create"
        );
    }

    /// A balance that cannot be read refuses the create.
    #[test]
    fn an_unreadable_balance_refuses_the_create() {
        let rig = Rig::new();
        let guard = rig.guard(policy(), roomy());
        rig.mock.state.lock().unwrap().balance = None;
        let error = rig.create(&guard, "run-1").unwrap_err();
        assert!(
            matches!(refusal(&error), SpendRefusal::BalanceUnreadable(_)),
            "{error:#}"
        );
        assert_eq!(rig.mock.count(POST), 0);
    }

    /// A latched halt refuses every create without touching the network, from any process (the latch is a row in
    /// the state database), and only `clear_halt` lifts it.
    #[test]
    fn a_latched_halt_refuses_the_create_until_a_human_clears_it() {
        let rig = Rig::new();
        let guard = rig.guard(policy(), roomy());
        rig.db
            .latch_halt(HaltKind::Drain, "a human said so", rig.clock.get())
            .unwrap();
        let error = rig.create(&guard, "run-1").unwrap_err();
        assert!(
            matches!(
                refusal(&error),
                SpendRefusal::Halted {
                    kind: HaltKind::Drain,
                    ..
                }
            ),
            "{error:#}"
        );
        assert!(
            rig.mock.requests().is_empty(),
            "the latch is checked before any request"
        );

        assert!(rig.db.clear_halt(rig.clock.get()).unwrap());
        rig.create(&guard, "run-1").unwrap();
        assert_eq!(rig.mock.count(POST), 1);
    }

    /// `halt --list` has the whole history: a kind keeps the date of its first latch, every kind is kept beside the
    /// others, the strictest is the one reported, and clearing keeps the rows with the time they were lifted.
    /// Mutation: delete the rows on clear (the old single-row latch) and the history is empty.
    #[test]
    fn the_halt_history_keeps_cleared_halts() {
        let db = Db::open(":memory:").unwrap();
        db.latch_halt(HaltKind::Burn, "burn", 10).unwrap();
        db.latch_halt(HaltKind::Drain, "drain", 11).unwrap();
        db.latch_halt(HaltKind::Burn, "burn again", 11).unwrap();
        assert_eq!(db.spend_halt().unwrap().unwrap().kind, HaltKind::Burn);
        db.latch_halt(HaltKind::Now, "now", 12).unwrap();
        db.latch_halt(HaltKind::Now, "again", 13).unwrap();
        assert_eq!(db.spend_halt().unwrap().unwrap().kind, HaltKind::Now);
        assert!(db.clear_halt(20).unwrap());
        assert!(db.spend_halt().unwrap().is_none());
        assert!(!db.clear_halt(21).unwrap(), "nothing left to clear");
        db.latch_halt(HaltKind::Drain, "later", 30).unwrap();
        let history: Vec<(HaltKind, i64, Option<i64>)> = db
            .halt_history()
            .unwrap()
            .into_iter()
            .map(|row| (row.halt.kind, row.halt.at, row.cleared_at))
            .collect();
        assert_eq!(
            history,
            [
                (HaltKind::Burn, 10, Some(20)),
                (HaltKind::Drain, 11, Some(20)),
                (HaltKind::Now, 12, Some(20)),
                (HaltKind::Drain, 30, None),
            ]
        );
    }

    /// The per-plan budget refuses a create whose worst case would pass it.
    #[test]
    fn the_plan_budget_refuses_the_pod_that_would_pass_it() {
        let rig = Rig::new();
        let guard = rig.guard(
            SpendPolicy {
                budget_usd: 1.0,
                ..policy()
            },
            roomy(),
        );
        rig.create(&guard, "run-1").unwrap();
        let error = rig.create(&guard, "run-1").unwrap_err();
        assert!(
            matches!(refusal(&error), SpendRefusal::OverBudget { .. }),
            "{error:#}"
        );
        assert_eq!(rig.mock.count(POST), 1, "the second pod was never created");
    }

    /// The creates-per-plan breaker trips on the next create, and tripping latches a halt.
    #[test]
    fn the_per_plan_breaker_trips_and_latches() {
        let rig = Rig::new();
        let guard = rig.guard(
            policy(),
            SpendLimits {
                max_creates_per_plan: 2,
                ..roomy()
            },
        );
        rig.mock.state.lock().unwrap().balance = Some(100.0);
        for _ in 0..2 {
            rig.create(&guard, "run-1").unwrap();
        }
        let error = rig.create(&guard, "run-1").unwrap_err();
        assert!(
            matches!(refusal(&error), SpendRefusal::Breaker(_)),
            "{error:#}"
        );
        assert_eq!(rig.mock.count(POST), 2);
        assert_eq!(
            rig.db.spend_halt().unwrap().unwrap().kind,
            HaltKind::Breaker
        );
    }

    /// The creates-per-hour breaker counts every plan together, and a create an hour later is not counted.
    #[test]
    fn the_per_hour_breaker_counts_all_plans_in_the_last_hour() {
        let rig = Rig::new();
        let guard = rig.guard(
            SpendPolicy {
                budget_usd: 100.0,
                ..policy()
            },
            SpendLimits {
                max_creates_per_hour: 2,
                ..roomy()
            },
        );
        rig.mock.state.lock().unwrap().balance = Some(100.0);
        rig.create(&guard, "run-1").unwrap();
        rig.create(&guard, "run-2").unwrap();
        let error = rig.create(&guard, "run-3").unwrap_err();
        assert!(
            matches!(refusal(&error), SpendRefusal::Breaker(_)),
            "{error:#}"
        );

        // An hour later the two creates have aged out of the window; a human lifts the latch.
        rig.clock.set(rig.clock.get() + HOUR + 1);
        rig.db.clear_halt(rig.clock.get()).unwrap();
        rig.create(&guard, "run-3").unwrap();
    }

    /// A GPU the catalog does not price is refused before a create: a pod without a price cannot be budgeted.
    #[test]
    fn a_gpu_without_a_catalog_price_is_refused_before_the_create() {
        let rig = Rig::new();
        let guard = rig.guard(policy(), roomy());
        rig.mock.state.lock().unwrap().catalog_lists_gpu = false;
        let error = rig.create(&guard, "run-1").unwrap_err();
        assert!(
            matches!(refusal(&error), SpendRefusal::NoCatalogPrice { .. }),
            "{error:#}"
        );
        assert_eq!(rig.mock.count(POST), 0);
    }

    /// A pod whose create answer carries no price is deleted and refused, not kept unpriced, and it latches a
    /// `price` halt. Mutation: drop the latch and the halt assertion is red.
    #[test]
    fn a_created_pod_without_a_price_is_deleted_and_refused() {
        let rig = Rig::new();
        let guard = rig.guard(policy(), roomy());
        rig.mock.state.lock().unwrap().create = (201, POD_WITHOUT_PRICE.to_string());
        let error = rig.create(&guard, "run-1").unwrap_err();
        assert!(
            matches!(refusal(&error), SpendRefusal::NoPodPrice { .. }),
            "{error:#}"
        );
        assert_eq!(
            rig.mock.count(DELETE_POD_1),
            1,
            "the unpriced pod was deleted"
        );
        assert!(rig.db.spend_live_pods().unwrap().is_empty());
        assert_eq!(rig.db.spend_halt().unwrap().unwrap().kind, HaltKind::Price);
        assert!(rig.open_ids().is_empty(), "the outcome is known");
    }

    /// HTTP 402 latches an account-wide halt; the next create is refused without a request to create.
    #[test]
    fn a_402_latches_an_account_wide_halt() {
        let rig = Rig::new();
        let guard = rig.guard(policy(), roomy());
        rig.mock.state.lock().unwrap().create = (
            402,
            r#"{"title":"Payment Required","status":402,"detail":"insufficient balance"}"#.into(),
        );
        let error = rig.create(&guard, "run-1").unwrap_err();
        assert_eq!(error.downcast_ref::<CreateError>().unwrap().status, 402);
        assert_eq!(
            rig.db.spend_halt().unwrap().unwrap().kind,
            HaltKind::Payment
        );

        let error = rig.create(&guard, "run-1").unwrap_err();
        assert!(
            matches!(refusal(&error), SpendRefusal::Halted { .. }),
            "{error:#}"
        );
        assert_eq!(
            rig.mock.count(POST),
            1,
            "only the first create reached Runpod"
        );
    }

    /// A definite refusal from Runpod does not count against the breakers: nothing was rented.
    #[test]
    fn a_refused_create_does_not_count_against_the_breaker() {
        let rig = Rig::new();
        let guard = rig.guard(
            policy(),
            SpendLimits {
                max_creates_per_plan: 1,
                ..roomy()
            },
        );
        rig.mock.state.lock().unwrap().create = (
            400,
            r#"{"title":"Bad Request","status":400,"detail":"no instances available with the requested specifications"}"#.into(),
        );
        for _ in 0..3 {
            let error = rig.create(&guard, "run-1").unwrap_err();
            assert!(error.downcast_ref::<CreateError>().is_some(), "{error:#}");
        }
        assert!(rig.db.spend_halt().unwrap().is_none());
    }

    /// A spend rate above the plan's maximum burn latches a halt; below it nothing happens.
    #[test]
    fn a_spend_rate_above_the_maximum_burn_latches_a_halt() {
        let rig = Rig::new();
        let guard = rig.guard(policy(), roomy());
        rig.mock.state.lock().unwrap().spend_rate = 2.9;
        guard.tick().unwrap();
        assert!(rig.db.spend_halt().unwrap().is_none());

        rig.mock.state.lock().unwrap().spend_rate = 3.1;
        guard.tick().unwrap();
        assert_eq!(rig.db.spend_halt().unwrap().unwrap().kind, HaltKind::Burn);
        let error = rig.create(&guard, "run-1").unwrap_err();
        assert!(
            matches!(refusal(&error), SpendRefusal::Halted { .. }),
            "{error:#}"
        );
    }

    /// A pod is deleted once it is older than the maximum age, and not before.
    #[test]
    fn a_pod_past_its_maximum_age_is_deleted() {
        let rig = Rig::new();
        let guard = rig.guard(policy(), roomy());
        rig.create(&guard, "run-1").unwrap();
        rig.clock.set(rig.clock.get() + 3 * HOUR - 1);
        guard.tick().unwrap();
        assert_eq!(rig.mock.count(DELETE_POD_1), 0);
        rig.clock.set(rig.clock.get() + 1);
        guard.tick().unwrap();
        assert_eq!(rig.mock.count(DELETE_POD_1), 1);
        assert!(rig.db.spend_live_pods().unwrap().is_empty());
    }

    /// Hard stop: a latched halt stops creates at once, gives live pods the gather window, then deletes them.
    /// `halt --now` skips the window, `halt --drain` never deletes.
    #[test]
    fn a_latched_halt_gathers_for_the_window_then_deletes() {
        let rig = Rig::new();
        let guard = rig.guard(policy(), roomy());
        rig.create(&guard, "run-1").unwrap();
        rig.mock.state.lock().unwrap().spend_rate = 9.0;
        guard.tick().unwrap(); // latches Burn
        let window = SpendLimits::STANDARD.gather_window.as_secs() as i64;
        rig.clock.set(rig.clock.get() + window - 1);
        guard.tick().unwrap();
        assert_eq!(rig.mock.count(DELETE_POD_1), 0, "still gathering");
        rig.clock.set(rig.clock.get() + 1);
        guard.tick().unwrap();
        assert_eq!(rig.mock.count(DELETE_POD_1), 1, "the window is over");

        let rig = Rig::new();
        let guard = rig.guard(policy(), roomy());
        rig.create(&guard, "run-1").unwrap();
        rig.db
            .latch_halt(HaltKind::Drain, "drain", rig.clock.get())
            .unwrap();
        rig.clock.set(rig.clock.get() + 2 * HOUR);
        guard.tick().unwrap();
        assert_eq!(rig.mock.count(DELETE_POD_1), 0, "a drain never deletes");
        rig.db
            .latch_halt(HaltKind::Now, "now", rig.clock.get())
            .unwrap();
        guard.tick().unwrap();
        assert_eq!(rig.mock.count(DELETE_POD_1), 1, "now deletes at once");
    }

    /// Rent a pod as exec `run` and keep it warm with a window that has already ended.
    fn rent_expired_warm(rig: &Rig, guard: &SpendGuard<'_>, run: &str) -> String {
        let pod = create_for(&rig.db, guard, run, run).unwrap();
        rig.db
            .create_run(&Run {
                id: run.into(),
                kind: "exec".into(),
                git_ref: "abc".into(),
                scenario: "--test".into(),
                repeats: 1,
                models: vec![],
                gpu_types: CLASS.into(),
                image: "img".into(),
                status: "running".into(),
                pod_id: None,
            })
            .unwrap();
        rig.db.set_pod(run, &pod.id, None, None).unwrap();
        rig.db
            .set_warm(run, &iso_from_secs(rig.clock.get() - 60))
            .unwrap();
        pod.id
    }

    /// The timer's pass with every delete refused: what latches a `teardown` halt.
    fn fail_the_expired_deletes(rig: &Rig) {
        delete_expired_warm_pods(&rig.db, rig.clock.get(), |id| {
            Err(anyhow::anyhow!("delete_pod {id} failed (500): refused"))
        })
        .unwrap_err();
    }

    fn latched_kinds(db: &Db) -> Vec<HaltKind> {
        db.halt_history()
            .unwrap()
            .into_iter()
            .filter(|row| row.cleared_at.is_none())
            .map(|row| row.halt.kind)
            .collect()
    }

    const WINDOW: i64 = SpendLimits::STANDARD.gather_window.as_secs() as i64;

    /// A pod that could not be deleted stops every create and nothing else: the healthy pod beside it runs on, long
    /// past the gather window. Mutation: give `teardown` the hard stop of the automatic halts and both are deleted.
    #[test]
    fn a_teardown_halt_refuses_creates_and_never_deletes() {
        let rig = Rig::new();
        let guard = rig.guard(policy(), roomy());
        rig.create(&guard, "run-1").unwrap();
        rent_expired_warm(&rig, &guard, "exec-stuck");
        fail_the_expired_deletes(&rig);

        rig.clock.set(rig.clock.get() + 2 * HOUR);
        guard.tick().unwrap();

        assert_eq!(rig.mock.count(DELETE_POD_1), 0, "the healthy pod runs on");
        assert_eq!(rig.mock.count("DELETE /v2/pods/pod-2"), 0);
        let error = rig.create(&guard, "run-2").unwrap_err();
        assert!(
            matches!(
                refusal(&error),
                SpendRefusal::Halted {
                    kind: HaltKind::Teardown,
                    ..
                }
            ),
            "{error:#}"
        );
    }

    /// A drain typed after a `teardown` halt is kept, and still deletes nothing. Mutation: keep only the first latch
    /// and the drain is lost.
    #[test]
    fn a_drain_after_a_teardown_halt_is_kept_and_deletes_nothing() {
        let rig = Rig::new();
        let guard = rig.guard(policy(), roomy());
        rig.create(&guard, "run-1").unwrap();
        rent_expired_warm(&rig, &guard, "exec-stuck");
        fail_the_expired_deletes(&rig);

        rig.db
            .latch_halt(HaltKind::Drain, "a human said so", rig.clock.get())
            .unwrap();
        rig.clock.set(rig.clock.get() + WINDOW + 60);
        guard.tick().unwrap();

        assert_eq!(
            latched_kinds(&rig.db),
            [HaltKind::Teardown, HaltKind::Drain]
        );
        assert_eq!(rig.mock.count(DELETE_POD_1), 0);
    }

    /// A `teardown` halt does not swallow a later hard stop: a burn latched an hour after it deletes the live pods
    /// once the burn's own gather window is over. Mutation: keep only the first latch and nothing is ever deleted.
    #[test]
    fn a_burn_after_a_teardown_halt_takes_effect_after_its_own_window() {
        let rig = Rig::new();
        let guard = rig.guard(policy(), roomy());
        rig.create(&guard, "run-1").unwrap();
        rent_expired_warm(&rig, &guard, "exec-stuck");
        fail_the_expired_deletes(&rig);

        rig.clock.set(rig.clock.get() + HOUR);
        rig.mock.state.lock().unwrap().spend_rate = 9.0;
        guard.tick().unwrap(); // latches Burn
        assert_eq!(rig.mock.count(DELETE_POD_1), 0, "still gathering");
        assert_eq!(rig.db.spend_halt().unwrap().unwrap().kind, HaltKind::Burn);

        rig.clock.set(rig.clock.get() + WINDOW);
        guard.tick().unwrap();
        assert_eq!(rig.mock.count(DELETE_POD_1), 1);
    }

    /// A delete that fails under a latched halt is still recorded, and the halt already in force keeps its effect.
    /// Mutation: keep only the first latch and the history holds the drain alone.
    #[test]
    fn a_failed_delete_under_a_latched_halt_is_recorded() {
        let rig = Rig::new();
        let guard = rig.guard(policy(), roomy());
        let stuck = rent_expired_warm(&rig, &guard, "exec-stuck");
        rig.db
            .latch_halt(HaltKind::Drain, "a human said so", rig.clock.get())
            .unwrap();

        fail_the_expired_deletes(&rig);

        assert_eq!(
            latched_kinds(&rig.db),
            [HaltKind::Drain, HaltKind::Teardown]
        );
        let recorded = rig.db.halt_history().unwrap().pop().unwrap().halt.reason;
        assert!(recorded.contains(&stuck), "{recorded}");
    }

    /// Every pod that could not be deleted is on record, once, however often the pass tries it again. Mutations:
    /// one `teardown` row for all pods and the second pod is not recorded; one row per attempt and the second pass
    /// adds two.
    #[test]
    fn every_stuck_pod_is_recorded_once() {
        let rig = Rig::new();
        let guard = rig.guard(policy(), roomy());
        let first = rent_expired_warm(&rig, &guard, "exec-a");
        let second = rent_expired_warm(&rig, &guard, "exec-b");

        fail_the_expired_deletes(&rig);
        rig.clock.set(rig.clock.get() + 600);
        fail_the_expired_deletes(&rig);

        let reasons: Vec<String> = rig
            .db
            .halt_history()
            .unwrap()
            .into_iter()
            .map(|row| row.halt.reason)
            .collect();
        assert_eq!(reasons.len(), 2, "{reasons:?}");
        for (pod, reason) in [first, second].iter().zip(&reasons) {
            assert!(reason.contains(pod.as_str()), "{reason}");
        }
    }

    /// After a drain the balance delta must match the ledger; a mismatch latches a halt.
    #[test]
    fn a_balance_delta_that_misses_the_ledger_latches_a_halt() {
        let rig = Rig::new();
        let guard = rig.guard(policy(), roomy());
        rig.create(&guard, "run-1").unwrap(); // reads balance 10.0 first
        rig.clock.set(rig.clock.get() + HOUR);
        rig.mock.state.lock().unwrap().balance = Some(9.78); // the 0.22 the pod accrued
        let (delta, ledger) = guard.settle(&rig).unwrap();
        assert!((delta - 0.22).abs() < 1e-9 && (ledger - 0.22).abs() < 1e-9);
        assert!(
            rig.db.spend_halt().unwrap().is_none(),
            "a matching delta latches nothing"
        );

        rig.mock.state.lock().unwrap().balance = Some(7.0); // 3 USD vanished
        guard.settle(&rig).unwrap();
        assert_eq!(
            rig.db.spend_halt().unwrap().unwrap().kind,
            HaltKind::Mismatch
        );
    }

    /// POOT-1672 (acceptance 1): Runpod posts pod charges to the balance in steps about every five minutes, and
    /// the final step can land several minutes after the pod is deleted. A mock whose balance sits flat for 280 s
    /// after teardown before posting the run's tail settles without latching a halt, and stops polling once the
    /// step lands. Mutation: set `settle_window` to zero (one immediate read) and a `mismatch` halt is latched.
    #[test]
    fn a_late_posting_balance_settles_without_a_halt() {
        let rig = Rig::new();
        let mock_clock = rig.clock.clone();
        {
            let mut state = rig.mock.state.lock().unwrap();
            state.gpu_price = 8.76;
            state.on_balance = Some(Box::new(move || {
                // Steps every ~5m 05s, final step 280 s (4.67 min) after teardown at 728 s.
                Some(match mock_clock.secs() {
                    ..305 => 50.0,
                    305..610 => 50.0 - 0.74,
                    610..1008 => 50.0 - 1.19,
                    _ => 50.0 - 1.77,
                })
            }));
        }
        let guard = rig.guard(
            SpendPolicy {
                budget_usd: 20.0,
                max_burn_usd_per_hour: 10.0,
                max_pod_age: Duration::from_secs(HOUR as u64),
            },
            roomy(),
        );

        let pod = rig.create(&guard, "run-1").unwrap();
        rig.at(728);
        guard.delete_pod(&pod.id).unwrap();
        let (delta, ledger) = guard.settle(&rig).unwrap();

        assert!(
            rig.db.spend_halt().unwrap().is_none(),
            "late posting inside the window must not latch: {:?}",
            rig.db.spend_halt().unwrap()
        );
        assert!((delta - 1.77).abs() < 1e-9, "{delta}");
        assert!((ledger - 8.76 * 728.0 / 3600.0).abs() < 1e-9, "{ledger}");
        assert_eq!(rig.clock.secs(), 728 + 285, "stopped once the step posted");
        rig.create(&guard, "run-2")
            .expect("the next run is admitted");
    }

    /// POOT-1672 (acceptance 2): a real mismatch still latches a human-cleared `mismatch` halt:
    /// - an immediate overspend above `ledger + tolerance` latches at once without waiting,
    /// - a late-posting step that overspends past `ledger + tolerance` latches as soon as it lands, and
    /// - an undercount whose missing charge still has not posted after `settle_window` latches when the window
    ///   ends.
    #[test]
    fn a_real_balance_mismatch_still_latches_a_human_cleared_halt() {
        let run_case = |balance_at: Box<dyn FnMut(i64) -> f64 + Send>| {
            let rig = Rig::new();
            let mock_clock = rig.clock.clone();
            {
                let mut state = rig.mock.state.lock().unwrap();
                state.gpu_price = 8.76;
                let mut balance_at = balance_at;
                state.on_balance = Some(Box::new(move || Some(balance_at(mock_clock.secs()))));
            }
            let guard = rig.guard(
                SpendPolicy {
                    budget_usd: 25.0,
                    max_burn_usd_per_hour: 10.0,
                    max_pod_age: Duration::from_secs(HOUR as u64),
                },
                roomy(),
            );
            let pod = rig.create(&guard, "run-1").unwrap();
            rig.at(728);
            guard.delete_pod(&pod.id).unwrap();
            let (delta, ledger) = guard.settle(&rig).unwrap();
            let reads = rig.mock.count("GET /v2/billing/balance");
            let halt = rig.db.spend_halt().unwrap();
            let next = rig.create(&guard, "run-2");
            let cleared_admits = if halt.is_some() {
                rig.db.clear_halt(rig.clock.get()).unwrap();
                rig.create(&guard, "run-2").is_ok()
            } else {
                false
            };
            (
                delta,
                ledger,
                rig.clock.secs(),
                reads,
                halt,
                next,
                cleared_admits,
            )
        };

        // 1. Immediate overspend: balance fell by 3.00 USD against 1.77 USD in the ledger.
        let (delta, _, ended_at, reads, halt, next, cleared_admits) =
            run_case(Box::new(|t| if t == 0 { 50.0 } else { 50.0 - 3.00 }));
        assert!((delta - 3.00).abs() < 1e-9);
        assert_eq!(ended_at, 728, "overspend latches without waiting");
        assert_eq!(
            reads, 2,
            "one read at create, one at settle, one refused before network"
        );
        assert_eq!(halt.unwrap().kind, HaltKind::Mismatch);
        assert!(matches!(
            refusal(&next.unwrap_err()),
            SpendRefusal::Halted {
                kind: HaltKind::Mismatch,
                ..
            }
        ));
        assert!(cleared_admits, "human clear lifts the latch");

        // 2. Late overspend: initial read undercounts (1.19), then the 80 s step drops total fall to 2.60 USD.
        let (delta, _, ended_at, _, halt, next, _) = run_case(Box::new(|t| match t {
            0 => 50.0,
            ..808 => 50.0 - 1.19,
            _ => 50.0 - 2.60,
        }));
        assert!((delta - 2.60).abs() < 1e-9);
        assert_eq!(
            ended_at,
            728 + 90,
            "stops as soon as the overspend step posts"
        );
        assert_eq!(halt.unwrap().kind, HaltKind::Mismatch);
        assert!(matches!(
            refusal(&next.unwrap_err()),
            SpendRefusal::Halted {
                kind: HaltKind::Mismatch,
                ..
            }
        ));

        // 3. Missing charge never posts inside `settle_window` (only after it): bounded wait, then latches.
        let window = SpendLimits::STANDARD.settle_window.as_secs() as i64;
        let (delta, _, ended_at, _, halt, next, _) = run_case(Box::new(move |t| match t {
            0 => 50.0,
            _ if t <= 728 + window => 50.0 - 1.19,
            _ => 50.0 - 1.77,
        }));
        assert!((delta - 1.19).abs() < 1e-9);
        assert_eq!(ended_at, 728 + window, "waited up to the bound and stopped");
        assert_eq!(halt.unwrap().kind, HaltKind::Mismatch);
        assert!(matches!(
            refusal(&next.unwrap_err()),
            SpendRefusal::Halted {
                kind: HaltKind::Mismatch,
                ..
            }
        ));
    }

    /// POOT-1672 review (Finding 2): `settle` polls up to 33 times across `settle_window`, so a transient 503 on
    /// `GET /v2/billing/balance` must retry within the window instead of discarding `first_balance`, while an
    /// outage across the whole window returns `Err` at the bound without latching a false `mismatch` halt.
    #[test]
    fn a_transient_balance_outage_during_settle_retries_within_the_window() {
        let policy = SpendPolicy {
            budget_usd: 25.0,
            max_burn_usd_per_hour: 10.0,
            max_pod_age: Duration::from_secs(HOUR as u64),
        };

        // 1. Transient 503 on the first settle poll and again mid-poll, then the step lands inside tolerance.
        let rig = Rig::new();
        let mock_clock = rig.clock.clone();
        {
            let mut state = rig.mock.state.lock().unwrap();
            state.gpu_price = 8.76;
            state.on_balance = Some(Box::new(move || match mock_clock.secs() {
                0 => Some(50.0),
                728 | 803 => None,
                ..1008 => Some(50.0 - 1.19),
                _ => Some(50.0 - 1.77),
            }));
        }
        let guard = rig.guard(policy, roomy());
        let pod = rig.create(&guard, "run-1").unwrap();
        rig.at(728);
        guard.delete_pod(&pod.id).unwrap();
        let (delta, ledger) = guard.settle(&rig).unwrap();
        assert!((delta - 1.77).abs() < 1e-9);
        assert!((ledger - 8.76 * 728.0 / 3600.0).abs() < 1e-9);
        assert_eq!(rig.clock.secs(), 728 + 285);
        assert!(rig.db.spend_halt().unwrap().is_none());

        // 2. Transient 503 mid-poll followed by an overspend still latches `HaltKind::Mismatch`.
        let rig = Rig::new();
        let mock_clock = rig.clock.clone();
        {
            let mut state = rig.mock.state.lock().unwrap();
            state.gpu_price = 8.76;
            state.on_balance = Some(Box::new(move || match mock_clock.secs() {
                0 => Some(50.0),
                728 => Some(50.0 - 1.19),
                743 => None,
                _ => Some(50.0 - 2.60),
            }));
        }
        let guard = rig.guard(policy, roomy());
        let pod = rig.create(&guard, "run-1").unwrap();
        rig.at(728);
        guard.delete_pod(&pod.id).unwrap();
        let (delta, _) = guard.settle(&rig).unwrap();
        assert!((delta - 2.60).abs() < 1e-9);
        assert_eq!(rig.clock.secs(), 728 + 30);
        assert_eq!(
            rig.db.spend_halt().unwrap().unwrap().kind,
            HaltKind::Mismatch
        );

        // 3. Persistent 503 across the rest of `settle_window`: stops at the bound with `Err` and no false latch.
        let window = SpendLimits::STANDARD.settle_window.as_secs() as i64;
        for initial_read_ok in [false, true] {
            let rig = Rig::new();
            let mock_clock = rig.clock.clone();
            {
                let mut state = rig.mock.state.lock().unwrap();
                state.gpu_price = 8.76;
                state.on_balance = Some(Box::new(move || match mock_clock.secs() {
                    0 => Some(50.0),
                    728 if initial_read_ok => Some(50.0 - 1.19),
                    _ => None,
                }));
            }
            let guard = rig.guard(policy, roomy());
            let pod = rig.create(&guard, "run-1").unwrap();
            rig.at(728);
            guard.delete_pod(&pod.id).unwrap();
            let err = guard.settle(&rig).unwrap_err();
            assert!(
                format!("{err:#}").contains("balance after the drain"),
                "{err:#}"
            );
            assert_eq!(rig.clock.secs(), 728 + window, "waited up to settle_window");
            assert!(
                rig.db.spend_halt().unwrap().is_none(),
                "unreadable balance must not latch a false mismatch halt"
            );
        }
    }

    /// SC-006, the guard's half: a 5xx, a dropped connection and an unreadable 201 each prove nothing, so the
    /// intent stays open under the pod's name, and no second create of the class is sent. Mutation: count 500
    /// in `refused_for_certain` and the first case closes the intent and sends a second POST.
    #[test]
    fn an_answer_that_proves_nothing_keeps_the_intent_open_and_blocks_the_class() {
        let answers: [(&str, Option<(u16, String)>); 4] = [
            (
                "500",
                Some(problem(
                    500,
                    "There are no instances available with the requested specifications",
                )),
            ),
            ("504", Some((504, "<html>gateway timeout</html>".into()))),
            ("unreadable 201", Some((201, "{\"id\":".into()))),
            ("no answer", None),
        ];
        for (case, answer) in answers {
            let rig = Rig::new();
            let guard = rig.guard(policy(), roomy());
            {
                let mut state = rig.mock.state.lock().unwrap();
                match answer {
                    Some(answer) => state.next_creates.push_back(answer),
                    None => state.drop_create = true,
                }
            }
            let error = rig.create(&guard, "run-1").unwrap_err();
            assert!(
                matches!(hold(&error), CreateHold::Ambiguous { intent: 1, .. }),
                "{case}: {error:#}"
            );
            assert_eq!(rig.open_ids(), [1], "{case}");
            assert!(rig.db.spend_halt().unwrap().is_none(), "{case}");

            rig.mock.state.lock().unwrap().drop_create = false;
            let error = rig.create(&guard, "run-1").unwrap_err();
            assert!(
                matches!(hold(&error), CreateHold::Blocked { intent: 1 }),
                "{case}: {error:#}"
            );
            let error = rig.create(&guard, "run-2").unwrap_err();
            assert!(
                matches!(hold(&error), CreateHold::Blocked { intent: 1 }),
                "{case}: another plan of the class waits too: {error:#}"
            );
            assert_eq!(rig.mock.count(POST), 1, "{case}");
        }
    }

    /// Each definite refusal closes its intent. 401, 402, 413 and 422 latch the halt no other candidate could
    /// escape; 400, 403 and 429 latch nothing. Mutation: drop a status from `refusal_halt` and its row is red.
    #[test]
    fn a_definite_refusal_closes_the_intent_and_latches_its_halt() {
        for (status, halt) in [
            (400, None),
            (401, Some(HaltKind::Key)),
            (402, Some(HaltKind::Payment)),
            (403, None),
            (413, Some(HaltKind::Contract)),
            (422, Some(HaltKind::Contract)),
            (429, None),
        ] {
            let rig = Rig::new();
            let guard = rig.guard(policy(), roomy());
            rig.mock.state.lock().unwrap().create = problem(status, "no");
            let error = rig.create(&guard, "run-1").unwrap_err();
            assert_eq!(
                error.downcast_ref::<CreateError>().map(|e| e.status),
                Some(status),
                "{error:#}"
            );
            assert!(rig.open_ids().is_empty(), "{status}");
            assert_eq!(
                rig.db.intent_outcome(1).unwrap(),
                IntentOutcome::Refused,
                "{status}"
            );
            assert_eq!(
                rig.db.spend_halt().unwrap().map(|h| h.kind),
                halt,
                "{status}"
            );
        }
    }

    /// An open intent's liability (its price over the maximum pod age) stays committed against the account's
    /// reserve for a create of another class, which is not blocked. It counts as spent in `settle`, capped at the
    /// maximum age. Mutations: drop the open intents from `committed`, or from `settle`'s ledger.
    #[test]
    fn an_open_intent_stays_committed_while_it_is_unresolved() {
        let rig = Rig::new();
        let guard = rig.guard(policy(), roomy());
        // Room for one 0.66 pod plus the reserve, not for two.
        rig.mock.state.lock().unwrap().balance = Some(2.0);
        rig.mock.state.lock().unwrap().drop_create = true;
        rig.create(&guard, "run-1").unwrap_err();
        assert_eq!(rig.db.open_intents().unwrap()[0].liability(), 0.22 * 3.0);

        rig.mock.state.lock().unwrap().drop_create = false;
        let error = create_for(&rig.db, &guard, "run-2", "NVIDIA A40").unwrap_err();
        assert!(
            matches!(refusal(&error), SpendRefusal::BelowReserve { committed, .. } if (*committed - 1.32).abs() < 1e-9),
            "0.66 stays committed beside the new 0.66: {error:#}"
        );
        assert_eq!(rig.mock.count(POST), 1);

        rig.mock.state.lock().unwrap().list_fails = true;
        rig.clock.set(rig.clock.get() + 10 * HOUR);
        let (_, ledger) = guard.settle(&rig).unwrap();
        assert!((ledger - 0.66).abs() < 1e-9, "{ledger}");
    }

    /// No list before [`RESOLVE_AFTER_SECS`] judges an intent. At that age a listed pod of its name is
    /// adopted at Runpod's price, and the age delete then reaches it. Mutations: judge at any age and the early
    /// tick reads the list; adopt at the catalog price and the price assertion is red.
    #[test]
    fn a_late_list_that_shows_the_pod_adopts_it() {
        let rig = Rig::new();
        let guard = rig.guard(policy(), roomy());
        rig.mock.state.lock().unwrap().drop_create = true;
        rig.create(&guard, "run-1").unwrap_err();
        rig.mock.state.lock().unwrap().pods = pod_page(&[("pod-9".to_string(), rig.name(1))]);

        rig.at(RESOLVE_AFTER_SECS - 1);
        guard.tick().unwrap();
        assert_eq!(rig.mock.count(LIST), 0, "too early to look");
        assert_eq!(rig.open_ids(), [1]);

        rig.at(RESOLVE_AFTER_SECS);
        assert_eq!(
            guard.intent_outcome(1).unwrap(),
            IntentOutcome::Created {
                pod_id: "pod-9".into(),
                price_per_hr: 0.25
            }
        );
        assert_eq!(rig.live_pod_ids(), ["pod-9"]);

        rig.at(3 * HOUR);
        guard.tick().unwrap();
        assert_eq!(
            rig.mock.count("DELETE /v2/pods/pod-9"),
            1,
            "adopted, then aged out from the time of its create"
        );
    }

    /// An intent is `absent` only after two successful lists [`MISS_SPACING_SECS`] apart that do not show its
    /// pod. A failed list says nothing, however old the intent is. Mutations: close on the first miss; drop the
    /// spacing; read a failed list as an empty one. Each closes the intent too early.
    #[test]
    fn an_intent_is_absent_only_after_two_spaced_lists_without_it() {
        let rig = Rig::new();
        let guard = rig.guard(policy(), roomy());
        rig.mock.state.lock().unwrap().drop_create = true;
        rig.create(&guard, "run-1").unwrap_err();

        rig.mock.state.lock().unwrap().list_fails = true;
        for secs in [RESOLVE_AFTER_SECS, RESOLVE_AFTER_SECS + HOUR] {
            rig.at(secs);
            assert_eq!(guard.intent_outcome(1).unwrap(), IntentOutcome::Open);
        }
        rig.mock.state.lock().unwrap().list_fails = false;

        let first = RESOLVE_AFTER_SECS + 2 * HOUR;
        for secs in [first, first + MISS_SPACING_SECS - 1] {
            rig.at(secs);
            assert_eq!(
                guard.intent_outcome(1).unwrap(),
                IntentOutcome::Open,
                "one miss, or two closer than the spacing"
            );
        }
        rig.at(first + MISS_SPACING_SECS);
        assert_eq!(guard.intent_outcome(1).unwrap(), IntentOutcome::Absent);
        assert!(rig.live_pod_ids().is_empty());
        rig.mock.state.lock().unwrap().drop_create = false;
        rig.create(&guard, "run-1")
            .expect("the class is free again");
    }

    /// A list is dated when it is requested. The tick reads the account's limits first, and a slow answer there
    /// must not date the list back: two lists made a second apart would count as two spaced observations and
    /// close the intent early. Mutation: pass the time the tick began as the list's time.
    #[test]
    fn a_list_is_dated_when_it_is_requested_not_when_the_tick_began() {
        let rig = Rig::new();
        let slow = Arc::new(AtomicI64::new(0));
        let (clock, delay) = (rig.clock.clone(), Arc::clone(&slow));
        let guard = SpendGuard::new(
            RunPod::with_base("key".into(), rig.mock.base.clone()).unwrap(),
            &rig.db,
            policy(),
            roomy(),
            move || clock.get() + delay.load(Ordering::SeqCst),
        );
        rig.mock.state.lock().unwrap().drop_create = true;
        rig.create(&guard, "run-1").unwrap_err();

        // The tick begins when the intent falls due, and its limits read takes 100 s.
        let taken = Arc::clone(&slow);
        rig.mock.state.lock().unwrap().on_limits =
            Some(Box::new(move || taken.store(100, Ordering::SeqCst)));
        rig.at(RESOLVE_AFTER_SECS);
        guard.tick().unwrap();

        // Another observer lists one second after that list.
        rig.at(RESOLVE_AFTER_SECS + 1);
        assert_eq!(guard.intent_outcome(1).unwrap(), IntentOutcome::Open);
        assert_eq!(rig.mock.count(LIST), 2);
    }

    /// An absent create counts against the breakers: a run whose creates keep going unanswered stops. Mutation:
    /// count only `open` and `created` intents and the second create is sent.
    #[test]
    fn an_absent_create_still_counts_against_the_breaker() {
        let rig = Rig::new();
        let guard = rig.guard(
            policy(),
            SpendLimits {
                max_creates_per_plan: 1,
                ..roomy()
            },
        );
        rig.mock.state.lock().unwrap().drop_create = true;
        rig.create(&guard, "run-1").unwrap_err();
        for secs in [RESOLVE_AFTER_SECS, RESOLVE_AFTER_SECS + MISS_SPACING_SECS] {
            rig.at(secs);
            guard.tick().unwrap();
        }
        assert!(rig.open_ids().is_empty());
        let error = rig.create(&guard, "run-1").unwrap_err();
        assert!(
            matches!(refusal(&error), SpendRefusal::Breaker(_)),
            "{error:#}"
        );
        assert_eq!(rig.mock.count(POST), 1);
    }

    /// Every create is sent under the name of its own intent, and a name is never handed out again, not even
    /// after the pod is gone. Mutation: name the pod by the run id and the two names are equal.
    #[test]
    fn every_create_is_sent_under_its_own_intent_name() {
        let rig = Rig::new();
        let guard = rig.guard(policy(), roomy());
        rig.mock.state.lock().unwrap().rented = Some(Vec::new());
        let first = rig.create(&guard, "run-1").unwrap();
        guard.delete_pod(&first.id).unwrap();
        rig.create(&guard, "run-1").unwrap();
        assert_eq!(rig.mock.rented()[0].1, rig.name(2));
        assert_eq!(first.name, rig.name(1));
        assert!(rig.open_ids().is_empty());
    }

    /// A guard whose database changed schema under it (a `state reset` while it ran) sends nothing. Mutation:
    /// drop the check in `reserve` and the create is sent.
    #[test]
    fn a_guard_under_a_changed_schema_creates_nothing() {
        let rig = Rig::new();
        let guard = rig.guard(policy(), roomy());
        rig.db.stamp_schema(99);
        let error = rig.create(&guard, "run-1").unwrap_err();
        assert!(
            matches!(refusal(&error), SpendRefusal::SchemaChanged),
            "{error:#}"
        );
        assert_eq!(rig.mock.count(POST), 0);
    }

    /// A 201 whose pod cannot be recorded is held like an unanswered create: the intent stays open under the
    /// pod's name, and the caller waits for the list instead of trying again. Mutation: return the database
    /// error as it is and the provision loop would count it as a capacity miss.
    #[test]
    fn a_created_pod_that_cannot_be_recorded_is_ambiguous() {
        let rig = Rig::new();
        let guard = rig.guard(policy(), roomy());
        rig.db.refuse_ledger_inserts();
        let error = rig.create(&guard, "run-1").unwrap_err();
        assert!(
            matches!(hold(&error), CreateHold::Ambiguous { intent: 1, .. }),
            "{error:#}"
        );
        assert_eq!(rig.open_ids(), [1]);
    }

    /// Two guards on one state database: the checks and the intent insert are one atomic step, so exactly one of
    /// two simultaneous creates passes a creates-per-hour breaker of one, in every round.
    #[test]
    fn two_guards_on_one_database_cannot_both_pass_a_breaker() {
        let mock = Mock::start();
        mock.state.lock().unwrap().balance = Some(100.0);
        let limits = SpendLimits {
            max_creates_per_hour: 1,
            ..roomy()
        };
        let wide = SpendPolicy {
            budget_usd: 100.0,
            ..policy()
        };
        for round in 0..10 {
            let path = std::env::temp_dir()
                .join(format!("poot-spend-race-{}-{round}.db", std::process::id()));
            let _ = std::fs::remove_file(&path);
            let path = path.to_string_lossy().into_owned();
            // Create the schema and mint the state id first: the race is about creates, not about opening.
            Db::open(&path).unwrap().pod_owner_prefix().unwrap();
            let gate = std::sync::Barrier::new(2);
            let outcomes: Vec<bool> = std::thread::scope(|scope| {
                let workers: Vec<_> = ["run-a", "run-b"]
                    .into_iter()
                    .map(|run| {
                        let (path, gate, base) = (&path, &gate, mock.base.clone());
                        scope.spawn(move || {
                            let db = Db::open(path).unwrap();
                            let guard = SpendGuard::new(
                                RunPod::with_base("key".into(), base).unwrap(),
                                &db,
                                wide,
                                limits,
                                || 1_000_000,
                            );
                            let owner = db.pod_owner_prefix().unwrap();
                            let env = HashMap::new();
                            gate.wait();
                            guard
                                .create_pod(&CreateSpec {
                                    owner: &owner,
                                    run_id: run,
                                    // Two classes, so only the breaker's atomicity can stop the second.
                                    class: run,
                                    image: "img",
                                    gpu_type_id: "NVIDIA GeForce RTX 3090",
                                    cloud_type: CloudType::Community,
                                    gpu_count: 1,
                                    container_disk_gb: 10,
                                    ports: &["22/tcp"],
                                    env: &env,
                                    network_volume_id: None,
                                    data_center_ids: &[],
                                })
                                .is_ok()
                        })
                    })
                    .collect();
                workers.into_iter().map(|w| w.join().unwrap()).collect()
            });
            assert_eq!(
                outcomes.iter().filter(|ok| **ok).count(),
                1,
                "round {round}: {outcomes:?}"
            );
        }
    }

    /// A plan that may hold a pod for `hours`, with budget room for it.
    fn holding(hours: u64) -> SpendPolicy {
        SpendPolicy {
            budget_usd: 100.0,
            max_pod_age: Duration::from_secs(hours * 3600),
            ..policy()
        }
    }

    /// POOT-1717 (acceptance): a pod's limit is its own, recorded by the create that rented it. The ticker of a
    /// plan that holds pods for 1 h runs beside a pod a 12 h plan rented and leaves it past that hour; the same
    /// ticker deletes it once the pod's own 12 h are over. Mutation: judge a pod by the ticking plan's
    /// `max_pod_age` and the first assertion is red.
    #[test]
    fn a_ticker_with_a_short_maximum_age_leaves_a_longer_pod_until_its_own_limit() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicI64, Ordering};

        let mock = Mock::start();
        let path =
            std::env::temp_dir().join(format!("poot-spend-limits-{}.db", std::process::id()));
        let _ = std::fs::remove_file(&path);
        let path = path.to_string_lossy().into_owned();
        let db = Db::open(&path).unwrap();
        let sweep = SpendGuard::new(
            RunPod::with_base("key".into(), mock.base.clone()).unwrap(),
            &db,
            holding(12),
            roomy(),
            || 1_000_000,
        );
        create_for(&db, &sweep, "run-sweep", CLASS).unwrap();

        let clock = Arc::new(AtomicI64::new(1_000_000 + 2 * HOUR));
        let ticker_clock = Arc::clone(&clock);
        let ticker = Ticker::start(
            path,
            RunPod::with_base("key".into(), mock.base.clone()).unwrap(),
            holding(1),
            roomy(),
            Duration::from_millis(10),
            move || ticker_clock.load(Ordering::SeqCst),
        );
        // Three more reads of the account's limits: two whole ticks ran since the call.
        let ticked = || {
            let from = mock.count("GET /v2/account/limits");
            for _ in 0..1000 {
                if mock.count("GET /v2/account/limits") >= from + 3 {
                    return;
                }
                std::thread::sleep(Duration::from_millis(10));
            }
            panic!("the ticker stopped ticking");
        };
        ticked();
        assert_eq!(mock.count(DELETE_POD_1), 0, "two hours into its twelve");

        clock.store(1_000_000 + 12 * HOUR - 1, Ordering::SeqCst);
        ticked();
        assert_eq!(mock.count(DELETE_POD_1), 0, "a second short of its limit");

        clock.store(1_000_000 + 12 * HOUR, Ordering::SeqCst);
        ticked();
        assert_eq!(mock.count(DELETE_POD_1), 1, "past its own limit");
        drop(ticker);
        assert!(db.spend_live_pods().unwrap().is_empty());
    }

    /// The other way round: a pod a 1 h plan rented is deleted at its own limit by the tick of a plan that holds
    /// pods for 12 h. Mutation: judge a pod by the ticking plan's `max_pod_age` and it lives eleven hours too long.
    #[test]
    fn a_pod_past_its_own_limit_is_deleted_by_a_longer_plans_tick() {
        let rig = Rig::new();
        let short = rig.guard(holding(1), roomy());
        rig.create(&short, "run-short").unwrap();
        let long = rig.guard(holding(12), roomy());
        rig.at(HOUR - 1);
        long.tick().unwrap();
        assert_eq!(rig.mock.count(DELETE_POD_1), 0);
        rig.at(HOUR);
        long.tick().unwrap();
        assert_eq!(rig.mock.count(DELETE_POD_1), 1);
    }

    /// The reserve counts what each live pod may still bill up to that pod's own limit: a 1 h plan cannot rent
    /// into the money a 12 h pod is still owed (0.22 per hour, 2.64 USD). Mutation: count live pods up to the
    /// creating plan's `max_pod_age` and the create goes through.
    #[test]
    fn the_reserve_counts_each_live_pod_up_to_its_own_limit() {
        let rig = Rig::new();
        let long = rig.guard(holding(12), roomy());
        create_for(&rig.db, &long, "run-long", "long").unwrap();
        rig.mock.state.lock().unwrap().balance = Some(3.0);
        let short = rig.guard(holding(1), roomy());

        let error = create_for(&rig.db, &short, "run-short", "short").unwrap_err();

        let SpendRefusal::BelowReserve { committed, .. } = refusal(&error) else {
            panic!("{error:#}");
        };
        assert!((committed - (2.64 + 0.22)).abs() < 1e-9, "{committed}");
        assert_eq!(rig.mock.count(POST), 1);
    }

    /// `settle` charges another plan's unresolved create up to that create's own limit: two hours in, a 12 h
    /// create has billed two hours also in the eyes of a 1 h plan. Mutation: cap it at the settling plan's
    /// `max_pod_age` and the ledger comes out one hour short.
    #[test]
    fn an_unresolved_create_of_another_plan_is_charged_up_to_its_own_limit() {
        let rig = Rig::new();
        let short = rig.guard(holding(1), roomy());
        let long = rig.guard(holding(12), roomy());
        rig.mock.state.lock().unwrap().drop_create = true;
        create_for(&rig.db, &long, "run-long", "long").unwrap_err();
        rig.mock.state.lock().unwrap().drop_create = false;
        create_for(&rig.db, &short, "run-short", "short").unwrap();

        rig.at(2 * HOUR);
        rig.mock.state.lock().unwrap().balance = Some(10.0 - 2.0 * (0.22 + 0.22));
        let (_, ledger) = short.settle(&rig).unwrap();

        assert!((ledger - 2.0 * (0.22 + 0.22)).abs() < 1e-9, "{ledger}");
    }

    /// A tick that runs while a claim is moving a pod's limit waits for it: it never deletes the pod by the limit
    /// the claim is replacing. Mutation: read the live pods of `pods_to_delete` outside the write lock.
    #[test]
    fn a_tick_waits_for_the_claim_that_is_moving_a_limit() {
        let mock = Mock::start();
        let path = std::env::temp_dir().join(format!("poot-spend-claim-{}.db", std::process::id()));
        let _ = std::fs::remove_file(&path);
        let path = path.to_string_lossy().into_owned();
        let db = Db::open(&path).unwrap();
        let client = || RunPod::with_base("key".into(), mock.base.clone()).unwrap();
        let renter = SpendGuard::new(client(), &db, holding(1), roomy(), || 1_000_000);
        create_for(&db, &renter, "run-1", CLASS).unwrap();

        let mut ticking = None;
        db.spend_atomically(|| {
            db.spend_claim_pod("pod-1", "run-2", 1_000_000, 1_000_000 + 12 * HOUR)?;
            let (path, rp) = (path.clone(), client());
            ticking = Some(std::thread::spawn(move || {
                let db = Db::open(&path).unwrap();
                SpendGuard::new(rp, &db, holding(1), roomy(), || 1_000_000 + 2 * HOUR).tick()
            }));
            // Long enough for a tick that does not wait to have read the old limit and sent its delete.
            std::thread::sleep(Duration::from_millis(500));
            assert_eq!(mock.count(DELETE_POD_1), 0, "deleted under the claim");
            Ok(())
        })
        .unwrap();
        ticking.unwrap().join().unwrap().unwrap();

        assert_eq!(mock.count(DELETE_POD_1), 0);
        assert_eq!(mock.count("GET /v2/account/limits"), 1, "the tick ran");
    }

    /// A pod of no GPU would be priced at nothing, so it could not be budgeted: it is refused before a create is
    /// recorded or sent. Mutation: judge the catalog's per-GPU price instead of the pod's.
    #[test]
    fn a_gpu_count_of_zero_rents_nothing() {
        let rig = Rig::new();
        let guard = rig.guard(policy(), roomy());
        let owner = rig.db.pod_owner_prefix().unwrap();
        let env = HashMap::new();

        let error = guard
            .create_pod(&CreateSpec {
                owner: &owner,
                run_id: "run-1",
                class: CLASS,
                image: "img",
                gpu_type_id: "NVIDIA GeForce RTX 3090",
                cloud_type: CloudType::Community,
                gpu_count: 0,
                container_disk_gb: 10,
                ports: &["22/tcp"],
                env: &env,
                network_volume_id: None,
                data_center_ids: &[],
            })
            .unwrap_err();

        assert!(
            matches!(refusal(&error), SpendRefusal::NoCatalogPrice { .. }),
            "{error:#}"
        );
        assert_eq!(rig.mock.count(POST), 0);
        assert!(rig.open_ids().is_empty());
    }

    /// A ledger row whose create recorded its create instant as its limit (and zero price) stops nothing else: a
    /// tick deletes it and leaves the others to their own limits, and the list pass and `halt --now` still act.
    #[test]
    fn a_create_that_recorded_no_rate_blocks_nothing() {
        let rig = Rig::new();
        let guard = rig.guard(policy(), roomy());
        rig.create(&guard, "run-1").unwrap();
        let intent = rig
            .db
            .insert_intent(
                &NewIntent {
                    plan_id: "run-zero",
                    class: "zero",
                    gpu: "NVIDIA GeForce RTX 3090",
                    cloud: "COMMUNITY",
                    rate: 0.0,
                    expires_at: rig.clock.get(),
                },
                rig.clock.get(),
            )
            .unwrap();
        rig.db
            .intent_created(intent, "pod-zero", 0.0, rig.clock.get())
            .unwrap();

        rig.at(60);
        guard.tick().unwrap();
        assert_eq!(rig.mock.count("DELETE /v2/pods/pod-zero"), 1);
        assert_eq!(rig.mock.count(DELETE_POD_1), 0, "inside its own limit");
        assert_eq!(rig.live_pod_ids(), ["pod-1"]);

        assert_eq!(halt_now(&rig.db, &guard, &SystemClock::start()).unwrap(), 1);
        assert_eq!(rig.mock.count(DELETE_POD_1), 1);
        record_gone_pods(&rig.db, &guard).unwrap();
    }

    /// The ticker runs `tick` on its own thread while the caller is blocked: a pod that passes its maximum age
    /// (by the injected clock) is deleted without the caller ever calling `tick`, and not before.
    #[test]
    fn the_ticker_ticks_while_the_main_thread_is_blocked() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicI64, Ordering};

        let mock = Mock::start();
        let path =
            std::env::temp_dir().join(format!("poot-spend-ticker-{}.db", std::process::id()));
        let _ = std::fs::remove_file(&path);
        let path = path.to_string_lossy().into_owned();
        let clock = Arc::new(AtomicI64::new(1_000_000));
        let db = Db::open(&path).unwrap();
        let main_clock = Arc::clone(&clock);
        let guard = SpendGuard::new(
            RunPod::with_base("key".into(), mock.base.clone()).unwrap(),
            &db,
            policy(),
            roomy(),
            move || main_clock.load(Ordering::SeqCst),
        );
        let owner = db.pod_owner_prefix().unwrap();
        let env = HashMap::new();
        guard
            .create_pod(&CreateSpec {
                owner: &owner,
                run_id: "run-1",
                class: CLASS,
                image: "img",
                gpu_type_id: "NVIDIA GeForce RTX 3090",
                cloud_type: CloudType::Community,
                gpu_count: 1,
                container_disk_gb: 10,
                ports: &["22/tcp"],
                env: &env,
                network_volume_id: None,
                data_center_ids: &[],
            })
            .unwrap();

        let ticker_clock = Arc::clone(&clock);
        let ticker = Ticker::start(
            path,
            RunPod::with_base("key".into(), mock.base.clone()).unwrap(),
            policy(),
            roomy(),
            Duration::from_millis(10),
            move || ticker_clock.load(Ordering::SeqCst),
        );
        let wait_for = |request: &str| {
            for _ in 0..500 {
                if mock.count(request) >= 1 {
                    return;
                }
                std::thread::sleep(Duration::from_millis(10));
            }
        };
        wait_for("GET /v2/account/limits");
        assert!(
            mock.count("GET /v2/account/limits") > 0,
            "the ticker has ticked"
        );
        assert_eq!(mock.count(DELETE_POD_1), 0, "the pod is not old yet");

        clock.fetch_add(3 * HOUR, Ordering::SeqCst);
        wait_for(DELETE_POD_1);
        assert_eq!(
            mock.count(DELETE_POD_1),
            1,
            "the ticker deleted the aged pod"
        );
        drop(ticker);
        assert!(db.spend_live_pods().unwrap().is_empty());
    }
}
