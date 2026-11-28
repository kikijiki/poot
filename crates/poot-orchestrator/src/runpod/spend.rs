//! The `SpendGuard`: the one way to create a pod.
//!
//! [`RunPod::create_pod`] is visible only inside the `runpod` module tree, so every create goes through
//! [`SpendGuard`]. Before a create the guard refuses when
//!
//! - a halt is latched (the durable latch in the state database, set by `poot-orchestrator halt`, by a 402, by a
//!   breaker or by a burn above the plan's maximum), or
//! - the catalog does not price the GPU (a pod without a price cannot be budgeted), or
//! - a breaker (creates per plan, creates per hour) is spent, or
//! - the per-plan budget cannot cover the pod's worst case (its price over the plan's maximum pod age), or
//! - the balance cannot be read, or `balance - committed` is below the reserve that pays for gathering and deleting
//!   every live pod plus a margin.
//!
//! After a create it refuses a pod whose answer carries no price (and deletes it). [`SpendGuard::tick`] reads the
//! account's spend rate, latches a halt above the plan's maximum burn, deletes pods past their maximum age and runs
//! the hard stop of a latched halt: creates stopped, a bounded time to gather, then every live pod deleted.
//! [`SpendGuard::settle`] compares the balance delta with the ledger once work is drained.
//!
//! Design: POOT-ADR-0121 review, finding 1 and card stage 0b. Create intents for ambiguous creates belong to the
//! revised design (stage 0a); the ledger row written before each create is the seam they will use.

use std::cell::Cell;
use std::sync::mpsc;
use std::thread::JoinHandle;
use std::time::Duration;

use anyhow::{Context, Result};

use super::{CatalogPrice, CreateError, CreateSpec, GpuCatalog, Pod, RunPod};
use crate::db::{Db, Halt, HaltKind, LedgerPod};
use crate::logging::log;
use crate::workflow::{PodApi, PodCreate};

/// What one plan may spend.
#[derive(Debug, Clone, Copy)]
pub(crate) struct SpendPolicy {
    /// The most this plan may spend in total (USD). Mandatory, no default, never renews.
    pub(crate) budget_usd: f64,
    /// A spend rate above this (USD per hour, account-wide) latches a halt.
    pub(crate) max_burn_usd_per_hour: f64,
    /// A pod is deleted when it is older than this, whatever else is going on.
    pub(crate) max_pod_age: Duration,
}

/// The fixed knobs of the guard. [`SpendLimits::STANDARD`] is what production runs with.
#[derive(Debug, Clone, Copy)]
pub(crate) struct SpendLimits {
    /// USD kept beyond the cost of gathering and deleting every live pod.
    pub(crate) reserve_margin_usd: f64,
    /// How long gathering and deleting a pod may take; the reserve pays for it, and a latched halt waits this long
    /// before it deletes.
    pub(crate) gather_window: Duration,
    /// Most creates one plan may make.
    pub(crate) max_creates_per_plan: u32,
    /// Most creates all plans together may make in one hour.
    pub(crate) max_creates_per_hour: u32,
    /// A balance delta may differ from the ledger by this fraction of the ledger (or `settle_floor_usd`).
    pub(crate) settle_tolerance: f64,
    pub(crate) settle_floor_usd: f64,
}

impl SpendLimits {
    pub(crate) const STANDARD: SpendLimits = SpendLimits {
        reserve_margin_usd: 1.0,
        gather_window: Duration::from_secs(30 * 60),
        max_creates_per_plan: 8,
        max_creates_per_hour: 6,
        settle_tolerance: 0.25,
        settle_floor_usd: 0.25,
    };
}

/// Why the guard refused to spend. Never a capacity miss: waiting does not fix it.
#[derive(Debug, thiserror::Error)]
pub(crate) enum SpendRefusal {
    #[error(
        "spend halt latched ({kind}: {reason}); creates stay refused until a human runs `poot-orchestrator halt --clear`"
    )]
    Halted { kind: HaltKind, reason: String },
    #[error("{gpu} in {cloud} has no catalog price, so the pod cannot be budgeted")]
    NoCatalogPrice { gpu: String, cloud: String },
    #[error("the created pod {pod_id} reported no price, so it cannot be budgeted: it was deleted")]
    NoPodPrice { pod_id: String },
    #[error("the balance could not be read, so nothing is created: {0}")]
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
    /// Unix seconds this guard was built: the ledger rows from then on are this process's spend.
    started_at: i64,
    /// The balance first read by this guard, the baseline of [`SpendGuard::settle`].
    first_balance: Cell<Option<f64>>,
}

fn hours(duration: Duration) -> f64 {
    duration.as_secs_f64() / 3600.0
}

/// What a ledger row has billed, at its price. An ambiguous create (no pod id) is charged as if its pod had
/// lived to the maximum age, because nothing else says when it ended.
fn accrued(pod: &LedgerPod, now: i64, max_pod_age: Duration) -> f64 {
    let mut end = pod.deleted_at.unwrap_or(now);
    if pod.pod_id.is_none() {
        end = end.min(pod.created_at + max_pod_age.as_secs() as i64);
    }
    pod.price_per_hr * (end - pod.created_at).max(0) as f64 / 3600.0
}

/// An ambiguous create is looked up in Runpod's list only after this long: the list lags a create, and the
/// create call itself times out after 60 s.
const AMBIGUOUS_GRACE_SECS: i64 = 120;

impl<'a> SpendGuard<'a> {
    pub(crate) fn new(
        rp: RunPod,
        db: &'a Db,
        policy: SpendPolicy,
        limits: SpendLimits,
        now: impl Fn() -> i64 + 'a,
    ) -> SpendGuard<'a> {
        let started_at = now();
        SpendGuard {
            rp,
            db,
            policy,
            limits,
            now: Box::new(now),
            started_at,
            first_balance: Cell::new(None),
        }
    }

    fn now(&self) -> i64 {
        (self.now)()
    }

    /// What a live pod may still bill before its maximum age.
    fn remaining_commitment(&self, pod: &LedgerPod, now: i64) -> f64 {
        let age = (now - pod.created_at).max(0) as f64;
        pod.price_per_hr * (hours(self.policy.max_pod_age) - age / 3600.0).max(0.0)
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

    /// The balance, or a refusal: a read that fails must not let a create through.
    fn read_balance(&self) -> Result<f64> {
        let balance = self
            .rp
            .balance()
            .map_err(|e| SpendRefusal::BalanceUnreadable(format!("{e:#}")))?;
        self.first_balance
            .set(self.first_balance.get().or(Some(balance)));
        Ok(balance)
    }

    /// The checks that read the ledger (halt, breakers, budget, reserve) and, when they pass, the intent insert,
    /// as one atomic step on the state database: two processes on one database cannot both pass the same
    /// room. `price` is what the new pod bills per hour, `balance` the account balance read just before.
    ///
    /// An intent keeps `pod_id` NULL until Runpod answers. A create that gets no answer stays that way: an
    /// *ambiguous* create. The ledger counts it conservatively as a pod of this class's catalog price that lives
    /// to the maximum age: it commits that money against the budget and the reserve, it is spent in
    /// [`SpendGuard::settle`], and [`SpendGuard::tick`] looks the pod up by name in Runpod's list, adopts it as a
    /// normal pod when it is there and drops the row when it is not.
    fn reserve(
        &self,
        plan: &str,
        pod_name: &str,
        price: f64,
        balance: f64,
        now: i64,
    ) -> Result<Result<i64, SpendRefusal>> {
        if let Err(refusal) = self.check_before_create(plan, price, balance, now)? {
            return Ok(Err(refusal));
        }
        Ok(Ok(self.db.spend_intent(plan, pod_name, price, now)?))
    }

    fn check_before_create(
        &self,
        plan: &str,
        price: f64,
        balance: f64,
        now: i64,
    ) -> Result<Result<(), SpendRefusal>> {
        if let Some(Halt { kind, reason, .. }) = self.db.spend_halt()? {
            return Ok(Err(SpendRefusal::Halted { kind, reason }));
        }
        if let Err(refusal) = self.check_breakers(plan, now)? {
            return Ok(Err(refusal));
        }
        let live = self.db.spend_live_pods()?;
        let new_commitment = price * hours(self.policy.max_pod_age);

        let mine = self.db.spend_pods(Some(plan), 0)?;
        let spent: f64 = mine
            .iter()
            .map(|pod| accrued(pod, now, self.policy.max_pod_age))
            .sum();
        let committed_plan: f64 = mine
            .iter()
            .filter(|pod| pod.deleted_at.is_none())
            .map(|pod| self.remaining_commitment(pod, now))
            .sum();
        if spent + committed_plan + new_commitment > self.policy.budget_usd {
            return Ok(Err(SpendRefusal::OverBudget {
                budget: self.policy.budget_usd,
                spent,
                committed: committed_plan,
                pod: new_commitment,
            }));
        }

        let committed: f64 = live
            .iter()
            .map(|pod| self.remaining_commitment(pod, now))
            .sum::<f64>()
            + new_commitment;
        let gather_cost: f64 = (live.iter().map(|pod| pod.price_per_hr).sum::<f64>() + price)
            * hours(self.limits.gather_window);
        let reserve = self.limits.reserve_margin_usd + gather_cost;
        if balance - committed < reserve {
            return Ok(Err(SpendRefusal::BelowReserve {
                balance,
                committed,
                reserve,
            }));
        }
        Ok(Ok(()))
    }

    /// Delete one ledger pod at Runpod and record it gone. A failed delete leaves it live in the ledger.
    fn delete_ledger_pod(&self, pod_id: &str) -> Result<()> {
        self.rp.delete_pod(pod_id)?;
        self.db.spend_pod_deleted(pod_id, self.now())
    }

    /// One look at the account, called from the provisioning and sweep loops: latch a halt above the maximum burn,
    /// delete pods past their maximum age, and run the hard stop of a latched halt (a bounded time to gather, then
    /// delete).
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
        let halt = self.db.spend_halt()?;
        let hard_stop = halt.as_ref().is_some_and(|halt| {
            halt.kind == HaltKind::Now
                || (halt.kind != HaltKind::Drain
                    && now >= halt.at + self.limits.gather_window.as_secs() as i64)
        });
        self.resolve_ambiguous(now)?;
        for (pod, pod_id) in self
            .db
            .spend_live_pods()?
            .into_iter()
            .filter_map(|pod| pod.pod_id.clone().map(|id| (pod, id)))
        {
            let age = (now - pod.created_at).max(0) as u64;
            let over_age = age >= self.policy.max_pod_age.as_secs();
            if !(hard_stop || over_age) {
                continue;
            }
            let why = if hard_stop {
                "the halt's gather window is over"
            } else {
                "it passed its maximum age"
            };
            log(format!("  deleting pod {pod_id}: {why}"));
            if let Err(e) = self.delete_ledger_pod(&pod_id) {
                log(format!(
                    "  pod {pod_id} was not deleted and may still be billing: {e:#}"
                ));
            }
        }
        Ok(())
    }

    /// Settle the ambiguous creates old enough to be in Runpod's list: a pod named like the create is adopted as
    /// a normal ledger pod, and a create with no such pod never rented one and leaves the ledger. A list that
    /// fails changes nothing.
    fn resolve_ambiguous(&self, now: i64) -> Result<()> {
        let ambiguous = self.db.spend_ambiguous(now - AMBIGUOUS_GRACE_SECS)?;
        if ambiguous.is_empty() {
            return Ok(());
        }
        let listed = match self.rp.list_pods() {
            Ok(listed) => listed,
            Err(e) => {
                log(format!(
                    "  ambiguous creates stay reserved, the list failed: {e:#}"
                ));
                return Ok(());
            }
        };
        // A listed pod answers one create. Rows are oldest first, so when one name repeats (several clouds in
        // one attempt, a resumed run id) the oldest row takes the first pod of that name that no row holds yet and
        // a row left without a pod rented nothing.
        let mut claimed: Vec<String> = self
            .db
            .spend_live_pods()?
            .into_iter()
            .filter_map(|row| row.pod_id)
            .collect();
        for row in ambiguous {
            let found = listed
                .iter()
                .find(|pod| pod.name == row.pod_name && !claimed.contains(&pod.id));
            match found {
                Some(pod) => {
                    let price = pod
                        .cost_per_hr
                        .filter(|cost| *cost > 0.0)
                        .unwrap_or(row.price_per_hr);
                    log(format!(
                        "  the create {} did rent pod {}",
                        row.pod_name, pod.id
                    ));
                    self.db.spend_adopt(row.id, &pod.id, price)?;
                    claimed.push(pod.id.clone());
                }
                None => {
                    log(format!("  the create {} rented nothing", row.pod_name));
                    self.db.spend_drop_ambiguous(row.id)?;
                }
            }
        }
        Ok(())
    }

    /// After a plan drains, compare what the balance lost with what the ledger says this process spent, and
    /// latch a halt when they differ by more than the tolerance. Returns the two figures `(balance delta, ledger)`.
    pub(crate) fn settle(&self) -> Result<(f64, f64)> {
        let now = self.now();
        let Some(first) = self.first_balance.get() else {
            return Ok((0.0, 0.0));
        };
        let last = self.rp.balance().context("balance after the drain")?;
        let delta = first - last;
        let ledger: f64 = self
            .db
            .spend_pods(None, self.started_at)?
            .iter()
            .map(|pod| accrued(pod, now, self.policy.max_pod_age))
            .sum();
        let tolerance = (ledger * self.limits.settle_tolerance).max(self.limits.settle_floor_usd);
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
        let now = self.now();
        self.refuse_if_halted()?;
        let price = self.catalog_price(spec)?;
        let balance = self.read_balance()?;
        let pod_name = spec.owner.pod_name(spec.run_id, spec.attempt);
        let intent = self
            .db
            .spend_atomically(|| self.reserve(spec.run_id, &pod_name, price, balance, now))?
            .map_err(anyhow::Error::new)?;
        let pod = match self.rp.create_pod(spec) {
            Ok(pod) => pod,
            Err(e) => {
                // An HTTP answer is a definite no: nothing was rented. A transport failure may have rented
                // a pod, so its intent stays and counts against the breakers.
                if let Some(refusal) = e.downcast_ref::<CreateError>() {
                    self.db.spend_intent_refused(intent)?;
                    if refusal.status == 402 {
                        self.latch(
                            HaltKind::Payment,
                            &format!("Runpod answered 402: {}", refusal.body),
                        )?;
                    }
                }
                return Err(e);
            }
        };
        let Some(reported) = pod.cost_per_hr.filter(|cost| *cost > 0.0) else {
            // The ledger keeps the catalog price until the delete is confirmed, so the pod stays budgeted.
            self.db.spend_intent_created(intent, &pod.id, price)?;
            self.delete_ledger_pod(&pod.id).with_context(|| {
                format!(
                    "pod {} reported no price and could not be deleted; it may be billing",
                    pod.id
                )
            })?;
            return Err(SpendRefusal::NoPodPrice { pod_id: pod.id }.into());
        };
        self.db.spend_intent_created(intent, &pod.id, reported)?;
        Ok(pod)
    }

    fn tick(&self) -> Result<()> {
        SpendGuard::tick(self)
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
        self.rp.delete_pod(id)?;
        self.db.spend_pod_deleted(id, self.now())
    }
}

/// How often the [`Ticker`] looks at the account while a command runs: well inside the gather window and the
/// minute-level granularity of Runpod's spend rate.
pub(crate) const TICK_INTERVAL: Duration = Duration::from_secs(60);

/// A background thread that calls [`SpendGuard::tick`] every `interval` until it is dropped, so the burn latch, the
/// maximum-age delete and the hard stop of a latched halt keep running while the main thread is blocked in a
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
    use std::rc::Rc;

    use super::*;
    use crate::runpod::mock::{Mock, POD_WITHOUT_PRICE};
    use crate::runpod::{CloudType, RunPod};

    const POST: &str = "POST /v2/pods";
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

    struct Rig {
        mock: Mock,
        db: Db,
        clock: Rc<Cell<i64>>,
    }

    impl Rig {
        fn new() -> Rig {
            Rig {
                mock: Mock::start(),
                db: Db::open(":memory:").unwrap(),
                clock: Rc::new(Cell::new(1_000_000)),
            }
        }

        fn guard(&self, policy: SpendPolicy, limits: SpendLimits) -> SpendGuard<'_> {
            let clock = Rc::clone(&self.clock);
            SpendGuard::new(
                RunPod::with_base("key".into(), self.mock.base.clone()).unwrap(),
                &self.db,
                policy,
                limits,
                move || clock.get(),
            )
        }

        fn create(&self, guard: &SpendGuard<'_>, run: &str) -> Result<Pod> {
            let owner = self.db.pod_owner_prefix().unwrap();
            let env = HashMap::new();
            guard.create_pod(&CreateSpec {
                owner: &owner,
                run_id: run,
                attempt: 1,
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

        assert!(rig.db.clear_halt().unwrap());
        rig.create(&guard, "run-1").unwrap();
        assert_eq!(rig.mock.count(POST), 1);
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
        rig.db.clear_halt().unwrap();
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

    /// A pod whose create answer carries no price is deleted and refused, not kept unpriced.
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

    /// After a drain the balance delta must match the ledger; a mismatch latches a halt.
    #[test]
    fn a_balance_delta_that_misses_the_ledger_latches_a_halt() {
        let rig = Rig::new();
        let guard = rig.guard(policy(), roomy());
        rig.create(&guard, "run-1").unwrap(); // reads balance 10.0 first
        rig.clock.set(rig.clock.get() + HOUR);
        rig.mock.state.lock().unwrap().balance = Some(9.78); // the 0.22 the pod accrued
        let (delta, ledger) = guard.settle().unwrap();
        assert!((delta - 0.22).abs() < 1e-9 && (ledger - 0.22).abs() < 1e-9);
        assert!(
            rig.db.spend_halt().unwrap().is_none(),
            "a matching delta latches nothing"
        );

        rig.mock.state.lock().unwrap().balance = Some(7.0); // 3 USD vanished
        guard.settle().unwrap();
        assert_eq!(
            rig.db.spend_halt().unwrap().unwrap().kind,
            HaltKind::Mismatch
        );
    }

    /// A create that gets no HTTP answer (a transport failure) may have rented a pod. The ledger counts it as a
    /// pod of the class's catalog price that lives to the maximum age: it commits that money against the plan
    /// budget (the second create is refused where, without the ambiguous one, it would pass), and it is spent in
    /// `settle`.
    #[test]
    fn an_ambiguous_create_stays_committed_at_the_catalog_price_times_the_max_age() {
        let rig = Rig::new();
        let guard = rig.guard(
            SpendPolicy {
                budget_usd: 1.0,
                ..policy()
            },
            roomy(),
        );
        rig.mock.state.lock().unwrap().drop_create = true;
        let error = rig.create(&guard, "run-1").unwrap_err();
        assert!(error.downcast_ref::<SpendRefusal>().is_none(), "{error:#}");
        let rows = rig.db.spend_live_pods().unwrap();
        assert_eq!(rows.len(), 1, "the intent stays");
        assert_eq!(rows[0].pod_id, None);
        assert_eq!(rows[0].price_per_hr, 0.22, "the catalog price");

        rig.mock.state.lock().unwrap().drop_create = false;
        let error = rig.create(&guard, "run-1").unwrap_err();
        assert!(
            matches!(refusal(&error), SpendRefusal::OverBudget { committed, .. } if (*committed - 0.66).abs() < 1e-9),
            "0.22 x 3 h stays committed: {error:#}"
        );
        assert_eq!(
            rig.mock.count(POST),
            1,
            "only the ambiguous create reached Runpod"
        );

        // Once past the maximum age it is spent, capped there however long ago it was.
        rig.clock.set(rig.clock.get() + 10 * HOUR);
        let (_, ledger) = guard.settle().unwrap();
        assert!((ledger - 0.66).abs() < 1e-9, "{ledger}");
    }

    /// `tick` finds an ambiguous create in Runpod's list by its pod name and adopts it as a normal pod (so the age
    /// delete can reach it), and drops one Runpod does not list. Nothing is decided inside the grace window.
    #[test]
    fn tick_resolves_an_ambiguous_create_by_pod_name() {
        let rig = Rig::new();
        let guard = rig.guard(policy(), roomy());
        rig.mock.state.lock().unwrap().drop_create = true;
        rig.create(&guard, "run-found").unwrap_err();
        rig.create(&guard, "run-lost").unwrap_err();
        let owner = rig.db.pod_owner_prefix().unwrap();

        guard.tick().unwrap();
        assert_eq!(
            rig.mock.count("GET /v2/pods"),
            0,
            "inside the grace window nothing is looked up"
        );
        assert_eq!(rig.db.spend_live_pods().unwrap().len(), 2);

        rig.mock.state.lock().unwrap().pods = format!(
            r#"{{"pods":[{{"id":"pod-9","name":"{}","status":"RUNNING","cost":0.25}}],"pagination":{{"hasNextPage":false,"nextCursor":null}}}}"#,
            owner.pod_name("run-found", 1)
        );
        rig.clock.set(rig.clock.get() + AMBIGUOUS_GRACE_SECS + 1);
        guard.tick().unwrap();
        let rows = rig.db.spend_live_pods().unwrap();
        assert_eq!(rows.len(), 1, "the lost create left the ledger");
        assert_eq!(rows[0].pod_id.as_deref(), Some("pod-9"));
        assert_eq!(
            rows[0].price_per_hr, 0.25,
            "Runpod's own price replaces the catalog's"
        );

        rig.clock.set(rig.clock.get() + 3 * HOUR);
        guard.tick().unwrap();
        assert_eq!(
            rig.mock.count("DELETE /v2/pods/pod-9"),
            1,
            "found by tick, then aged out"
        );
    }

    /// One pod name can stand for several ambiguous creates (the same run id and attempt tried in two clouds, or
    /// a resumed run). Rows are matched by intent id, never by name alone: one listed pod answers one row, the
    /// oldest, and the row left without a pod leaves the ledger. Mutation: key `spend_adopt` on the name again
    /// and the second row is adopted to the same pod.
    #[test]
    fn two_ambiguous_rows_with_one_name_are_matched_one_to_one() {
        let rig = Rig::new();
        let guard = rig.guard(policy(), roomy());
        rig.mock.state.lock().unwrap().drop_create = true;
        rig.create(&guard, "run-1").unwrap_err();
        rig.create(&guard, "run-1").unwrap_err(); // the same name again
        let owner = rig.db.pod_owner_prefix().unwrap();
        let name = owner.pod_name("run-1", 1);
        let page = |ids: &[&str]| {
            let pods: Vec<String> = ids
                .iter()
                .map(|id| {
                    format!(r#"{{"id":"{id}","name":"{name}","status":"RUNNING","cost":0.25}}"#)
                })
                .collect();
            format!(
                r#"{{"pods":[{}],"pagination":{{"hasNextPage":false,"nextCursor":null}}}}"#,
                pods.join(",")
            )
        };
        rig.clock.set(rig.clock.get() + AMBIGUOUS_GRACE_SECS + 1);

        rig.mock.state.lock().unwrap().pods = page(&["pod-a"]);
        guard.tick().unwrap();
        let rows = rig.db.spend_live_pods().unwrap();
        assert_eq!(
            rows.len(),
            1,
            "one pod answers one row; the other rented nothing"
        );
        assert_eq!(rows[0].pod_id.as_deref(), Some("pod-a"));

        // Two pods under one name answer two rows, each its own pod.
        rig.mock.state.lock().unwrap().drop_create = true;
        rig.create(&guard, "run-1").unwrap_err();
        rig.create(&guard, "run-1").unwrap_err();
        rig.clock.set(rig.clock.get() + AMBIGUOUS_GRACE_SECS + 1);
        rig.mock.state.lock().unwrap().pods = page(&["pod-a", "pod-b", "pod-c"]);
        guard.tick().unwrap();
        let mut ids: Vec<String> = rig
            .db
            .spend_live_pods()
            .unwrap()
            .into_iter()
            .filter_map(|row| row.pod_id)
            .collect();
        ids.sort();
        assert_eq!(ids, ["pod-a", "pod-b", "pod-c"]);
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
                                    attempt: 1,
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
                attempt: 1,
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
