//! Scheduler leader election and the `Unknown` liveness rule (ADR-0121, design 4.4, SC-016).
//!
//! One `scheduler` row records the leader's [`ExecOwner`] identity and latest heartbeat (unix seconds),
//! mirrored into `state_meta['scheduler_heartbeat_unix']` so `watchdog` reads one heartbeat.
//!
//! Takeover rules:
//! - Empty row or matching owner: acquire / renew.
//! - Different owner with [`OwnerLiveness::Live`]: refuse to start (never two leaders).
//! - Different owner with [`OwnerLiveness::Dead`]: take over atomically.
//! - Different owner with [`OwnerLiveness::Unknown`]: NEVER take over. When the heartbeat is stale
//!   (`now - heartbeat_at > LEADER_STALE_SECS`), latch [`HaltKind::LeaderUnknown`] (refusing creates and
//!   extensions while leaving existing pods to their deadlines and the watchdog) and refuse to schedule.

use anyhow::Result;

use crate::db::runs::OwnerLiveness;
use crate::db::{Db, ExecOwner, HaltKind, SchedulerLeader};

/// How old a recorded leader heartbeat must be before an [`OwnerLiveness::Unknown`] holder triggers
/// [`HaltKind::LeaderUnknown`] instead of a plain refusal (3 minutes = 6 missed 30 s scheduler ticks).
pub(crate) const LEADER_STALE_SECS: i64 = 3 * 60;

/// Outcome of attempting to acquire the singleton scheduler leader row.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum LeaderAcquire {
    /// This process now owns the leader row (freshly acquired, renewed, or taken over from a dead holder).
    Acquired {
        took_over_dead: Option<SchedulerLeader>,
    },
    /// Another live (or `Unknown` with a fresh heartbeat) process owns the leader row; caller must exit.
    RefusedHeld { holder: SchedulerLeader },
    /// An `Unknown` holder (another or unreadable pid namespace) has a stale heartbeat: never taken over,
    /// [`HaltKind::LeaderUnknown`] is latched, caller must refuse to schedule.
    LatchedUnknown { holder: SchedulerLeader },
}

/// Attempt to acquire the singleton scheduler leader row atomically at `now` (unix seconds), evaluating any
/// existing holder's liveness with `liveness`.
pub(crate) fn acquire_leader(
    db: &Db,
    me: &ExecOwner,
    now: i64,
    liveness: impl Fn(&ExecOwner) -> OwnerLiveness,
) -> Result<LeaderAcquire> {
    db.spend_atomically(|| {
        let Some(existing) = db.scheduler_leader()? else {
            db.write_scheduler_leader(me, now, now)?;
            return Ok(LeaderAcquire::Acquired {
                took_over_dead: None,
            });
        };
        if existing.owner == *me {
            db.write_scheduler_leader(me, existing.started_at, now)?;
            return Ok(LeaderAcquire::Acquired {
                took_over_dead: None,
            });
        }
        match liveness(&existing.owner) {
            OwnerLiveness::Dead => {
                db.write_scheduler_leader(me, now, now)?;
                Ok(LeaderAcquire::Acquired {
                    took_over_dead: Some(existing),
                })
            }
            OwnerLiveness::Live => Ok(LeaderAcquire::RefusedHeld { holder: existing }),
            OwnerLiveness::Unknown => {
                if now - existing.heartbeat_at > LEADER_STALE_SECS {
                    let reason = format!(
                        "scheduler leader pid {} on {} ({}) has unknown liveness and stale heartbeat ({}s old); \
                         refusing takeover, leaving live pods to their deadlines and watchdog",
                        existing.owner.pid,
                        existing.owner.hostname,
                        existing.owner.pid_ns,
                        now - existing.heartbeat_at,
                    );
                    db.latch_halt(HaltKind::LeaderUnknown, &reason, now)?;
                    Ok(LeaderAcquire::LatchedUnknown { holder: existing })
                } else {
                    Ok(LeaderAcquire::RefusedHeld { holder: existing })
                }
            }
        }
    })
}

/// Renew the leader heartbeat (both `scheduler.heartbeat_at` and `state_meta['scheduler_heartbeat_unix']`)
/// fenced on `me`. Returns `false` if this process no longer owns the leader row.
pub(crate) fn renew_leader(db: &Db, me: &ExecOwner, now: i64) -> Result<bool> {
    db.spend_atomically(|| db.renew_scheduler_heartbeat(me, now))
}

/// Release the singleton leader row on clean shutdown, fenced on `me`.
pub(crate) fn release_leader(db: &Db, me: &ExecOwner) -> Result<bool> {
    db.spend_atomically(|| db.release_scheduler_leader(me))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn owner(pid: i64, ns: &str) -> ExecOwner {
        ExecOwner {
            hostname: "host-a".to_string(),
            pid,
            boot_id: "boot-1".to_string(),
            start_ticks: format!("{}", pid * 10),
            pid_ns: ns.to_string(),
        }
    }

    /// SC-016 unit contract: live holder refuses; dead holder transfers cleanly; unknown holder with stale
    /// heartbeat NEVER transfers and latches `leader-unknown` halt (no deadlock, no two leaders).
    #[test]
    fn leader_election_enforces_live_dead_and_unknown_rules() {
        let db = Db::open(":memory:").unwrap();
        let a = owner(100, "pid:[1]");
        let b = owner(200, "pid:[1]");
        let c = owner(300, "pid:[999]");
        let t0 = 1_800_000_000;

        // Fresh DB -> A acquires and mirrors heartbeat to state_meta for watchdog.
        assert_eq!(
            acquire_leader(&db, &a, t0, |_| OwnerLiveness::Dead).unwrap(),
            LeaderAcquire::Acquired {
                took_over_dead: None
            }
        );
        assert_eq!(db.scheduler_heartbeat().unwrap(), Some(t0));

        // B sees A live -> refused, A keeps leader row.
        assert!(matches!(
            acquire_leader(&db, &b, t0 + 30, |_| OwnerLiveness::Live).unwrap(),
            LeaderAcquire::RefusedHeld { ref holder } if holder.owner == a
        ));
        assert_eq!(db.scheduler_leader().unwrap().unwrap().owner, a);

        // C sees A unknown with fresh heartbeat -> refused without takeover and without halt.
        assert!(matches!(
            acquire_leader(&db, &c, t0 + 60, |_| OwnerLiveness::Unknown).unwrap(),
            LeaderAcquire::RefusedHeld { ref holder } if holder.owner == a
        ));
        assert!(db.spend_halts().unwrap().is_empty());
        assert_eq!(db.scheduler_leader().unwrap().unwrap().owner, a);

        // C sees A unknown with stale heartbeat (> LEADER_STALE_SECS) -> NEVER takes over, latches leader-unknown!
        assert!(matches!(
            acquire_leader(&db, &c, t0 + LEADER_STALE_SECS + 1, |_| OwnerLiveness::Unknown).unwrap(),
            LeaderAcquire::LatchedUnknown { ref holder } if holder.owner == a
        ));
        assert_eq!(
            db.scheduler_leader().unwrap().unwrap().owner,
            a,
            "unknown holder must never be overwritten"
        );
        let halts = db.spend_halts().unwrap();
        assert_eq!(halts.len(), 1);
        assert_eq!(halts[0].kind, HaltKind::LeaderUnknown);

        // B sees A provably dead -> takes over cleanly.
        assert!(matches!(
            acquire_leader(&db, &b, t0 + 400, |_| OwnerLiveness::Dead).unwrap(),
            LeaderAcquire::Acquired {
                took_over_dead: Some(ref prev)
            } if prev.owner == a
        ));
        assert_eq!(db.scheduler_leader().unwrap().unwrap().owner, b);
        assert_eq!(db.scheduler_heartbeat().unwrap(), Some(t0 + 400));

        // Clean release clears the row only for B.
        assert!(!release_leader(&db, &a).unwrap());
        assert!(release_leader(&db, &b).unwrap());
        assert!(db.scheduler_leader().unwrap().is_none());
    }
}
