//! Local process ownership identity (`ExecOwner`, `OwnerLiveness`) and pool-based reap protection
//! (POOT-1350, ADR-0121 design 4.4 & 8.2).

use std::io::ErrorKind;

use rusqlite::{OptionalExtension, params};

use super::{Db, Result, now_iso};

/// Typed errors reading local process ownership identity from `/proc`.
#[derive(Debug, thiserror::Error)]
pub(crate) enum OwnerError {
    #[error("read local boot id")]
    ReadBootId(#[source] std::io::Error),
    #[error("read local pid namespace")]
    ReadPidNs(#[source] std::io::Error),
    #[error("read /proc/{pid}/stat")]
    ReadProcStat {
        pid: i64,
        #[source]
        source: std::io::Error,
    },
    #[error("invalid pid {pid}")]
    InvalidPid { pid: i64 },
    #[error("malformed /proc/{pid}/stat")]
    MalformedProcStat { pid: i64 },
    #[error("missing starttime in /proc/{pid}/stat")]
    MissingStartTime { pid: i64 },
    #[error("current process {pid} disappeared while reading start ticks")]
    CurrentProcessDisappeared { pid: i64 },
}

/// Identity of a local process (used for singleton scheduler leadership and active lease holders). A PID can be
/// reused, so the process start tick and boot id must also match before the owner counts as live. `/proc/<pid>`
/// only shows the processes of the reader's own pid namespace, so a pid is evidence of death only inside the
/// namespace the owner was recorded in.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ExecOwner {
    pub hostname: String,
    pub pid: i64,
    pub boot_id: String,
    pub start_ticks: String,
    /// Identity of the pid namespace the owner runs in (`pid:[inode]`, the `/proc/self/ns/pid` link).
    pub pid_ns: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum OwnerLiveness {
    /// The recorded owner is still the same local process.
    Live,
    /// The recorded owner is provably gone, or the PID now names a different process.
    Dead,
    /// Liveness cannot be proven safely (different host or pid namespace, or unreadable `/proc`).
    Unknown,
}

/// Final DB-side protection snapshot for one normal reap pass (design 8.2, invariant 2):
/// a pod of this database is an orphan unless an active `pods` row records it (not `reaping` or `terminated`)
/// or an open `create_intents` row names it.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct ReapProtection {
    pub pod_ids: Vec<String>,
    pub open_intent_names: Vec<String>,
}

impl ExecOwner {
    pub(crate) fn current() -> std::result::Result<Self, OwnerError> {
        let pid = std::process::id() as i64;
        Ok(Self {
            hostname: local_hostname(),
            pid,
            boot_id: local_boot_id()?,
            start_ticks: process_start_ticks(pid)?
                .ok_or(OwnerError::CurrentProcessDisappeared { pid })?,
            pid_ns: local_pid_ns()?,
        })
    }

    pub(crate) fn local_liveness(&self) -> OwnerLiveness {
        let hostname = local_hostname();
        if self.hostname != hostname {
            return OwnerLiveness::Unknown;
        }
        let boot_id = match local_boot_id() {
            Ok(id) => id,
            Err(_) => return OwnerLiveness::Unknown,
        };
        if self.boot_id != boot_id {
            return OwnerLiveness::Dead;
        }
        // A pid missing from /proc proves death only where the pid is visible: another or unreadable pid
        // namespace (a sandbox that keeps the host's hostname and boot id) can hide a live owner.
        match local_pid_ns() {
            Ok(ns) if ns == self.pid_ns => {}
            _ => return OwnerLiveness::Unknown,
        }
        process_start_liveness(process_start_ticks(self.pid), &self.start_ticks)
    }
}

fn local_pid_ns() -> std::result::Result<String, OwnerError> {
    Ok(std::fs::read_link("/proc/self/ns/pid")
        .map_err(OwnerError::ReadPidNs)?
        .to_string_lossy()
        .into_owned())
}

fn local_hostname() -> String {
    std::fs::read_to_string("/proc/sys/kernel/hostname")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .or_else(|| std::env::var("HOSTNAME").ok())
        .unwrap_or_else(|| "unknown".to_string())
}

fn local_boot_id() -> std::result::Result<String, OwnerError> {
    Ok(std::fs::read_to_string("/proc/sys/kernel/random/boot_id")
        .map_err(OwnerError::ReadBootId)?
        .trim()
        .to_string())
}

fn process_start_ticks(pid: i64) -> std::result::Result<Option<String>, OwnerError> {
    if pid <= 0 {
        return Err(OwnerError::InvalidPid { pid });
    }
    let stat = match std::fs::read_to_string(format!("/proc/{pid}/stat")) {
        Ok(stat) => stat,
        Err(e) if e.kind() == ErrorKind::NotFound => return Ok(None),
        Err(source) => return Err(OwnerError::ReadProcStat { pid, source }),
    };
    let (_, rest) = stat
        .rsplit_once(") ")
        .ok_or(OwnerError::MalformedProcStat { pid })?;
    let Some(start) = rest.split_whitespace().nth(19) else {
        return Err(OwnerError::MissingStartTime { pid });
    };
    Ok(Some(start.to_string()))
}

pub(crate) fn process_start_liveness(
    observed: std::result::Result<Option<String>, OwnerError>,
    expected_start_ticks: &str,
) -> OwnerLiveness {
    match observed {
        Ok(Some(ticks)) if ticks == expected_start_ticks => OwnerLiveness::Live,
        Ok(Some(_)) | Ok(None) => OwnerLiveness::Dead,
        Err(_) => OwnerLiveness::Unknown,
    }
}

impl Db {
    /// DB-side protection snapshot for one normal `reap` pass (design 8.2, invariant 2): every live pool pod
    /// (not `reaping` or `terminated`) and every open create intent pod name is protected.
    pub(crate) fn reap_protection(&self) -> Result<ReapProtection> {
        let mut stmt = self.conn.prepare(
            "SELECT id FROM pods
             WHERE status NOT IN ('terminated', 'reaping')
               AND pool_state NOT IN ('terminated', 'terminating')
             ORDER BY created_at, id",
        )?;
        let pod_ids = stmt
            .query_map([], |row| row.get(0))?
            .collect::<rusqlite::Result<Vec<String>>>()?;
        let open_intents = self.open_intents()?;
        let open_intent_names = if open_intents.is_empty() {
            Vec::new()
        } else {
            let owner = self.pod_owner_prefix()?;
            open_intents
                .into_iter()
                .map(|intent| owner.intent_name(intent.id))
                .collect()
        };
        Ok(ReapProtection {
            pod_ids,
            open_intent_names,
        })
    }

    /// Atomically claim an orphan pod `id` for deletion inside an `IMMEDIATE` transaction before sending
    /// `DELETE /v2/pods/{id}`. Returns `false` if the pod is protected by an active `pods` row (not
    /// `reaping`/`terminated`) or an open `create_intents` row.
    pub(crate) fn take_orphan_pod(&self, id: &str) -> Result<bool> {
        self.spend_atomically(|| {
            let status: Option<(String, String)> = self
                .conn
                .query_row(
                    "SELECT status, pool_state FROM pods WHERE id = ?1",
                    params![id],
                    |row| Ok((row.get(0)?, row.get(1)?)),
                )
                .optional()?;
            if let Some((ref st, ref pool_st)) = status
                && !matches!(st.as_str(), "reaping" | "terminated")
                && !matches!(pool_st.as_str(), "terminating" | "terminated")
            {
                return Ok(false);
            }
            if status.is_some() {
                self.conn.execute(
                    "UPDATE pods
                     SET status = 'reaping', pool_state = 'terminating', current_run = NULL, updated_at = ?2
                     WHERE id = ?1 AND status != 'terminated'",
                    params![id, now_iso()],
                )?;
            }
            Ok(true)
        })
    }

    /// Whether `pod_id` has an active lease whose recorded holder process is `Live` or `Unknown` (or a `hold`
    /// lease with no process holder while active), or a live/unknown scheduler leader owns the pool.
    /// Used by `watchdog` as the fallback when `scheduler_heartbeat_unix` is absent.
    pub(crate) fn pod_has_live_holder(
        &self,
        pod_id: &str,
        liveness: &impl Fn(&ExecOwner) -> OwnerLiveness,
    ) -> Result<bool> {
        let leases = self.active_leases()?;
        for lease in leases.iter().filter(|l| l.pod_id == pod_id) {
            if let Some(holder) = &lease.holder {
                if matches!(
                    liveness(holder),
                    OwnerLiveness::Live | OwnerLiveness::Unknown
                ) {
                    return Ok(true);
                }
            } else if lease.kind == crate::db::JobKind::Hold {
                return Ok(true);
            }
        }
        if let Some(leader) = self.scheduler_leader()?
            && matches!(
                liveness(&leader.owner),
                OwnerLiveness::Live | OwnerLiveness::Unknown
            )
        {
            return Ok(true);
        }
        Ok(false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A PID is not an identity: the recorded start tick is what distinguishes the owner from a process the
    /// kernel reused its PID for (leader election, reap, lease takeover and `state reset` all read this).
    #[test]
    fn local_process_identity_uses_start_ticks_not_pid_alone() {
        let current = ExecOwner::current().unwrap();
        assert_eq!(current.local_liveness(), OwnerLiveness::Live);

        let mut reused_pid = current;
        reused_pid.start_ticks.push('9');
        assert_eq!(
            reused_pid.local_liveness(),
            OwnerLiveness::Dead,
            "same PID with a different process start identity is not the original owner"
        );
    }

    /// A peer in another pid namespace (sandbox, container) shares hostname and boot id but its `/proc/<pid>`
    /// is invisible here: a missing pid there is no proof of death, so its pods and leases stay protected.
    #[test]
    fn an_owner_in_another_pid_namespace_is_never_dead() {
        let mut hidden = ExecOwner::current().unwrap();
        hidden.pid = i64::from(i32::MAX); // not visible in this namespace's /proc
        assert_eq!(
            hidden.local_liveness(),
            OwnerLiveness::Dead,
            "in the owner's own namespace a missing pid is proof of death"
        );
        hidden.pid_ns = "pid:[1]".into();
        assert_eq!(
            hidden.local_liveness(),
            OwnerLiveness::Unknown,
            "in another namespace the same missing pid proves nothing"
        );
        let mut live = ExecOwner::current().unwrap();
        live.pid_ns = "pid:[1]".into();
        assert_eq!(live.local_liveness(), OwnerLiveness::Unknown);
    }

    /// What each `/proc` reading may conclude: a match is live, a different start tick or a missing process is
    /// definitively dead, and anything that could not be read conservatively says nothing (a permission or I/O
    /// failure must never release pod protection).
    #[test]
    fn process_start_tick_failures_are_conservative_except_missing_process() {
        assert_eq!(
            process_start_liveness(Ok(Some("10".to_string())), "10"),
            OwnerLiveness::Live
        );
        assert_eq!(
            process_start_liveness(Ok(Some("11".to_string())), "10"),
            OwnerLiveness::Dead,
            "PID reuse with a different start tick is definitive"
        );
        assert_eq!(
            process_start_liveness(Ok(None), "10"),
            OwnerLiveness::Dead,
            "a missing /proc/<pid>/stat is definitive"
        );
        assert_eq!(
            process_start_liveness(Err(OwnerError::MalformedProcStat { pid: 10 }), "10"),
            OwnerLiveness::Unknown,
            "permission, I/O, and parse failures must not release pod protection"
        );
    }

    /// A stale leader (its recorded start tick no longer matches the live process) protects no pod, so the
    /// watchdog and `reap` may reclaim what it held; the matching leader protects the pool.
    #[test]
    fn pid_reuse_identity_mismatch_is_reclaimable() {
        let db = Db::open(":memory:").unwrap();
        let liveness = |owner: &ExecOwner| owner.local_liveness();

        let me = ExecOwner::current().unwrap();
        db.write_scheduler_leader(&me, 100, 200).unwrap();
        assert!(
            db.pod_has_live_holder("pod-1", &liveness).unwrap(),
            "the live leader owns the pool, so its pods are protected"
        );

        let mut reused = me;
        reused.start_ticks.push('9');
        db.write_scheduler_leader(&reused, 100, 200).unwrap();
        assert!(
            !db.pod_has_live_holder("pod-1", &liveness).unwrap(),
            "same pid, different start identity: the stale leader protects nothing, its pods are reclaimable"
        );
    }
}
