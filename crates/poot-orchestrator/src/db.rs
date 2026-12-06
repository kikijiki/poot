//! Durable run-state in SQLite. Every phase transition and per-model flag is committed, so a later
//! invocation can resume a sweep or reap the pod it recorded.
//!
//! Tables: `runs` (one row per sweep or exec, its pod, its phase), `model_runs` (per-model progress),
//! `pods` (worker records), `create_intents`, `ledger`, `pod_holders`, `budgets`, `plan_limits`,
//! `denied_candidates` and `halts` (the spend side). A create intent is committed before the create call,
//! so a pod can always be found again by its name.
//!
//! Ownership is split by semantic area (ADR 0096): `core` owns the `Db` handle, the schema and the version
//! gate, `reset` the one way to change schema, `runs` the sweep/exec run lifecycle, `pods` the worker records,
//! `intents` the create intents and `spend` the ledger and the halts.

use anyhow::{Context, Result, bail};
use rusqlite::{Connection, OptionalExtension, params};
use std::io::ErrorKind;

use crate::clock::now_iso;

mod core;
mod intents;
mod pods;
pub(crate) mod pool;
mod reset;
pub(crate) mod runs;
mod spend;

pub(crate) use core::{Db, SchemaFound};
pub(crate) use intents::{IntentOutcome, NewIntent, OpenIntent};
pub(crate) use pods::Pod;
pub(crate) use pool::{
    BackoffRow, GpuClassConfig, JobKind, JobState, Lease, LeaseState, OperationKind,
    OperationState, PodShapeSnapshot, PoolJob, PoolOperation, PoolPod, PoolPodState,
    SchedulerLeader,
};
pub(crate) use reset::{ResetFacts, ResetSource, Unanswered, stored_schema};
pub(crate) use runs::{
    ClaimAdmission, ClaimRefused, ExecOwner, ExecReapReport, OnClaimCommitted, PodClaim,
    ReapProtection, Run,
};
pub(crate) use spend::{ClearHaltOutcome, Halt, HaltKind, LedgerPod, PlanBurn, PodStop};

/// Every pod this orchestrator creates is named `poot-orch-<state id>-i<create intent id>`.
const POD_NAME_PREFIX: &str = "poot-orch-";

/// The schema version this build writes. A database with another version is refused (no migrations):
/// `state reset` is the only way to change it.
pub(crate) const SCHEMA_VERSION: i64 = 10;

/// The name prefix of every pod created against one state database: the only thing `reap` selects by.
///
/// Its field is private to this module and it is built only from a state database's own id
/// ([`Db::pod_owner_prefix`], or `state reset` reading the id it is about to carry over), so a pod name
/// cannot be built under a prefix no state database minted. A pod created under any other name (the old
/// `poot-batch-` pods were) is invisible to `reap` and leaks.
///
/// A string is not a prefix:
///
/// ```compile_fail,E0277
/// use poot_orchestrator::PodOwnerPrefix;
///
/// let _: PodOwnerPrefix = "poot-batch-".into();
/// ```
///
/// and neither is one accepted where the create call wants it:
///
/// ```compile_fail,E0308
/// use poot_orchestrator::{CloudType, CreateSpec};
///
/// let env = std::collections::HashMap::new();
/// let _ = CreateSpec {
///     owner: &"poot-batch-",
///     run_id: "run-1",
///     class: "NVIDIA L40S",
///     image: "ghcr.io/kikijiki/poot-bench:latest",
///     gpu_type_id: "NVIDIA L40S",
///     cloud_type: CloudType::Secure,
///     gpu_count: 1,
///     container_disk_gb: 10,
///     ports: &["22/tcp"],
///     env: &env,
///     network_volume_id: None,
///     data_center_ids: &[],
///     min_cuda_version: None,
/// };
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PodOwnerPrefix(String);

impl PodOwnerPrefix {
    /// True when `pod_name` was created under this prefix.
    pub fn owns(&self, pod_name: &str) -> bool {
        pod_name.starts_with(&self.0)
    }

    /// The cloud name of the pod create intent `intent` asks for: unique in this database and never reused.
    pub fn intent_name(&self, intent: i64) -> String {
        format!("{}i{intent}", self.0)
    }

    fn of_state_id(state_id: &str) -> PodOwnerPrefix {
        PodOwnerPrefix(format!("{POD_NAME_PREFIX}{state_id}-"))
    }
}

impl std::fmt::Display for PodOwnerPrefix {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl Db {
    /// The identity of this state database: eight lowercase hex digits, minted the first time it is
    /// asked for and committed before this returns, so every later open of the same file sees the same
    /// value.
    ///
    /// Every pod the orchestrator creates carries it in its cloud name, so `reap` can tell this
    /// database's pods from another database's (worktrees and tests each have their own).
    pub(crate) fn state_id(&self) -> Result<String> {
        // INSERT OR IGNORE then SELECT: two processes minting at once converge on the row that won.
        self.conn.execute(
            "INSERT OR IGNORE INTO state_meta (key, value) VALUES ('state_id', ?1)",
            params![mint_state_id()],
        )?;
        Ok(self.conn.query_row(
            "SELECT value FROM state_meta WHERE key = 'state_id'",
            [],
            |row| row.get(0),
        )?)
    }
}

/// `state_meta` key storing the scheduler's latest heartbeat (unix seconds), read by `watchdog` (design 4.5).
pub(crate) const SCHEDULER_HEARTBEAT_KEY: &str = "scheduler_heartbeat_unix";

impl Db {
    /// Read the scheduler's latest heartbeat timestamp (unix seconds) from `state_meta`, if recorded.
    pub(crate) fn scheduler_heartbeat(&self) -> Result<Option<i64>> {
        let raw: Option<String> = self
            .conn
            .query_row(
                "SELECT value FROM state_meta WHERE key = ?1",
                params![SCHEDULER_HEARTBEAT_KEY],
                |row| row.get(0),
            )
            .optional()?;
        Ok(raw.and_then(|s| s.trim().parse::<i64>().ok()))
    }

    /// Record the scheduler's latest heartbeat timestamp (unix seconds) in `state_meta`.
    pub(crate) fn set_scheduler_heartbeat(&self, unix_secs: i64) -> Result<()> {
        self.conn.execute(
            "INSERT INTO state_meta (key, value) VALUES (?1, ?2)
             ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            params![SCHEDULER_HEARTBEAT_KEY, unix_secs.to_string()],
        )?;
        Ok(())
    }

    /// The prefix every pod created against this database carries. The state id is committed here, before
    /// the first create call, so a pod created and then lost to a crash is still named under a prefix
    /// `reap` can find.
    pub(crate) fn pod_owner_prefix(&self) -> Result<PodOwnerPrefix> {
        Ok(PodOwnerPrefix::of_state_id(&self.state_id()?))
    }

    /// Read this database's pod owner prefix without writing to `state_meta` (`None` when the database
    /// never minted a `state_id`). Used on signal teardown paths so a contending writer cannot delay `DELETE`
    /// by `busy_timeout`.
    pub(crate) fn existing_pod_owner_prefix(&self) -> Result<Option<PodOwnerPrefix>> {
        let state_id: Option<String> = self
            .conn
            .query_row(
                "SELECT value FROM state_meta WHERE key = 'state_id'",
                [],
                |row| row.get(0),
            )
            .optional()?;
        Ok(state_id.as_deref().map(PodOwnerPrefix::of_state_id))
    }
}

/// A fresh state id. `RandomState` is seeded from the OS per process, so this needs no extra dependency.
fn mint_state_id() -> String {
    use std::hash::{BuildHasher, Hasher};
    let bits = std::collections::hash_map::RandomState::new()
        .build_hasher()
        .finish();
    format!("{:08x}", bits as u32)
}

#[cfg(test)]
mod tests;
