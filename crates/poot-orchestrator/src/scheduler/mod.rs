//! Pool of one and continuous scheduler service (ADR-0121 stage 2, design 4.1-4.5, 5, 8.2, 9.6).

pub(crate) mod client;
pub(crate) mod decide;
pub(crate) mod engine;
pub(crate) mod exec_log;
pub(crate) mod leader;
pub(crate) mod transfers;

pub(crate) use client::{cmd_exec_pool, cmd_hold, cmd_release, cmd_scheduler};
pub(crate) use decide::{DEFAULT_IDLE_TTL_SECS, SchedulerPolicy};
pub(crate) use engine::{ActionBoundary, PodShellFactory, Scheduler, SchedulerConfig};
pub(crate) use leader::{LeaderAcquire, acquire_leader};
pub(crate) use transfers::SimTransferPool;
