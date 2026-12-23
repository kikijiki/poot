//! Command handlers and the remote benchmark lifecycle.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::{Context, Result, anyhow, bail};

use crate::cli::{ImageArgs, LogsArgs, ReapArgs};
use crate::clock::{
    Clock, LISTING_GRACE_SECS, SystemClock, created_within_listing_grace, iso_from_secs, now_secs,
    secs_from_iso, secs_from_rfc3339_utc,
};
use crate::db::OwnerLiveness;
use crate::db::{Db, ExecOwner, HaltKind, PodOwnerPrefix, ReapProtection};
use crate::logging::{list_logs, log, logs_dir, read_log_tail, run_streaming, set_log_sink};
use crate::runpod::{CreateSpec, MAX_POD_AGE, Pod, RunPod, is_unauthorized, resolve_intents};

mod build;
mod commands;
mod exec;
mod pods;
mod reconcile;
mod run;
mod state_reset;
mod watchdog;

use build::{
    build_poot_runner, build_workspace_pod_binary, patchelf_for_pod, patchelf_named_for_pod,
};
pub(crate) use commands::*;
pub(crate) use exec::*;
pub(crate) use pods::*;
pub(crate) use reconcile::*;
pub(crate) use run::*;
pub(crate) use state_reset::cmd_state_reset;
pub(crate) use watchdog::*;

#[cfg(test)]
mod tests;
