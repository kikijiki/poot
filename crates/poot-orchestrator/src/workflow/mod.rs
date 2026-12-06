//! Command handlers and the remote benchmark lifecycle.

use std::collections::HashMap;
use std::fmt;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, anyhow, bail};

use crate::cli::CloudChoice;
use crate::cli::{ExecArgs, ImageArgs, LogsArgs, RunArgs};
use crate::clock::{
    Clock, LISTING_GRACE_SECS, SystemClock, Timestamp, created_within_listing_grace, iso_from_secs,
    new_exec_run_id, now_iso, now_secs, secs_from_iso, secs_from_rfc3339_utc,
};
use crate::cuda::CudaVersion;
use crate::db::runs::OwnerLiveness;
use crate::db::{
    ClaimAdmission, ClaimRefused, Db, ExecOwner, ExecReapReport, ExpiredWarm, HaltKind,
    IntentOutcome, PodClaim, PodOwnerPrefix, ReapProtection, Run, WarmExec,
};
use crate::gather;
use crate::hardware;
use crate::heal::{
    self, Cancelled, Cursor, Healing, HostFault, LocalFault, Outcome, PodLost, Replacement,
    SetupFault, Unrecoverable,
};
use crate::hf;
use crate::image_resolve::{
    DigestResolver, ImageLabels, RegistryV2Resolver, image_min_cuda, pin_image, pinned_digest,
};
use crate::logging::{list_logs, log, logs_dir, read_log_tail, run_streaming, set_log_sink};
use crate::manifest::{Model, parse_manifest_models, select_models};
use crate::runpod::{
    CandidateDenied, CatalogPrice, CloudType, CreateError, CreateHold, CreateSpec, GpuCatalog,
    MAX_POD_AGE, Pod, PodNotFound, PodSsh, PodStatus, RunPod, SpendGuard, SpendLimits, SpendPolicy,
    SpendRefusal, TICK_INTERVAL, Ticker, gpu_class, is_rate_limited, is_unauthorized,
    resolve_intents,
};
use crate::ssh::{self, Remote, SSH_UNREACHABLE};

mod build;
mod commands;
mod exec;
mod pods;
mod provision;
mod reconcile;
mod run;
mod setup;
mod state_reset;
mod sweep;
mod watchdog;

use build::{build_poot_runner, patchelf_for_pod};
pub(crate) use commands::*;
pub(crate) use exec::*;
pub(crate) use pods::*;
pub(crate) use provision::*;
pub(crate) use reconcile::*;
pub(crate) use run::*;
pub(crate) use setup::*;
pub(crate) use state_reset::cmd_state_reset;
use sweep::{SSH_GRACE, Watch, gather, postprocess, stop_sweep_command, sweep};
pub(crate) use watchdog::*;

#[cfg(test)]
mod tests;
