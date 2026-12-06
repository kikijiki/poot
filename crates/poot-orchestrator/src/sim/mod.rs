//! Simulated world for deterministic, OpenAPI-validated testing and `--simulate` dry runs (ADR-0121 stage 1,
//! design Section 9).
//!
//! Ships in the production binary behind [`SimEnv`], which carries no API key field, never reads
//! `RUNPOD_API_KEY`, and refuses any non-loopback base URL.

pub(crate) mod checker;
pub(crate) mod clock;
pub(crate) mod harness;
pub(crate) mod mock_v2;
pub(crate) mod openapi;
pub(crate) mod scenario;
pub(crate) mod shell;
pub(crate) mod world;

pub(crate) use harness::cmd_dev_sim;
pub(crate) use openapi::{OPENAPI_SNAPSHOT_URL, cmd_openapi_drift};
