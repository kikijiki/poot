//! The one IRON link driver this compiler runs: the one whose source it was built with.
//!
//! The driver decides what the NPU runs: the shim transfers, the object FIFOs and each core's stack. But
//! `$POOT_AIE_IRON` is exported by the devshell of whichever checkout the shell was entered in, and a shell keeps
//! it when that checkout moves on, so the driver and the binary can be of different revisions. Such a pair links
//! and runs, and the NPU can return wrong data without a fault: a driver that leaves a loop of one element
//! between two others builds a transfer whose outermost loop the shim repeats past its 64 times (POOT-1665).
//!
//! So a driver's revision is its content: FNV-1a of its source, which the driver states in its version line and
//! this module computes from the source compiled into the binary (`include_bytes!`, so a changed driver rebuilds
//! the binary). A number bumped by hand does not tell two drivers apart: the change that dropped those loops
//! left the driver's number and the recipe header as they were. Nor is it enough to send the driver only loops
//! it need not rewrite: that closes one difference, and the stack, the wiring and the windows stay the driver's.
//!
//! The driver is a file of this package (`aie-link/`) because it is compiled in. Cargo records an embedded file
//! outside the package by its absolute path: in a target directory that several checkouts share, it then judged
//! this module against the other checkout's driver and reused that checkout's build, which refuses its own driver
//! and takes the other (`scripts/check-cargo-freshness.sh`).

use std::path::Path;

use super::AieCompileError;

/// The source of the link driver this binary was built with.
const SOURCE: &[u8] = include_bytes!("../../aie-link/poot-aie-link.py");

/// The revision of the link driver this binary was built with, as that driver's version line states it.
pub(crate) fn revision_built_with() -> String {
    format!("{:016x}", poot_runtime_common::fnv1a_bytes(SOURCE))
}

/// Refuse the driver at `path` unless its version line, `poot-aie-link <revision>; ..`, states
/// [`revision_built_with`].
pub(super) fn check_revision(path: &Path, version_line: &str) -> Result<(), AieCompileError> {
    let built_with = revision_built_with();
    let stated = version_line
        .strip_prefix("poot-aie-link ")
        .and_then(|rest| rest.split_once(';'))
        .map(|(revision, _)| revision);
    if stated == Some(built_with.as_str()) {
        return Ok(());
    }
    Err(AieCompileError::LinkDriverRevision {
        driver: path.to_string_lossy().into_owned(),
        built_with,
        version_line: version_line.to_owned(),
    })
}
