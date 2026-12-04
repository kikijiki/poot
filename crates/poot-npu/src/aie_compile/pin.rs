//! The AIE tools this compiler runs, and how a shell's tools are held to them (POOT-1700).
//!
//! `$POOT_AIE_LLC` and `$POOT_AIE_IRON` come from the devshell of whichever checkout the shell was entered in. The
//! link driver's revision ([`super::driver`]) covers the driver's own source and not the tools under it, and the
//! compiler's figures for them are measured ones ([`super::stack`]). So the mlir-aie release and the Peano
//! revision are pinned in `aie-toolchain.pin`, compiled in here and asserted by `flake.nix` against the packages
//! it assembles the driver from. The driver states what it runs, and a driver stating another of either is
//! refused. `llc` is a second path the shell sets, and its `--version` states no revision, so the driver also
//! states the content of the `llc` of its own Peano, and `$POOT_AIE_LLC` has to be those bytes.
//!
//! **What this does not catch.** The pin names a version and a revision, not content: a repackaged or rebuilt
//! mlir-aie that reports the same version passes, and so does a rebuilt Peano of the same revision. Such a pair
//! gets cache entries of its own (the identity hashes both tools' files) and is not refused. The content check
//! covers the `llc` executable, not the LLVM libraries it loads.

use std::fmt;
use std::path::Path;

use super::{AieCompileError, AieToolIdentity};

/// The pin file: `key value` lines, `#` starting a comment line.
pub(crate) const AIE_TOOLCHAIN_PIN: &str = include_str!("../../aie-toolchain.pin");

/// The value of the `key` line of the pin file `pin`.
pub(crate) fn pin_value<'a>(pin: &'a str, key: &str) -> Option<&'a str> {
    pin.lines()
        .filter(|line| !line.starts_with('#'))
        .find_map(|line| line.strip_prefix(key)?.strip_prefix(' '))
        .map(str::trim)
}

/// A tool `aie-toolchain.pin` names.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AiePinnedTool {
    /// mlir-aie (IRON), by its release.
    MlirAie,
    /// Peano (llvm-aie), by its source revision.
    Peano,
}

impl AiePinnedTool {
    /// The tool's key, in the pin file and in the driver's version line.
    fn key(self) -> &'static str {
        match self {
            Self::MlirAie => "mlir-aie",
            Self::Peano => "peano",
        }
    }

    /// What the pin file names the tool by.
    fn pinned(self) -> &'static str {
        pin_value(AIE_TOOLCHAIN_PIN, self.key())
            .unwrap_or_else(|| panic!("aie-toolchain.pin has no `{}` line", self.key()))
    }
}

impl fmt::Display for AiePinnedTool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::MlirAie => "mlir-aie release",
            Self::Peano => "Peano revision",
        })
    }
}

/// The value of the `key` field of a driver's version line, `poot-aie-link <revision>; key value; ..`.
fn stated<'a>(version_line: &'a str, key: &str) -> Option<&'a str> {
    version_line
        .split("; ")
        .find_map(|field| field.strip_prefix(key)?.strip_prefix(' '))
}

/// Refuse the link driver at `driver` unless its version line states the pinned mlir-aie release and Peano
/// revision, and the content it states for its Peano's `llc` is that of `llc`, the tool `$POOT_AIE_LLC` names.
pub(super) fn check_tools(
    driver: &Path,
    version_line: &str,
    llc: &AieToolIdentity,
) -> Result<(), AieCompileError> {
    let named = || driver.to_string_lossy().into_owned();
    let said = |key| stated(version_line, key).unwrap_or("none").to_owned();
    for tool in [AiePinnedTool::MlirAie, AiePinnedTool::Peano] {
        if stated(version_line, tool.key()) != Some(tool.pinned()) {
            return Err(AieCompileError::UnpinnedTool {
                driver: named(),
                tool,
                pinned: tool.pinned(),
                stated: said(tool.key()),
            });
        }
    }
    let content = format!("{:016x}", llc.content);
    if stated(version_line, "llc") != Some(content.as_str()) {
        return Err(AieCompileError::UnpinnedLlc {
            llc: llc.path.clone(),
            content,
            driver: named(),
            stated: said("llc"),
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The pin names both tools, the revision in full: the driver states all 40 digits, and the flake asserts the
    /// first eight, all its package's version carries.
    /// Mutation: shorten the pin's `peano` line to those eight digits.
    #[test]
    fn the_pin_names_a_release_and_a_full_revision() {
        let release = AiePinnedTool::MlirAie.pinned();
        assert!(
            release.split('.').count() == 3
                && release.split('.').all(|part| part.parse::<u32>().is_ok()),
            "`{release}` is not a release"
        );
        let revision = AiePinnedTool::Peano.pinned();
        assert!(
            revision.len() == 40 && revision.bytes().all(|b| b.is_ascii_hexdigit()),
            "`{revision}` is not a full revision"
        );
    }
}
