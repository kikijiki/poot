//! POOT-1620: the recorded Intel NPU stack pin (`npu-stack.pin`) is the one the flake builds.
//!
//! The NarrowingContract leaves interior precision to the vendor compiler at a pinned version, and the real-device
//! rows (`poot-npu-rows`) fail when the device reports another compiler. This model-free row ties the pin to the
//! flake's `npuUserMode.version`, so changing either one alone is red before any device runs.

use poot_npu::test_support::stack_pin;

/// The `version` of the `intel-npu-user-mode` derivation of the running checkout's `flake.nix`. Read at run time:
/// the flake is no package's file, so it is not compiled in (POOT-1700).
fn flake_release() -> String {
    let path = poot_test_util::repo_root().join("flake.nix");
    let flake = std::fs::read_to_string(&path)
        .unwrap_or_else(|error| panic!("read {}: {error}", path.display()));
    let from = flake
        .find("pname = \"intel-npu-user-mode\";")
        .expect("flake.nix names the intel-npu-user-mode derivation");
    flake[from..]
        .lines()
        .find_map(|line| line.trim().strip_prefix("version = \""))
        .and_then(|rest| rest.split('"').next())
        .expect("the derivation has a version")
        .to_owned()
}

/// The pin's release is the flake's, and its compiler is a `major.minor` pair.
/// Mutation: change the pin's `release` line (or the flake's `version`); the release row goes red naming both.
#[test]
fn the_recorded_pin_matches_the_flake() {
    assert_eq!(
        stack_pin("release"),
        flake_release(),
        "npu-stack.pin `release` differs from flake.nix `npuUserMode.version`: a vendor bump needs the whole-step \
         rows re-validated, then the pin updated"
    );
    let compiler = stack_pin("compiler");
    let (major, minor) = compiler.split_once('.').expect("compiler is `major.minor`");
    assert!(
        major.parse::<u16>().is_ok() && minor.parse::<u16>().is_ok(),
        "compiler `{compiler}` is not `major.minor`"
    );
}
