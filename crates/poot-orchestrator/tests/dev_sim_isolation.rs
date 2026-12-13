//! Design 9.3 simulate-mode isolation integration test: spawning `poot-orchestrator dev sim` with a
//! sentinel `RUNPOD_API_KEY` and an isolated `XDG_STATE_HOME` exits 0, never reads `RUNPOD_API_KEY`, and
//! never creates `state.db`.

use std::path::{Path, PathBuf};
use std::process::Command;

fn contains_state_db(dir: &Path) -> bool {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return false;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            if contains_state_db(&path) {
                return true;
            }
        } else if entry.file_name() == "state.db" {
            return true;
        }
    }
    false
}

#[test]
fn dev_sim_binary_ignores_sentinel_api_key_and_creates_no_state_db() {
    let bin = env!("CARGO_BIN_EXE_poot-orchestrator");
    let manifest_dir = PathBuf::from(
        std::env::var("CARGO_MANIFEST_DIR").expect("cargo sets CARGO_MANIFEST_DIR for tests"),
    );
    let scenario = manifest_dir.join("scenarios/a-capacity-drought.toml");
    let state_home =
        std::env::temp_dir().join(format!("poot-dev-sim-isolation-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&state_home);
    std::fs::create_dir_all(&state_home).expect("create isolated XDG_STATE_HOME");

    let sentinel = "sentinel-must-not-be-read";
    let output = Command::new(bin)
        .args(["dev", "sim", scenario.to_str().unwrap()])
        .env("RUNPOD_API_KEY", sentinel)
        .env("XDG_STATE_HOME", &state_home)
        .env_remove("PBO_STATE_DB")
        .output()
        .expect("spawn poot-orchestrator dev sim");

    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "dev sim exited with {:?}\nstdout:\n{stdout}\nstderr:\n{stderr}",
        output.status
    );
    assert!(
        stdout.contains("PASS:"),
        "expected PASS output from dev sim, got:\n{stdout}"
    );
    assert!(
        !stdout.contains(sentinel) && !stderr.contains(sentinel),
        "sentinel API key leaked into output"
    );
    assert!(
        !contains_state_db(&state_home),
        "dev sim must not create state.db under {}",
        state_home.display()
    );

    let _ = std::fs::remove_dir_all(&state_home);
}

/// SC-020 binary integration proof: from an empty results root, `poot-orchestrator plan` lists every
/// required cell of `benchmarks/manifest.toml` and writes a plan file; `poot-orchestrator plan --simulate`
/// prints a simulated schedule showing pod reuse across jobs, never reads `RUNPOD_API_KEY`, and never
/// creates `state.db`.
#[test]
fn plan_binary_from_empty_results_and_simulate_are_isolated_from_key_and_state_db() {
    let bin = env!("CARGO_BIN_EXE_poot-orchestrator");
    let manifest_dir = PathBuf::from(
        std::env::var("CARGO_MANIFEST_DIR").expect("cargo sets CARGO_MANIFEST_DIR for tests"),
    );
    let repo_root = manifest_dir
        .parent()
        .and_then(|p| p.parent())
        .expect("repo root");
    let manifest = repo_root.join("benchmarks/manifest.toml");

    let scratch = std::env::temp_dir().join(format!("poot-plan-sc020-bin-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&scratch);
    let empty_results = scratch.join("empty-results");
    let state_home = scratch.join("state-home");
    let plan_out = scratch.join("matrix-plan.toml");
    std::fs::create_dir_all(&empty_results).expect("create empty results dir");
    std::fs::create_dir_all(&state_home).expect("create isolated XDG_STATE_HOME");

    let sentinel = "sentinel-plan-key-must-not-be-read";

    // 1. Full manifest plan from an empty results root lists every GPU class and writes the plan file.
    let plan_cmd = Command::new(bin)
        .args([
            "plan",
            "--manifest",
            manifest.to_str().unwrap(),
            "--results-dir",
            empty_results.to_str().unwrap(),
            "--repeats",
            "5",
            "-o",
            plan_out.to_str().unwrap(),
        ])
        .env("RUNPOD_API_KEY", sentinel)
        .env("XDG_STATE_HOME", &state_home)
        .env_remove("PBO_STATE_DB")
        .output()
        .expect("spawn poot-orchestrator plan");

    let plan_stdout = String::from_utf8_lossy(&plan_cmd.stdout);
    let plan_stderr = String::from_utf8_lossy(&plan_cmd.stderr);
    assert!(
        plan_cmd.status.success(),
        "plan exited with {:?}\nstdout:\n{plan_stdout}\nstderr:\n{plan_stderr}",
        plan_cmd.status
    );
    for class_id in ["rtx3090", "rtx-pro-6000", "a100-sxm", "h200"] {
        assert!(
            plan_stdout.contains(&format!("Class {class_id} ")),
            "expected Class {class_id} in full manifest plan output:\n{plan_stdout}"
        );
    }
    assert!(plan_out.is_file(), "expected plan file written to -o path");
    assert!(
        !plan_stdout.contains(sentinel) && !plan_stderr.contains(sentinel),
        "sentinel API key leaked into plan output"
    );
    assert!(
        !contains_state_db(&state_home),
        "plan must not create state.db under {}",
        state_home.display()
    );

    // 2. `plan --simulate` runs the real scheduler against loopback MockV2Server and prints a schedule.
    let sim_cmd = Command::new(bin)
        .args([
            "plan",
            "--manifest",
            manifest.to_str().unwrap(),
            "--results-dir",
            empty_results.to_str().unwrap(),
            "--scenario",
            "decode-curve",
            "--models",
            "qwen3-0.6b,qwen3-4b",
            "--gpu-class",
            "rtx3090",
            "--repeats",
            "1",
            "--simulate",
        ])
        .env("RUNPOD_API_KEY", sentinel)
        .env("XDG_STATE_HOME", &state_home)
        .env_remove("PBO_STATE_DB")
        .output()
        .expect("spawn poot-orchestrator plan --simulate");

    let sim_stdout = String::from_utf8_lossy(&sim_cmd.stdout);
    let sim_stderr = String::from_utf8_lossy(&sim_cmd.stderr);
    assert!(
        sim_cmd.status.success(),
        "plan --simulate exited with {:?}\nstdout:\n{sim_stdout}\nstderr:\n{sim_stderr}",
        sim_cmd.status
    );
    assert!(
        sim_stdout.contains("Simulated schedule ("),
        "expected simulated schedule header, got:\n{sim_stdout}"
    );
    assert!(
        sim_stdout.contains("qwen3-0.6b") && sim_stdout.contains("qwen3-4b"),
        "expected both planned models in simulated schedule:\n{sim_stdout}"
    );
    assert!(
        sim_stdout.contains("pods_created=1"),
        "expected 2 sequential jobs in one class to reuse 1 pod:\n{sim_stdout}"
    );
    assert!(
        !sim_stdout.contains(sentinel) && !sim_stderr.contains(sentinel),
        "sentinel API key leaked into simulate output"
    );
    assert!(
        !contains_state_db(&state_home),
        "plan --simulate must not create state.db under {}",
        state_home.display()
    );

    let _ = std::fs::remove_dir_all(&scratch);
}
