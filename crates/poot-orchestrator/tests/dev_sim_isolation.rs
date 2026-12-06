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
