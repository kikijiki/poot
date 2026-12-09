//! The hardware a result set was measured on, which `--extend-set` and a job that moves pods must keep. TTFT and the
//! per-point times depend on the host CPU's launch overhead, so repeats from two host CPUs are two populations:
//! pooled into one set they make a two-mode cell that no repeat count narrows. Sets of different hosts are
//! different cells.

use std::fmt;
use std::path::Path;

use anyhow::{Context, Result, anyhow};

use crate::gather;
use crate::manifest::Model;

/// Prints the GPU name and driver (as `nvidia-smi` reports them, which is what the harness records in
/// `env.json`) on the first line and the host CPU model on the second.
pub(crate) const PROBE_COMMAND: &str = "nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | head -n 1; \
     grep -m1 'model name' /proc/cpuinfo | cut -d: -f2";

/// What `env.json` records about the machine a set ran on, and what is compared.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub(crate) struct Hardware {
    pub gpu_name: String,
    pub gpu_driver: String,
    pub cpu: String,
}

impl fmt::Display for Hardware {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} (driver {}) on {}",
            self.gpu_name, self.gpu_driver, self.cpu
        )
    }
}

impl Hardware {
    /// The hardware a set's `env.json` names. Every field must be there: a set that does not say where it ran
    /// cannot be extended safely.
    pub(crate) fn of_env(text: &str) -> Result<Self> {
        let env: serde_json::Value = serde_json::from_str(text).context("env.json is not JSON")?;
        let field = |name: &str| {
            env.get(name)
                .and_then(|v| v.as_str())
                .map(|v| v.trim().to_string())
                .filter(|v| !v.is_empty())
                .ok_or_else(|| anyhow!("env.json has no {name}"))
        };
        Ok(Self {
            gpu_name: field("gpu_name")?,
            gpu_driver: field("gpu_driver")?,
            cpu: field("cpu")?,
        })
    }

    pub(crate) fn of_probe(stdout: &str) -> Result<Self> {
        let mut lines = stdout.lines();
        let smi = lines.next().unwrap_or_default();
        let (gpu_name, gpu_driver) = smi
            .split_once(',')
            .ok_or_else(|| anyhow!("nvidia-smi printed no `name, driver` line: {stdout:?}"))?;
        let cpu = lines.next().unwrap_or_default().trim();
        if cpu.is_empty() {
            return Err(anyhow!("/proc/cpuinfo printed no model name: {stdout:?}"));
        }
        Ok(Self {
            gpu_name: gpu_name.trim().to_string(),
            gpu_driver: gpu_driver.trim().to_string(),
            cpu: cpu.to_string(),
        })
    }
}

/// Every gathered repeat of `models` under the set id `set`, with the hardware its `env.json` names.
pub(crate) fn extended_sets(
    results: &Path,
    set: &str,
    models: &[Model],
) -> Result<Vec<(String, Hardware)>> {
    let mut found = Vec::new();
    for model in models {
        // A run of one repeat names its set without the `-r<N>` suffix.
        let bare = format!("{set}-{}", model.id);
        let names = std::iter::once(bare.clone())
            .chain((1..=gather::MAX_EXTENDED_REPEATS).map(|n| format!("{bare}-r{n}")));
        for name in names {
            let Some(dir) = gather::local_set(results, &name) else {
                continue;
            };
            let text = std::fs::read_to_string(results.join(&dir).join("env.json"))
                .with_context(|| format!("read {dir}/env.json"))?;
            let hardware = Hardware::of_env(&text)
                .with_context(|| format!("the set {dir} cannot be compared"))?;
            found.push((dir, hardware));
        }
    }
    Ok(found)
}
