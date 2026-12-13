//! Benchmark manifest model definitions, parsing, and selection.

use std::collections::{HashMap, HashSet};

use serde::{Deserialize, Serialize};

use crate::cuda::CudaVersion;
use crate::db::GpuClassConfig;
use crate::runpod::normalize_gpu_type_id;
use crate::scheduler::decide::{MAX_BOOT_DEADLINE_SECS, MIN_BOOT_DEADLINE_SECS};

/// Typed manifest parsing and validation error (ADR-0121 section 8.1).
#[derive(Debug, thiserror::Error)]
pub(crate) enum ManifestError {
    #[error("parse manifest.toml")]
    Parse(#[from] toml::de::Error),
    #[error("duplicate [[gpu_class]] id {class_id:?}")]
    DuplicateGpuClass { class_id: String },
    #[error("[[gpu_class]] {class_id:?} field `{field}` is invalid")]
    InvalidGpuClassField {
        class_id: String,
        field: &'static str,
    },
    #[error(
        "[[gpu_class]] {class_id:?} has unsupported cloud {cloud:?} (expected SECURE or COMMUNITY)"
    )]
    InvalidCloud { class_id: String, cloud: String },
    #[error("[[gpu_class]] {class_id:?} has invalid min_cuda {version:?}")]
    InvalidMinCuda { class_id: String, version: String },
    #[error("[[gpu_class]] {class_id:?} has invalid data_center {data_center:?}")]
    InvalidDataCenter {
        class_id: String,
        data_center: String,
    },
    #[error(
        "manifest model id {model_id:?} ends in -r<N>: a run of one repeat names its set without a repeat suffix"
    )]
    RepeatSuffixModelId { model_id: String },
    #[error("manifest model {model_id:?} declares no gpu_classes")]
    MissingModelGpuClasses { model_id: String },
    #[error("manifest model {model_id:?} references undeclared gpu_class {class_id:?}")]
    UnknownModelGpuClass { model_id: String, class_id: String },
    #[error("manifest model {model_id:?} lists gpu_class {class_id:?} more than once")]
    DuplicateModelGpuClass { model_id: String, class_id: String },
    #[error("unknown model '{model_id}'; known: {known:?}")]
    UnknownModel {
        model_id: String,
        known: Vec<String>,
    },
    #[error("model '{model_id}' has no supported frameworks in the manifest")]
    NoSupportedFrameworks { model_id: String },
}

/// One `[[gpu_class]]` entry from `benchmarks/manifest.toml` (ADR-0121 section 8.1).
///
/// Unknown fields (`max_pods`, `park`, `minDownloadMbps`) are refused at parse time.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct ManifestGpuClass {
    pub(crate) id: String,
    pub(crate) gpu_types: Vec<String>,
    pub(crate) clouds: Vec<String>,
    pub(crate) image: String,
    pub(crate) container_disk_gb: u32,
    #[serde(default = "default_gpu_count")]
    pub(crate) gpu_count: u32,
    #[serde(default)]
    pub(crate) min_cuda: Option<String>,
    pub(crate) max_price_per_hour: f64,
    #[serde(default = "default_idle_ttl_min")]
    pub(crate) idle_ttl_min: u64,
    #[serde(default = "default_max_age_h")]
    pub(crate) max_age_h: u64,
    #[serde(default)]
    pub(crate) boot_deadline_min: Option<u64>,
    #[serde(default)]
    pub(crate) data_centers: Vec<String>,
}

fn default_gpu_count() -> u32 {
    1
}

fn default_idle_ttl_min() -> u64 {
    15
}

fn default_max_age_h() -> u64 {
    12
}

impl ManifestGpuClass {
    /// Convert this manifest GPU class into a pool [`GpuClassConfig`] with `pinned_image` (digest-resolved at
    /// submission time, or the manifest's image tag in offline planning/simulation).
    pub(crate) fn to_pool_config(&self, pinned_image: String) -> GpuClassConfig {
        let gpu_types = self
            .gpu_types
            .iter()
            .map(|g| normalize_gpu_type_id(g).to_string())
            .collect();
        let boot_deadline_secs = self
            .boot_deadline_min
            .map(|m| i64::try_from(m).unwrap_or(i64::MAX).saturating_mul(60))
            .unwrap_or(1200)
            .clamp(MIN_BOOT_DEADLINE_SECS, MAX_BOOT_DEADLINE_SECS);
        GpuClassConfig {
            id: self.id.clone(),
            gpu_types,
            clouds: self.clouds.clone(),
            image: pinned_image,
            container_disk_gb: self.container_disk_gb,
            gpu_count: self.gpu_count,
            min_cuda: self.min_cuda.clone(),
            max_price_per_hour: Some(self.max_price_per_hour),
            idle_ttl_secs: i64::try_from(self.idle_ttl_min)
                .unwrap_or(i64::MAX)
                .saturating_mul(60),
            boot_deadline_secs,
            max_age_secs: i64::try_from(self.max_age_h)
                .unwrap_or(i64::MAX)
                .saturating_mul(3600),
            data_centers: self.data_centers.clone(),
            env: HashMap::new(),
            min_uplink_mbps: 1.0,
        }
    }
}

/// Parsed `benchmarks/manifest.toml`: declared `[[gpu_class]]` rows, `[[model]]` rows, and minimum repeats.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Manifest {
    pub(crate) gpu_classes: Vec<ManifestGpuClass>,
    pub(crate) models: Vec<Model>,
    pub(crate) min_trials: u32,
}

impl Manifest {
    pub(crate) fn gpu_class(&self, id: &str) -> Option<&ManifestGpuClass> {
        self.gpu_classes.iter().find(|c| c.id == id)
    }

    pub(crate) fn model(&self, id: &str) -> Option<&Model> {
        self.models.iter().find(|m| m.id == id)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Model {
    pub(crate) id: String,
    pub(crate) hf_repo: Option<String>,
    /// Weights directory name. The harness reads MODELS_DIR/<local_dir> (bench.py), which differs from
    /// the id for some models (qwen2.5-3b -> qwen2.5-3b-instruct), so downloads must use the same dir.
    pub(crate) local_dir: Option<String>,
    /// `hf download --include` patterns: fetch only these files of `hf_repo` (a repo holding many quants of a
    /// model is hundreds of GB). Empty: the whole repo.
    pub(crate) hf_include: Vec<String>,
    /// `hf download --revision`: the commit of `hf_repo` the weights are fetched at. A repo that is re-quantised in
    /// place (unsloth's GGUF repos) changes what a name means; a pinned commit keeps every engine on the same bytes.
    /// None: the repo's head.
    pub(crate) hf_revision: Option<String>,
    /// The file the runners are handed instead of the directory (the first shard of a split GGUF), relative to
    /// the model's directory. Set for a pre-quantized model, whose download is already the format llama.cpp loads.
    pub(crate) weights_file: Option<String>,
    /// Size tier (`small`, `mid`, `xl`) used as a fallback when no repeat history exists yet (design 7).
    pub(crate) size_class: Option<String>,
    /// Declared `[[gpu_class]]` ids this model runs on (design 8.1, owner Q1).
    pub(crate) gpu_classes: Vec<String>,
    pub(crate) poot_supported: bool,
    /// The manifest marks llama.cpp as supporting the model (an undeclared framework is unsupported).
    pub(crate) llamacpp_supported: bool,
    /// True if any framework (poot or external) has support = true. A model can be sweepable by
    /// transformers/vllm/llamacpp when poot cannot run it.
    pub(crate) any_framework_supported: bool,
}

impl Model {
    /// The directory name the weights live under (matches the harness): local_dir if set, else the id.
    pub(crate) fn dir_name(&self) -> &str {
        self.local_dir.as_deref().unwrap_or(&self.id)
    }

    /// Does the pod pre-convert the HF checkpoint to an f16 GGUF? Only for a llama.cpp-supported model that
    /// downloads as safetensors: a model with a `weights_file` already is a GGUF, and one llama.cpp does not
    /// run (an FP8 checkpoint) has no GGUF to make.
    pub(crate) fn needs_gguf_preconversion(&self) -> bool {
        self.llamacpp_supported && self.weights_file.is_none()
    }
}

/// Validate `[[gpu_class]]` entries cleanly so both `manifest.toml` and serialized `<plan>.toml` share the
/// exact same semantic checks.
pub(crate) fn validate_gpu_classes(
    classes: &[ManifestGpuClass],
) -> std::result::Result<(), ManifestError> {
    let mut class_ids = HashSet::new();
    for c in classes {
        if c.id.trim().is_empty() {
            return Err(ManifestError::InvalidGpuClassField {
                class_id: c.id.clone(),
                field: "id",
            });
        }
        if !class_ids.insert(c.id.as_str()) {
            return Err(ManifestError::DuplicateGpuClass {
                class_id: c.id.clone(),
            });
        }
        if c.gpu_types.is_empty() || c.gpu_types.iter().any(|g| g.trim().is_empty()) {
            return Err(ManifestError::InvalidGpuClassField {
                class_id: c.id.clone(),
                field: "gpu_types",
            });
        }
        if c.clouds.is_empty() {
            return Err(ManifestError::InvalidGpuClassField {
                class_id: c.id.clone(),
                field: "clouds",
            });
        }
        let mut seen_clouds = HashSet::new();
        for cloud in &c.clouds {
            if !matches!(cloud.as_str(), "SECURE" | "COMMUNITY") {
                return Err(ManifestError::InvalidCloud {
                    class_id: c.id.clone(),
                    cloud: cloud.clone(),
                });
            }
            if !seen_clouds.insert(cloud.as_str()) {
                return Err(ManifestError::InvalidGpuClassField {
                    class_id: c.id.clone(),
                    field: "clouds",
                });
            }
        }
        if c.image.trim().is_empty() {
            return Err(ManifestError::InvalidGpuClassField {
                class_id: c.id.clone(),
                field: "image",
            });
        }
        if c.container_disk_gb == 0 {
            return Err(ManifestError::InvalidGpuClassField {
                class_id: c.id.clone(),
                field: "container_disk_gb",
            });
        }
        if c.gpu_count == 0 {
            return Err(ManifestError::InvalidGpuClassField {
                class_id: c.id.clone(),
                field: "gpu_count",
            });
        }
        if !c.max_price_per_hour.is_finite() || c.max_price_per_hour <= 0.0 {
            return Err(ManifestError::InvalidGpuClassField {
                class_id: c.id.clone(),
                field: "max_price_per_hour",
            });
        }
        if c.idle_ttl_min == 0
            || i64::try_from(c.idle_ttl_min)
                .ok()
                .and_then(|m| m.checked_mul(60))
                .is_none()
        {
            return Err(ManifestError::InvalidGpuClassField {
                class_id: c.id.clone(),
                field: "idle_ttl_min",
            });
        }
        if c.max_age_h == 0
            || i64::try_from(c.max_age_h)
                .ok()
                .and_then(|h| h.checked_mul(3600))
                .is_none()
        {
            return Err(ManifestError::InvalidGpuClassField {
                class_id: c.id.clone(),
                field: "max_age_h",
            });
        }
        if let Some(boot_min) = c.boot_deadline_min
            && !(15..=60).contains(&boot_min)
        {
            return Err(ManifestError::InvalidGpuClassField {
                class_id: c.id.clone(),
                field: "boot_deadline_min",
            });
        }
        if let Some(cuda) = c.min_cuda.as_deref()
            && cuda.parse::<CudaVersion>().is_err()
        {
            return Err(ManifestError::InvalidMinCuda {
                class_id: c.id.clone(),
                version: cuda.to_string(),
            });
        }
        for dc in &c.data_centers {
            if crate::cli::parse_data_center_id(dc).is_err() {
                return Err(ManifestError::InvalidDataCenter {
                    class_id: c.id.clone(),
                    data_center: dc.clone(),
                });
            }
        }
    }
    Ok(())
}

/// Parse and validate `benchmarks/manifest.toml`, including `[[gpu_class]]` and per-model `gpu_classes`.
pub(crate) fn parse_manifest(toml_src: &str) -> std::result::Result<Manifest, ManifestError> {
    #[derive(Deserialize)]
    struct RawManifest {
        #[serde(default)]
        gpu_class: Vec<ManifestGpuClass>,
        #[serde(default)]
        model: Vec<RawModel>,
        #[serde(default)]
        performance: Option<RawPerformance>,
    }
    #[derive(Deserialize)]
    struct RawPerformance {
        min_trials: Option<u32>,
    }
    #[derive(Deserialize)]
    struct RawModel {
        id: String,
        hf_repo: Option<String>,
        local_dir: Option<String>,
        #[serde(default)]
        hf_include: Vec<String>,
        hf_revision: Option<String>,
        weights_file: Option<String>,
        size_class: Option<String>,
        #[serde(default)]
        gpu_classes: Vec<String>,
        #[serde(default)]
        frameworks: HashMap<String, RawFwCfg>,
    }
    #[derive(Deserialize)]
    struct RawFwCfg {
        #[serde(default)]
        support: Option<bool>,
    }

    let raw: RawManifest = toml::from_str(toml_src)?;
    validate_gpu_classes(&raw.gpu_class)?;
    let class_ids: HashSet<&str> = raw.gpu_class.iter().map(|c| c.id.as_str()).collect();

    let mut models = Vec::with_capacity(raw.model.len());
    for m in raw.model {
        if crate::gather::id_ends_in_a_repeat_suffix(&m.id) {
            return Err(ManifestError::RepeatSuffixModelId { model_id: m.id });
        }
        if !class_ids.is_empty() && m.gpu_classes.is_empty() {
            return Err(ManifestError::MissingModelGpuClasses { model_id: m.id });
        }
        let mut seen = HashSet::new();
        for cid in &m.gpu_classes {
            if !class_ids.contains(cid.as_str()) {
                return Err(ManifestError::UnknownModelGpuClass {
                    model_id: m.id,
                    class_id: cid.clone(),
                });
            }
            if !seen.insert(cid.as_str()) {
                return Err(ManifestError::DuplicateModelGpuClass {
                    model_id: m.id,
                    class_id: cid.clone(),
                });
            }
        }
        let poot_supported = m
            .frameworks
            .get("poot")
            .is_some_and(|f| f.support.unwrap_or(true));
        let any_framework_supported = m.frameworks.values().any(|f| f.support.unwrap_or(true));
        let llamacpp_supported = m
            .frameworks
            .get("llamacpp")
            .is_some_and(|f| f.support.unwrap_or(true));
        models.push(Model {
            id: m.id,
            hf_repo: m.hf_repo,
            local_dir: m.local_dir,
            hf_include: m.hf_include,
            hf_revision: m.hf_revision,
            weights_file: m.weights_file,
            size_class: m.size_class,
            gpu_classes: m.gpu_classes,
            poot_supported,
            llamacpp_supported,
            any_framework_supported,
        });
    }

    Ok(Manifest {
        gpu_classes: raw.gpu_class,
        models,
        min_trials: raw
            .performance
            .and_then(|p| p.min_trials)
            .filter(|&n| n > 0)
            .unwrap_or(5),
    })
}

/// Resolve the requested model ids against the manifest. `None` = all poot-supported.
pub(crate) fn select_models(
    all: &[Model],
    requested: Option<&str>,
) -> Result<Vec<Model>, ManifestError> {
    match requested {
        None => Ok(all.iter().filter(|m| m.poot_supported).cloned().collect()),
        Some(list) => {
            let want: Vec<&str> = list
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .collect();
            let mut out = Vec::new();
            for id in want {
                let m =
                    all.iter()
                        .find(|m| m.id == id)
                        .ok_or_else(|| ManifestError::UnknownModel {
                            model_id: id.to_string(),
                            known: all.iter().map(|m| m.id.clone()).collect(),
                        })?;
                // An explicit --models request needs only some framework to support the model; the
                // default selection stays poot-supported-only.
                if !m.any_framework_supported {
                    return Err(ManifestError::NoSupportedFrameworks {
                        model_id: id.to_string(),
                    });
                }
                out.push(m.clone());
            }
            Ok(out)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A model id ending in `-r<N>` cannot be told, in a one-repeat set's name, from repeat N of another model, so
    /// the manifest refuses it before any pod is rented. Mutation: skip the check and the first assertion goes red.
    #[test]
    fn a_model_id_that_reads_as_a_repeat_suffix_is_refused() {
        let manifest = |id: &str| format!("[[model]]\nid = \"{id}\"\nhf_repo = \"org/m\"\n");
        let err = parse_manifest(&manifest("llama-r2")).unwrap_err();
        assert!(format!("{err:#}").contains("llama-r2"), "{err:#}");
        // An id that merely contains "-r" is fine, as is one whose "r" is not followed by digits only.
        for ok in ["llama-rerank", "qwen3-r1x", "model-r", "qwen3.8-27b-fp8"] {
            assert!(parse_manifest(&manifest(ok)).is_ok(), "{ok}");
        }
    }

    #[test]
    fn parse_manifest_reads_committed_gpu_classes_and_rejects_cut_fields() {
        let manifest_path = std::path::PathBuf::from(
            std::env::var("CARGO_MANIFEST_DIR").expect("cargo sets CARGO_MANIFEST_DIR"),
        )
        .join("../../benchmarks/manifest.toml");
        let repo_manifest =
            std::fs::read_to_string(&manifest_path).expect("read benchmarks/manifest.toml");
        let parsed = parse_manifest(&repo_manifest).expect("committed manifest must parse cleanly");
        assert!(!parsed.gpu_classes.is_empty());
        assert!(parsed.models.iter().all(|m| !m.gpu_classes.is_empty()));
        assert!(parsed.models.iter().all(|m| m.poot_supported));

        for bad_line in ["max_pods = 2", "park = true", "minDownloadMbps = 500"] {
            let src = format!(
                r#"
[[gpu_class]]
id = "rtx3090"
gpu_types = ["NVIDIA GeForce RTX 3090"]
clouds = ["SECURE", "COMMUNITY"]
image = "ghcr.io/kikijiki/poot-bench:latest"
container_disk_gb = 120
min_cuda = "12.8"
max_price_per_hour = 0.50
idle_ttl_min = 15
max_age_h = 12
{bad_line}

[[model]]
id = "qwen3-0.6b"
gpu_classes = ["rtx3090"]
"#
            );
            assert!(
                parse_manifest(&src).is_err(),
                "manifest must reject cut/v1 field {bad_line}"
            );
        }

        let unknown_class = r#"
[[gpu_class]]
id = "rtx3090"
gpu_types = ["NVIDIA GeForce RTX 3090"]
clouds = ["SECURE"]
image = "ghcr.io/kikijiki/poot-bench:latest"
container_disk_gb = 120
max_price_per_hour = 0.50

[[model]]
id = "qwen3-0.6b"
gpu_classes = ["missing-class"]
"#;
        assert!(matches!(
            parse_manifest(unknown_class),
            Err(ManifestError::UnknownModelGpuClass { .. })
        ));
    }
}
