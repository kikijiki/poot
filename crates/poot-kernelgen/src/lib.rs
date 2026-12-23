//! Generate shape-specialized [`poot_kernel_ir::Body`] kernels for primitive tensor ops: the un-fused GPU
//! path (one kernel per graph op), plus the fused and synthesized generators. These are runtime-generated
//! equivalents of the hand-written fixtures.
//!
//! Conventions: a 1-D grid covers the output; the output length comes from `Len(out)` (so a kernel works for
//! any length, not a baked-in size); the naive reductions loop serially over the reduced dim (no LDS). The
//! standard skeleton is `i = tid.x; if i < out.len() { ... }`.
//!
//! # One generation seam
//!
//! [`generate`] and [`serialized_schedule`] over [`KernelRequest`] are the only kernel-synthesis entry points;
//! per-family generator functions stay crate-private:
//!
//! ```compile_fail,E0425
//! let _ = poot_kernelgen::movement_body;
//! ```
//!
//! ```compile_fail,E0425
//! let _ = poot_kernelgen::reduce_last_dt;
//! ```

mod aie_row;
mod attention;
mod block_top_k;
mod contraction;
mod data_movement;
mod elementwise;
mod emit;
mod error;
mod fp8;
mod fused;
mod gemv;
mod greedy_pick;
mod helpers;
mod matmul;
mod microtile;
mod order_key;
mod packed;
mod precision;
mod reduce;
#[cfg(test)]
mod register_budget;
mod request;
mod scan;
mod stable_rank;
#[cfg(test)]
mod synchronization;
#[cfg(test)]
mod vec4_probe;
#[cfg(test)]
mod wmma;

pub use attention::{
    AttentionCombineSpec, AttentionMicro, AttentionRows, AttentionSchedule, AttentionSink,
    AttentionSpec, KeyBound, KeyWalk, KvLane, LaneTile, MaskKind, QOperand, ScoreTransform,
    WaveTile,
};

// The one generation seam. `poot-graph-plan` plans every generated kernel through `generate` and the request
// types; nothing else it needs from this crate is a generator.
pub use block_top_k::{BlockTopKSpec, LANES as BLOCK_TOP_K_LANES};
pub use error::{BodyResource, BodyStage, KernelGenError};
pub use greedy_pick::GREEDY_PICK_SCRATCH_WORDS;
pub use request::{
    AieFragmentContraction, AieFragmentStep, AieOp, AieRunPrograms, AieRunTiling, BodyUse,
    CastSpec, CollapsedBroadcast, ConcatCut, ConcatInputCut, ContractionSpec,
    DenseTiledContraction, ErrorBound, ExpertGroupSpec, ExpertGroupStage, Fold, FragmentUse,
    GatherCut, Generated, GreedyPickCut, GreedyPickSpec, IndexedContraction, KernelLaunch,
    KernelRequest, KernelRequirements, KernelRowRotary, KernelRowSink, KernelSliceIndex,
    LaunchOwnership, MatmulShapes, NumericalContract, PackedContraction, PackedRequest, PackedRows,
    PointwiseForm, PointwiseSpec, RopeKernelSpec, RowArmSpec, RowArmsSpec, RowSchedule, RowSpec,
    SerializedAccess, SerializedBinding, SerializedGenerated, SliceCut, SliceGeom, TopKSpec,
    Transpose2dGeom, TransposeTileAxis, UnmeasurableLds, ViewOperand, Workgroup, fold_groups,
    generate, index_bound, packed_threads, serialized_schedule,
};
pub use scan::{
    DELTA_CHUNK_MAX_DIM, DELTA_CHUNK_MIN_LDS_BYTES, DELTA_CHUNK_MIN_WORKGROUP, DELTA_CHUNK_SIZE,
    DeltaChunkSpec, DeltaChunkStage, ScanKernel, ScanSpec, TriMask,
};
pub use stable_rank::StableRankSpec;

// The types a request carries (the planner builds them).
pub use contraction::{
    AieContractionSchedule, AieMultiply, ContractionTiling, DenseTiledWeight, Epilogue,
    EpilogueInput, EpilogueLeaf, EpilogueStep, FRAGMENT, Feasibility, FragmentBlocks,
    FragmentOperand, GemvActivation, GemvBodyCost, GemvPrologue, GemvRows, GemvShape, LoadDepth,
    RegisterTiling, RunLength, Schedule, Selection, SiblingGemvMode, SiblingGemvSpec,
    SiblingGemvWeights, SiblingTiledSpec, SiblingTiledWeights, SpillCheck, StagedWeight, TileSize,
    TiledRows, TiledShape, WarpLaneMap, aie_contraction_schedule,
};
pub use data_movement::{
    EXPERT_GROUP_PARALLEL_MIN_ROWS, EXPERT_GROUP_TILE_ROWS, LaneStorage, MovementOp, MovementRead,
    MovementSpec, UnitWindow, UpdateIndex,
};
pub use fused::{
    FloatOp, FusedInput, FusedKernel, FusedScalarOp, LaneId, LeafId, LeafTy, RowKernel, RowOp,
    RowReduce, RowValue, ScalarStep, StepId,
};
pub use helpers::{BodyLimits, Layout, WeightLayout};
pub use microtile::{FragmentTile, LaneRows, MicroCols, StagePipeline};
pub use packed::{
    PackedKernelOp, PackedKernelSpec, PackedQ8_1Contraction, PackedRunSharing, Q8_1Schedule,
    Q8_1Shape, QuantizeActivationQ8_1Spec, SiblingQ8_1Spec, packed_gemv_body_cost,
    packed_run_sharing,
};
pub use precision::dense_value_bits;
#[cfg(any(test, feature = "test-support"))]
pub use {
    contraction::{CostFit, CostTerms, fit_cost_ratios},
    stable_rank::STABLE_RANK_MAX_LANES,
};

/// Shared compile-and-check helpers for this crate's own unit tests (card 622): the crate's `pub(crate)`
/// kernel builders have no cross-crate caller, so their coverage lives here rather than in `tests/`, which
/// compiles as a separate crate and cannot see `pub(crate)` items.
#[cfg(test)]
pub(crate) mod unit_helpers {
    use std::path::PathBuf;

    use poot_codegen::{CodegenTarget, compile, compile_kernel};
    use poot_kernel_ir::Body;
    use poot_target::Backend;

    pub(crate) fn spv(body: &Body, name: &str) -> poot_codegen::CompiledKernel {
        let dir: PathBuf = std::env::temp_dir()
            .join("poot-kernelgen-unit-test")
            .join(name);
        std::fs::create_dir_all(&dir).unwrap();
        let out = poot_codegen::artifact_path(&dir, name, CodegenTarget::SpirvVulkan);
        let artifact = compile_kernel(body, Backend::SpirvVulkan, &out).expect("compile");
        poot_codegen::kernel_handle(body, &artifact).unwrap()
    }

    /// The compiled SPIR-V word count of a handle [`spv`] built, for callers that just want to assert a
    /// non-empty compile (card 608: `CompiledKernel` has no `len`/`is_empty` of its own).
    pub(crate) fn spirv_word_count(kernel: &poot_codegen::CompiledKernel) -> usize {
        let poot_codegen::KernelCode::SpirvWords(words) = kernel.code() else {
            panic!("expected a SpirvVulkan-compiled kernel");
        };
        words.len()
    }

    pub(crate) fn ptx(body: &Body, name: &str) -> String {
        let dir: PathBuf = std::env::temp_dir()
            .join("poot-kernelgen-unit-test")
            .join(format!("{name}_ptx"));
        std::fs::create_dir_all(&dir).unwrap();
        let out = poot_codegen::artifact_path(&dir, name, CodegenTarget::Nvptx);
        compile(body, CodegenTarget::Nvptx, &out).expect("compile to NVPTX");
        std::fs::read_to_string(&out).unwrap()
    }

    pub(crate) fn ctx() -> Option<poot_wgpu_runtime::WgpuContext> {
        match poot_wgpu_runtime::WgpuContext::new() {
            Ok(c) => Some(c),
            Err(e) => {
                poot_test_util::skip_report(
                    "poot-kernelgen",
                    &format_args!("no wgpu context: {e}"),
                );
                None
            }
        }
    }

    /// Assert every fixture in `names` is staged in the drop point: a staging test that stops calling
    /// [`stage_nvptx`] for one fails here instead of leaving `ptx-check` to find it missing on a pod. Without
    /// `llc` nothing can be staged, and [`stage_nvptx`] has reported the skip.
    pub(crate) fn assert_staged(names: &[&str]) {
        if !which("llc") {
            return;
        }
        let dir = poot_test_util::ptx_stage_dir();
        for name in names {
            assert!(
                poot_codegen::NVPTX_COMPILE_ONLY_FIXTURES.contains(name),
                "{name} is staged by a unit test but is not in poot_codegen::NVPTX_COMPILE_ONLY_FIXTURES"
            );
            let path = dir.join(format!("{name}.ptx"));
            assert!(path.is_file(), "{} was not staged", path.display());
        }
    }

    pub(crate) fn which(tool: &str) -> bool {
        std::process::Command::new(tool)
            .arg("--version")
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false)
    }

    /// Compile `body` for `arch` to `out`. `false` when the AMD toolchain is absent (`POOT_AMD_CLANG` unset: the
    /// typed [`poot_codegen::CodegenError::ToolchainMissing`]), after reporting the skip with its reason: a row
    /// that needs the toolchain skips on a machine without it (a pod), never fails there. Any other compile
    /// error is the row's failure.
    pub(crate) fn compile_amdgcn_or_skip(
        test: &str,
        body: &Body,
        arch: poot_target::AmdArch,
        out: &std::path::Path,
    ) -> bool {
        match compile(body, CodegenTarget::AmdGcn(arch), out) {
            Ok(_) => true,
            Err(poot_codegen::CodegenError::ToolchainMissing { variable, .. }) => {
                eprintln!("POOT-SKIP poot-kernelgen: {test} (no AMD toolchain: {variable} unset)");
                false
            }
            Err(error) => panic!("{test}: AMDGCN compile: {error}"),
        }
    }

    /// Stage `body`'s NVPTX to `<poot_test_util::ptx_stage_dir()>/<name>.ptx`, the drop point `tests/emit_nvptx.rs`
    /// and `ptx-check` (the PTX lane's `POOT_PTX_STAGE_DIR`) share. Skips (not fails) if `llc` is
    /// absent, matching `emit_nvptx.rs`'s own skip.
    pub(crate) fn stage_nvptx(body: &Body) {
        if std::process::Command::new("llc")
            .arg("--version")
            .output()
            .is_err()
        {
            poot_test_util::skip_report(
                "poot-kernelgen",
                &format_args!("llc not on PATH, {} not staged", body.name),
            );
            return;
        }
        let dir = poot_test_util::ptx_stage_dir();
        std::fs::create_dir_all(&dir).unwrap();
        let out = dir.join(format!("{}.ptx", body.name));
        compile(body, CodegenTarget::Nvptx, &out).unwrap_or_else(|e| panic!("{}: {e}", body.name));
    }
}
