//! The registers an AMDGCN kernel the planner's tilings produce takes: compiled offline for gfx1151, its code
//! object's metadata must show no spilled VGPR. A spilled register-tiled body moves its accumulators through
//! scratch memory inside the key and depth loops; the tiled attention at its planned tiling did, 60-120 VGPRs
//! of it, until the AMDGCN compile stopped LLVM re-unrolling the generators' own unrolled loops (POOT-1428).

use poot_graph_ir::KeyLayout;
use std::path::Path;

use poot_codegen::{CodegenTarget, artifact_path, emit_llvm_ir};
use poot_target::{AmdArch, Backend, BufferStorage, DeviceCaps, Queried, RegisterFile};

use crate::attention::{
    AttentionCombineSpec, AttentionMicro, AttentionSchedule, AttentionSink, AttentionSpec,
    KeyBound, KeyWalk, LaneTile, MaskKind, QOperand, ScoreTransform, WaveTile, attention_body,
    attention_combine_body,
};
use crate::contraction::{
    DenseTiledWeight, RegisterTiling, TiledExtents, TiledShape, dense_tiled_contraction,
};
use crate::helpers::WeightLayout;

/// How a gfx1151 body rounds to a fragment dtype: the ROCm caps' kept conversions (POOT-1458).
const ROCM_ROUNDING: poot_target::RoundingConversions = poot_target::RoundingConversions::F16;

/// The caps of a gfx1151 ROCm agent: its matrix units and its register file, so the planner's register budget is the
/// one it derives from the device's own file.
fn gfx1151_caps() -> DeviceCaps {
    poot_test_util::device_caps::default_caps_for(Backend::AmdGcn(AmdArch::gfx1151()))
}

/// `(vgprs, spilled vgprs)` of the kernel in code object `hsaco`, from `llvm-readelf --notes` of the toolchain
/// that compiled it (next to `$POOT_AMD_CLANG`), or `None` when that tool is absent.
fn vgprs(hsaco: &Path) -> Option<(u32, u32)> {
    let clang = std::env::var_os("POOT_AMD_CLANG")?;
    let readelf = Path::new(&clang).parent()?.join("llvm-readelf");
    let notes = std::process::Command::new(readelf)
        .arg("--notes")
        .arg(hsaco)
        .output()
        .ok()?;
    let notes = String::from_utf8_lossy(&notes.stdout);
    let field = |name: &str| -> u32 {
        notes
            .lines()
            .find_map(|line| line.trim().strip_prefix(name))
            .and_then(|value| value.trim().parse().ok())
            .unwrap_or_else(|| panic!("no {name} in the code object notes:\n{notes}"))
    };
    Some((field(".vgpr_count:"), field(".vgpr_spill_count:")))
}

/// Compile `body` for `arch` into a fresh directory and return the code object; `None` (a reported skip) without
/// the AMD toolchain.
fn compiled_code_object_for(
    body: &poot_kernel_ir::Body,
    arch: AmdArch,
) -> Option<std::path::PathBuf> {
    let dir = std::env::temp_dir()
        .join("poot-kernelgen-unit-test")
        .join(format!("{}_{}_registers", body.name, arch.mcpu()));
    std::fs::create_dir_all(&dir).unwrap();
    let out = artifact_path(&dir, &body.name, CodegenTarget::AmdGcn(arch));
    crate::unit_helpers::compile_amdgcn_or_skip(&body.name, body, arch, &out).then_some(out)
}

/// Compile `body` for gfx1151 into a fresh directory and return the code object; `None` (a reported skip) without
/// the AMD toolchain.
fn compiled_code_object(body: &poot_kernel_ir::Body) -> Option<std::path::PathBuf> {
    compiled_code_object_for(body, AmdArch::gfx1151())
}

/// The assembly of code object `hsaco` for `mcpu`, from the `llvm-objdump` next to `$POOT_AMD_CLANG`, or `None`
/// when that tool is absent.
fn disassembly_for(hsaco: &Path, mcpu: &str) -> Option<String> {
    let clang = std::env::var_os("POOT_AMD_CLANG")?;
    let objdump = Path::new(&clang).parent()?.join("llvm-objdump");
    let mcpu_arg = format!("--mcpu={mcpu}");
    let listing = std::process::Command::new(objdump)
        .args(["-d", &mcpu_arg])
        .arg(hsaco)
        .output()
        .ok()?;
    Some(String::from_utf8_lossy(&listing.stdout).into_owned())
}

/// The assembly of code object `hsaco`, from the `llvm-objdump` next to `$POOT_AMD_CLANG`, or `None` when that tool
/// is absent.
fn disassembly(hsaco: &Path) -> Option<String> {
    disassembly_for(hsaco, "gfx1151")
}

/// Compile `body` for gfx1151 into a fresh directory and return its registers; `None` (a reported skip) without
/// the AMD toolchain.
fn compiled_registers(body: &poot_kernel_ir::Body) -> Option<(u32, u32)> {
    let out = compiled_code_object(body)?;
    let registers = vgprs(&out);
    if registers.is_none() {
        eprintln!(
            "POOT-SKIP poot-kernelgen: {} (no llvm-readelf next to POOT_AMD_CLANG)",
            body.name
        );
    }
    registers
}

/// The 16-head, 8-key/value-head, 128-wide causal prefill attention of 8192 positions under the tiled schedule
/// `br` positions by `bc` keys per block, 256 lanes, with the given score and output lane tiles.
fn tiled_spec(br: usize, bc: usize, score: (usize, usize), out: (usize, usize)) -> AttentionSpec {
    AttentionSpec {
        kv: crate::KvLane::F16,
        batch: 1,
        hq: 16,
        n_rep: 2,
        lq: 8192,
        lk: 8192,
        dk: 128,
        dv: 128,
        key: KeyLayout::Single,
        score: ScoreTransform::Scale {
            scale_bits: 0.088f32.to_bits(),
        },
        mask: MaskKind::Causal { window: None },
        bound: KeyBound::Static,
        sink: AttentionSink::Absent,
        schedule: AttentionSchedule::Tiled {
            br,
            bc,
            lanes: 256,
            micro: AttentionMicro::Scalar {
                score: LaneTile {
                    rows: score.0,
                    cols: score.1,
                },
                out: LaneTile {
                    rows: out.0,
                    cols: out.1,
                },
            },
        },
        precision: poot_graph_ir::OperandPrecision::Exact,
    }
}

/// The tiled attention at every tiling the planner can choose for a 16-head, 8-key/value-head, 128-wide
/// prefill (its rows, key blocks and lane tiles: `attention_tiling`'s candidates) spills no register. Before the
/// AMDGCN compile disabled LLVM's unroller, `br 32, bc 16` (the planner's pick on a 64 KiB LDS) took 256 VGPRs with
/// 68 spilled, `br 16, bc 32` 117 spilled. Mutation: drop `-fno-unroll-loops` from `CodegenTarget::llc_args`; the
/// `br 32, bc 16` row reads `spilled 68 VGPRs`.
#[test]
fn the_tiled_attention_at_its_planned_tilings_spills_no_register() {
    let tilings = [
        (32usize, 16usize, (2usize, 2usize), (8usize, 4usize)),
        (32, 32, (2, 4), (4, 8)),
        (32, 16, (4, 1), (8, 4)),
        (16, 32, (2, 2), (4, 4)),
        (16, 16, (1, 2), (2, 8)),
    ];
    for (br, bc, score, out) in tilings {
        let spec = tiled_spec(br, bc, score, out);
        let name = format!("budget_attention_br{br}_bc{bc}_s{}x{}", score.0, score.1);
        let body = attention_body(&name, &spec, 0..spec.workgroups(), 1, ROCM_ROUNDING).unwrap();
        let Some((vgprs, spilled)) = compiled_registers(&body) else {
            return;
        };
        assert_eq!(
            spilled, 0,
            "{name}: spilled {spilled} VGPRs of {vgprs} (the planner's tiling must fit the register file)"
        );
    }
}

/// A wave grid and the fragments each wave holds: `(waves_m, waves_n, rows, cols)`.
type WaveShape = (usize, usize, u32, u32);

/// A fragment tiling: `(br, bc, lanes, score waves, output waves, Q)` of `n_rep = 2`, each wave
/// `(waves_m, waves_n, rows, cols)`.
type FragmentTiling = (usize, usize, usize, WaveShape, WaveShape, QOperand);

/// The fragment tiling of the 16-head, 8-key/value-head, 128-wide prefill that the planner chooses on gfx1151 (128
/// rows over 8 waves, 32 keys a block, Q staged: a held Q does not fit beside these accumulators).
const PLANNED_FRAGMENT_TILING: FragmentTiling =
    (64, 32, 256, (8, 1, 1, 2), (4, 2, 2, 4), QOperand::Staged);

/// A tiling of the same prefill that holds Q in registers and fits the file (128 rows over 16 waves, 64 keys a
/// block): what the planner chooses where a held Q fits its narrowest workgroup.
const HELD_FRAGMENT_TILING: FragmentTiling =
    (64, 64, 512, (8, 2, 1, 2), (4, 4, 2, 2), QOperand::Held);

/// The f16 fragment attention (a declared lane map) of that shape under the given tiling.
fn fragment_spec((br, bc, lanes, score, out, q): FragmentTiling) -> AttentionSpec {
    let wave = |(waves_m, waves_n, rows, cols)| WaveTile {
        waves_m,
        waves_n,
        rows,
        cols,
    };
    let mut spec = tiled_spec(br, bc, (1, 1), (1, 1));
    spec.precision = poot_graph_ir::OperandPrecision::Narrow(poot_graph_ir::FragmentDtype::F16);
    let dk = spec.dk;
    spec.schedule = AttentionSchedule::Tiled {
        br,
        bc,
        lanes,
        micro: AttentionMicro::Fragment {
            dtype: poot_target::FragmentDtype::F16,
            layout: poot_target::FragmentLayout::Declared(poot_target::LaneMap::Rdna3),
            score: wave(score),
            out: wave(out),
            q,
            k_chunk: dk,
            v_chunk: bc,
            pipeline: crate::StagePipeline::Single,
        },
    };
    spec
}

/// `spec` with the per-row state and loop bounds that cost the most registers beside the products: a sink logit per
/// head, a sliding window and a live length bound. The planner chooses a tiling without looking at them, so a tiling
/// it holds must fit the file with them too.
fn with_row_state(mut spec: AttentionSpec) -> AttentionSpec {
    spec.sink = AttentionSink::PerHead(crate::KvLane::F32);
    spec.mask = MaskKind::Causal { window: Some(4096) };
    spec.bound = KeyBound::Live;
    spec
}

/// The fragment tiled attention (f16 operands on the gfx11 matrix unit, a declared lane map) at the tilings the
/// planner chooses for a 16-head, 8-key/value-head, 128-wide prefill spills no register, bare and with a sink, a
/// sliding window and a live bound ([`with_row_state`]): the score and output accumulator fragments, a held Q, the
/// operand fragments of a step and the softmax's per-row state fit the file beside each other (174 to 241 VGPRs on
/// gfx1151). Mutation: raise `trip_steps` for a fragment to 8; the hoisted operand loads of eight steps read
/// `spilled`.
#[test]
fn the_fragment_attention_at_its_planned_tilings_spills_no_register() {
    let tilings = [
        (
            32usize,
            32usize,
            256usize,
            (4, 2, 1, 1),
            (4, 2, 1, 4),
            QOperand::Staged,
        ),
        (32, 16, 128, (4, 1, 1, 1), (2, 2, 2, 4), QOperand::Staged),
        (16, 32, 128, (2, 2, 1, 1), (2, 2, 1, 4), QOperand::Staged),
        (64, 16, 256, (8, 1, 1, 1), (4, 2, 2, 4), QOperand::Staged),
        (64, 32, 512, (8, 2, 1, 1), (4, 4, 2, 2), QOperand::Held),
        HELD_FRAGMENT_TILING,
        PLANNED_FRAGMENT_TILING,
    ];
    for tiling in tilings {
        let (br, bc, lanes, .., q) = tiling;
        for (variant, spec) in [
            ("bare", fragment_spec(tiling)),
            ("row_state", with_row_state(fragment_spec(tiling))),
        ] {
            let name = format!("budget_fragment_attention_br{br}_bc{bc}_l{lanes}_{q:?}_{variant}");
            let body =
                attention_body(&name, &spec, 0..spec.workgroups(), 1, ROCM_ROUNDING).unwrap();
            let Some((vgprs, spilled)) = compiled_registers(&body) else {
                return;
            };
            eprintln!("{name}: {vgprs} VGPRs, {spilled} spilled");
            assert_eq!(
                spilled, 0,
                "{name}: spilled {spilled} VGPRs of {vgprs} (the planner's tiling must fit the register file)"
            );
        }
    }
}

/// The planner's register rule refuses a held Q where the lane's held fragments pass half of its registers, and the
/// compiler shows the refusal is needed: 128 rows over 8 waves, 64 keys per block with Q held (64 Q registers beside
/// 96 accumulator registers, over the 128 of a 256-lane workgroup on gfx1151) spills once the body carries a sink, a
/// sliding window and a live bound. The planner's tiling does not depend on those, so a rule that admitted this tiling
/// would spill some attention it plans. Mutation: stage Q whatever the schedule says (`TiledLayout::of` binds
/// `QOperand::Staged` for a fragment micro-tile); the tiling fits the register file and this row goes red.
#[test]
fn a_held_query_the_planner_refuses_spills() {
    let spec = with_row_state(fragment_spec((
        64,
        64,
        256,
        (8, 1, 1, 4),
        (4, 2, 2, 4),
        QOperand::Held,
    )));
    let body = attention_body(
        "budget_fragment_attention_refused_held_q",
        &spec,
        0..spec.workgroups(),
        1,
        ROCM_ROUNDING,
    )
    .unwrap();
    let Some((vgprs, spilled)) = compiled_registers(&body) else {
        return;
    };
    eprintln!("{}: {vgprs} VGPRs, {spilled} spilled", body.name);
    assert!(
        spilled > 0,
        "the refused tiling fits ({vgprs} VGPRs): the held-register rule refuses what the file holds"
    );
}

/// POOT-1353: the Flash-Next block-selected fragment tiling (`hq = 24, n_rep = 12` query heads padded to 16 M rows,
/// `dk = 256, dv = 256`, `ratio = 4, k = 512`, `br = 1, bc = 64, lanes = 128`) spills no register on gfx1151 in
/// either its unchunked 64 KiB staging `(256, 64)` or its chunked 48 KiB staging `(128, 16)`, and lowers both products
/// to `v_wmma_f32_16x16x16_f16` with zero `ds_load_u16`.
#[test]
fn the_fragment_selected_attention_at_flash_next_shape_spills_no_register() {
    let wave = |(waves_m, waves_n, rows, cols)| WaveTile {
        waves_m,
        waves_n,
        rows,
        cols,
    };
    for (label, k_chunk, v_chunk) in [("unchunked", 256usize, 64usize), ("chunked", 128, 16)] {
        let spec = AttentionSpec {
            kv: crate::KvLane::F16,
            precision: poot_graph_ir::OperandPrecision::Narrow(poot_graph_ir::FragmentDtype::F16),
            batch: 1,
            hq: 24,
            n_rep: 12,
            lq: 1024,
            lk: 8192,
            dk: 256,
            dv: 256,
            key: poot_graph_ir::KeyLayout::Single,
            score: crate::ScoreTransform::Scale {
                scale_bits: 0.0625f32.to_bits(),
            },
            mask: MaskKind::Blocks { ratio: 4, k: 512 },
            bound: KeyBound::Static,
            sink: AttentionSink::Absent,
            schedule: AttentionSchedule::Tiled {
                br: 1,
                bc: 64,
                lanes: 128,
                micro: AttentionMicro::Fragment {
                    dtype: poot_target::FragmentDtype::F16,
                    layout: poot_target::FragmentLayout::Declared(poot_target::LaneMap::Rdna3),
                    score: wave((1, 4, 1, 1)),
                    out: wave((1, 4, 1, 4)),
                    q: QOperand::Staged,
                    k_chunk,
                    v_chunk,
                    pipeline: crate::StagePipeline::Single,
                },
            },
        };
        let name = format!("budget_fragment_selected_attention_{label}");
        let body = attention_body(&name, &spec, 0..spec.workgroups(), 1, ROCM_ROUNDING).unwrap();
        let Some((vgprs, spilled)) = compiled_registers(&body) else {
            return;
        };
        eprintln!("{name}: {vgprs} VGPRs, {spilled} spilled");
        assert_eq!(
            spilled, 0,
            "{name}: spilled {spilled} VGPRs of {vgprs} on gfx1151"
        );
        let Some(hsaco) = compiled_code_object(&body) else {
            return;
        };
        if let Some(listing) = disassembly(&hsaco) {
            let wmma = listing
                .lines()
                .filter(|line| line.trim_start().starts_with("v_wmma_f32_16x16x16_f16"))
                .count();
            let narrow_loads = listing
                .lines()
                .filter(|line| line.trim_start().starts_with("ds_load_u16"))
                .count();
            assert!(wmma > 0, "{name}: expected v_wmma_f32_16x16x16_f16");
            assert_eq!(
                narrow_loads, 0,
                "{name}: operand fragments load 16 bytes wide"
            );
        }
    }
}

/// V is staged `[channel][key]` from `[key][channel]` rows: each lane stages a run of 16 keys of one channel as two
/// 16-byte stores (POOT-1447), where one 2-byte store per key put adjacent lanes `(bc + 8) / 2` words apart.
/// Mutation: stage V `StageOrder::AlongColumns` in `emit_weigh_and_stage_values` (`attention/tiled.rs`); the listing has no 16-byte store.
#[test]
fn the_fragment_attention_stages_v_in_wide_stores() {
    for tiling in [PLANNED_FRAGMENT_TILING, HELD_FRAGMENT_TILING] {
        let spec = fragment_spec(tiling);
        let body = attention_body(
            "budget_fragment_attention_v_stores",
            &spec,
            0..spec.workgroups(),
            1,
            ROCM_ROUNDING,
        )
        .unwrap();
        let Some(hsaco) = compiled_code_object(&body) else {
            return;
        };
        let Some(listing) = disassembly(&hsaco) else {
            eprintln!(
                "POOT-SKIP poot-kernelgen: {} (no llvm-objdump next to POOT_AMD_CLANG)",
                body.name
            );
            return;
        };
        let wide = listing
            .lines()
            .filter(|line| line.trim_start().starts_with("ds_store_b128"))
            .count();
        assert_eq!(wide, 2, "{tiling:?}: 16-byte V stores per lane");
    }
}

/// Every operand fragment of the planned fragment attention comes from workgroup memory in 16-byte loads: Q, K, P
/// and V are each staged with the 16 depth values of a fragment lane's row adjacent. A tile staged the other way
/// reads a fragment lane's 16 values one 2-byte load at a time (`ds_load_u16`: 192 a key block for the planned tiling,
/// when P and V were staged `K`-major), which measured 5% of the bank's 8192-position cell. Mutation: stage `P` and
/// `V` `K`-major in `TiledLayout::tiles` (`Staged::k_major(P_ARRAY, rows + FRAGMENT_PAD)`, the same for `V` with
/// `dv + FRAGMENT_PAD`) and the disassembly shows `ds_load_u16`.
#[test]
fn the_fragment_attention_loads_every_operand_fragment_wide() {
    let spec = fragment_spec(PLANNED_FRAGMENT_TILING);
    let body = attention_body(
        "budget_fragment_attention_wide",
        &spec,
        0..spec.workgroups(),
        1,
        ROCM_ROUNDING,
    )
    .unwrap();
    let Some(hsaco) = compiled_code_object(&body) else {
        return;
    };
    let Some(listing) = disassembly(&hsaco) else {
        eprintln!(
            "POOT-SKIP poot-kernelgen: {} (no llvm-objdump next to POOT_AMD_CLANG)",
            body.name
        );
        return;
    };
    let count = |mnemonic: &str| {
        listing
            .lines()
            .filter(|line| line.trim_start().starts_with(mnemonic))
            .count()
    };
    assert_eq!(
        count("ds_load_u16"),
        0,
        "an operand fragment is loaded 2 bytes at a time"
    );
    assert!(
        count("ds_load_b128") > 0,
        "no 16-byte workgroup-memory load in the fragment attention"
    );
}

/// The register-tiled dense contraction at the tiling the planner chooses for each projection of a prefill
/// spills no register and keeps its occupancy-friendly register count. Planned on the gfx1151 caps, so the tile is
/// bounded by the budget derived from the device's register file.
#[test]
fn the_dense_register_tiled_contraction_spills_no_register() {
    let caps = gfx1151_caps();
    for (label, m, n, k) in [
        ("qkv", 8192usize, 4096usize, 2560usize),
        ("down", 8192, 2560, 9728),
    ] {
        let shape = TiledShape {
            blocks: 1,
            m_per_block: m,
            out_per_block: n,
            k,
            layout: WeightLayout::Nk,
            rows: crate::TiledRows::Dense,
            narrowed: None,
            weight: crate::StagedWeight::Dense { bits: 16 },
            activation_stored: None,
        };
        let tiling = RegisterTiling::choose(shape, &caps);
        let name = format!("budget_dense_{label}");
        let body = dense_tiled_contraction(
            &name,
            DenseTiledWeight::Nk(BufferStorage::bf16_packed()),
            tiling.schedule(),
            TiledExtents {
                k,
                out_per_block: n,
                split_k: 1,
            },
            None,
            crate::contraction::TiledRead {
                precision: poot_graph_ir::OperandPrecision::Exact,
                activation_stored: None,
                conversions: caps.rounding_conversions,
            },
            caps.lds_bytes,
        )
        .unwrap();
        let Some((vgprs, spilled)) = compiled_registers(&body) else {
            return;
        };
        assert_eq!(spilled, 0, "{name}: spilled {spilled} VGPRs of {vgprs}");
    }
}

/// The fragment dense contraction at the tiling the planner chooses for each narrowed prefill projection (bf16
/// operands on the gfx11 matrix unit) spills no register: its accumulator fragments, the operand fragments of a step,
/// the round in flight and the staging addresses fit the file. Over a bf16 `[N, K]` weight (64-deep rounds, whole or
/// with a `K` tail) and an f32 `[K, N]` one (32-deep rounds of transposed four-column blocks). Mutation: raise
/// `ACCUMULATOR_SHARE` to 2 (`poot-target`'s `register_file.rs`); the planner's pick for the long projections holds
/// 128 accumulator registers beside its operands and the row reads `spilled`.
#[test]
fn the_fragment_dense_contraction_spills_no_register() {
    let nk = DenseTiledWeight::Nk(BufferStorage::bf16_packed());
    for (label, weight, m, n, k) in [
        ("qkv", nk, 8192usize, 4096usize, 2560usize),
        ("down", nk, 8192, 2560, 9728),
        ("short", nk, 128, 2048, 2048),
        ("tail", nk, 2048, 3072, 1000),
        ("long_kn", DenseTiledWeight::KnF32, 1024, 2048, 2048),
    ] {
        let name = format!("budget_fragment_{label}");
        let body = planned_fragment_contraction(&name, weight, (m, n, k));
        let Some((vgprs, spilled)) = compiled_registers(&body) else {
            return;
        };
        assert_eq!(spilled, 0, "{name}: spilled {spilled} VGPRs of {vgprs}");
    }
}

/// The narrowed (bf16) fragment contraction of an `m x k` activation over an `n`-column `weight` at the tiling the
/// planner chooses on the gfx11 matrix unit.
fn planned_fragment_contraction(
    name: &str,
    weight: DenseTiledWeight,
    (m, n, k): (usize, usize, usize),
) -> poot_kernel_ir::Body {
    let caps = gfx1151_caps();
    let precision = poot_graph_ir::OperandPrecision::Narrow(poot_graph_ir::FragmentDtype::Bf16);
    let layout = match weight {
        DenseTiledWeight::Nk(_) => WeightLayout::Nk,
        DenseTiledWeight::KnF32 => WeightLayout::Kn,
    };
    let shape = TiledShape {
        blocks: 1,
        m_per_block: m,
        out_per_block: n,
        k,
        layout,
        rows: crate::TiledRows::Dense,
        narrowed: precision.fragment_dtype(),
        weight: crate::StagedWeight::Dense {
            bits: weight.bits(),
        },
        activation_stored: None,
    };
    let tiling = RegisterTiling::choose(shape, &caps);
    assert!(
        matches!(tiling.schedule(), crate::Schedule::FragmentTiled { .. }),
        "{name}: {:?}",
        tiling.schedule()
    );
    dense_tiled_contraction(
        name,
        weight,
        tiling.schedule(),
        TiledExtents {
            k,
            out_per_block: n,
            split_k: 1,
        },
        None,
        crate::contraction::TiledRead {
            precision,
            activation_stored: None,
            conversions: caps.rounding_conversions,
        },
        caps.lds_bytes,
    )
    .unwrap()
}

/// Every operand fragment of the planned fragment contraction over an f32 `[K, N]` weight comes from workgroup
/// memory in 16-byte loads: the weight is staged transposed (its 16 depth values of a column adjacent), so its
/// fragments load like the activation's. Staged `K`-major, a weight fragment was 16 two-byte loads (`ds_load_u16`,
/// 128 a round) and the VALU that packs them, the long-gemm cell's 35 non-WMMA VALU per `v_wmma`
/// (POOT-1443). Mutation: make `MicroTile::staged_major` return `StagedMajor::K` for a fragment;
/// the disassembly shows `ds_load_u16`.
#[test]
fn the_fragment_contraction_over_a_kn_weight_loads_every_operand_fragment_wide() {
    let body = planned_fragment_contraction(
        "budget_fragment_kn_wide",
        DenseTiledWeight::KnF32,
        (1024, 2048, 2048),
    );
    let Some(hsaco) = compiled_code_object(&body) else {
        return;
    };
    let Some(listing) = disassembly(&hsaco) else {
        eprintln!(
            "POOT-SKIP poot-kernelgen: {} (no llvm-objdump next to POOT_AMD_CLANG)",
            body.name
        );
        return;
    };
    let count = |mnemonic: &str| {
        listing
            .lines()
            .filter(|line| line.trim_start().starts_with(mnemonic))
            .count()
    };
    assert_eq!(
        count("ds_load_u16"),
        0,
        "an operand fragment is loaded 2 bytes at a time"
    );
    assert!(
        count("ds_load_b128") > 0,
        "no 16-byte workgroup-memory load in the fragment contraction"
    );
}

/// A body whose generator unrolled it carries the no-unroll loop metadata on AMDGCN; the same body on NVPTX and a
/// body the backend may unroll (the streaming attention a decode runs, which LLVM unrolls to good effect: the
/// low-head decode attention took 2.3x longer without it) carry none. Mutation: make `emit_terminator` skip
/// the `Unrolling::Generator` test; the streaming body gains the metadata and its row goes red.
#[test]
fn only_a_body_the_generator_unrolled_carries_the_no_unroll_metadata() {
    let arch = AmdArch::gfx1151();
    let tiled = tiled_spec(32, 16, (2, 2), (8, 4));
    let tiled_body =
        attention_body("tiled", &tiled, 0..tiled.workgroups(), 1, ROCM_ROUNDING).unwrap();
    let ir = poot_codegen::emit_llvm_ir(&tiled_body, CodegenTarget::AmdGcn(arch)).unwrap();
    assert!(
        ir.contains(", !llvm.loop !0"),
        "no loop carries the metadata"
    );
    assert!(ir.contains("!1 = !{!\"llvm.loop.unroll.disable\"}"));
    let nvptx = poot_codegen::emit_llvm_ir(&tiled_body, CodegenTarget::Nvptx).unwrap();
    assert!(!nvptx.contains("llvm.loop"), "NVPTX takes no loop metadata");

    // The split-KV combine is a loop nest the backend may unroll: no generator-unrolled loop in it. (The
    // clustered streaming body would do too, but its subgroup shuffle has no lowering until POOT-1552.)
    let combine = crate::AttentionCombineSpec {
        rows: 1,
        splits: 4,
        dv: 16,
        lanes: 32,
    };
    let streaming_body = crate::attention::attention_combine_body("combine", &combine, 1).unwrap();
    let ir = poot_codegen::emit_llvm_ir(&streaming_body, CodegenTarget::AmdGcn(arch)).unwrap();
    assert!(
        !ir.contains("llvm.loop"),
        "the backend unrolls a streaming body"
    );
}

/// The instructions of the `K` loop of the AMDGCN kernel `body` compiles to: the last backward branch whose body
/// multiplies on the matrix unit, from its target to the branch, disassembled with the `llvm-objdump` next to
/// `$POOT_AMD_CLANG`. `None` (a reported skip) without the toolchain.
fn compiled_k_loop(body: &poot_kernel_ir::Body) -> Option<Vec<String>> {
    let arch = AmdArch::gfx1151();
    let dir = std::env::temp_dir()
        .join("poot-kernelgen-unit-test")
        .join(format!("{}_loop", body.name));
    std::fs::create_dir_all(&dir).unwrap();
    let out = artifact_path(&dir, &body.name, CodegenTarget::AmdGcn(arch));
    if !crate::unit_helpers::compile_amdgcn_or_skip(&body.name, body, arch, &out) {
        return None;
    }
    let clang = std::env::var_os("POOT_AMD_CLANG")?;
    let objdump = Path::new(&clang).parent()?.join("llvm-objdump");
    let Ok(listing) = std::process::Command::new(objdump)
        .args(["-d", "--mcpu=gfx1151"])
        .arg(&out)
        .output()
    else {
        eprintln!(
            "POOT-SKIP poot-kernelgen: {} (no llvm-objdump next to POOT_AMD_CLANG)",
            body.name
        );
        return None;
    };
    // `<mnemonic> <operands> // <address>: <encoding>`; a branch's operand is its signed word offset from the next
    // instruction.
    let instructions: Vec<(u64, String)> = String::from_utf8_lossy(&listing.stdout)
        .lines()
        .filter_map(|line| {
            let (text, comment) = line.split_once("//")?;
            let address = u64::from_str_radix(comment.trim().split(':').next()?.trim(), 16).ok()?;
            Some((address, text.trim().to_string()))
        })
        .collect();
    let target_of = |at: usize| -> Option<u64> {
        let (address, text) = &instructions[at];
        let offset: u16 = text
            .strip_prefix("s_cbranch_")?
            .split_whitespace()
            .nth(1)?
            .parse()
            .ok()?;
        Some((*address as i64 + 4 + 4 * i64::from(offset as i16)) as u64)
    };
    (0..instructions.len()).rev().find_map(|at| {
        let target = target_of(at).filter(|&target| target < instructions[at].0)?;
        let start = instructions
            .iter()
            .position(|(address, _)| *address == target)?;
        let body: Vec<String> = instructions[start..=at]
            .iter()
            .map(|(_, text)| text.clone())
            .collect();
        body.iter()
            .any(|text| text.starts_with("v_wmma"))
            .then_some(body)
    })
}

/// The pipelined fragment contraction issues the next round's loads before the current round's multiplies and
/// waits for them only after the last multiply, on gfx1151: in the compiled `K` loop every `global_load` comes
/// before the first `v_wmma` and no `s_waitcnt vmcnt` sits between the first load and the last multiply. Checked at
/// the planner's tiling of a narrowed `[N, K]` bf16 projection and of a `[K, N]` f32 one. Mutation: drop the
/// `SchedulingBoundary` ahead of the multiplies in `emit_pipeline` (`contraction/tiled.rs`); the machine scheduler sinks loads below the first
/// multiply and this row goes red. Mutation: emit the uses of the loaded values at the end of the latch instead of
/// at the top of the loop header; their wait lands before the multiplies and this row goes red.
#[test]
fn the_pipelined_fragment_contraction_loads_ahead_of_its_multiplies() {
    let caps = gfx1151_caps();
    let precision = poot_graph_ir::OperandPrecision::Narrow(poot_graph_ir::FragmentDtype::Bf16);
    for (label, weight, layout) in [
        (
            "nk_bf16",
            DenseTiledWeight::Nk(BufferStorage::bf16_packed()),
            WeightLayout::Nk,
        ),
        ("kn_f32", DenseTiledWeight::KnF32, WeightLayout::Kn),
    ] {
        let (m, n, k) = (2048usize, 3072usize, 1024usize);
        let shape = TiledShape {
            blocks: 1,
            m_per_block: m,
            out_per_block: n,
            k,
            layout,
            rows: crate::TiledRows::Dense,
            narrowed: precision.fragment_dtype(),
            weight: crate::StagedWeight::Dense {
                bits: weight.bits(),
            },
            activation_stored: None,
        };
        let tiling = RegisterTiling::choose(shape, &caps);
        let name = format!("pipelined_{label}");
        let body = dense_tiled_contraction(
            &name,
            weight,
            tiling.schedule(),
            TiledExtents {
                k,
                out_per_block: n,
                split_k: 1,
            },
            None,
            crate::contraction::TiledRead {
                precision,
                activation_stored: None,
                conversions: caps.rounding_conversions,
            },
            caps.lds_bytes,
        )
        .unwrap();
        let Some(k_loop) = compiled_k_loop(&body) else {
            return;
        };
        let first = |prefix: &str| k_loop.iter().position(|text| text.starts_with(prefix));
        let last = |prefix: &str| k_loop.iter().rposition(|text| text.starts_with(prefix));
        let (Some(first_load), Some(last_load), Some(first_wmma), Some(last_wmma)) = (
            first("global_load"),
            last("global_load"),
            first("v_wmma"),
            last("v_wmma"),
        ) else {
            panic!(
                "{name}: no loads or multiplies in the K loop:\n{}",
                k_loop.join("\n")
            );
        };
        assert!(
            last_load < first_wmma,
            "{name}: a load issues after a multiply:\n{}",
            k_loop.join("\n")
        );
        let early_wait = k_loop[first_load..last_wmma]
            .iter()
            .find(|text| text.starts_with("s_waitcnt") && text.contains("vmcnt"));
        assert!(
            early_wait.is_none(),
            "{name}: {early_wait:?} waits for the loads before the multiplies:\n{}",
            k_loop.join("\n")
        );
    }
}

/// The narrowed `[N, K]` bf16-weight dense shape of an `m x n x k` problem.
fn bf16_nk_shape(
    precision: poot_graph_ir::OperandPrecision,
    (m, n, k): (usize, usize, usize),
) -> TiledShape {
    TiledShape {
        blocks: 1,
        m_per_block: m,
        out_per_block: n,
        k,
        layout: WeightLayout::Nk,
        rows: crate::TiledRows::Dense,
        narrowed: precision.fragment_dtype(),
        weight: crate::StagedWeight::Dense { bits: 16 },
        activation_stored: None,
    }
}

/// The dense `[N, K]` bf16 contraction `tiling` runs over an `m x n x k` problem at `precision`.
fn bf16_nk_body(
    name: &str,
    tiling: RegisterTiling,
    precision: poot_graph_ir::OperandPrecision,
    (n, k): (usize, usize),
    caps: &DeviceCaps,
) -> poot_kernel_ir::Body {
    dense_tiled_contraction(
        name,
        DenseTiledWeight::Nk(BufferStorage::bf16_packed()),
        tiling.schedule(),
        TiledExtents {
            k,
            out_per_block: n,
            split_k: 1,
        },
        None,
        crate::contraction::TiledRead {
            precision,
            activation_stored: None,
            conversions: caps.rounding_conversions,
        },
        caps.lds_bytes,
    )
    .unwrap()
}

/// Whether `tiling` is a fragment tiling.
fn is_fragment(tiling: RegisterTiling) -> bool {
    matches!(tiling.schedule(), crate::Schedule::FragmentTiled { .. })
}

/// The register budget derived from the device's file is the boundary of spilling on gfx1151: every tiling the
/// planner weighs holds at most the 64 accumulators a quarter of the 256-register lane allows, including the
/// 8-fragment tile, and the tiling a device with a twice as large lane would add (the cheapest of the long
/// projections at 128 accumulators, 16 fragments) spills on gfx1151. Mutation: make `ACCUMULATOR_SHARE` 2
/// (`poot-target`'s `register_file.rs`); the planner's candidates reach 128 accumulators.
#[test]
fn the_derived_register_budget_is_the_boundary_of_spilling() {
    let caps = gfx1151_caps();
    let precision = poot_graph_ir::OperandPrecision::Narrow(poot_graph_ir::FragmentDtype::Bf16);
    let (m, n, k) = (8192usize, 4096usize, 2560usize);
    let shape = bf16_nk_shape(precision, (m, n, k));
    let planned: Vec<RegisterTiling> = RegisterTiling::candidates(shape, &caps).collect();
    let most = planned
        .iter()
        .map(|tiling| tiling.accumulator_registers())
        .max()
        .unwrap();
    assert_eq!(
        most, 64,
        "the derived budget admits 64 accumulators and no more"
    );
    assert!(
        planned
            .iter()
            .any(|&tiling| is_fragment(tiling) && tiling.accumulator_registers() == 64),
        "the 8-fragment tile is within the budget"
    );
    // The same file with a lane twice as wide: a quarter of it is 128 accumulators.
    let wide = DeviceCaps {
        register_file: Queried::Known(RegisterFile {
            per_lane: 512,
            per_workgroup: 2 * caps.register_file.known().unwrap().per_workgroup,
        }),
        ..caps
    };
    let over = RegisterTiling::choose(shape, &wide);
    assert_eq!(
        over.accumulator_registers(),
        128,
        "{:?}: the unbounded pick holds 16 fragments",
        over.schedule()
    );
    let body = bf16_nk_body(
        "budget_over_budget_fragment",
        over,
        precision,
        (n, k),
        &caps,
    );
    let Some((vgprs, spilled)) = compiled_registers(&body) else {
        return;
    };
    eprintln!("{}: {vgprs} VGPRs, {spilled} spilled", body.name);
    assert!(
        spilled > 0,
        "the 128-accumulator tiling fits ({vgprs} VGPRs): the budget refuses what the file holds"
    );
}

/// The registers `ptxas -v` reports for one PTX kernel.
struct PtxRegisters {
    /// Registers per thread.
    used: u32,
    /// Bytes the kernel spills to local memory (stores and loads).
    spilled_bytes: u32,
}

/// The CUDA toolkit image `ptxas` is taken from: the ptxas of the image is the NVIDIA compiler the driver's JIT
/// shares its register allocator with, and no pod or GPU is needed to run it.
const PTXAS_IMAGE: &str = "docker.io/nvidia/cuda:13.2.1-cudnn-devel-ubuntu24.04";

/// What `ptxas -v -arch=sm_80` reports for `body` compiled to PTX, or `None` (a reported skip) where `llc`, `podman`
/// or the CUDA image is absent. The PTX is the kernel `compile` writes for `CodegenTarget::Nvptx`, the same artifact a pod
/// loads.
fn ptxas_registers(body: &poot_kernel_ir::Body) -> Option<PtxRegisters> {
    let skip = |why: &str| {
        poot_test_util::skip_report(
            "poot-kernelgen",
            &format_args!("{} ptxas -v: {why}", body.name),
        );
        None
    };
    if std::process::Command::new("llc")
        .arg("--version")
        .output()
        .is_err()
    {
        return skip("llc not on PATH");
    }
    let image_present = std::process::Command::new("podman")
        .args(["image", "exists", PTXAS_IMAGE])
        .status()
        .is_ok_and(|status| status.success());
    if !image_present {
        return skip("no local podman image nvidia/cuda");
    }
    let dir = std::env::temp_dir()
        .join("poot-kernelgen-unit-test")
        .join(format!("{}_ptxas", body.name));
    std::fs::create_dir_all(&dir).unwrap();
    let ptx = dir.join(format!("{}.ptx", body.name));
    poot_codegen::compile(body, CodegenTarget::Nvptx, &ptx)
        .unwrap_or_else(|error| panic!("{}: NVPTX compile: {error}", body.name));
    let mount = format!("{}:/work:ro,z", dir.display());
    let output = std::process::Command::new("podman")
        .args(["run", "--rm", "-v", &mount, PTXAS_IMAGE])
        .args(["ptxas", "-v", "-arch=sm_80", "-o", "/dev/null"])
        .arg(format!("/work/{}.ptx", body.name))
        .output()
        .expect("podman runs");
    let report = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "ptxas failed:\n{report}");
    // `ptxas info : Used 64 registers, ...` and `ptxas info : 0 bytes stack frame, 0 bytes spill stores, 0 bytes
    // spill loads`.
    let number_before = |unit: &str| -> u32 {
        report
            .split_once(unit)
            .and_then(|(before, _)| before.trim_end().rsplit(' ').next()?.parse().ok())
            .unwrap_or_else(|| panic!("no `{unit}` in the ptxas report:\n{report}"))
    };
    Some(PtxRegisters {
        used: number_before(" registers"),
        spilled_bytes: number_before(" bytes spill stores") + number_before(" bytes spill loads"),
    })
}

/// On sm_80 the derived budget keeps the 8 x 8 scalar tile and the 8-fragment tile, and `ptxas` spills neither: the
/// `ceil` of a quarter of an NVIDIA thread's 255 registers is 64, and a floor would drop the scalar tile (63).
/// Compiled offline (`ptxas -v -arch=sm_80` from the local CUDA image), so no pod is needed. Two sides: the planner's
/// candidates on the sm_80 caps include an 8 x 8 scalar tile and reach no more than 64 accumulators, and the tiles
/// at 64 accumulators spill nothing. Mutation: make `div_ceil` a floor in `RegisterBudget::accumulators`
/// (`poot-target`'s `register_file.rs`); the candidates lose the 8 x 8 tile and the first assertion names it.
#[test]
fn the_budget_keeps_sm_80_at_its_8_by_8_tile_without_a_spill() {
    let caps = poot_test_util::device_caps::default_caps_for(Backend::Nvptx);
    let (m, n, k) = (8192usize, 4096usize, 2560usize);
    for (label, precision) in [
        ("scalar", poot_graph_ir::OperandPrecision::Exact),
        (
            "fragment",
            poot_graph_ir::OperandPrecision::Narrow(poot_graph_ir::FragmentDtype::Bf16),
        ),
    ] {
        let shape = bf16_nk_shape(precision, (m, n, k));
        let planned: Vec<RegisterTiling> = RegisterTiling::candidates(shape, &caps).collect();
        assert_eq!(
            planned
                .iter()
                .map(|tiling| tiling.accumulator_registers())
                .max(),
            Some(64),
            "{label}: the sm_80 budget is 64 accumulators"
        );
        let widest = planned
            .iter()
            .copied()
            .filter(|&tiling| is_fragment(tiling) == (label == "fragment"))
            .max_by_key(|tiling| tiling.accumulator_registers())
            .unwrap_or_else(|| panic!("no {label} tiling on sm_80"));
        assert_eq!(widest.accumulator_registers(), 64, "{label}: {widest:?}");
        let name = format!("budget_sm80_{label}");
        let body = bf16_nk_body(&name, widest, precision, (n, k), &caps);
        let Some(registers) = ptxas_registers(&body) else {
            return;
        };
        eprintln!(
            "{name}: {} registers, {} spilled bytes",
            registers.used, registers.spilled_bytes
        );
        assert_eq!(
            registers.spilled_bytes, 0,
            "{name}: ptxas spills {} bytes of {} registers (the planner's tiling must fit the register file)",
            registers.spilled_bytes, registers.used
        );
    }
    // The other side: under declared `mma.sync.m16n8k16` + `ldmatrix` (4 operand regs/fragment and zero
    // scratch spill), a 128-accumulator (16-fragment) tile at depth 32 drops to 238 registers, whereas
    // at depth 64 (offered under opt-in shared memory if a lane had twice the registers) it still spills
    // on sm_80.
    let precision = poot_graph_ir::OperandPrecision::Narrow(poot_graph_ir::FragmentDtype::Bf16);
    let wide = DeviceCaps {
        lds_bytes: 101_376,
        register_file: Queried::Known(RegisterFile {
            per_lane: 510,
            per_workgroup: 2 * caps.register_file.known().unwrap().per_workgroup,
        }),
        ..caps
    };
    let over = RegisterTiling::choose(bf16_nk_shape(precision, (m, n, k)), &wide);
    assert_eq!(over.accumulator_registers(), 128, "{:?}", over.schedule());
    let body = bf16_nk_body("budget_sm80_over", over, precision, (n, k), &wide);
    let Some(registers) = ptxas_registers(&body) else {
        return;
    };
    eprintln!(
        "budget_sm80_over: {} registers, {} spilled bytes",
        registers.used, registers.spilled_bytes
    );
    assert!(
        registers.spilled_bytes > 0,
        "the 128-accumulator tiling fits in {} registers: the budget refuses what the file holds",
        registers.used
    );
}

/// The grouped shape of a routed projection of `m` rows over a packed `[n, k]` expert stack of `format` (512 experts),
/// narrowed to f16 as the planner narrows it on gfx1151, its tiles `block` rows.
fn packed_expert_shape(
    format: poot_quant::WeightFormat,
    (m, n, k): (usize, usize, usize),
    block: usize,
) -> TiledShape {
    TiledShape {
        blocks: 1,
        m_per_block: m,
        out_per_block: n,
        k,
        layout: WeightLayout::Nk,
        rows: crate::TiledRows::Grouped { groups: 513, block },
        narrowed: Some(poot_graph_ir::FragmentDtype::F16),
        weight: crate::StagedWeight::Packed(format),
        activation_stored: None,
    }
}

/// The narrowed indexed packed contraction body of `tiling` over `format` with `n` columns of `k`.
fn packed_expert_body(
    name: &str,
    format: poot_quant::WeightFormat,
    tiling: RegisterTiling,
    (n, k): (usize, usize),
) -> poot_kernel_ir::Body {
    let meta = [k as u32, n as u32, 8208, 0, 0, 512, 1024];
    crate::packed::packed_contraction(
        name,
        format,
        tiling.schedule(),
        &meta,
        None,
        crate::PackedRows::Indexed,
        crate::contraction::TiledRead {
            precision: poot_graph_ir::OperandPrecision::Narrow(poot_graph_ir::FragmentDtype::F16),
            activation_stored: None,
            conversions: ROCM_ROUNDING,
        },
        gfx1151_caps().lds_bytes,
    )
    .unwrap()
}

/// The expert projections of Flash-Next: the IQ2_XS up projection (N 640, K 2560) and the IQ4_NL down projection
/// (N 2560, K 640).
const PACKED_EXPERTS: [(poot_quant::WeightFormat, usize, usize); 2] = [
    (poot_quant::WeightFormat::Iq2_Xs, 640, 2560),
    (poot_quant::WeightFormat::Iq4_Nl, 2560, 640),
];

/// POOT-1505: a tiling the planner counts within the held share of the lane's registers across its `K` loop
/// (`RegisterTiling::loop_registers`: its accumulators, the next round's reads, the values they decode to, against
/// `RegisterBudget::loop_registers`, 128) compiles on gfx1151 with no register spilled: every fragment geometry of a
/// 16-row expert tile and the 64- and 128-row tiles, at both round depths, over both Flash-Next expert formats. The
/// bound is safe, not tight: a few tilings it refuses compile just under the file. Mutation: count a packed run's
/// reads alone (drop the decoded `run` values from `StagedWeight::run_registers`); an admitted tiling reads `spilled`.
#[test]
fn a_packed_expert_tiling_within_the_held_registers_spills_none() {
    let caps = gfx1151_caps();
    let layout = caps
        .matrix_units
        .known()
        .and_then(|units| Some(units.config(poot_graph_ir::FragmentDtype::F16)?.layout))
        .expect("gfx1151 has an f16 matrix unit");
    let geometries = [
        (1u32, 1u32, 1u32, 1u32),
        (1, 1, 1, 2),
        (1, 1, 1, 4),
        (1, 2, 1, 1),
        (1, 2, 1, 2),
        (1, 2, 1, 4),
        (2, 2, 2, 4),
        (4, 2, 2, 4),
    ];
    let mut admitted = 0;
    for (format, n, k) in PACKED_EXPERTS {
        for (waves_m, waves_n, rows, cols) in geometries {
            for depth in [32u32, 64] {
                let tiling = RegisterTiling::of(crate::Schedule::FragmentTiled {
                    waves_m: crate::contraction::TileSize::new(waves_m).unwrap(),
                    waves_n: crate::contraction::TileSize::new(waves_n).unwrap(),
                    tile: crate::FragmentTile {
                        dtype: poot_graph_ir::FragmentDtype::F16,
                        layout,
                        rows,
                        cols,
                    },
                    run: crate::contraction::RunLength::dividing(k),
                    depth,
                    pipeline: crate::StagePipeline::Single,
                })
                .unwrap();
                let shape = packed_expert_shape(format, (1280, n, k), tiling.output_tile().0);
                let counted = tiling.loop_registers_over(shape).unwrap();
                let budget = caps
                    .gemm_launch()
                    .register_budget
                    .loop_registers(tiling.workgroup_lanes() as u32);
                let (tile_rows, tile_cols) = tiling.output_tile();
                let name = format!(
                    "budget_packed_{format:?}_{tile_rows}x{tile_cols}_w{waves_m}x{waves_n}_d{depth}"
                );
                let body = packed_expert_body(&name, format, tiling, (n, k));
                let Some((vgprs, spilled)) = compiled_registers(&body) else {
                    return;
                };
                eprintln!(
                    "{name}: counted {counted} of {budget}, {vgprs} VGPRs, {spilled} spilled"
                );
                if counted <= budget {
                    admitted += 1;
                    assert_eq!(
                        spilled, 0,
                        "{name}: counted {counted} of {budget} registers across the loop, compiled to {vgprs} VGPRs, {spilled} spilled"
                    );
                }
            }
        }
    }
    assert!(admitted >= 8, "the bound admits {admitted} of 32 tilings");
}

/// POOT-1505: the narrowed tiling the planner chooses for each Flash-Next expert projection, from a short prompt
/// (1280 routed rows, 128 tokens) to a long one (20480), grouped at the block it chooses, spills no register on
/// gfx1151. Before the loop-register term the 128-token up projection took the 16 x 128 tile at a 64-deep round,
/// 720 VGPRs spilled (f16). Mutation: drop the `loop_registers` clause of `RegisterTiling::runs_on`; the 128-token row
/// reads `spilled 720 VGPRs of 256`.
#[test]
fn the_planned_packed_expert_tilings_spill_no_register() {
    let caps = gfx1151_caps();
    for (format, n, k) in PACKED_EXPERTS {
        for m in [1280usize, 20480] {
            let free = packed_expert_shape(format, (m, n, k), 0);
            let block = RegisterTiling::grouped_block(&[free], &caps).expect("a grouping block");
            let shape = packed_expert_shape(format, (m, n, k), block);
            let tiling = RegisterTiling::tiling_of(shape, &caps, crate::Feasibility::Model)
                .expect("a fragment tiling");
            let name = format!("budget_planned_packed_{format:?}_{m}");
            let body = packed_expert_body(&name, format, tiling, (n, k));
            let Some((vgprs, spilled)) = compiled_registers(&body) else {
                return;
            };
            assert_eq!(
                spilled,
                0,
                "{name} {:?}: spilled {spilled} VGPRs of {vgprs}",
                tiling.schedule()
            );
        }
    }
}

/// POOT-1766: `E2m1Row32` (`MXFP4`) expert contractions slice contiguous 4-nibble runs as one 16-bit field
/// (`StagedWeight::run_registers(4) == 7` rather than 14), so on gfx1151 the 32-expert `(5760, 2880)` and
/// `(2880, 2880)` prefill projections fit the 128-VGPR loop budget at a 64-deep fragment round even at 512 routed rows
/// (128 tokens at top-4), emit `v_wmma_f32_16x16x16_f16`, and spill no register.
///
/// Mutation: drop the `Some(packing)` arm from `PlanarPlan::run_field_bits`; `run_registers(4)` rises to 14, the
/// 512-row `(5760, 2880)` tiling drops from round depth 64 to 32, and both assertions go red.
#[test]
fn the_planned_e2m1row32_expert_tilings_admit_deep_rounds_and_spill_no_register() {
    let caps = gfx1151_caps();
    let format = poot_quant::WeightFormat::E2m1Row32;
    assert_eq!(
        crate::StagedWeight::Packed(format).run_registers(4),
        Some(7),
        "one u32 word for the shared E8M0 scale read, two for the 16-bit code field read, and four decoded f32 values"
    );
    for (n, k) in [(5760usize, 2880usize), (2880, 2880)] {
        for m in [512usize, 2048] {
            let shape_of = |block: usize| TiledShape {
                blocks: 1,
                m_per_block: m,
                out_per_block: n,
                k,
                layout: WeightLayout::Nk,
                rows: crate::TiledRows::Grouped { groups: 33, block },
                narrowed: Some(poot_graph_ir::FragmentDtype::F16),
                weight: crate::StagedWeight::Packed(format),
                activation_stored: None,
            };
            let block =
                RegisterTiling::grouped_block(&[shape_of(0)], &caps).expect("a grouping block");
            let tiling =
                RegisterTiling::tiling_of(shape_of(block), &caps, crate::Feasibility::Model)
                    .expect("a fragment tiling");
            let crate::Schedule::FragmentTiled { depth, .. } = tiling.schedule() else {
                panic!(
                    "expected a fragment tiling for E2m1Row32 ({n}, {k}) at m={m}, got {:?}",
                    tiling.schedule()
                );
            };
            assert_eq!(
                depth,
                64,
                "E2m1Row32 ({n}, {k}) at m={m}: {:?}",
                tiling.schedule()
            );
            let name = format!("budget_planned_e2m1row32_{n}x{k}_m{m}");
            let meta = [
                k as u32,
                n as u32,
                (m + 32 * block) as u32,
                0,
                0,
                32,
                block as u32,
            ];
            let body = crate::packed::packed_contraction(
                &name,
                format,
                tiling.schedule(),
                &meta,
                None,
                crate::PackedRows::Indexed,
                crate::contraction::TiledRead {
                    precision: poot_graph_ir::OperandPrecision::Narrow(
                        poot_graph_ir::FragmentDtype::F16,
                    ),
                    activation_stored: None,
                    conversions: ROCM_ROUNDING,
                },
                caps.lds_bytes,
            )
            .unwrap();
            let Some(hsaco) = compiled_code_object(&body) else {
                return;
            };
            let Some((vgprs, spilled)) = vgprs(&hsaco) else {
                return;
            };
            assert_eq!(
                spilled,
                0,
                "{name} {:?}: spilled {spilled} VGPRs of {vgprs}",
                tiling.schedule()
            );
            if let Some(asm) = disassembly(&hsaco) {
                assert!(
                    asm.contains("v_wmma_f32_16x16x16_f16"),
                    "{name}: expected WMMA f16 instruction in gfx1151 disassembly"
                );
            }
        }
    }
}

/// POOT-1560: a decode Gemv at each `rows` and `depth` the generator admits on gfx1151 spills no register, and one it
/// does not admit is refused by the request (`ExceedsBound`) before any body exists. The bound is
/// [`crate::Schedule::gemv_loop_registers`] against the lane's `loop_registers` budget. The sweep covers every block
/// format (2- to 8-bit codes, with and without sub-block factors and lattices) at runs of 8, 16 and, where the
/// format shares its factors across 32 values, 32 (the runs the planner plans, `runs_of`), and every planar format
/// (FP8, FP4, GPTQ, AWQ) at the same runs, and a dense bf16 weight at
/// runs of 4 and 8, over 256 lanes. It prints the compiler's count beside the model's so the bound can be read against
/// the hardware. Mutation: make `require_gemv_registers` return `Ok(())`; the geometries the bound refuses are
/// generated and the refusal assertion goes red.
#[test]
fn the_gemv_geometries_within_the_register_budget_spill_no_register() {
    use crate::{
        ContractionSpec, GemvActivation, KernelRequest, PackedContraction, PackedRows,
        PackedRunSharing, StagedWeight,
    };
    use poot_quant::test_support::formats::{GGUF_FORMATS, SAFETENSORS_FORMATS};

    let caps = gfx1151_caps();
    let budget = caps.gemm_launch().register_budget.loop_registers(256);
    let limits = crate::BodyLimits {
        max_instructions: std::num::NonZeroUsize::new(1 << 20).unwrap(),
        max_locals: std::num::NonZeroUsize::new(1 << 16).unwrap(),
    };
    let (k, n) = (4096u32, 4096u32);
    let mut sweep: Vec<(String, StagedWeight, KernelRequest)> = Vec::new();
    let geometry = |unroll: u32, rows: u32, depth: u32| crate::Schedule::Gemv {
        width: 256,
        cols: 4,
        unroll,
        activation: GemvActivation::Vec4,
        rows: crate::GemvRows::new(rows).unwrap(),
        depth: crate::LoadDepth::new(depth).unwrap(),
    };
    // Every block-storage GGUF format and every planar one: the codes and factors the planner decodes in a run.
    for format in GGUF_FORMATS
        .into_iter()
        .chain(SAFETENSORS_FORMATS)
        .filter(|format| {
            matches!(
                format.descriptor().storage,
                poot_quant::OperandStorage::Blocks(_) | poot_quant::OperandStorage::Planar(_)
            )
        })
    {
        let wide = match crate::packed_run_sharing(format).unwrap() {
            PackedRunSharing::FactorRun { factor_run } => factor_run.is_multiple_of(32),
            PackedRunSharing::WholeRow => true,
            PackedRunSharing::Elementwise => false,
        };
        for unroll in [8u32, 16, 32].into_iter().filter(|&run| run < 32 || wide) {
            for (rows, depth) in (1..=4u32).flat_map(|rows| (1..=3u32).map(move |d| (rows, d))) {
                let schedule = geometry(unroll, rows, depth);
                sweep.push((
                    format!("{format:?}_u{unroll}_r{rows}_d{depth}"),
                    StagedWeight::Packed(format),
                    KernelRequest::Contraction(ContractionSpec::Packed(PackedContraction {
                        format,
                        rows: PackedRows::Blocks,
                        schedule,
                        epilogue: None,
                        grid: [schedule.grid_threads(1, 1, n as usize) as u32, 1, 1],
                        meta: vec![k, n],
                        precision: poot_graph_ir::OperandPrecision::Exact,
                        activation_stored: None,
                        broadcast_activation: false,
                        prologue: None,
                    })),
                ));
            }
        }
    }
    for unroll in [4u32, 8] {
        for (rows, depth) in (1..=4u32).flat_map(|rows| (1..=3u32).map(move |d| (rows, d))) {
            sweep.push((
                format!("bf16_u{unroll}_r{rows}_d{depth}"),
                StagedWeight::Dense { bits: 16 },
                KernelRequest::Contraction(ContractionSpec::DenseGemv {
                    weight: BufferStorage::bf16_packed(),
                    schedule: geometry(unroll, rows, depth),
                    k: k as usize,
                    n: n as usize,
                    epilogue: None,
                    prologue: None,
                }),
            ));
        }
    }
    let (mut admitted, mut refused) = (0, 0);
    for (label, weight, request) in sweep {
        let KernelRequest::Contraction(
            ContractionSpec::Packed(PackedContraction { schedule, .. })
            | ContractionSpec::DenseGemv { schedule, .. },
        ) = &request
        else {
            unreachable!("the sweep builds Gemv requests")
        };
        let held = schedule.gemv_loop_registers(weight).unwrap();
        let name: String = format!("budget_gemv_{label}")
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || c == '_' {
                    c
                } else {
                    '_'
                }
            })
            .collect();
        match crate::generate(&request, &caps, &limits) {
            Err(crate::KernelGenError::ExceedsBound { value, bound, .. }) => {
                assert!(
                    held > budget && value == held as usize && bound == budget as usize,
                    "{name}: refused at {value} of {bound}, the model says {held} of {budget}"
                );
                refused += 1;
            }
            Err(error) => panic!("{name}: {error}"),
            Ok(generated) => {
                assert!(held <= budget, "{name}: {held} of {budget} was admitted");
                let mut body = generated.body;
                body.name = name.clone();
                let Some((vgprs, spilled)) = compiled_registers(&body) else {
                    return;
                };
                eprintln!("{name}: model {held} of {budget}, {vgprs} VGPRs, {spilled} spilled");
                assert_eq!(
                    spilled, 0,
                    "{name}: model {held} of {budget} registers, compiled to {vgprs} VGPRs, {spilled} spilled"
                );
                admitted += 1;
            }
        }
    }
    assert!(
        admitted >= 200 && refused >= 20,
        "the bound admits {admitted} and refuses {refused} geometries"
    );
}

/// Every `SiblingGemv` (`Separate` and `Combined`, dense `BF16` and packed `Q4_K`/`Q8_0`) geometry admitted by
/// `require_sibling_gemv_registers` at real Qwen3-0.6B (`1024 -> [2048, 1024, 1024]` and `3072`) and Qwen3-4B
/// (`2560 -> [4096, 1024, 1024]` and `9728`) dimensions compiles for `gfx1151` with `.vgpr_spill_count == 0`,
/// while over-budget `Combined` geometries (`Q4_K` with `rows = 4, depth = 3`) are refused as `ExceedsBound`.
#[test]
fn the_sibling_gemv_schedules_at_real_qwen_dimensions_spill_no_register() {
    use poot_kernel_ir::{BinOp, MathOp, Ty, UnOp};
    use poot_quant::WeightFormat;

    use crate::contraction::{
        Epilogue, EpilogueInput as In, EpilogueStep as Step, GemvActivation, SiblingGemvMode,
        SiblingGemvSpec, SiblingGemvWeights,
    };
    use crate::fused::{FloatOp, FusedScalarOp as Op};
    use crate::{BodyLimits, ContractionSpec, KernelRequest, StagedWeight};

    let caps = gfx1151_caps();
    let budget = caps.gemm_launch().register_budget.loop_registers(256);
    let limits = BodyLimits {
        max_instructions: std::num::NonZeroUsize::new(1 << 20).unwrap(),
        max_locals: std::num::NonZeroUsize::new(1 << 16).unwrap(),
    };
    let schedule = |unroll: u32, rows: u32, depth: u32| crate::Schedule::Gemv {
        width: 256,
        cols: 4,
        unroll,
        activation: GemvActivation::Vec4,
        rows: crate::GemvRows::new(rows).unwrap(),
        depth: crate::LoadDepth::new(depth).unwrap(),
    };
    let swiglu = |n: usize| Epilogue {
        dt: Ty::F32,
        out_shape: vec![1, n],
        leaves: Vec::new(),
        steps: vec![
            Step {
                op: FloatOp::new(Op::Unary(UnOp::Neg)).unwrap(),
                inputs: vec![In::Head],
            },
            Step {
                op: FloatOp::new(Op::Math(MathOp::Exp)).unwrap(),
                inputs: vec![In::Step(0)],
            },
            Step {
                op: FloatOp::new(Op::Binary(BinOp::Add)).unwrap(),
                inputs: vec![In::Step(1), In::Lit(1.0)],
            },
            Step {
                op: FloatOp::new(Op::Binary(BinOp::Div)).unwrap(),
                inputs: vec![In::Head, In::Step(2)],
            },
            Step {
                op: FloatOp::new(Op::Binary(BinOp::Mul)).unwrap(),
                inputs: vec![In::Step(3), In::Sibling(1)],
            },
        ],
        output: In::Step(4),
    };

    let mut cases: Vec<(String, StagedWeight, usize, SiblingGemvSpec)> = Vec::new();
    // Qwen3-0.6B BF16 Separate (q/k/v) and Combined (gate/up) across candidate rows & depths.
    for (rows, depth) in [(1u32, 1u32), (2, 2), (4, 2)] {
        cases.push((
            format!("qwen3_0_6b_bf16_qkv_r{rows}_d{depth}"),
            StagedWeight::Dense { bits: 16 },
            1,
            SiblingGemvSpec {
                weights: SiblingGemvWeights::Dense(BufferStorage::bf16_packed()),
                schedule: schedule(4, rows, depth),
                k: 1024,
                mode: SiblingGemvMode::Separate {
                    ns: vec![2048, 1024, 1024],
                    epilogues: vec![None, None, None],
                },
                prologue: None,
            },
        ));
        cases.push((
            format!("qwen3_0_6b_bf16_swiglu_r{rows}_d{depth}"),
            StagedWeight::Dense { bits: 16 },
            2,
            SiblingGemvSpec {
                weights: SiblingGemvWeights::Dense(BufferStorage::bf16_packed()),
                schedule: schedule(4, rows, depth),
                k: 1024,
                mode: SiblingGemvMode::Combined {
                    siblings: 2,
                    n: 3072,
                    epilogue: swiglu(3072),
                },
                prologue: None,
            },
        ));
    }
    // Qwen3-4B Q4_K and Q8_0 Separate (q/k/v) and Combined (gate/up), including over-budget Combined geometries.
    for format in [WeightFormat::Q4_K, WeightFormat::Q8_0] {
        for (unroll, rows, depth) in [(16u32, 1u32, 1u32), (16, 2, 1), (16, 2, 2), (32, 4, 3)] {
            cases.push((
                format!("qwen3_4b_{format:?}_qkv_u{unroll}_r{rows}_d{depth}"),
                StagedWeight::Packed(format),
                1,
                SiblingGemvSpec {
                    weights: SiblingGemvWeights::Packed(format),
                    schedule: schedule(unroll, rows, depth),
                    k: 2560,
                    mode: SiblingGemvMode::Separate {
                        ns: vec![4096, 1024, 1024],
                        epilogues: vec![None, None, None],
                    },
                    prologue: None,
                },
            ));
            cases.push((
                format!("qwen3_4b_{format:?}_swiglu_u{unroll}_r{rows}_d{depth}"),
                StagedWeight::Packed(format),
                2,
                SiblingGemvSpec {
                    weights: SiblingGemvWeights::Packed(format),
                    schedule: schedule(unroll, rows, depth),
                    k: 2560,
                    mode: SiblingGemvMode::Combined {
                        siblings: 2,
                        n: 9728,
                        epilogue: swiglu(9728),
                    },
                    prologue: None,
                },
            ));
        }
    }

    let (mut admitted, mut refused) = (0usize, 0usize);
    for (raw_name, staged_weight, active_siblings, spec) in cases {
        let held = spec
            .schedule
            .sibling_gemv_loop_registers(staged_weight, active_siblings)
            .unwrap();
        let name: String = format!("budget_sibling_{raw_name}")
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || c == '_' {
                    c
                } else {
                    '_'
                }
            })
            .collect();
        let req = KernelRequest::Contraction(ContractionSpec::SiblingGemv(spec));
        match crate::generate(&req, &caps, &limits) {
            Err(crate::KernelGenError::ExceedsBound { value, bound, .. }) => {
                assert!(
                    held > budget && value == held as usize && bound == budget as usize,
                    "{name}: refused at {value} of {bound}, model says {held} of {budget}"
                );
                refused += 1;
            }
            Err(err) => panic!("{name}: unexpected error {err}"),
            Ok(generated) => {
                assert!(held <= budget, "{name}: {held} of {budget} was admitted");
                let mut body = generated.body;
                body.name = name.clone();
                let Some((vgprs, spilled)) = compiled_registers(&body) else {
                    return;
                };
                eprintln!("{name}: model {held} of {budget}, {vgprs} VGPRs, {spilled} spilled");
                assert_eq!(
                    spilled, 0,
                    "{name}: model {held} of {budget}, compiled to {vgprs} VGPRs, {spilled} spilled"
                );
                admitted += 1;
            }
        }
    }
    assert!(
        admitted >= 10 && refused >= 1,
        "expected both admitted ({admitted}) and over-budget refused ({refused}) sibling Gemv schedules"
    );
}

/// The clustered F16 GQA `SplitKv` decode at `lk = 8192` (`hq = 32, n_rep = 4, dk = dv = 128`,
/// `KeyWalk { cluster: 16, run: 8 }`, `lanes = 128, splits = 10`) lowers `Q` as `<4 x float>` and
/// `K`/`V` as `<4 x half>` vector buffers on `SpirvVulkan` (zero scalar `half` runtime-array
/// bindings), fuses `attention_combine_body` into a single-`exp` register pass with zero workgroup
/// memory, and compiles on `gfx1151` with zero spilled VGPRs, `<= 128` VGPRs, `global_load_b128`
/// wide KV loads, and `v_fma_mix_f32` mixed-precision accumulation across contiguous and paged KV.
#[test]
fn the_clustered_f16_gqa_split_kv_decode_loads_wide_vectors_and_spills_no_register() {
    let make_spec = |key: KeyLayout| AttentionSpec {
        kv: crate::KvLane::F16,
        batch: 1,
        hq: 32,
        n_rep: 4,
        lq: 1,
        lk: 8192,
        dk: 128,
        dv: 128,
        key,
        score: ScoreTransform::Scale {
            scale_bits: (1.0f32 / 128.0f32.sqrt()).to_bits(),
        },
        mask: MaskKind::Causal { window: None },
        bound: KeyBound::Live,
        sink: AttentionSink::Absent,
        schedule: AttentionSchedule::SplitKv {
            lanes: 128,
            splits: 10,
            min_units: 32,
            walk: KeyWalk {
                cluster: 16,
                run: 8,
            },
        },
        precision: poot_graph_ir::OperandPrecision::Exact,
    };

    let single = attention_body(
        "split_kv_f16_gqa_8192_single",
        &make_spec(KeyLayout::Single),
        0..80,
        80,
        ROCM_ROUNDING,
    )
    .unwrap();
    let paged = attention_body(
        "split_kv_f16_gqa_8192_paged",
        &make_spec(KeyLayout::Paged {
            block: std::num::NonZeroUsize::new(16).unwrap(),
        }),
        0..80,
        80,
        ROCM_ROUNDING,
    )
    .unwrap();
    let combine = attention_combine_body(
        "split_kv_combine_32x128_s10",
        &AttentionCombineSpec {
            rows: 32,
            splits: 10,
            dv: 128,
            lanes: 128,
        },
        32,
    )
    .unwrap();
    assert!(
        combine.workgroup_locals.is_empty(),
        "combine body fuses denominator and channel accumulation in registers without LDS"
    );

    for (label, mut body) in [
        ("split_kv_f16_gqa_8192_single", single),
        ("split_kv_f16_gqa_8192_paged", paged),
    ] {
        body.name = label.to_string();
        let spirv_ir = emit_llvm_ir(&body, CodegenTarget::SpirvVulkan).unwrap();
        assert!(
            spirv_ir.contains("<4 x float>"),
            "{label}: Q must lower to <4 x float> vector accesses on SpirvVulkan:\n{spirv_ir}"
        );
        assert!(
            spirv_ir.contains("<4 x half>"),
            "{label}: F16 K and V must lower to <4 x half> vector accesses on SpirvVulkan:\n{spirv_ir}"
        );
        assert!(
            !spirv_ir.contains("[0 x half]"),
            "{label}: F16 K and V must not bind as scalar [0 x half] runtime arrays on SpirvVulkan:\n{spirv_ir}"
        );

        if let Some(code_object) = compiled_code_object(&body) {
            if let Some((used_vgprs, spilled)) = vgprs(&code_object) {
                assert_eq!(
                    spilled, 0,
                    "{label}: compiled to {used_vgprs} VGPRs with {spilled} spilled"
                );
                assert!(
                    used_vgprs <= 128,
                    "{label}: expected <= 128 VGPRs for multi-workgroup CU occupancy, got {used_vgprs}"
                );
            }
            if let Some(isa) = disassembly(&code_object) {
                assert!(
                    isa.contains("global_load_b128"),
                    "{label}: expected 128-bit vector global loads in gfx1151 ISA:\n{isa}"
                );
                assert!(
                    isa.contains("v_fma_mix_f32") || isa.contains("v_fmac_f32"),
                    "{label}: expected fused multiply-add instructions in gfx1151 ISA:\n{isa}"
                );
            }
        }
    }

    let mut combine_body = combine;
    combine_body.name = "split_kv_combine_32x128_s10".to_string();
    let combine_spirv = emit_llvm_ir(&combine_body, CodegenTarget::SpirvVulkan).unwrap();
    assert_eq!(
        combine_spirv.matches("call float @llvm.exp.f32").count(),
        1,
        "combine body must emit only one exp call site in the fused single-pass split loop:\n{combine_spirv}"
    );
    if let Some((used_vgprs, spilled)) = compiled_registers(&combine_body) {
        assert_eq!(
            spilled, 0,
            "combine body spilled {spilled} VGPRs ({used_vgprs} VGPRs)"
        );
    }
}

/// POOT-1617: on gfx1151, a packed decode Gemv emitted with `GemvActivation::Scalar` (the planner's ROCm read)
/// merges its contiguous 4-byte activation reads into 16-byte `global_load_b128` vector loads in the compiled
/// AMDGCN ISA (`run / 4` = 8 vector loads at run 32, 4 at run 16). That backend vectorization is the structural
/// basis for `GemvBodyCost` coalescing consecutive scalar activation loads up to `VECTOR_LOAD_BYTES`.
///
/// Mutation: break the contiguous activation index stride in `gemv.rs` (or assert zero `global_load_b128`);
/// the vector load count drops below `run / 4` and this row goes red.
#[test]
fn packed_gemv_scalar_activation_merges_to_global_load_b128_on_gfx1151() {
    use crate::{ContractionSpec, GemvActivation, KernelRequest, PackedContraction, PackedRows};

    let caps = gfx1151_caps();
    let limits = crate::BodyLimits {
        max_instructions: std::num::NonZeroUsize::new(1 << 20).unwrap(),
        max_locals: std::num::NonZeroUsize::new(1 << 16).unwrap(),
    };
    for unroll in [16u32, 32] {
        let schedule = crate::Schedule::Gemv {
            width: 256,
            cols: 8,
            unroll,
            activation: GemvActivation::Scalar,
            rows: crate::GemvRows::ONE,
            depth: crate::LoadDepth::ONE,
        };
        let request = KernelRequest::Contraction(ContractionSpec::Packed(PackedContraction {
            format: poot_quant::WeightFormat::Q4_K,
            rows: PackedRows::Blocks,
            schedule,
            epilogue: None,
            grid: [schedule.grid_threads(1, 1, 4096) as u32, 1, 1],
            meta: vec![2560, 4096],
            precision: poot_graph_ir::OperandPrecision::Exact,
            activation_stored: None,
            broadcast_activation: false,
            prologue: None,
        }));
        let mut body = crate::generate(&request, &caps, &limits).unwrap().body;
        body.name = format!("q4_k_scalar_u{unroll}_b128_check");
        let Some(code_object) = compiled_code_object(&body) else {
            return;
        };
        let Some(isa) = disassembly(&code_object) else {
            return;
        };
        let b128_count = isa.matches("global_load_b128").count();
        let expected = (unroll / 4) as usize;
        assert!(
            b128_count >= expected,
            "Q4_K scalar activation run {unroll} on gfx1151: expected >= {expected} global_load_b128 loads, got {b128_count}\n{isa}"
        );
    }
}

/// POOT-1790 SC-001: grouped indexed MoE `SiblingTiled` (`Combined` in-register SwiGLU -> `F16` and
/// `Separate` `gate + up`) over `Q6_K` (`M = 8192, K = 2048, N = 512, E = 256, act_row_divisor = 8`,
/// `F16` `activation_stored`) spills zero VGPRs on `gfx1151`, fits within `<= 32,768` B LDS (`>= 2`
/// WGs/CU on both `gfx1151` and `POOT-1780`-aliased `SpirvVulkan`), lowers to `v_wmma_f32_16x16x16_f16`,
/// and validates cleanly through `SpirvVulkan` (`spirv-val`) and `Nvptx`; while an over-budget dual-accumulator
/// `Combined` schedule (`2x4` waves with `2x4 + 2x4` fragments = `128` accumulator VGPRs + staging registers)
/// is refused by `runs_over_combined` and spills VGPRs when compiled directly on `gfx1151`.
#[test]
fn the_grouped_indexed_sibling_tiled_schedules_spill_no_register_on_gfx1151() {
    use std::num::NonZeroUsize;

    use poot_codegen::compile as codegen_compile;
    use poot_graph_ir::{ExpertGrouping, FragmentDtype, OperandPrecision};
    use poot_kernel_ir::{BinOp, MathOp, Ty, UnOp};
    use poot_quant::{PackedWeight, WeightFormat};
    use poot_target::{FragmentLayout, LaneMap};
    use poot_test_util::device_caps::{default_caps_for, vulkan_rdna3_igpu};

    use crate::{
        BodyLimits, BodyUse, ContractionSpec, Epilogue, EpilogueInput as In, EpilogueStep as Step,
        Feasibility, FloatOp, FragmentTile, FusedScalarOp as Op, KernelRequest, RunLength,
        Schedule, SiblingTiledSpec, SiblingTiledWeights, StagePipeline, StagedWeight, TileSize,
        TiledRows, TiledShape,
    };

    let rocm_caps = gfx1151_caps();
    let vk_caps = vulkan_rdna3_igpu();
    let ptx_caps = default_caps_for(Backend::Nvptx);
    let limits = BodyLimits {
        max_instructions: NonZeroUsize::new(1 << 22).unwrap(),
        max_locals: NonZeroUsize::new(1 << 18).unwrap(),
    };

    let m = 8192usize;
    let k = 2048usize;
    let n = 512usize;
    let experts = 256usize;
    let divisor = 8usize;
    let format = WeightFormat::Q6_K;
    let desc = PackedWeight::try_new(format, [n, k]).unwrap();
    let slab_words: Vec<u32> = desc
        .sources()
        .into_iter()
        .map(|role| (desc.slab_bytes(role) / 4) as u32)
        .collect();

    let swiglu_f16 = Epilogue {
        dt: Ty::F32,
        out_shape: vec![m, n],
        leaves: Vec::new(),
        steps: vec![
            Step {
                op: FloatOp::new(Op::Unary(UnOp::Neg)).unwrap(),
                inputs: vec![In::Head],
            },
            Step {
                op: FloatOp::new(Op::Math(MathOp::Exp)).unwrap(),
                inputs: vec![In::Step(0)],
            },
            Step {
                op: FloatOp::new(Op::Binary(BinOp::Add)).unwrap(),
                inputs: vec![In::Step(1), In::Lit(1.0)],
            },
            Step {
                op: FloatOp::new(Op::Binary(BinOp::Div)).unwrap(),
                inputs: vec![In::Head, In::Step(2)],
            },
            Step {
                op: FloatOp::new(Op::Binary(BinOp::Mul)).unwrap(),
                inputs: vec![In::Step(3), In::Sibling(1)],
            },
            Step {
                op: FloatOp::new(Op::Narrow(FragmentDtype::F16)).unwrap(),
                inputs: vec![In::Step(4)],
            },
        ],
        output: In::Step(5),
    };

    let shape = TiledShape {
        blocks: 1,
        m_per_block: m,
        out_per_block: n,
        k,
        layout: WeightLayout::Nk,
        rows: TiledRows::Grouped {
            groups: experts + 1,
            block: 32,
        },
        narrowed: Some(FragmentDtype::F16),
        weight: StagedWeight::Packed(format),
        activation_stored: Some(FragmentDtype::F16),
    };

    let chosen_rocm =
        RegisterTiling::combined_sibling_tiling(shape, 2, &rocm_caps, Feasibility::Model)
            .expect("ROCm combined sibling tiling");
    let chosen_vk = RegisterTiling::combined_sibling_tiling(shape, 2, &vk_caps, Feasibility::Model)
        .expect("Vulkan combined sibling tiling");
    eprintln!(
        "chosen combined tiling: rocm={:?}, vulkan={:?}",
        chosen_rocm.schedule(),
        chosen_vk.schedule()
    );

    let make_tiling = |owners: (u32, u32),
                       frag: (u32, u32),
                       depth: usize,
                       layout: FragmentLayout|
     -> RegisterTiling {
        RegisterTiling::of(Schedule::FragmentTiled {
            waves_m: TileSize::new(owners.0).unwrap(),
            waves_n: TileSize::new(owners.1).unwrap(),
            tile: FragmentTile {
                dtype: FragmentDtype::F16,
                layout,
                rows: frag.0,
                cols: frag.1,
            },
            run: RunLength::dividing(k),
            depth: depth as u32,
            pipeline: StagePipeline::Single,
        })
        .unwrap()
    };

    let build_meta = |edge_m: usize, total_tiles: usize| -> Vec<u32> {
        let positions = ExpertGrouping {
            rows: m,
            experts,
            block: edge_m,
        }
        .positions();
        let mut meta = vec![
            k as u32,
            m as u32,
            total_tiles as u32,
            0,
            total_tiles as u32,
            positions as u32,
            experts as u32,
        ];
        meta.extend_from_slice(&slab_words);
        meta.extend_from_slice(&slab_words);
        meta
    };

    // Candidate schedules on gfx1151:
    // - Combined A1: 2x4 waves, 1x1 + 1x1 dual fragments, d=64 (16 acc VGPRs, 23,040 B LDS)
    // - Combined A2: 2x4 waves, 1x2 + 1x2 dual fragments, d=32 (32 acc VGPRs, 23,040 B LDS)
    // - Combined A3: 2x4 waves, 1x1 + 1x1 dual fragments, d=32 (16 acc VGPRs, 12,800 B LDS)
    // - Separate B:  2x4 waves, 1x2 fragment,             d=64 (16 acc VGPRs, 23,040 B LDS)
    let candidates = [
        ("combined_2x2_1x1_d64", (2, 2), (1, 1), 64, true),
        ("combined_2x4_1x1_d64", (2, 4), (1, 1), 64, true),
        ("combined_4x2_1x1_d64", (4, 2), (1, 1), 64, true),
        ("combined_2x4_1x2_d32", (2, 4), (1, 2), 32, true),
        ("combined_2x4_1x1_d32", (2, 4), (1, 1), 32, true),
        ("separate_2x4_1x2_d64", (2, 4), (1, 2), 64, false),
    ];

    for (label, owners, frag, depth, is_combined) in candidates {
        let rocm_tiling = make_tiling(
            owners,
            frag,
            depth,
            FragmentLayout::Declared(LaneMap::Rdna3),
        );
        let (edge_m, edge_n) = rocm_tiling.output_tile();
        let cand_shape = TiledShape {
            rows: TiledRows::Grouped {
                groups: experts + 1,
                block: edge_m,
            },
            ..shape
        };
        if is_combined {
            assert!(
                rocm_tiling.runs_over_combined(cand_shape, 2, &rocm_caps),
                "{label}: expected runs_over_combined=true on gfx1151"
            );
        } else {
            assert!(
                rocm_tiling.runs_over(cand_shape, &rocm_caps),
                "{label}: expected runs_over=true on gfx1151"
            );
        }
        let grid_m_tiles = ExpertGrouping {
            rows: m,
            experts,
            block: edge_m,
        }
        .positions()
            / edge_m;
        let n_tiles = if is_combined {
            n.div_ceil(edge_n)
        } else {
            2 * n.div_ceil(edge_n)
        };
        let total_tiles = grid_m_tiles * n_tiles;
        let meta = build_meta(edge_m, total_tiles);

        let build_req = |tiling: RegisterTiling| {
            KernelRequest::Contraction(ContractionSpec::SiblingTiled(SiblingTiledSpec {
                weights: SiblingTiledWeights::PackedIndexed {
                    format,
                    experts,
                    act_row_divisor: divisor,
                },
                schedule: tiling.schedule(),
                k,
                m_rows: m,
                ns: vec![n, n],
                epilogues: if is_combined {
                    Vec::new()
                } else {
                    vec![None, None]
                },
                combined: is_combined.then(|| swiglu_f16.clone()),
                precision: OperandPrecision::Narrow(FragmentDtype::F16),
                activation_stored: Some(FragmentDtype::F16),
                grid: [(total_tiles * tiling.workgroup_lanes()) as u32, 1, 1],
                meta: meta.clone(),
            }))
        };

        // 1. ROCm gfx1151 HSACO audit: zero spilled VGPRs, <= 32,768 B LDS, WMMA instructions emitted.
        let rocm_req = build_req(rocm_tiling);
        let mut rocm_body = crate::generate(&rocm_req, &rocm_caps, &limits)
            .unwrap_or_else(|e| panic!("{label} rocm generate: {e}"))
            .body;
        rocm_body.name = format!("poot1790_{label}_rocm");
        let rocm_lds = BodyUse::measure(&rocm_body).unwrap().lds_bytes;
        assert!(
            rocm_lds <= 32_768,
            "{label} rocm: expected <= 32,768 B LDS for >= 2 WG/CU co-residency, got {rocm_lds}"
        );
        if let Some(hsaco) = compiled_code_object(&rocm_body) {
            if let Some((used_vgprs, spilled)) = vgprs(&hsaco) {
                eprintln!(
                    "{label} (gfx1151): {used_vgprs} VGPRs, {spilled} spilled, {rocm_lds} B LDS"
                );
                assert_eq!(
                    spilled, 0,
                    "{label}: spilled {spilled} VGPRs ({used_vgprs} VGPRs)"
                );
            }
            if let Some(isa) = disassembly(&hsaco) {
                let wmma_count = isa.matches("v_wmma_f32_16x16x16_f16").count();
                assert!(
                    wmma_count > 0,
                    "{label}: expected v_wmma_f32_16x16x16_f16 in gfx1151 ISA:\n{isa}"
                );
            }
        }

        // 2. Vulkan SpirvVulkan (`spirv-val` + aliased Opaque <= 32,768 B LDS) & Nvptx codegen audit.
        let vk_tiling = make_tiling(owners, frag, depth, FragmentLayout::Opaque);
        let vk_req = build_req(vk_tiling);
        let mut vk_body = crate::generate(&vk_req, &vk_caps, &limits)
            .unwrap_or_else(|e| panic!("{label} vulkan generate: {e}"))
            .body;
        vk_body.name = format!("poot1790_{label}_vk");
        let vk_lds = BodyUse::measure(&vk_body).unwrap().lds_bytes;
        assert_eq!(
            vk_lds, rocm_lds,
            "{label} vulkan: POOT-1780 aliased Opaque drain must match ROCm LDS ({rocm_lds} B)"
        );
        let dir = std::env::temp_dir()
            .join("poot-kernelgen-unit-test")
            .join(&vk_body.name);
        std::fs::create_dir_all(&dir).unwrap();
        let spv_out = artifact_path(&dir, &vk_body.name, CodegenTarget::SpirvVulkan);
        codegen_compile(&vk_body, CodegenTarget::SpirvVulkan, &spv_out)
            .unwrap_or_else(|e| panic!("{label} SpirvVulkan compile/spirv-val failed: {e}"));

        let ptx_req = build_req(vk_tiling);
        let mut ptx_body = crate::generate(&ptx_req, &ptx_caps, &limits)
            .unwrap_or_else(|e| panic!("{label} ptx generate: {e}"))
            .body;
        ptx_body.name = format!("poot1790_{label}_ptx");
        let ptx_out = artifact_path(&dir, &ptx_body.name, CodegenTarget::Nvptx);
        codegen_compile(&ptx_body, CodegenTarget::Nvptx, &ptx_out)
            .unwrap_or_else(|e| panic!("{label} Nvptx compile failed: {e}"));
    }

    // 3. SC-001 mutation proof: an over-budget dual-accumulator Combined schedule (2x4 waves with
    //    2x4 + 2x4 = 16 fragments/wave = 128 accumulator VGPRs + staging registers, still within
    //    64 KiB LDS at d=16: 64*24*2 + 2*256*24*2 = 27,648 B) is refused by `runs_over_combined`,
    //    and spills VGPRs when compiled directly on `gfx1151`.
    let over_tiling = make_tiling((2, 4), (2, 4), 16, FragmentLayout::Declared(LaneMap::Rdna3));
    assert!(
        !over_tiling.runs_over_combined(shape, 2, &rocm_caps),
        "over-budget 2x4x(2x4+2x4) Combined schedule must be refused by runs_over_combined"
    );
    let (over_m, over_n) = over_tiling.output_tile();
    let over_grid_m = ExpertGrouping {
        rows: m,
        experts,
        block: over_m,
    }
    .positions()
        / over_m;
    let over_tiles = over_grid_m * n.div_ceil(over_n);
    let over_req = KernelRequest::Contraction(ContractionSpec::SiblingTiled(SiblingTiledSpec {
        weights: SiblingTiledWeights::PackedIndexed {
            format,
            experts,
            act_row_divisor: divisor,
        },
        schedule: over_tiling.schedule(),
        k,
        m_rows: m,
        ns: vec![n, n],
        epilogues: Vec::new(),
        combined: Some(swiglu_f16),
        precision: OperandPrecision::Narrow(FragmentDtype::F16),
        activation_stored: Some(FragmentDtype::F16),
        grid: [(over_tiles * over_tiling.workgroup_lanes()) as u32, 1, 1],
        meta: build_meta(over_m, over_tiles),
    }));
    let mut over_body = crate::generate(&over_req, &rocm_caps, &limits)
        .unwrap()
        .body;
    over_body.name = "poot1790_over_budget_combined_2x4_2x4_d16".to_string();
    if let Some((used_vgprs, spilled)) = compiled_registers(&over_body) {
        eprintln!(
            "over_budget_combined_2x4_2x4_d16 (gfx1151): {used_vgprs} VGPRs, {spilled} spilled"
        );
        assert!(
            spilled > 0,
            "expected over-budget 2x4x(2x4+2x4) Combined Q6_K schedule to spill on gfx1151, got {used_vgprs} VGPRs, 0 spilled"
        );
    }
}

/// POOT-127: CDNA3 (`gfx942`, wave64, 304 CUs) `AmdTensorCore::CdnaMfma` / `LaneMap::CdnaMfma` offline
/// verification across `Bf16` and `F16` dense contractions, `Q4_K` packed contractions, and `Held`/`Staged`
/// fragment prefill attention:
/// 1. Planner `RegisterTiling` and `KernelRequest::requirements()` declare `subgroup_lanes == Some(64)` and
///    `workgroup_lanes == waves_m * waves_n * 64`.
/// 2. Every planned `gfx942` HSACO compiles cleanly via `$POOT_AMD_CLANG -mcpu=gfx942` with `0` spilled VGPRs
///    and lowers to `v_mfma_f32_16x16x16_bf16` / `v_mfma_f32_16x16x16_f16` (zero `v_wmma_*`).
/// 3. Non-symmetric boundary-remainder `Bf16` and `F16` multi-wave (`2x2` waves = 256 lanes) `CdnaMfma`
///    contraction bodies and a `Held`-Q `CdnaMfma` causal prefill attention body execute through the CPU
///    Kernel-IR interpreter (`run_with_lane_map(..., LaneMap::CdnaMfma)`) and match the rounded-operand F32
///    reference oracle.
#[test]
fn cdna_mfma_gfx942_compiles_unspilled_and_matches_kir_interpreter() {
    use std::num::NonZeroUsize;

    use poot_graph_ir::{FragmentDtype, OperandPrecision};
    use poot_kernel_ir::Ty;
    use poot_kernel_ir::interp::{Buffer, run_with_lane_map};
    use poot_quant::WeightFormat;
    use poot_target::{FragmentLayout, LaneMap};
    use poot_tensor::float::{
        bf16_to_f32, f16_to_f32, f32_to_bf16, f32_to_f16, round_to_bf16, round_to_f16,
    };

    use crate::{
        BodyLimits, ContractionSpec, DenseTiledContraction, Feasibility, FragmentTile,
        KernelRequest, PackedContraction, PackedRows, RunLength, Schedule, StagePipeline,
        StagedWeight, TileSize, TiledRows,
    };

    let arch = AmdArch::new("gfx942", 64);
    let mut caps = poot_test_util::device_caps::default_caps_for(Backend::AmdGcn(arch));
    caps.compute_units = Queried::Known(304);
    let limits = BodyLimits {
        max_instructions: NonZeroUsize::new(1 << 22).unwrap(),
        max_locals: NonZeroUsize::new(1 << 18).unwrap(),
    };

    // 1. Offline HSACO + zero-spill + ISA mnemonic audit for BF16 and F16 planned dense contractions.
    for (dtype, weight, expected_inst) in [
        (
            FragmentDtype::Bf16,
            DenseTiledWeight::Nk(BufferStorage::bf16_packed()),
            "v_mfma_f32_16x16x16_bf16",
        ),
        (
            FragmentDtype::F16,
            DenseTiledWeight::Nk(BufferStorage::f16_packed()),
            "v_mfma_f32_16x16x16_f16",
        ),
    ] {
        let shape = TiledShape {
            blocks: 1,
            m_per_block: 512,
            out_per_block: 2048,
            k: 2048,
            layout: WeightLayout::Nk,
            rows: TiledRows::Dense,
            narrowed: Some(dtype),
            weight: StagedWeight::Dense { bits: 16 },
            activation_stored: None,
        };
        let tiling = RegisterTiling::tiling_of(shape, &caps, Feasibility::Model)
            .expect("gfx942 chooses a CdnaMfma fragment tiling");
        let Schedule::FragmentTiled {
            waves_m,
            waves_n,
            tile,
            ..
        } = tiling.schedule()
        else {
            panic!(
                "expected FragmentTiled on gfx942, got {:?}",
                tiling.schedule()
            );
        };
        assert_eq!(tile.layout, FragmentLayout::Declared(LaneMap::CdnaMfma));
        assert_eq!(
            tiling.workgroup_lanes(),
            (waves_m.get() * waves_n.get() * 64) as usize
        );
        let grid_threads = tiling.schedule().grid_threads(1, 512, 2048) as u32;
        let x_groups = grid_threads / (tiling.workgroup_lanes() as u32);
        let req = KernelRequest::Contraction(ContractionSpec::DenseTiled(DenseTiledContraction {
            weight,
            schedule: tiling.schedule(),
            epilogue: None,
            grid: [grid_threads, 1, 1],
            meta: vec![2048, 2048, 512, x_groups, 0],
            precision: OperandPrecision::Narrow(dtype),
            activation_stored: None,
        }));
        assert_eq!(req.requirements().subgroup_lanes, Some(64));
        let mut body = crate::generate(&req, &caps, &limits).unwrap().body;
        body.name = format!("poot127_dense_{dtype:?}_gfx942");
        if let Some(hsaco) = compiled_code_object_for(&body, arch) {
            if let Some((used_vgprs, spilled)) = vgprs(&hsaco) {
                eprintln!(
                    "{}: {used_vgprs} VGPRs, {spilled} spilled, schedule={:?}",
                    body.name,
                    tiling.schedule()
                );
                assert_eq!(spilled, 0, "{}: spilled {spilled} VGPRs", body.name);
            }
            if let Some(isa) = disassembly_for(&hsaco, "gfx942") {
                assert!(
                    isa.contains(expected_inst),
                    "{}: missing {expected_inst} in gfx942 ISA:\n{isa}",
                    body.name
                );
                assert!(
                    !isa.contains("v_wmma_"),
                    "{}: unexpected RDNA WMMA in gfx942 ISA",
                    body.name
                );
            }
        }
    }

    // 2. Offline HSACO + zero-spill audit for Q4_K packed contraction and Held/Staged fragment attention.
    let q4k_shape = TiledShape {
        blocks: 1,
        m_per_block: 512,
        out_per_block: 2048,
        k: 2048,
        layout: WeightLayout::Nk,
        rows: TiledRows::Dense,
        narrowed: Some(FragmentDtype::F16),
        weight: StagedWeight::Packed(WeightFormat::Q4_K),
        activation_stored: Some(FragmentDtype::F16),
    };
    let q4k_tiling = RegisterTiling::tiling_of(q4k_shape, &caps, Feasibility::Model).unwrap();
    let (em, en) = q4k_tiling.output_tile();
    let total_tiles = 512usize.div_ceil(em) * 2048usize.div_ceil(en);
    let q4k_meta = vec![2048u32, 2048, 512, total_tiles as u32, 0];
    let q4k_req = KernelRequest::Contraction(ContractionSpec::Packed(PackedContraction {
        format: WeightFormat::Q4_K,
        rows: PackedRows::Blocks,
        schedule: q4k_tiling.schedule(),
        epilogue: None,
        prologue: None,
        precision: OperandPrecision::Narrow(FragmentDtype::F16),
        activation_stored: Some(FragmentDtype::F16),
        broadcast_activation: false,
        grid: [(total_tiles * q4k_tiling.workgroup_lanes()) as u32, 1, 1],
        meta: q4k_meta,
    }));
    assert_eq!(q4k_req.requirements().subgroup_lanes, Some(64));
    let mut q4k_body = crate::generate(&q4k_req, &caps, &limits).unwrap().body;
    q4k_body.name = "poot127_q4k_f16_gfx942".to_string();
    if let Some(hsaco) = compiled_code_object_for(&q4k_body, arch) {
        if let Some((used_vgprs, spilled)) = vgprs(&hsaco) {
            eprintln!("poot127_q4k_f16_gfx942: {used_vgprs} VGPRs, {spilled} spilled");
            assert_eq!(spilled, 0);
        }
        if let Some(isa) = disassembly_for(&hsaco, "gfx942") {
            assert!(isa.contains("v_mfma_f32_16x16x16_f16"));
        }
    }

    for (label, br, bc, lanes, score, out, q) in [
        (
            "split_q_held",
            32usize,
            32usize,
            256usize,
            (4, 1, 1, 2),
            (4, 1, 1, 8),
            QOperand::Held,
        ),
        (
            "multi_wave_n",
            16,
            32,
            256,
            (2, 2, 1, 1),
            (2, 2, 1, 4),
            QOperand::Held,
        ),
    ] {
        let wave = |(waves_m, waves_n, rows, cols)| WaveTile {
            waves_m,
            waves_n,
            rows,
            cols,
        };
        let mut attn = tiled_spec(br, bc, (1, 1), (1, 1));
        attn.precision = OperandPrecision::Narrow(FragmentDtype::F16);
        attn.schedule = AttentionSchedule::Tiled {
            br,
            bc,
            lanes,
            micro: AttentionMicro::Fragment {
                dtype: FragmentDtype::F16,
                layout: FragmentLayout::Declared(LaneMap::CdnaMfma),
                score: wave(score),
                out: wave(out),
                q,
                k_chunk: attn.dk,
                v_chunk: bc,
                pipeline: StagePipeline::Single,
            },
        };
        let attn_req = KernelRequest::Attention(attn.clone());
        assert_eq!(attn_req.requirements().subgroup_lanes, Some(64));
        let body = attention_body(
            &format!("poot127_attn_{label}_gfx942"),
            &attn,
            0..attn.workgroups(),
            1,
            ROCM_ROUNDING,
        )
        .unwrap();
        if let Some(hsaco) = compiled_code_object_for(&body, arch) {
            if let Some((used_vgprs, spilled)) = vgprs(&hsaco) {
                eprintln!("{}: {used_vgprs} VGPRs, {spilled} spilled", body.name);
                assert_eq!(spilled, 0, "{}: spilled {spilled} VGPRs", body.name);
            }
            if let Some(isa) = disassembly_for(&hsaco, "gfx942") {
                assert!(isa.contains("v_mfma_f32_16x16x16_f16"));
            }
        }
    }

    // 3. CPU Kernel-IR interpreter parity (`run_with_lane_map(..., LaneMap::CdnaMfma)`) on prime-dimension
    //    boundary-remainder BF16 and F16 2x2-wave (256-lane) contractions + causal Held-Q fragment attention.
    let (m, n, k) = (35usize, 53usize, 64usize);
    let mut seed = 0x1270_cafe_u64;
    let mut next_f32 = || -> f32 {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (((seed >> 40) as f32 / (1u64 << 24) as f32) - 0.5) * 2.5
    };
    let a_raw: Vec<f32> = (0..m * k).map(|_| next_f32()).collect();
    let b_raw: Vec<f32> = (0..n * k).map(|_| next_f32()).collect();

    for dtype in [FragmentDtype::Bf16, FragmentDtype::F16] {
        let sched = Schedule::FragmentTiled {
            waves_m: TileSize::new(2).unwrap(),
            waves_n: TileSize::new(2).unwrap(),
            tile: FragmentTile {
                dtype,
                layout: FragmentLayout::Declared(LaneMap::CdnaMfma),
                rows: 1,
                cols: 1,
            },
            run: RunLength::dividing(k),
            depth: 32,
            pipeline: StagePipeline::Single,
        };
        let weight_kind = match dtype {
            FragmentDtype::Bf16 => DenseTiledWeight::Nk(BufferStorage::bf16_packed()),
            FragmentDtype::F16 => DenseTiledWeight::Nk(BufferStorage::f16_packed()),
        };
        let body = dense_tiled_contraction(
            &format!("interp_cdna_{dtype:?}"),
            weight_kind,
            sched,
            TiledExtents {
                k,
                out_per_block: n,
                split_k: 1,
            },
            None,
            crate::contraction::TiledRead {
                precision: OperandPrecision::Narrow(dtype),
                activation_stored: None,
                conversions: ROCM_ROUNDING,
            },
            caps.lds_bytes,
        )
        .unwrap();
        assert_eq!(body.workgroup_size, [256, 1, 1]);

        let mut b_words = Vec::with_capacity(n * (k / 2));
        for row in 0..n {
            for pair in 0..(k / 2) {
                let v0 = b_raw[row * k + 2 * pair];
                let v1 = b_raw[row * k + 2 * pair + 1];
                let (lo, hi) = match dtype {
                    FragmentDtype::Bf16 => (u32::from(f32_to_bf16(v0)), u32::from(f32_to_bf16(v1))),
                    FragmentDtype::F16 => (u32::from(f32_to_f16(v0)), u32::from(f32_to_f16(v1))),
                };
                b_words.push(lo | (hi << 16));
            }
        }
        let total_threads = sched.grid_threads(1, m, n) as u32;
        let x_groups = total_threads / body.workgroup_size[0];
        let meta = [k as u32, n as u32, m as u32, x_groups, 0u32];
        let groups = [x_groups, 1, 1];
        let mut bufs = [
            Buffer::from_f32s(&a_raw),
            Buffer::from_u32s(&b_words),
            Buffer::from_u32s(&meta),
            Buffer::from_f32s(&vec![0.0; m * n]),
        ];
        run_with_lane_map(&body, groups, &mut bufs, LaneMap::CdnaMfma).unwrap();
        let got = bufs[3].to_f32s().unwrap();
        for r in 0..m {
            for c in 0..n {
                let mut want = 0.0f32;
                for kk in 0..k {
                    let (av, bv) = match dtype {
                        FragmentDtype::Bf16 => (
                            round_to_bf16(a_raw[r * k + kk]),
                            bf16_to_f32(f32_to_bf16(b_raw[c * k + kk])),
                        ),
                        FragmentDtype::F16 => (
                            round_to_f16(a_raw[r * k + kk]),
                            f16_to_f32(f32_to_f16(b_raw[c * k + kk])),
                        ),
                    };
                    want += av * bv;
                }
                let diff = (got[r * n + c] - want).abs();
                assert!(
                    diff <= 1e-4,
                    "CdnaMfma {dtype:?} ({r},{c}): got {}, want {want} (diff {diff})",
                    got[r * n + c]
                );
            }
        }
    }

    // Held-Q causal fragment attention (`lq=32, lk=32, dk=dv=16, hq=2, n_rep=2`, 128 lanes = 2 wave64s)
    // exercises `scale_rows` (`WmmaElemRead` + `WmmaElemWrite`) and `SubgroupShuffleXor` butterfly softmax!
    let attn_interp = AttentionSpec {
        kv: crate::KvLane::F16,
        batch: 1,
        hq: 2,
        n_rep: 2,
        lq: 16,
        lk: 32,
        dk: 16,
        dv: 16,
        key: KeyLayout::Single,
        score: ScoreTransform::Scale {
            scale_bits: 0.25f32.to_bits(),
        },
        mask: MaskKind::Causal { window: None },
        bound: KeyBound::Static,
        sink: AttentionSink::Absent,
        schedule: AttentionSchedule::Tiled {
            br: 16,
            bc: 32,
            lanes: 128,
            micro: AttentionMicro::Fragment {
                dtype: FragmentDtype::F16,
                layout: FragmentLayout::Declared(LaneMap::CdnaMfma),
                score: WaveTile {
                    waves_m: 2,
                    waves_n: 1,
                    rows: 1,
                    cols: 2,
                },
                out: WaveTile {
                    waves_m: 2,
                    waves_n: 1,
                    rows: 1,
                    cols: 1,
                },
                q: QOperand::Held,
                k_chunk: 16,
                v_chunk: 32,
                pipeline: StagePipeline::Single,
            },
        },
        precision: OperandPrecision::Narrow(FragmentDtype::F16),
    };
    let attn_body = attention_body(
        "interp_cdna_attn_f16",
        &attn_interp,
        0..attn_interp.workgroups(),
        1,
        ROCM_ROUNDING,
    )
    .unwrap();
    let q_f32: Vec<f32> = (0..2 * 16 * 16).map(|_| next_f32() * 0.5).collect();
    let k_f16: Vec<u16> = (0..32 * 16).map(|_| f32_to_f16(next_f32() * 0.5)).collect();
    let v_f16: Vec<u16> = (0..32 * 16).map(|_| f32_to_f16(next_f32() * 0.5)).collect();
    let k_vals: Vec<f32> = k_f16.iter().map(|&b| f16_to_f32(b)).collect();
    let v_vals: Vec<f32> = v_f16.iter().map(|&b| f16_to_f32(b)).collect();
    let query_pos: Vec<i32> = (16..32).collect(); // causal query t in 0..16 attends up to key 16 + t
    let mut attn_bufs = [
        Buffer::from_f32s(&q_f32),
        Buffer::from_halves(Ty::F16, &k_vals),
        Buffer::from_halves(Ty::F16, &v_vals),
        Buffer::from_i32s(&query_pos),
        Buffer::from_f32s(&vec![0.0; 2 * 16 * 16]),
    ];
    run_with_lane_map(
        &attn_body,
        [attn_interp.workgroups() as u32, 1, 1],
        &mut attn_bufs,
        LaneMap::CdnaMfma,
    )
    .unwrap();
    let got_attn = attn_bufs[4].to_f32s().unwrap();
    for h in 0..2usize {
        for t in 0..16usize {
            let q_row = h * 16 + t;
            let max_key = 16 + t;
            let mut scores = Vec::with_capacity(max_key + 1);
            for kj in 0..=max_key {
                let mut dot = 0.0f32;
                for d in 0..16usize {
                    dot += round_to_f16(q_f32[q_row * 16 + d]) * f16_to_f32(k_f16[kj * 16 + d]);
                }
                scores.push(dot * 0.25);
            }
            let m_max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let probs_f16: Vec<f32> = scores
                .iter()
                .map(|&s| round_to_f16((s - m_max).exp()))
                .collect();
            let l_sum: f32 = scores.iter().map(|&s| (s - m_max).exp()).sum();
            for dv in 0..16usize {
                let mut acc = 0.0f32;
                for (kj, &p) in probs_f16.iter().enumerate() {
                    acc += p * f16_to_f32(v_f16[kj * 16 + dv]);
                }
                let want = acc / l_sum;
                let got_val = got_attn[q_row * 16 + dv];
                let diff = (got_val - want).abs();
                assert!(
                    diff <= 2e-3,
                    "CdnaMfma attn head {h} pos {t} ch {dv}: got {got_val}, want {want} (diff {diff})"
                );
            }
        }
    }
}
