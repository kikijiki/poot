//! POOT-1753 SC-001: fast single-block `FusedRow` schedule (wider workgroup, two-level subgroup
//! shuffle reduce with <= 2 barriers per reduction, direct contiguous stride with zero Div/Rem,
//! aligned Vec4 loads, and clean bounded / LDS fallback on Vulkan/wgpu and AIE).

use poot_graph_ir::{Builder, OpKind, TensorType};
use poot_graph_plan::{CompileLimits, CompileOptions, Target, compile};
use poot_kernel_ir::{BinOp, Body, Rvalue, Statement, Terminator, Ty};
use poot_target::{AmdArch, Backend, Queried, SubgroupSupport};
use poot_test_util::device_caps::{default_caps_for, wgpu_rdna3_igpu};

fn find_fused_row_dispatch(
    graph: &poot_graph_ir::Graph,
    target: &Target,
) -> (Body, poot_graph_plan::Launch) {
    let program = compile(graph, target, &CompileOptions::new(CompileLimits::STANDARD))
        .expect("compile succeeds");
    let (_, plan) = program
        .planned()
        .find(|(eqn, _)| matches!(eqn.op, OpKind::FusedRow(_)))
        .expect("graph fuses into a FusedRow equation");
    let dispatch = plan.single().expect("FusedRow lowers as a single dispatch");
    (dispatch.body().clone(), dispatch.launch().clone())
}

fn body_stats(body: &Body) -> (bool, bool, usize, usize, usize) {
    let mut has_shuffle = false;
    let mut has_vec_load = false;
    let mut barriers = 0usize;
    let mut usize_divs = 0usize;
    let mut usize_rems = 0usize;
    for block in &body.blocks {
        if matches!(block.terminator, Terminator::Barrier { .. }) {
            barriers += 1;
        }
        for stmt in &block.statements {
            if let Statement::Assign(place, rvalue) = stmt {
                match rvalue {
                    Rvalue::SubgroupShuffleXor { .. } => has_shuffle = true,
                    Rvalue::VectorLoad { .. } => has_vec_load = true,
                    Rvalue::BinaryOp(BinOp::Div, _, _)
                        if body.locals[place.local.index as usize].ty == Ty::Usize =>
                    {
                        usize_divs += 1;
                    }
                    Rvalue::BinaryOp(BinOp::Rem, _, _)
                        if body.locals[place.local.index as usize].ty == Ty::Usize =>
                    {
                        usize_rems += 1;
                    }
                    _ => {}
                }
            }
        }
    }
    (has_shuffle, has_vec_load, barriers, usize_divs, usize_rems)
}

fn rmsnorm_graph(shape: Vec<usize>) -> poot_graph_ir::Graph {
    let n_cols = *shape.last().expect("non-empty shape");
    let b = Builder::for_tests();
    let x = b.constant("x", TensorType::f32(shape)).unwrap();
    let w = b.constant("w", TensorType::f32(vec![n_cols])).unwrap();
    let out = poot_graph_ir::ops::rmsnorm(&b, x, w, 1e-6).unwrap();
    b.finish(out).unwrap()
}

fn softmax_graph(shape: Vec<usize>) -> poot_graph_ir::Graph {
    let b = Builder::for_tests();
    let x = b.constant("x", TensorType::f32(shape)).unwrap();
    let out = poot_graph_ir::ops::softmax(&b, x).unwrap();
    b.finish(out).unwrap()
}

/// POOT-1753 SC-001: Generated `FusedRow` body for `[1, 1, 5120]` on PTX and ROCm caps has
/// `workgroup_size[0] >= 512`, uses `Rvalue::SubgroupShuffleXor`, has `<= 2` `Terminator::Barrier`s
/// per reduction, and contains `0` `BinOp::Div`/`BinOp::Rem` in its contiguous leaf offset path.
/// Mutation: clamp width back to 128 or disable subgroup shuffle -> assertions turn red.
#[test]
fn fused_row_decode_schedule_on_ptx_and_rocm_caps() {
    let rms_graph = rmsnorm_graph(vec![1, 1, 5120]);
    let sm_graph = softmax_graph(vec![1, 1, 5120]);

    for (label, backend, expect_vec4) in [
        ("ptx", Backend::Nvptx, true),
        ("rocm", Backend::AmdGcn(AmdArch::gfx1151()), false),
    ] {
        let target = Target::Gpu {
            backend,
            caps: default_caps_for(backend),
        };
        let (body, launch) = find_fused_row_dispatch(&rms_graph, &target);
        body.verify()
            .unwrap_or_else(|e| panic!("{label} rmsnorm body invalid: {e}"));
        let (has_shuffle, has_vec_load, barriers, usize_divs, usize_rems) = body_stats(&body);
        assert!(
            body.workgroup_size[0] >= 512,
            "{label} rmsnorm workgroup_size[0]={} must be >= 512",
            body.workgroup_size[0]
        );
        assert_eq!(
            launch.grid,
            [body.workgroup_size[0], 1, 1],
            "{label} rmsnorm launch grid must stay synchronized with workgroup_size[0]"
        );
        assert!(
            has_shuffle,
            "{label} rmsnorm must use Rvalue::SubgroupShuffleXor"
        );
        assert!(
            barriers <= 2,
            "{label} rmsnorm must have <= 2 barriers per reduction, got {barriers}"
        );
        assert_eq!(
            usize_divs, 0,
            "{label} rmsnorm contiguous offset path must have 0 Usize Div, got {usize_divs}"
        );
        assert_eq!(
            usize_rems, 0,
            "{label} rmsnorm contiguous offset path must have 0 Usize Rem, got {usize_rems}"
        );
        assert_eq!(
            has_vec_load, expect_vec4,
            "{label} rmsnorm VectorLoad presence mismatch"
        );

        // Two-reduction Softmax: <= 2 barriers per reduction (<= 4 total) and zero Usize Div/Rem.
        let (sm_body, sm_launch) = find_fused_row_dispatch(&sm_graph, &target);
        sm_body
            .verify()
            .unwrap_or_else(|e| panic!("{label} softmax body invalid: {e}"));
        let (sm_shuffle, _, sm_barriers, sm_divs, sm_rems) = body_stats(&sm_body);
        assert!(
            sm_body.workgroup_size[0] >= 512,
            "{label} softmax wg >= 512"
        );
        assert_eq!(sm_launch.grid, [sm_body.workgroup_size[0], 1, 1]);
        assert!(sm_shuffle, "{label} softmax must use SubgroupShuffleXor");
        assert!(
            sm_barriers <= 4,
            "{label} softmax must have <= 2 barriers per reduction (<= 4 total), got {sm_barriers}"
        );
        assert_eq!(sm_divs, 0, "{label} softmax contiguous offset 0 Usize Div");
        assert_eq!(sm_rems, 0, "{label} softmax contiguous offset 0 Usize Rem");
    }
}

/// Bounded workgroup cap on Vulkan/wgpu and clean LDS fallback when subgroup support is absent.
#[test]
fn fused_row_schedule_respects_vulkan_wgpu_caps_and_lds_fallback() {
    let rms_graph = rmsnorm_graph(vec![1, 1, 5120]);

    // Constrained Vulkan/wgpu workgroup cap (256 invocations): stays bounded at 256 and uses shuffles.
    let mut capped = wgpu_rdna3_igpu();
    capped.max_workgroup_size = [256, 256, 64];
    capped.max_workgroup_invocations = 256;
    let target_capped = Target::Gpu {
        backend: Backend::SpirvVulkan,
        caps: capped,
    };
    let (body, launch) = find_fused_row_dispatch(&rms_graph, &target_capped);
    body.verify().expect("capped vulkan body valid");
    let (has_shuffle, _, barriers, usize_divs, usize_rems) = body_stats(&body);
    assert_eq!(body.workgroup_size[0], 256);
    assert_eq!(launch.grid, [256, 1, 1]);
    assert!(has_shuffle);
    assert!(barriers <= 2);
    assert_eq!(usize_divs, 0);
    assert_eq!(usize_rems, 0);

    // Subgroup support absent: clean LDS tree fallback without SubgroupShuffleXor.
    let mut no_sg = wgpu_rdna3_igpu();
    no_sg.subgroup = Queried::Known(SubgroupSupport::Absent);
    let target_no_sg = Target::Gpu {
        backend: Backend::SpirvVulkan,
        caps: no_sg,
    };
    let (lds_body, lds_launch) = find_fused_row_dispatch(&rms_graph, &target_no_sg);
    lds_body.verify().expect("lds fallback body valid");
    let (lds_shuffle, _, _, lds_divs, lds_rems) = body_stats(&lds_body);
    assert!(
        !lds_shuffle,
        "LDS fallback must not emit SubgroupShuffleXor"
    );
    assert!(lds_body.workgroup_size[0] <= 128);
    assert_eq!(lds_launch.grid, [lds_body.workgroup_size[0], 1, 1]);
    assert_eq!(lds_divs, 0);
    assert_eq!(lds_rems, 0);

    // Narrow row (n_cols = 32) on a 32..=64 subgroup device (RADV/Vulkan): falls back to LDS
    // rather than emitting a 32-lane shuffling workgroup that violates Vulkan's full-subgroup
    // multiple-of-max_size rule.
    let narrow_graph = rmsnorm_graph(vec![1, 1, 32]);
    let target_rdna3 = Target::Gpu {
        backend: Backend::SpirvVulkan,
        caps: wgpu_rdna3_igpu(),
    };
    let (narrow_body, _) = find_fused_row_dispatch(&narrow_graph, &target_rdna3);
    narrow_body.verify().expect("narrow rdna3 body valid");
    let (narrow_shuffle, _, _, _, _) = body_stats(&narrow_body);
    assert!(
        !narrow_shuffle || narrow_body.workgroup_size[0].is_multiple_of(64),
        "a shuffling workgroup on a max_size=64 device must be a multiple of 64 lanes"
    );
}
