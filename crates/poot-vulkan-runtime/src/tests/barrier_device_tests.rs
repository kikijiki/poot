//! Real-device acceptance tests for POOT-1752 exact RAW/WAR/WAW barrier tracking (SC-001..SC-004).
//! Each test opens a live Vulkan context (skipping when absent, failing when required) and runs under
//! `POOT_VULKAN_VALIDATION=1` in `just test-device-vulkan`.

use super::*;
use poot_codegen::{CodegenTarget, compile_kernel, kernel_handle};
use poot_kernel_ir::{
    BasicBlock, BinOp, BlockId, Body, IndexAxis, Local, LocalDecl, Operand, Place, ProjectionElem,
    Rvalue, Statement, SwitchTargets, Terminator, Ty, fixtures,
};
use poot_runtime_common::DeviceBackend;
use poot_runtime_common::device_skip::open_or_skip;
use std::path::PathBuf;

fn live_context() -> Option<VulkanContext> {
    open_or_skip(DeviceBackend::Vulkan, VulkanContext::new())
}

fn compile_spirv(body: &Body, name: &str) -> CompiledKernel {
    let dir: PathBuf = std::env::temp_dir().join("poot-vulkan-runtime-barrier-test");
    std::fs::create_dir_all(&dir).unwrap();
    let out = poot_codegen::artifact_path(&dir, name, CodegenTarget::SpirvVulkan);
    let artifact =
        compile_kernel(body, poot_target::Backend::SpirvVulkan, &out).expect("compile spirv");
    kernel_handle(body, &artifact).expect("kernel handle")
}

/// `dual_write(a: &[f32], b: &[f32], side: &mut [f32], main_out: &mut [f32])`:
/// writes `side[i] = a[i] + b[i]` and `main_out[i] = a[i] * b[i]`.
/// Models a fused kernel with a `SideOutput` writable argument that is not `args.last()`.
fn dual_write_kernel() -> Body {
    let slice = |mutable| Ty::Ref {
        mutable,
        pointee: Box::new(Ty::Slice(Box::new(Ty::F32))),
    };
    // _0 ret, _1 a, _2 b, _3 side, _4 main_out, _5 i, _6 len, _7 cmp, _8 sum, _9 prod.
    let locals = vec![
        LocalDecl {
            ty: Ty::Unit,
            mutable: false,
        },
        LocalDecl {
            ty: slice(false),
            mutable: false,
        },
        LocalDecl {
            ty: slice(false),
            mutable: false,
        },
        LocalDecl {
            ty: slice(true),
            mutable: true,
        },
        LocalDecl {
            ty: slice(true),
            mutable: true,
        },
        LocalDecl {
            ty: Ty::Usize,
            mutable: false,
        },
        LocalDecl {
            ty: Ty::Usize,
            mutable: false,
        },
        LocalDecl {
            ty: Ty::Bool,
            mutable: false,
        },
        LocalDecl {
            ty: Ty::F32,
            mutable: false,
        },
        LocalDecl {
            ty: Ty::F32,
            mutable: false,
        },
    ];
    let l = |idx| Local { index: idx };
    let (a, b, side, main_out, i, len, cmp, sum, prod) =
        (l(1), l(2), l(3), l(4), l(5), l(6), l(7), l(8), l(9));
    let elem = |p: Local| Place {
        local: p,
        projection: vec![ProjectionElem::Deref, ProjectionElem::Index(i)],
    };
    let bb0 = BasicBlock {
        statements: vec![],
        terminator: Terminator::ThreadIndexCall {
            destination: Place::local(i),
            dim: IndexAxis::X,
            target: BlockId { index: 1 },
        },
    };
    let bb1 = BasicBlock {
        statements: vec![
            Statement::Assign(Place::local(len), Rvalue::Len(Place::local(main_out))),
            Statement::Assign(
                Place::local(cmp),
                Rvalue::BinaryOp(
                    BinOp::Lt,
                    Operand::Copy(Place::local(i)),
                    Operand::Copy(Place::local(len)),
                ),
            ),
        ],
        terminator: Terminator::SwitchInt {
            discr: Operand::Copy(Place::local(cmp)),
            targets: SwitchTargets {
                branches: vec![(0, BlockId { index: 3 })],
                otherwise: BlockId { index: 2 },
            },
        },
    };
    let bb2 = BasicBlock {
        statements: vec![
            Statement::Assign(
                Place::local(sum),
                Rvalue::BinaryOp(BinOp::Add, Operand::Copy(elem(a)), Operand::Copy(elem(b))),
            ),
            Statement::Assign(elem(side), Rvalue::Use(Operand::Copy(Place::local(sum)))),
            Statement::Assign(
                Place::local(prod),
                Rvalue::BinaryOp(BinOp::Mul, Operand::Copy(elem(a)), Operand::Copy(elem(b))),
            ),
            Statement::Assign(
                elem(main_out),
                Rvalue::Use(Operand::Copy(Place::local(prod))),
            ),
        ],
        terminator: Terminator::Return,
    };
    let bb3 = BasicBlock {
        statements: vec![],
        terminator: Terminator::Return,
    };
    Body::new("dual_write", 4, locals, vec![bb0, bb1, bb2, bb3])
}

fn upload_f32(ctx: &VulkanContext, role: BufferRole, data: &[f32]) -> VulkanBuffer {
    let buf = ctx
        .alloc_storage(role, BufferStorage::f32(), data.len())
        .expect("alloc_storage");
    write_host_bytes(&buf, 0, &f32_bytes(data)).expect("write_host_bytes");
    buf
}

fn arg(buffer: &VulkanBuffer, offset: u64, elems: usize) -> VulkanKernelArg<'_> {
    VulkanKernelArg {
        buffer,
        offset,
        elems,
    }
}

/// SC-001: independent dispatches reading a shared input into disjoint outputs emit 0 barriers
/// between them; a dependent dispatch reading either output emits 1 COMPUTE -> COMPUTE barrier.
///
/// Mutation: always treat every command as having a hazard in `HazardTracker::plan_barrier` ->
/// barrier counts become `n - 1` (2 and 3 instead of 0 and 1), red.
#[test]
fn independent_dispatches_emit_zero_barriers_and_dependent_emits_one() {
    let Some(mut ctx) = live_context() else {
        return;
    };
    let add_pipe = ctx
        .pipeline("add", &compile_spirv(&fixtures::add_kernel(), "add"))
        .expect("pipeline");
    let n = 64usize;
    let x = upload_f32(&ctx, BufferRole::Input, &vec![2.0; n]);
    let b1 = upload_f32(&ctx, BufferRole::Input, &vec![3.0; n]);
    let b2 = upload_f32(&ctx, BufferRole::Input, &vec![5.0; n]);
    let b3 = upload_f32(&ctx, BufferRole::Input, &vec![7.0; n]);
    let y1 = ctx
        .alloc_storage(BufferRole::Activation, BufferStorage::f32(), n)
        .unwrap();
    let y2 = ctx
        .alloc_storage(BufferRole::Activation, BufferStorage::f32(), n)
        .unwrap();
    let y3 = ctx
        .alloc_storage(BufferRole::Activation, BufferStorage::f32(), n)
        .unwrap();
    let out = ctx
        .alloc_storage(BufferRole::Output, BufferStorage::f32(), n)
        .unwrap();

    // Purely independent dispatches sharing input `x`: 0 barriers.
    let mut indep = ctx.begin_graph(GraphTiming::Off).unwrap();
    for (rhs, dst) in [(&b1, &y1), (&b2, &y2), (&b3, &y3)] {
        ctx.record_dispatch(
            &mut indep,
            "add",
            &add_pipe,
            [64, 1, 1],
            [n as u32, 1, 1],
            &[arg(&x, 0, n), arg(rhs, 0, n), arg(dst, 0, n)],
        )
        .unwrap();
    }
    let indep = ctx.end_graph(indep).unwrap();
    assert_eq!(indep.dispatch_count(), 3);
    assert_eq!(
        indep.barrier_count(),
        0,
        "independent dispatches must emit 0 barriers"
    );
    indep.replay().unwrap();
    assert_eq!(read_f32_bytes(&y1).unwrap(), vec![5.0; n]);
    assert_eq!(read_f32_bytes(&y2).unwrap(), vec![7.0; n]);
    assert_eq!(read_f32_bytes(&y3).unwrap(), vec![9.0; n]);

    // 3 independent dispatches + 1 dependent dispatch reading `y1` and `y2`: exactly 1 barrier.
    let mut dep = ctx.begin_graph(GraphTiming::Off).unwrap();
    for (rhs, dst) in [(&b1, &y1), (&b2, &y2), (&b3, &y3)] {
        ctx.record_dispatch(
            &mut dep,
            "add",
            &add_pipe,
            [64, 1, 1],
            [n as u32, 1, 1],
            &[arg(&x, 0, n), arg(rhs, 0, n), arg(dst, 0, n)],
        )
        .unwrap();
    }
    ctx.record_dispatch(
        &mut dep,
        "add",
        &add_pipe,
        [64, 1, 1],
        [n as u32, 1, 1],
        &[arg(&y1, 0, n), arg(&y2, 0, n), arg(&out, 0, n)],
    )
    .unwrap();
    let dep = ctx.end_graph(dep).unwrap();
    assert_eq!(dep.dispatch_count(), 4);
    assert_eq!(
        dep.barrier_count(),
        1,
        "dependent dispatch reading prior outputs must emit 1 barrier"
    );
    dep.replay().unwrap();
    assert_eq!(read_f32_bytes(&out).unwrap(), vec![12.0; n]);
}

/// SC-002: WAR and WAW over overlapping byte ranges of one arena `VkBuffer` (with non-zero
/// offset views) emit a barrier, while disjoint byte ranges of one `VkBuffer` emit none.
///
/// Mutation: drop WAR or WAW check or ignore byte-range overlap -> fails barrier count assertions.
#[test]
fn arena_byte_ranges_separate_disjoint_views_and_barrier_war_waw() {
    let Some(mut ctx) = live_context() else {
        return;
    };
    let add_pipe = ctx
        .pipeline("add", &compile_spirv(&fixtures::add_kernel(), "add"))
        .expect("pipeline");
    let align = ctx.device_caps().storage_offset_align.get();
    let slot_bytes = 256u64.max(align);
    assert!(slot_bytes.is_multiple_of(4));
    let slot_elems = (slot_bytes / 4) as usize;

    let a = upload_f32(&ctx, BufferRole::Input, &vec![1.0; slot_elems * 2]);
    let b = upload_f32(&ctx, BufferRole::Input, &vec![10.0; slot_elems * 2]);
    let c = upload_f32(&ctx, BufferRole::Input, &vec![100.0; slot_elems * 2]);
    let arena = ctx
        .alloc_storage(BufferRole::Activation, BufferStorage::f32(), slot_elems * 3)
        .unwrap();

    // 1. Disjoint non-zero offset views inside one arena VkBuffer -> 0 barriers.
    let mut disjoint = ctx.begin_graph(GraphTiming::Off).unwrap();
    for (slot, (lhs, rhs)) in [(&a, &b), (&a, &c), (&b, &c)].into_iter().enumerate() {
        let offset = slot as u64 * slot_bytes;
        ctx.record_dispatch(
            &mut disjoint,
            "add",
            &add_pipe,
            [64, 1, 1],
            [slot_elems as u32, 1, 1],
            &[
                arg(lhs, 0, slot_elems),
                arg(rhs, 0, slot_elems),
                arg(&arena, offset, slot_elems),
            ],
        )
        .unwrap();
    }
    let disjoint = ctx.end_graph(disjoint).unwrap();
    assert_eq!(
        disjoint.barrier_count(),
        0,
        "disjoint byte ranges of one arena VkBuffer must emit 0 barriers"
    );
    disjoint.replay().unwrap();
    let vals = read_f32_bytes(&arena).unwrap();
    assert_eq!(&vals[..slot_elems], vec![11.0; slot_elems].as_slice());
    assert_eq!(
        &vals[slot_elems..slot_elems * 2],
        vec![101.0; slot_elems].as_slice()
    );
    assert_eq!(&vals[slot_elems * 2..], vec![110.0; slot_elems].as_slice());

    // 2. WAR on non-zero offset view [slot_bytes, 2*slot_bytes) -> 1 barrier.
    write_host_bytes(
        &arena,
        slot_bytes as usize,
        &f32_bytes(&vec![42.0; slot_elems]),
    )
    .unwrap();
    let mut war = ctx.begin_graph(GraphTiming::Off).unwrap();
    // Read arena[1], write arena[0].
    ctx.record_dispatch(
        &mut war,
        "add",
        &add_pipe,
        [64, 1, 1],
        [slot_elems as u32, 1, 1],
        &[
            arg(&arena, slot_bytes, slot_elems),
            arg(&a, 0, slot_elems),
            arg(&arena, 0, slot_elems),
        ],
    )
    .unwrap();
    // Overwrite arena[1] (WAR against the read above).
    ctx.record_dispatch(
        &mut war,
        "add",
        &add_pipe,
        [64, 1, 1],
        [slot_elems as u32, 1, 1],
        &[
            arg(&a, 0, slot_elems),
            arg(&b, 0, slot_elems),
            arg(&arena, slot_bytes, slot_elems),
        ],
    )
    .unwrap();
    let war = ctx.end_graph(war).unwrap();
    assert_eq!(
        war.barrier_count(),
        1,
        "WAR on overlapping non-zero offset view must emit 1 barrier"
    );
    war.replay().unwrap();
    let vals = read_f32_bytes(&arena).unwrap();
    assert_eq!(&vals[..slot_elems], vec![43.0; slot_elems].as_slice());
    assert_eq!(
        &vals[slot_elems..slot_elems * 2],
        vec![11.0; slot_elems].as_slice()
    );

    // 3. WAW on non-zero offset view [slot_bytes, 2*slot_bytes) -> 1 barrier.
    let mut waw = ctx.begin_graph(GraphTiming::Off).unwrap();
    ctx.record_dispatch(
        &mut waw,
        "add",
        &add_pipe,
        [64, 1, 1],
        [slot_elems as u32, 1, 1],
        &[
            arg(&a, 0, slot_elems),
            arg(&a, 0, slot_elems),
            arg(&arena, slot_bytes, slot_elems),
        ],
    )
    .unwrap();
    ctx.record_dispatch(
        &mut waw,
        "add",
        &add_pipe,
        [64, 1, 1],
        [slot_elems as u32, 1, 1],
        &[
            arg(&a, 0, slot_elems),
            arg(&c, 0, slot_elems),
            arg(&arena, slot_bytes, slot_elems),
        ],
    )
    .unwrap();
    let waw = ctx.end_graph(waw).unwrap();
    assert_eq!(
        waw.barrier_count(),
        1,
        "WAW on overlapping non-zero offset view must emit 1 barrier"
    );
    waw.replay().unwrap();
    let vals = read_f32_bytes(&arena).unwrap();
    assert_eq!(
        &vals[slot_elems..slot_elems * 2],
        vec![101.0; slot_elems].as_slice()
    );

    // 4. Partial byte-range overlap: [0, 2*slot_bytes) followed by [slot_bytes, 2*slot_bytes) -> 1 barrier.
    let mut partial = ctx.begin_graph(GraphTiming::Off).unwrap();
    ctx.record_dispatch(
        &mut partial,
        "add",
        &add_pipe,
        [64, 1, 1],
        [(slot_elems * 2) as u32, 1, 1],
        &[
            arg(&a, 0, slot_elems * 2),
            arg(&b, 0, slot_elems * 2),
            arg(&arena, 0, slot_elems * 2),
        ],
    )
    .unwrap();
    ctx.record_dispatch(
        &mut partial,
        "add",
        &add_pipe,
        [64, 1, 1],
        [slot_elems as u32, 1, 1],
        &[
            arg(&b, 0, slot_elems),
            arg(&c, 0, slot_elems),
            arg(&arena, slot_bytes, slot_elems),
        ],
    )
    .unwrap();
    let partial = ctx.end_graph(partial).unwrap();
    assert_eq!(
        partial.barrier_count(),
        1,
        "partial byte-range overlap on one arena VkBuffer must emit 1 barrier"
    );
    partial.replay().unwrap();
    let vals = read_f32_bytes(&arena).unwrap();
    assert_eq!(&vals[..slot_elems], vec![11.0; slot_elems].as_slice());
    assert_eq!(
        &vals[slot_elems..slot_elems * 2],
        vec![110.0; slot_elems].as_slice()
    );
}

/// SC-003: a `SideOutput` multi-write dispatch marks every writable `ArgSchema` arg as written,
/// not just `args.last()`.
///
/// Mutation: mark only `args.last()` as written in `record_dispatch` -> reading `side` emits 0
/// barriers instead of 1, red.
#[test]
fn side_output_multi_write_marks_every_writable_arg() {
    let Some(mut ctx) = live_context() else {
        return;
    };
    let dual_pipe = ctx
        .pipeline(
            "dual_write",
            &compile_spirv(&dual_write_kernel(), "dual_write"),
        )
        .expect("dual_write pipeline");
    let add_pipe = ctx
        .pipeline("add", &compile_spirv(&fixtures::add_kernel(), "add"))
        .expect("add pipeline");
    assert_eq!(
        dual_pipe
            .shape
            .args
            .iter()
            .map(|a| a.access())
            .collect::<Vec<_>>(),
        vec![
            poot_target::ArgAccess::Read,
            poot_target::ArgAccess::Read,
            poot_target::ArgAccess::Write,
            poot_target::ArgAccess::Write,
        ]
    );

    let n = 64usize;
    let a = upload_f32(&ctx, BufferRole::Input, &vec![3.0; n]);
    let b = upload_f32(&ctx, BufferRole::Input, &vec![4.0; n]);
    let side = ctx
        .alloc_storage(BufferRole::Activation, BufferStorage::f32(), n)
        .unwrap();
    let main_out = ctx
        .alloc_storage(BufferRole::Output, BufferStorage::f32(), n)
        .unwrap();
    let consumer_out = ctx
        .alloc_storage(BufferRole::Output, BufferStorage::f32(), n)
        .unwrap();

    let mut graph = ctx.begin_graph(GraphTiming::Off).unwrap();
    ctx.record_dispatch(
        &mut graph,
        "dual_write",
        &dual_pipe,
        [64, 1, 1],
        [n as u32, 1, 1],
        &[
            arg(&a, 0, n),
            arg(&b, 0, n),
            arg(&side, 0, n),
            arg(&main_out, 0, n),
        ],
    )
    .unwrap();
    // Read `side` (arg index 2, NOT `args.last()`), ignoring `main_out`.
    ctx.record_dispatch(
        &mut graph,
        "add",
        &add_pipe,
        [64, 1, 1],
        [n as u32, 1, 1],
        &[arg(&side, 0, n), arg(&b, 0, n), arg(&consumer_out, 0, n)],
    )
    .unwrap();
    let graph = ctx.end_graph(graph).unwrap();
    assert_eq!(graph.dispatch_count(), 2);
    assert_eq!(
        graph.barrier_count(),
        1,
        "reading SideOutput arg must trigger a RAW barrier"
    );
    graph.replay().unwrap();
    assert_eq!(read_f32_bytes(&side).unwrap(), vec![7.0; n]);
    assert_eq!(read_f32_bytes(&main_out).unwrap(), vec![12.0; n]);
    assert_eq!(read_f32_bytes(&consumer_out).unwrap(), vec![11.0; n]);
}

/// SC-004: `cut_graph` keeps a barrier before the first command of segment >= 2
/// (`IN_FLIGHT_SUBMITS = 2`), even when that command touches completely disjoint buffers, and
/// resets prior intra-segment hazard state across the cut.
///
/// Mutation: drop the `segment_boundary` (`commands_in_segment == 0 && segments.len() > 1`)
/// check in `GraphCore::barrier_before_command` -> barrier count drops to 0, red.
#[test]
fn cut_graph_barriers_first_command_of_later_segments() {
    let Some(mut ctx) = live_context() else {
        return;
    };
    let add_pipe = ctx
        .pipeline("add", &compile_spirv(&fixtures::add_kernel(), "add"))
        .expect("pipeline");
    let n = 64usize;
    let a = upload_f32(&ctx, BufferRole::Input, &vec![2.0; n]);
    let b = upload_f32(&ctx, BufferRole::Input, &vec![3.0; n]);
    let y1 = ctx
        .alloc_storage(BufferRole::Activation, BufferStorage::f32(), n)
        .unwrap();
    let y2 = ctx
        .alloc_storage(BufferRole::Activation, BufferStorage::f32(), n)
        .unwrap();
    let y3 = ctx
        .alloc_storage(BufferRole::Activation, BufferStorage::f32(), n)
        .unwrap();
    let y4 = ctx
        .alloc_storage(BufferRole::Output, BufferStorage::f32(), n)
        .unwrap();
    let y5 = ctx
        .alloc_storage(BufferRole::Output, BufferStorage::f32(), n)
        .unwrap();

    let mut graph = ctx.begin_graph(GraphTiming::Off).unwrap();
    // Segment 1: two independent dispatches (0 barriers).
    ctx.record_dispatch(
        &mut graph,
        "add",
        &add_pipe,
        [64, 1, 1],
        [n as u32, 1, 1],
        &[arg(&a, 0, n), arg(&b, 0, n), arg(&y1, 0, n)],
    )
    .unwrap();
    ctx.record_dispatch(
        &mut graph,
        "add",
        &add_pipe,
        [64, 1, 1],
        [n as u32, 1, 1],
        &[arg(&a, 0, n), arg(&b, 0, n), arg(&y2, 0, n)],
    )
    .unwrap();

    ctx.cut_graph(&mut graph).unwrap();
    // Segment 2: first command uses disjoint `y3`, still gets 1 cross-segment barrier.
    ctx.record_dispatch(
        &mut graph,
        "add",
        &add_pipe,
        [64, 1, 1],
        [n as u32, 1, 1],
        &[arg(&a, 0, n), arg(&b, 0, n), arg(&y3, 0, n)],
    )
    .unwrap();
    // Second command reads segment-1 outputs `y1` and `y2`, already ordered by segment-2 entry barrier.
    ctx.record_dispatch(
        &mut graph,
        "add",
        &add_pipe,
        [64, 1, 1],
        [n as u32, 1, 1],
        &[arg(&y1, 0, n), arg(&y2, 0, n), arg(&y4, 0, n)],
    )
    .unwrap();

    ctx.cut_graph(&mut graph).unwrap();
    // Segment 3: first command gets 1 cross-segment barrier.
    ctx.record_dispatch(
        &mut graph,
        "add",
        &add_pipe,
        [64, 1, 1],
        [n as u32, 1, 1],
        &[arg(&a, 0, n), arg(&b, 0, n), arg(&y5, 0, n)],
    )
    .unwrap();

    let graph = ctx.end_graph(graph).unwrap();
    assert_eq!(graph.segment_count(), 3);
    assert_eq!(graph.dispatch_count(), 5);
    assert_eq!(
        graph.barrier_count(),
        2,
        "segments 2 and 3 must each start with 1 cross-segment barrier"
    );
    graph.replay().unwrap();
    assert_eq!(read_f32_bytes(&y3).unwrap(), vec![5.0; n]);
    assert_eq!(read_f32_bytes(&y4).unwrap(), vec![10.0; n]);
    assert_eq!(read_f32_bytes(&y5).unwrap(), vec![5.0; n]);
}

/// `record_copy` tracks `TRANSFER` src reads and dst writes: independent copies emit 0 barriers,
/// while COMPUTE -> TRANSFER and TRANSFER -> COMPUTE dependencies emit tight barriers.
#[test]
fn copy_and_dispatch_emit_tight_transfer_barriers_only_on_overlap() {
    let Some(mut ctx) = live_context() else {
        return;
    };
    let add_pipe = ctx
        .pipeline("add", &compile_spirv(&fixtures::add_kernel(), "add"))
        .expect("pipeline");
    let n = 64usize;
    let a = upload_f32(&ctx, BufferRole::Input, &vec![4.0; n]);
    let b = upload_f32(&ctx, BufferRole::Input, &vec![6.0; n]);
    let sum1 = ctx
        .alloc_storage(BufferRole::Activation, BufferStorage::f32(), n)
        .unwrap();
    let sum2 = ctx
        .alloc_storage(BufferRole::Activation, BufferStorage::f32(), n)
        .unwrap();
    let copy1 = ctx
        .alloc_storage(BufferRole::Activation, BufferStorage::f32(), n)
        .unwrap();
    let copy2 = ctx
        .alloc_storage(BufferRole::Activation, BufferStorage::f32(), n)
        .unwrap();
    let out = ctx
        .alloc_storage(BufferRole::Output, BufferStorage::f32(), n)
        .unwrap();

    let mut graph = ctx.begin_graph(GraphTiming::Off).unwrap();
    // Two independent dispatches: 0 barriers.
    ctx.record_dispatch(
        &mut graph,
        "add",
        &add_pipe,
        [64, 1, 1],
        [n as u32, 1, 1],
        &[arg(&a, 0, n), arg(&b, 0, n), arg(&sum1, 0, n)],
    )
    .unwrap();
    ctx.record_dispatch(
        &mut graph,
        "add",
        &add_pipe,
        [64, 1, 1],
        [n as u32, 1, 1],
        &[arg(&a, 0, n), arg(&b, 0, n), arg(&sum2, 0, n)],
    )
    .unwrap();
    // Copy from `sum1` -> COMPUTE -> TRANSFER barrier (#1).
    ctx.record_copy(&mut graph, &sum1, 0, &copy1).unwrap();
    // Independent copy from `a` -> `copy2`: 0 barriers.
    ctx.record_copy(&mut graph, &a, 0, &copy2).unwrap();
    // Dispatch reading `copy1` and `copy2` -> TRANSFER -> COMPUTE barrier (#2).
    ctx.record_dispatch(
        &mut graph,
        "add",
        &add_pipe,
        [64, 1, 1],
        [n as u32, 1, 1],
        &[arg(&copy1, 0, n), arg(&copy2, 0, n), arg(&out, 0, n)],
    )
    .unwrap();
    let graph = ctx.end_graph(graph).unwrap();
    assert_eq!(graph.barrier_count(), 2);
    graph.replay().unwrap();
    assert_eq!(read_f32_bytes(&copy1).unwrap(), vec![10.0; n]);
    assert_eq!(read_f32_bytes(&copy2).unwrap(), vec![4.0; n]);
    assert_eq!(read_f32_bytes(&out).unwrap(), vec![14.0; n]);
}
