//! POOT-1070 hardware probes for cooperative launch on ROCm/HSA (`gfx1151`):
//!
//! 1. Driver-reported capability (`Device::cooperative_launch`) and per-kernel occupancy witness
//!    (`Device::cooperative_grid_limit`).
//! 2. Co-residency at the full witnessed grid: every workgroup arrives at a grid-wide barrier
//!    (plus a 367-barrier latency measurement for spec POOT-1069).
//! 3. Cross-block atomics (global CAS ticket counter) and scoped `Fence{Device}` ordering.
//! 4. Over-resident spin-wait (`max_blocks + 1`) refused with typed
//!    `CooperativeError::ExceedsCoResidency` rather than hung.

use poot_codegen::{CodegenTarget, CompiledKernel, KernelCache, kernel_handle};
use poot_executor::{Arg, CooperativeDispatch, CooperativeError, Device, DeviceTime, write_slice};
use poot_graph_plan::{CompileLimits, Target};
use poot_kernel_ir::{
    AtomicOp, BasicBlock, BinOp, BlockId, Body, Constant, IndexAxis, Local, LocalDecl,
    MemoryOrdering, MemoryScope, Operand, Place, ProjectionElem, Rvalue, Statement, SwitchTargets,
    Terminator, Ty,
};
use poot_rocm_device::RocmDevice;
use poot_runtime_common::{BufferRole, DeviceBackend, device_skip};
use poot_target::{BufferStorage, CooperativeLaunch};

fn open_rocm(device_timing: bool) -> Option<RocmDevice> {
    let opened = if device_timing {
        RocmDevice::new_with_device_timing()
    } else {
        RocmDevice::new()
    };
    device_skip::open_or_skip(DeviceBackend::Rocm, opened)
}

fn compile_for_device(device: &RocmDevice, body: &Body) -> CompiledKernel {
    let target = match device.target() {
        Target::Gpu { backend, .. } => CodegenTarget::from(backend),
        Target::Npu(_) => panic!("RocmDevice must report a GPU target"),
    };
    let artifact = KernelCache::open(target)
        .load_or_compile(body, CompileLimits::STANDARD.max_artifact_bytes)
        .expect("compile probe body");
    kernel_handle(body, &artifact).expect("kernel handle")
}

fn elem(slice: Local, idx: Local) -> Place {
    Place {
        local: slice,
        projection: vec![ProjectionElem::Deref, ProjectionElem::Index(idx)],
    }
}

fn copy(place: Place) -> Operand {
    Operand::Copy(place)
}

fn ld(ty: Ty, mutable: bool) -> LocalDecl {
    LocalDecl { ty, mutable }
}

fn guard(cmp: Local, zero_target: u32, otherwise: u32) -> Terminator {
    Terminator::SwitchInt {
        discr: copy(Place::local(cmp)),
        targets: SwitchTargets {
            branches: vec![(0, BlockId { index: zero_target })],
            otherwise: BlockId { index: otherwise },
        },
    }
}

fn slice_i32(mutable: bool) -> Ty {
    Ty::Ref {
        mutable,
        pointee: Box::new(Ty::Slice(Box::new(Ty::I32))),
    }
}

/// Grid-wide barrier kernel (`workgroup_size = [64, 1, 1]`):
/// - `params[0]`: total workgroups `N`
/// - `params[1]`: number of consecutive grid-wide barrier rounds `R`
/// - `barrier[0]`: global monotonic arrival counter (initially 0)
/// - `out[block_id]`: written by thread 0 of every block after all `R` barriers complete as
///   `(block_id + 1) * 100 + R`.
///
/// Every block waits until ALL `N` blocks have arrived at each round (`barrier[0] >= (r + 1) * N`).
/// If even one block were not co-resident, the active blocks would spin forever.
fn grid_barrier_body(name: &str) -> Body {
    let locals = vec![
        ld(Ty::Unit, false),        // 0 ret
        ld(slice_i32(false), true), // 1 params: [N, R]
        ld(slice_i32(true), true),  // 2 barrier: [arrival_counter]
        ld(slice_i32(true), true),  // 3 out: [N]
        ld(Ty::Usize, false),       // 4 tid (LocalX)
        ld(Ty::Usize, false),       // 5 block (GroupX)
        ld(Ty::Usize, false),       // 6 zero
        ld(Ty::Usize, false),       // 7 one
        ld(Ty::Bool, false),        // 8 is_leader (tid == 0)
        ld(Ty::I32, false),         // 9 n_blocks
        ld(Ty::I32, false),         // 10 rounds
        ld(Ty::I32, true),          // 11 r (current round)
        ld(Ty::Bool, false),        // 12 round_lt (r < rounds)
        ld(Ty::I32, false),         // 13 target ((r + 1) * n_blocks)
        ld(Ty::I32, false),         // 14 arrived
        ld(Ty::Bool, false),        // 15 waiting (arrived < target)
        ld(Ty::I32, false),         // 16 tmp
        ld(Ty::I32, false),         // 17 block_i32
    ];
    let (
        params,
        barrier,
        out,
        tid,
        block,
        zero,
        one,
        is_leader,
        n_blocks,
        rounds,
        r,
        round_lt,
        target,
        arrived,
        waiting,
        tmp,
        block_i32,
    ) = (
        Local { index: 1 },
        Local { index: 2 },
        Local { index: 3 },
        Local { index: 4 },
        Local { index: 5 },
        Local { index: 6 },
        Local { index: 7 },
        Local { index: 8 },
        Local { index: 9 },
        Local { index: 10 },
        Local { index: 11 },
        Local { index: 12 },
        Local { index: 13 },
        Local { index: 14 },
        Local { index: 15 },
        Local { index: 16 },
        Local { index: 17 },
    );
    let assign = |d: Local, rv: Rvalue| Statement::Assign(Place::local(d), rv);
    let ci = |v: i32| Operand::Const(Constant::I32(v));

    // bb0: tid = LocalX
    let bb0 = BasicBlock {
        statements: vec![],
        terminator: Terminator::ThreadIndexCall {
            destination: Place::local(tid),
            dim: IndexAxis::LocalX,
            target: BlockId { index: 1 },
        },
    };
    // bb1: block = GroupX
    let bb1 = BasicBlock {
        statements: vec![],
        terminator: Terminator::ThreadIndexCall {
            destination: Place::local(block),
            dim: IndexAxis::GroupX,
            target: BlockId { index: 2 },
        },
    };
    // bb2: only lane 0 per workgroup participates in the grid barrier; others return.
    let bb2 = BasicBlock {
        statements: vec![
            assign(zero, Rvalue::Use(Operand::Const(Constant::Usize(0)))),
            assign(one, Rvalue::Use(Operand::Const(Constant::Usize(1)))),
            assign(
                is_leader,
                Rvalue::BinaryOp(BinOp::Eq, copy(Place::local(tid)), copy(Place::local(zero))),
            ),
        ],
        terminator: guard(is_leader, 8, 3),
    };
    // bb3: load N = params[0], R = params[1], r = 0
    let bb3 = BasicBlock {
        statements: vec![
            assign(n_blocks, Rvalue::Use(copy(elem(params, zero)))),
            assign(rounds, Rvalue::Use(copy(elem(params, one)))),
            assign(r, Rvalue::Use(ci(0))),
        ],
        terminator: Terminator::Goto {
            target: BlockId { index: 4 },
        },
    };
    // bb4: loop header: if r < rounds -> bb5 else bb7
    let bb4 = BasicBlock {
        statements: vec![assign(
            round_lt,
            Rvalue::BinaryOp(BinOp::Lt, copy(Place::local(r)), copy(Place::local(rounds))),
        )],
        terminator: guard(round_lt, 7, 5),
    };
    // bb5: arrive at round r: Fence(Device, Release), atomic_add(barrier[0], 1), target = (r + 1) * N
    let bb5 = BasicBlock {
        statements: vec![
            Statement::Fence {
                scope: MemoryScope::Device,
                ordering: MemoryOrdering::Release,
            },
            assign(
                arrived,
                Rvalue::GlobalAtomic {
                    place: elem(barrier, zero),
                    value: ci(1),
                    op: AtomicOp::Add,
                },
            ),
            assign(
                tmp,
                Rvalue::BinaryOp(BinOp::Add, copy(Place::local(r)), ci(1)),
            ),
            assign(
                target,
                Rvalue::BinaryOp(
                    BinOp::Mul,
                    copy(Place::local(tmp)),
                    copy(Place::local(n_blocks)),
                ),
            ),
        ],
        terminator: Terminator::Goto {
            target: BlockId { index: 6 },
        },
    };
    // bb6: spin until barrier[0] >= target; then Fence(Device, Acquire), r += 1, goto bb4
    let bb6 = BasicBlock {
        statements: vec![
            assign(
                arrived,
                Rvalue::GlobalAtomic {
                    place: elem(barrier, zero),
                    value: ci(0),
                    op: AtomicOp::Add,
                },
            ),
            assign(
                waiting,
                Rvalue::BinaryOp(
                    BinOp::Lt,
                    copy(Place::local(arrived)),
                    copy(Place::local(target)),
                ),
            ),
        ],
        terminator: guard(waiting, 9, 6),
    };
    // bb7: done: out[block] = (block + 1) * 100 + rounds; return
    let bb7 = BasicBlock {
        statements: vec![
            assign(
                block_i32,
                Rvalue::Cast {
                    operand: copy(Place::local(block)),
                    to: Ty::I32,
                },
            ),
            assign(
                tmp,
                Rvalue::BinaryOp(BinOp::Add, copy(Place::local(block_i32)), ci(1)),
            ),
            assign(
                tmp,
                Rvalue::BinaryOp(BinOp::Mul, copy(Place::local(tmp)), ci(100)),
            ),
            assign(
                tmp,
                Rvalue::BinaryOp(
                    BinOp::Add,
                    copy(Place::local(tmp)),
                    copy(Place::local(rounds)),
                ),
            ),
            Statement::Assign(elem(out, block), Rvalue::Use(copy(Place::local(tmp)))),
        ],
        terminator: Terminator::Return,
    };
    // bb8: non-leader exit
    let bb8 = BasicBlock {
        statements: vec![],
        terminator: Terminator::Return,
    };
    // bb9: post-barrier acquire fence and r += 1
    let bb9 = BasicBlock {
        statements: vec![
            Statement::Fence {
                scope: MemoryScope::Device,
                ordering: MemoryOrdering::Acquire,
            },
            assign(
                r,
                Rvalue::BinaryOp(BinOp::Add, copy(Place::local(r)), ci(1)),
            ),
        ],
        terminator: Terminator::Goto {
            target: BlockId { index: 4 },
        },
    };

    let mut body = Body::new(
        name,
        3,
        locals,
        vec![bb0, bb1, bb2, bb3, bb4, bb5, bb6, bb7, bb8, bb9],
    );
    body.workgroup_size = [64, 1, 1];
    body
}

/// Cross-block lock-free global CAS ticket counter (`workgroup_size = [64, 1, 1]`):
/// every thread across every workgroup atomically claims a unique ticket from `counter[0]` using
/// `GlobalCompareExchange` and writes it to `out[global_tid]`.
fn global_cas_tickets_body(name: &str) -> Body {
    let locals = vec![
        ld(Ty::Unit, false),       // 0 ret
        ld(slice_i32(true), true), // 1 counter: [1]
        ld(slice_i32(true), true), // 2 out: [grid * 64]
        ld(Ty::Usize, false),      // 3 tid (Global X)
        ld(Ty::Usize, false),      // 4 zero
        ld(Ty::I32, true),         // 5 expected
        ld(Ty::I32, false),        // 6 next
        ld(Ty::I32, false),        // 7 observed
        ld(Ty::Bool, false),       // 8 retry (observed != expected)
    ];
    let (counter, out, tid, zero, expected, next, observed, retry) = (
        Local { index: 1 },
        Local { index: 2 },
        Local { index: 3 },
        Local { index: 4 },
        Local { index: 5 },
        Local { index: 6 },
        Local { index: 7 },
        Local { index: 8 },
    );
    let assign = |d: Local, rv: Rvalue| Statement::Assign(Place::local(d), rv);
    let ci = |v: i32| Operand::Const(Constant::I32(v));

    let bb0 = BasicBlock {
        statements: vec![],
        terminator: Terminator::ThreadIndexCall {
            destination: Place::local(tid),
            dim: IndexAxis::X,
            target: BlockId { index: 1 },
        },
    };
    let bb1 = BasicBlock {
        statements: vec![
            assign(zero, Rvalue::Use(Operand::Const(Constant::Usize(0)))),
            assign(
                expected,
                Rvalue::GlobalAtomic {
                    place: elem(counter, zero),
                    value: ci(0),
                    op: AtomicOp::Add,
                },
            ),
        ],
        terminator: Terminator::Goto {
            target: BlockId { index: 2 },
        },
    };
    let bb2 = BasicBlock {
        statements: vec![
            assign(
                next,
                Rvalue::BinaryOp(BinOp::Add, copy(Place::local(expected)), ci(1)),
            ),
            assign(
                observed,
                Rvalue::GlobalCompareExchange {
                    place: elem(counter, zero),
                    expected: copy(Place::local(expected)),
                    desired: copy(Place::local(next)),
                },
            ),
            assign(
                retry,
                Rvalue::BinaryOp(
                    BinOp::Ne,
                    copy(Place::local(observed)),
                    copy(Place::local(expected)),
                ),
            ),
            assign(expected, Rvalue::Use(copy(Place::local(observed)))),
        ],
        terminator: guard(retry, 3, 2),
    };
    let bb3 = BasicBlock {
        statements: vec![Statement::Assign(
            elem(out, tid),
            Rvalue::Use(copy(Place::local(observed))),
        )],
        terminator: Terminator::Return,
    };

    let mut body = Body::new(name, 2, locals, vec![bb0, bb1, bb2, bb3]);
    body.workgroup_size = [64, 1, 1];
    body
}

fn read_i32s(
    device: &mut RocmDevice,
    buf: &<RocmDevice as Device>::Buffer,
    len: usize,
) -> Vec<i32> {
    let mut raw = vec![0u8; len * 4];
    device.read(buf, &mut raw).expect("read i32 buffer");
    raw.as_chunks::<4>()
        .0
        .iter()
        .map(|&c| i32::from_le_bytes(c))
        .collect()
}

fn write_i32s(device: &mut RocmDevice, buf: &<RocmDevice as Device>::Buffer, vals: &[i32]) {
    let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    write_slice(device, buf, 0, &bytes).expect("write i32 buffer");
}

fn read_f32s(
    device: &mut RocmDevice,
    buf: &<RocmDevice as Device>::Buffer,
    len: usize,
) -> Vec<f32> {
    let mut raw = vec![0u8; len * 4];
    device.read(buf, &mut raw).expect("read f32 buffer");
    raw.as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect()
}

/// POOT-1070 hardware probe on ROCm (`gfx1151`):
/// 1. Driver-reported `Device::cooperative_launch` and `Device::cooperative_grid_limit`.
/// 2. Co-residency proof at the full witnessed grid (`max_blocks`): all blocks arrive at a
///    grid-wide barrier (and measure 367-barrier cost via hardware timestamps per spec POOT-1069).
/// 3. Cross-block `Fence{Device}` handoff (`cross_block_fence_spin_wait_coop`) and lock-free
///    global CAS counter (`GlobalCompareExchange`) across co-resident blocks.
#[test]
fn cooperative_launch_hardware_probe_on_rocm() {
    let Some(mut device) = open_rocm(true) else {
        return;
    };
    let CooperativeLaunch::Supported { compute_units } = device.cooperative_launch() else {
        panic!(
            "gfx1151 HSA driver reports cooperative queues; got {:?}",
            device.cooperative_launch()
        );
    };
    assert!(compute_units > 0, "cooperative CU count must be positive");

    // --- 1. Full witnessed grid co-residency + 367-barrier latency measurement ---
    let barrier_body = grid_barrier_body("coop_grid_barrier_rocm");
    let barrier_compiled = compile_for_device(&device, &barrier_body);
    let barrier_kernel = device
        .load_kernel("coop_grid_barrier_rocm", barrier_compiled)
        .expect("load grid barrier");
    let limit = device
        .cooperative_grid_limit(&barrier_kernel, [64, 1, 1])
        .expect("witness cooperative grid limit");
    assert_eq!(limit.compute_units, compute_units);
    assert!(
        limit.blocks_per_cu >= 1 && limit.max_blocks >= compute_units,
        "unexpected witness: {limit}"
    );
    let n_blocks = limit.max_blocks as usize;

    let params_buf = device
        .allocate(BufferRole::Input, BufferStorage::i32(), 2)
        .expect("alloc params");
    let counter_buf = device
        .allocate(BufferRole::Output, BufferStorage::i32(), 1)
        .expect("alloc barrier counter");
    let out_buf = device
        .allocate(BufferRole::Output, BufferStorage::i32(), n_blocks)
        .expect("alloc out");

    let mut run_barrier_rounds = |blocks: u32, rounds: i32| -> std::time::Duration {
        let blocks_usize = blocks as usize;
        write_i32s(&mut device, &params_buf, &[blocks as i32, rounds]);
        write_i32s(&mut device, &counter_buf, &[0]);
        write_i32s(&mut device, &out_buf, &vec![0; blocks_usize]);
        device.begin_step().expect("begin_step");
        device
            .dispatch_cooperative(CooperativeDispatch {
                kernel: &barrier_kernel,
                inputs: &[
                    Arg {
                        buffer: &params_buf,
                        offset: 0,
                        elems: 2,
                    },
                    Arg {
                        buffer: &counter_buf,
                        offset: 0,
                        elems: 1,
                    },
                ],
                output: Arg {
                    buffer: &out_buf,
                    offset: 0,
                    elems: blocks_usize,
                },
                grid: [blocks, 1, 1],
                workgroup: [64, 1, 1],
            })
            .expect("cooperative grid barrier launch must succeed at witnessed limit");
        let counter = read_i32s(&mut device, &counter_buf, 1)[0];
        assert_eq!(
            counter,
            blocks as i32 * rounds,
            "all {blocks} blocks must arrive on every barrier round"
        );
        let out = read_i32s(&mut device, &out_buf, blocks_usize);
        for (b, &val) in out.iter().enumerate() {
            let expected = ((b as i32) + 1) * 100 + rounds;
            assert_eq!(val, expected, "block {b} output mismatch");
        }
        match device.device_time() {
            DeviceTime::Measured(m) => m
                .device_span
                .expect("timed ROCm cooperative dispatch reports device_span"),
            DeviceTime::Unknown => panic!("timed ROCm device must report Measured device_time"),
        }
    };

    // Warm up once, then measure 1 round vs 368 rounds (delta = 367 grid barriers, spec POOT-1069)
    // at both 1 block/CU (persistent-grid baseline) and the full witnessed co-resident grid.
    let _warm = run_barrier_rounds(limit.max_blocks, 1);
    let cu_1 = run_barrier_rounds(compute_units, 1);
    let cu_368 = run_barrier_rounds(compute_units, 368);
    let cu_delta_us = cu_368.saturating_sub(cu_1).as_secs_f64() * 1e6;
    let t_1 = run_barrier_rounds(limit.max_blocks, 1);
    let t_368 = run_barrier_rounds(limit.max_blocks, 368);
    let delta_us = t_368.saturating_sub(t_1).as_secs_f64() * 1e6;
    eprintln!(
        "POOT-1070 ROCm probe: witness={limit} | \
         1_blk_per_cu({compute_units} blks): 1_round={:.2}us 368_rounds={:.2}us delta={:.2}us ({:.3}us/barrier) | \
         full_witness({} blks): 1_round={:.2}us 368_rounds={:.2}us delta={:.2}us ({:.3}us/barrier)",
        cu_1.as_secs_f64() * 1e6,
        cu_368.as_secs_f64() * 1e6,
        cu_delta_us,
        cu_delta_us / 367.0,
        limit.max_blocks,
        t_1.as_secs_f64() * 1e6,
        t_368.as_secs_f64() * 1e6,
        delta_us,
        delta_us / 367.0,
    );

    // --- 2. Cross-block Fence{Device} release/acquire handoff ---
    let fence_body =
        poot_kernel_ir::test_support::cross_block_fence_spin_wait_coop("coop_fence_handoff_rocm");
    let fence_compiled = compile_for_device(&device, &fence_body);
    let fence_kernel = device
        .load_kernel("coop_fence_handoff_rocm", fence_compiled)
        .expect("load fence handoff");
    let fence_limit = device
        .cooperative_grid_limit(&fence_kernel, [1, 1, 1])
        .expect("witness fence handoff limit");
    assert!(fence_limit.max_blocks >= 2);
    let data_buf = device
        .allocate(BufferRole::Output, BufferStorage::f32(), 1)
        .expect("alloc data");
    let flag_buf = device
        .allocate(BufferRole::Output, BufferStorage::f32(), 1)
        .expect("alloc flag");
    let result_buf = device
        .allocate(BufferRole::Output, BufferStorage::f32(), 1)
        .expect("alloc result");
    device
        .dispatch_cooperative(CooperativeDispatch {
            kernel: &fence_kernel,
            inputs: &[
                Arg {
                    buffer: &data_buf,
                    offset: 0,
                    elems: 1,
                },
                Arg {
                    buffer: &flag_buf,
                    offset: 0,
                    elems: 1,
                },
            ],
            output: Arg {
                buffer: &result_buf,
                offset: 0,
                elems: 1,
            },
            grid: [fence_limit.max_blocks, 1, 1],
            workgroup: [1, 1, 1],
        })
        .expect("cross-block Fence{Device} handoff must complete");
    let handoff = read_f32s(&mut device, &result_buf, 1);
    assert_eq!(
        handoff,
        vec![42.0],
        "consumer must observe released data[0]=42"
    );

    // --- 3. Cross-block lock-free GlobalCompareExchange ticket counter ---
    let cas_body = global_cas_tickets_body("coop_global_cas_rocm");
    let cas_compiled = compile_for_device(&device, &cas_body);
    let cas_kernel = device
        .load_kernel("coop_global_cas_rocm", cas_compiled)
        .expect("load global CAS");
    let cas_limit = device
        .cooperative_grid_limit(&cas_kernel, [64, 1, 1])
        .expect("witness global CAS limit");
    let cas_blocks = cas_limit.compute_units.min(cas_limit.max_blocks);
    let total_threads = (cas_blocks as usize) * 64;
    let cas_counter = device
        .allocate(BufferRole::Output, BufferStorage::i32(), 1)
        .expect("alloc cas counter");
    let cas_out = device
        .allocate(BufferRole::Output, BufferStorage::i32(), total_threads)
        .expect("alloc cas out");
    device
        .dispatch_cooperative(CooperativeDispatch {
            kernel: &cas_kernel,
            inputs: &[Arg {
                buffer: &cas_counter,
                offset: 0,
                elems: 1,
            }],
            output: Arg {
                buffer: &cas_out,
                offset: 0,
                elems: total_threads,
            },
            grid: [cas_blocks, 1, 1],
            workgroup: [64, 1, 1],
        })
        .expect("global CAS counter must complete");
    let final_count = read_i32s(&mut device, &cas_counter, 1)[0];
    assert_eq!(final_count, total_threads as i32);
    let mut tickets = read_i32s(&mut device, &cas_out, total_threads);
    tickets.sort_unstable();
    let expected_tickets: Vec<i32> = (0..total_threads as i32).collect();
    assert_eq!(
        tickets, expected_tickets,
        "every thread must claim a unique CAS ticket"
    );
}

/// POOT-1070 refusal row on ROCm (`gfx1151`): a spin-wait cooperative grid of `max_blocks + 1`
/// (one non-resident block) is refused immediately with `CooperativeError::ExceedsCoResidency`
/// rather than launched and hung; zero-axis geometry and open recordings are also refused typed.
///
/// Mutation: remove the co-residency check in `CooperativeGridLimit::admits` /
/// `RocmContext::dispatch_cooperative`; the `max_blocks + 1` launch is admitted instead of refused
/// and this test goes red (and on hardware hangs on the non-resident block).
#[test]
fn cooperative_launch_refuses_non_resident_grid_on_rocm() {
    let Some(mut device) = open_rocm(false) else {
        return;
    };
    let body = grid_barrier_body("coop_refusal_probe_rocm");
    let compiled = compile_for_device(&device, &body);
    let kernel = device
        .load_kernel("coop_refusal_probe_rocm", compiled)
        .expect("load refusal probe");
    let limit = device
        .cooperative_grid_limit(&kernel, [64, 1, 1])
        .expect("witness limit");
    let over_blocks = limit.max_blocks + 1;

    let params_buf = device
        .allocate(BufferRole::Input, BufferStorage::i32(), 2)
        .expect("alloc params");
    let counter_buf = device
        .allocate(BufferRole::Output, BufferStorage::i32(), 1)
        .expect("alloc barrier counter");
    let out_buf = device
        .allocate(
            BufferRole::Output,
            BufferStorage::i32(),
            over_blocks as usize,
        )
        .expect("alloc out");
    write_i32s(&mut device, &params_buf, &[over_blocks as i32, 1]);

    let refused = device.dispatch_cooperative(CooperativeDispatch {
        kernel: &kernel,
        inputs: &[
            Arg {
                buffer: &params_buf,
                offset: 0,
                elems: 2,
            },
            Arg {
                buffer: &counter_buf,
                offset: 0,
                elems: 1,
            },
        ],
        output: Arg {
            buffer: &out_buf,
            offset: 0,
            elems: over_blocks as usize,
        },
        grid: [over_blocks, 1, 1],
        workgroup: [64, 1, 1],
    });
    assert!(
        matches!(
            refused,
            Err(CooperativeError::ExceedsCoResidency {
                requested_blocks,
                max_blocks,
                compute_units,
                blocks_per_cu,
            }) if requested_blocks == u64::from(over_blocks)
                && max_blocks == limit.max_blocks
                && compute_units == limit.compute_units
                && blocks_per_cu == limit.blocks_per_cu
        ),
        "expected ExceedsCoResidency for {over_blocks} > {limit}, got {refused:?}"
    );
    // Nothing ran on the device: the counter stays untouched at zero.
    assert_eq!(read_i32s(&mut device, &counter_buf, 1), vec![0]);

    // Zero grid axis is refused with InvalidGeometry.
    let zero_grid = device.dispatch_cooperative(CooperativeDispatch {
        kernel: &kernel,
        inputs: &[
            Arg {
                buffer: &params_buf,
                offset: 0,
                elems: 2,
            },
            Arg {
                buffer: &counter_buf,
                offset: 0,
                elems: 1,
            },
        ],
        output: Arg {
            buffer: &out_buf,
            offset: 0,
            elems: 1,
        },
        grid: [0, 1, 1],
        workgroup: [64, 1, 1],
    });
    assert!(matches!(
        zero_grid,
        Err(CooperativeError::InvalidGeometry { .. })
    ));

    // Calling dispatch_cooperative while a recording is open is refused with RecordingOpen.
    device.begin().expect("begin recording");
    let while_open = device.dispatch_cooperative(CooperativeDispatch {
        kernel: &kernel,
        inputs: &[
            Arg {
                buffer: &params_buf,
                offset: 0,
                elems: 2,
            },
            Arg {
                buffer: &counter_buf,
                offset: 0,
                elems: 1,
            },
        ],
        output: Arg {
            buffer: &out_buf,
            offset: 0,
            elems: 1,
        },
        grid: [1, 1, 1],
        workgroup: [64, 1, 1],
    });
    assert!(matches!(
        while_open,
        Err(CooperativeError::RecordingOpen { backend: "rocm" })
    ));
    device.abort().expect("abort recording");
}
