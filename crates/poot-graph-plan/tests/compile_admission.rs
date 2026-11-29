//! POOT-1249: `compile` is the only admission point. A value no device buffer can hold is a typed refusal naming
//! the value, its dtype and the target, never a program an executor refuses at load and never a panic inside
//! compile. State donation never overwrites bytes a caller still observes.
//!
//! Every row drives the production `compile`.

use poot_graph_ir::{
    BoundaryId, Builder, ElementwiseBinOp, Graph, Outputs, Slot, StateRole, TensorType,
};
use poot_graph_plan::{
    CompileError, CompileLimits, CompileOptions, PlanError, Program, StorageGap, Target, compile,
};
use poot_target::{AmdArch, Backend, DeviceCaps};
use poot_tensor::DType;

fn targets() -> [Target; 3] {
    [
        Target::Gpu {
            backend: Backend::SpirvVulkan,
            caps: poot_test_util::device_caps::wgpu_rdna3_igpu(),
        },
        Target::Gpu {
            backend: Backend::Nvptx,
            caps: DeviceCaps::ptx_default(),
        },
        Target::Gpu {
            backend: Backend::AmdGcn(AmdArch::gfx1151()),
            caps: DeviceCaps::rocm_default(),
        },
    ]
}

fn compiled(g: &Graph, target: &Target) -> Result<Program, CompileError> {
    compile(g, target, &CompileOptions::new(CompileLimits::STANDARD))
}

/// The value, dtype, target and gap of `g`'s refusal on `target`.
#[track_caller]
fn refused_value(g: &Graph, target: &Target) -> (poot_graph_ir::ValueId, DType, StorageGap) {
    match compiled(g, target) {
        Err(CompileError::Plan(plan)) => match *plan {
            PlanError::UnrepresentableValue {
                value,
                dtype,
                target: refused_on,
                gap,
            } => {
                assert_eq!(refused_on, target.id(), "the refusal names the target");
                (value, dtype, gap)
            }
            other => panic!("{:?}: expected a storage refusal, got {other}", target.id()),
        },
        Err(other) => panic!("{:?}: expected a storage refusal, got {other}", target.id()),
        Ok(_) => panic!("{:?}: compiled a value no device buffer holds", target.id()),
    }
}

/// SC-001: a dense E4M3FN intermediate (`cast(cast(x, e4m3fn), f32)`) has no element lane, so `compile` refuses
/// it by name on every GPU target. A target without any E4M3FN storage refuses the cast equation itself.
///
/// Mutation: drop the `check_device_lanes` call in `value_storage_of_plans` and restore the silent skip of a value
/// without `device_elems` in `plan_buffers`; the graph compiles and this goes red.
#[test]
fn a_dense_e4m3_intermediate_is_refused_by_compile() {
    let b = Builder::for_tests();
    let x = b.constant("x", TensorType::f32(vec![4, 8])).unwrap();
    let packed = b.cast(x, DType::E4M3FN).unwrap();
    let back = b.cast(packed, DType::F32).unwrap();
    let packed = packed.id();
    let g = b.finish(back).unwrap();
    let mut lane_refusals = 0;
    for target in targets() {
        let Target::Gpu { caps, .. } = &target else {
            unreachable!("the rows are GPU targets")
        };
        if caps.e4m3_storage == poot_target::E4m3Storage::None {
            assert!(compiled(&g, &target).is_err(), "{:?}", target.id());
            continue;
        }
        assert_eq!(
            refused_value(&g, &target),
            (packed, DType::E4M3FN, StorageGap::NoDeviceLane),
            "{:?}",
            target.id()
        );
        lane_refusals += 1;
    }
    assert!(lane_refusals > 0, "no target reached the lane check");
}

/// A dense I8 input that holds no weight bytes is no packed-weight carrier: it has no element lane either.
///
/// Mutation: drop `holds_weight_bytes()` from `check_device_lanes`' carrier test; the host-written I8 slot is
/// taken for a carrier, `compile` admits it, and this goes red.
#[test]
fn a_dense_i8_slot_is_refused_by_compile() {
    let b = Builder::for_tests();
    let x = b.slot(Slot::Activation, TensorType::f32(vec![4])).unwrap();
    let codes = b
        .slot_named(
            Slot::Activation,
            "codes",
            TensorType::new(vec![4], DType::I8),
        )
        .unwrap();
    let out = b.binary(ElementwiseBinOp::Add, x, x).unwrap();
    let codes = codes.id();
    let g = b.finish(out).unwrap();
    for target in targets() {
        assert_eq!(
            refused_value(&g, &target),
            (codes, DType::I8, StorageGap::NoDeviceLane),
            "{:?}",
            target.id()
        );
    }
}

/// An I8 constant the caller observes, here as the graph's result through a reshape, is no carrier either: the
/// engine would read it back as a tensor, which no element lane holds. The refusal names the buffer, not the view.
///
/// Mutation: drop the `!observed.contains(&id)` condition from `check_device_lanes`' carrier test; the
/// observed constant is admitted and this goes red.
#[test]
fn an_observed_i8_constant_is_refused_by_compile() {
    let b = Builder::for_tests();
    let codes = b
        .constant("codes", TensorType::new(vec![2, 4], DType::I8))
        .unwrap();
    let flat = b.reshape(codes, vec![8]).unwrap();
    let codes = codes.id();
    let g = b.finish(flat).unwrap();
    for target in targets() {
        assert_eq!(
            refused_value(&g, &target),
            (codes, DType::I8, StorageGap::NoDeviceLane),
            "{:?}",
            target.id()
        );
    }
}

/// SC-002: a checkpoint-storage-only dtype is a typed refusal, whether the value is read by nothing (it reached
/// the storage record, which panicked) or moved (it reached the kernel element table, which panicked).
///
/// Mutation: replace `DeviceDType::of`'s `None` arm with `unreachable!`; both rows panic inside `compile`.
#[test]
fn a_storage_only_dtype_is_a_typed_refusal_not_a_panic() {
    for dtype in [
        DType::Bool,
        DType::U8,
        DType::I16,
        DType::U16,
        DType::U32,
        DType::I64,
        DType::U64,
        DType::F64,
        DType::E8M0,
    ] {
        let unread = {
            let b = Builder::for_tests();
            let x = b.constant("x", TensorType::f32(vec![4])).unwrap();
            let u = b.constant("u", TensorType::new(vec![4], dtype)).unwrap();
            let y = b.binary(ElementwiseBinOp::Add, x, x).unwrap();
            let u = u.id();
            (b.finish(y).unwrap(), u)
        };
        let moved = {
            let b = Builder::for_tests();
            let u = b.constant("u", TensorType::new(vec![4, 3], dtype)).unwrap();
            let t = b.transpose(u, vec![1, 0]).unwrap();
            let u = u.id();
            (b.finish(t).unwrap(), u)
        };
        for (g, value) in [unread, moved] {
            for target in targets() {
                assert_eq!(
                    refused_value(&g, &target),
                    (value, dtype, StorageGap::StorageOnlyDtype),
                    "{:?}",
                    target.id()
                );
            }
        }
    }
}

/// A KV-style write of `update` into a carried state, optionally exporting a view of the state's old value.
fn state_update(export_old_state: bool) -> (Graph, poot_graph_ir::ValueId) {
    let b = Builder::for_tests();
    let state = b
        .state_input(
            "kv",
            TensorType::f32(vec![2, 4]),
            StateRole::Positional { axis: 0 },
        )
        .unwrap();
    let update = b
        .slot(Slot::Activation, TensorType::f32(vec![1, 4]))
        .unwrap();
    // The view is traced before the update: no equation reads the old state after it, so only the export keeps
    // those bytes alive.
    let old = b.reshape(state, vec![8]).unwrap();
    let updated = b.dynamic_update_slice(state, update, 1, 0).unwrap();
    let id = updated.id();
    let mut outputs = Outputs::new(updated).with_state(&[(state, updated)]);
    if export_old_state {
        outputs = outputs.with_export(BoundaryId(old.id()), old);
    }
    (b.finish(outputs).unwrap(), id)
}

/// SC-004: an export that aliases the state input is read after the step's equations, so the update may not be
/// donated into the state's buffer. Without the export the same update is donated: the control that the refusal
/// is the export's.
///
/// Mutation: check only the primary result (`roots[g.result()] != state_input`) in `commit_from_roots`; the
/// update is donated over the exported bytes and this goes red.
#[test]
fn donation_with_an_export_aliasing_the_state_input_is_refused() {
    for target in targets() {
        let (g, updated) = state_update(false);
        let program = compiled(&g, &target).expect("the update compiles");
        assert_eq!(
            program.state_commit().inplace.len(),
            1,
            "{:?}: {updated} is donated when nothing else reads the old state",
            target.id()
        );

        let (g, _) = state_update(true);
        let program = compiled(&g, &target).expect("the exporting update compiles");
        let commit = program.state_commit();
        assert!(
            commit.inplace.is_empty(),
            "{:?}: donated over an exported view of the old state: {commit:?}",
            target.id()
        );
        assert_eq!(commit.copies.len(), 1, "{:?}", target.id());
    }
}
