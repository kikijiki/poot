//! Dtype Cast equation planning.

use super::{
    Capability, CastSpec, ContractionHead, DType, ImportedKernel, KernelRequest, Lowering, OpKind,
    PlanError, Planned, ValueId, value_ids,
};
use crate::planner::{PlanCtx, StorageDtypes};
use crate::refusal::Site;
use poot_kernelgen::Workgroup;
use poot_target::{AieTargetId, Backend, DeviceCaps};

/// Whether this family lowers these storage dtypes: a cast reads and writes E4M3FN only on a device that
/// stores it natively, and its (input, output) pair is then matched exhaustively by [`plan`].
pub(super) fn admits_dtypes(dtypes: StorageDtypes, caps: &DeviceCaps) -> Result<(), Capability> {
    if dtypes.touches_e4m3fn() && caps.e4m3_storage == poot_target::E4m3Storage::None {
        Err(Capability::E4m3Storage)
    } else {
        Ok(())
    }
}

/// An AIE target's plan of a cast: the ordinary request for BF16 or I32 to F32 under the serialized schedule.
/// Every other pair is refused: no AIE schedule runs it.
pub(super) fn plan_aie(ctx: &PlanCtx<'_>, target: AieTargetId) -> Result<Planned, PlanError> {
    let PlanCtx {
        g, eqn, out_numel, ..
    } = *ctx;
    let site = ctx.site(target);
    let OpKind::Cast { to } = eqn.op else {
        unreachable!("plan_eqn routes only Cast here")
    };
    let spec = match (g.aval(value_ids(eqn)[0]).dtype, to) {
        (DType::BF16, DType::F32) => CastSpec::Bf16ToF32 { numel: out_numel },
        (DType::I32, DType::F32) => CastSpec::I32ToF32 { numel: out_numel },
        _ => return Err(site.refuse(Capability::DtypeLowering)),
    };
    let lowering = Lowering::Aie(target);
    let request = KernelRequest::Cast(spec, lowering.workgroup(out_numel));
    Planned::lowered(site, request, lowering)
}

/// Plan one Cast equation for a GPU, matching the (input, output) dtype pair exhaustively.
pub(super) fn plan(
    ctx: &PlanCtx<'_>,
    backend: Backend,
    caps: &DeviceCaps,
) -> Result<Planned, PlanError> {
    let PlanCtx {
        g,
        eqn,
        out_shape,
        out_numel,
        limits,
        const_lanes,
        ..
    } = *ctx;
    let packed_source = const_lanes.packed(0);
    let site = Site::new(g, eqn, backend, limits);
    let shape = |vid: ValueId| g.aval(vid).shape.clone();
    let ids = value_ids(eqn);
    let planned = match &eqn.op {
        OpKind::Cast { to } => {
            // Each cast kernel hard-codes both element types, so this arm must match the (input,
            // output) dtype pair exhaustively. Dispatching on the target alone routed every non-F16
            // source of a Cast-to-F32 through `cast_bf16_to_f32`: an i32/i8 source's bytes
            // reinterpreted as packed bf16 halves, silent garbage on bf16-capable backends (the
            // "cast(i32->f32) emits a bf16 kernel" bug), and the BF16/F16 targets assumed an F32 source
            // the same way. A same-dtype cast is the identity, so it aliases like Reshape. Unwired
            // pairs are rejected by name.
            let in_dt = g.aval(ids[0]).dtype;
            let cast = |spec: CastSpec| {
                let workgroup = Workgroup::for_threads(spec.threads(), caps);
                Planned::generated(site, KernelRequest::Cast(spec, workgroup), backend, caps)
            };
            match (in_dt, *to) {
                (a, b) if a == b => Planned::alias(ids[0]),
                (DType::F32, DType::E4M3FN) => {
                    let row_len = out_shape.last().copied().unwrap_or(1);
                    if out_shape.contains(&0) || row_len == 0 {
                        return Err(site.refuse(Capability::ZeroElementE4m3));
                    }
                    // Spec 149 SC-005: the packed-row writer owns one physical u32 output word per
                    // thread, so the launch uses the row-padded word count, not out_numel.
                    cast(CastSpec::F32ToE4m3 {
                        out_shape: out_shape.to_vec(),
                        row_len,
                    })?
                }
                (DType::E4M3FN, DType::F32) => {
                    let input_shape = shape(ids[0]);
                    let row_len = input_shape.last().copied().unwrap_or(1);
                    if out_shape.contains(&0) || row_len == 0 {
                        return Err(site.refuse(Capability::ZeroElementE4m3));
                    }
                    cast(CastSpec::E4m3ToF32 {
                        row_len,
                        numel: out_numel,
                    })?
                }
                // SPIR-V has no bf16 type: a device without native two-byte lanes has no native bf16 cast
                // body (a packed const's widening below is the one bf16 reader it has), so the pair is
                // refused here by name instead of failing in code generation.
                (DType::F32, DType::BF16) if !caps.native_two_byte_floats => {
                    return Err(site.refuse(Capability::DtypeLowering));
                }
                (DType::F32, DType::BF16) => cast(CastSpec::F32ToBf16 { numel: out_numel })?,
                (DType::F32, DType::F16) => cast(CastSpec::F32ToF16 { numel: out_numel })?,
                (DType::F16, DType::F32) => cast(CastSpec::F16ToF32 { numel: out_numel })?,
                // Card 1011: a BF16 const read only by packed readers is stored as packed `u32` lanes (the
                // storage plan's `bf16_const_is_packed`), so the cast reads those lanes and widens in
                // register; no F32 copy of the const is uploaded. Any other BF16 source (a computed value,
                // or a native-lane const) is the native two-byte cast.
                (DType::BF16, DType::F32) if packed_source => Planned::imported(
                    ImportedKernel::PackedBf16ToF32,
                    backend,
                    caps,
                    None,
                    [out_numel as u32, 1, 1],
                )?,
                (DType::BF16, DType::F32) if !caps.native_two_byte_floats => {
                    return Err(site.refuse(Capability::DtypeLowering));
                }
                (DType::BF16, DType::F32) => cast(CastSpec::Bf16ToF32 { numel: out_numel })?,
                // Card 372c: the guarded selector Cast and the witness flag Cast. Exact for every lane
                // at or below 2^24, which the guard's bound and the device witness admission both hold.
                // The reverse pair stays unwired; nothing needs it.
                //
                // The source is an I32 value, read through `Slice<i32>` like every other reader of it.
                (DType::I32, DType::F32) => cast(CastSpec::I32ToF32 { numel: out_numel })?,
                (_, _) => {
                    return Err(site.refuse(Capability::DtypeLowering));
                }
            }
        }
        OpKind::Iota { .. } => {
            unreachable!("plan_eqn refuses an unfolded Iota before dispatching to a family")
        }
        imported_ops!()
        | side_output_ops!()
        | packed_ops!()
        | moe_ops!()
        | elementwise_ops!()
        | matmul_ops!()
        | attention_ops!()
        | scan_ops!()
        | block_top_k_ops!()
        | stable_rank_ops!()
        | movement_ops!()
        | sampling_ops!() => unreachable!("plan_eqn routes only Cast here"),
    };
    Ok(planned)
}
