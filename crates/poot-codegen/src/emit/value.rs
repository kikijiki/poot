use std::fmt::Write as _;

use crate::spirv_postprocess::NO_CONTRACT_MARKER;
use poot_tensor::float::e4m3fn_to_f32;

use super::{
    AieCoreGap, AtomicOp, BinOp, CodegenTarget, EmitError, EmitRefusal, Emitter, Fp8Format,
    NO_CONTRACT_STRICTFP_ATTR, Operand, ResultTy, Rvalue, Ty, align_of, binop_inst, float_bits,
    int_bits, intrinsic_overload,
};

impl<'a> Emitter<'a> {
    /// Emit an rvalue, returning (value register/literal, its llvm type). `dest_ty` is the declared type of the
    /// `Assign`'s LHS local; most rvalues ignore it, but `VectorLoad`/`VectorSplat` (spec 134 P1) read `elem`/`lanes`
    /// from it, since a bare scalar splat source or a scalar-slice load source carries no lane count.
    pub(super) fn emit_rvalue(
        &mut self,
        rv: &Rvalue,
        dest_ty: &Ty,
        w: &mut String,
    ) -> Result<(String, String), EmitError> {
        if self.target == CodegenTarget::AieCore {
            self.refuse_aie_bf16_operator(rv)?;
        }
        match rv {
            Rvalue::Use(op) => self.operand(op, w),
            Rvalue::BinaryOp(op, a, b) => self.emit_binop(*op, a, b, w),
            Rvalue::BinaryOpNoContract(op, a, b) => self.emit_binop_no_contract(*op, a, b, w),
            Rvalue::MulAdd(a, b, c) => self.emit_mul_add(a, b, c, w),
            Rvalue::Dot4I8Signed { a, b, acc } => self.emit_dot4_i8_signed(a, b, acc, w),
            Rvalue::UnaryOp(op, a) => self.emit_unary(*op, a, w),
            Rvalue::MathUnary(op, a) => self.emit_mathunary(*op, a, w),
            Rvalue::Len(place) => self.emit_len(place.local, w),
            Rvalue::Cast { to, operand } => self.emit_cast(to, operand, w),
            Rvalue::Narrow { to, operand } => self.emit_narrow(to, operand, w),
            Rvalue::FromLowBits { to, operand } => self.emit_from_low_bits(to, operand, w),
            Rvalue::PackHalves { low, high } => self.emit_pack_halves(low, high, w),
            Rvalue::Bitcast { to, operand } => self.emit_bitcast(to, operand, w),
            Rvalue::Select {
                condition,
                if_true,
                if_false,
            } => self.emit_select(condition, if_true, if_false, w),
            Rvalue::Fp8Encode { format, operand } => {
                self.emit_fp8_encode(*format, operand, dest_ty, w)
            }
            Rvalue::ConstantTableRead { idx, table } => {
                let (i, _) = self.operand(idx, w)?;
                let space = self.constant_table_addrspace()?;
                let n = self.body.constant_tables[*table as usize].words.len();
                let us = self.usize_llty();
                let name = self.body.name.clone();
                let p = self.fresh();
                let _ = writeln!(
                    w,
                    "  {p} = getelementptr inbounds [{n} x i32], ptr addrspace({space}) @{name}_ct{table}, {us} 0, {us} {i}"
                );
                let t = self.fresh();
                let _ = writeln!(w, "  {t} = load i32, ptr addrspace({space}) {p}, align 4");
                Ok((t, "i32".to_string()))
            }
            Rvalue::WorkgroupLocalRead { idx, array } => {
                let (i, _) = self.operand(idx, w)?;
                let (p, elem) = self.lds_elem_ptr(*array, &i, w)?;
                let t = self.fresh();
                let align = align_of(&elem);
                let _ = writeln!(
                    w,
                    "  {t} = load {elem}, ptr addrspace(3) {p}, align {align}"
                );
                Ok((t, elem))
            }
            // Atomic RMW on a workgroup-local (LDS, addrspace 3) array element, returning the old value: the
            // intra-workgroup counterpart of GlobalAtomic, for in-tile reductions and histograms. One workgroup is
            // co-resident, so there is no forward-progress concern and it verifies on RADV directly. Same atomicrmw
            // lowering as GlobalAtomic, but ordered at workgroup scope: only the workgroup reaches LDS (see
            // `workgroup_atomic_syncscope`).
            Rvalue::WorkgroupLocalAtomic {
                idx,
                value,
                op,
                array,
            } => {
                let (i, _) = self.operand(idx, w)?;
                let (v, _) = self.operand(value, w)?;
                let (p, elem) = self.lds_elem_ptr(*array, &i, w)?;
                // Matching only "float" (f32) would emit an integer atomicrmw mnemonic (`add`, not `fadd`) on a float-typed
                // pointer for f16/f64/bf16, which the LLVM verifier rejects with an opaque error instead of this crate's named
                // Unsupported diagnostic (no producer emits these today).
                let is_float = matches!(elem.as_str(), "float" | "double" | "half" | "bfloat");
                let inst = match (op, is_float) {
                    (AtomicOp::Add, true) => "fadd",
                    (AtomicOp::Add, false) => "add",
                };
                let t = self.fresh();
                let align = align_of(&elem);
                let scope = self.workgroup_atomic_syncscope();
                let _ = writeln!(
                    w,
                    "  {t} = atomicrmw {inst} ptr addrspace(3) {p}, {elem} {v} {scope}monotonic, align {align}"
                );
                Ok((t, elem))
            }
            // Atomic read-modify-write on a global slice element (`slice[idx] op= value`), returning the old value. It is
            // an event-counter primitive: a producer atomically bumps a dependency counter and a consumer spin-waits on it. Ordering is monotonic (relaxed):
            // correct for a counter read after a barrier; the cross-CTA acquire/release spin-wait is the NVPTX
            // persistent-grid concern (M2). atomicrmw lowers to OpAtomic* on SPIR-V (float add via
            // SPV_EXT_shader_atomic_float_add) and atom.global.* on NVPTX.
            //
            // Card 147 probe: without an explicit `syncscope`, LLVM's SPIR-V backend emits `OpAtomic*`'s Memory Scope as
            // `CrossDevice` (0), which `spirv-val --target-env vulkan1.3` rejects (VUID-StandaloneSpirv-None-04638; Vulkan
            // shaders lack the capability). RADV tolerated it, and the CAS work (`GlobalCompareExchange`) surfaced it. So on
            // SpirvVulkan emit `syncscope("device")`, which selects `Device` (1) scope and validates; it is also the right
            // scope, since contending threads span workgroups. Probed with a hand-written `.ll` through
            // `llc --spirv-ext=+SPV_EXT_shader_atomic_float_add` and `spirv-dis`: both integer `atomicrmw add` and float
            // `atomicrmw fadd` lower to `OpAtomicIAdd`/`OpAtomicFAddEXT` with Scope `Device`. NVPTX/AMDGCN are unchanged
            // (no explicit syncscope; `atom.global.*`/`global_atomic_*` are the correct SYSTEM-scope lowering). See
            // `atomic_syncscope`.
            Rvalue::GlobalAtomic { place, value, op } => {
                let (ptr, elem_llty, addrspace) = self.element_ptr(place, w)?;
                let (v, _) = self.operand(value, w)?;
                let is_float = matches!(elem_llty.as_str(), "float" | "double" | "half" | "bfloat");
                let inst = match (op, is_float) {
                    (AtomicOp::Add, true) => "fadd",
                    (AtomicOp::Add, false) => "add",
                };
                let t = self.fresh();
                let align = align_of(&elem_llty);
                let scope = self.atomic_syncscope();
                let _ = writeln!(
                    w,
                    "  {t} = atomicrmw {inst} ptr addrspace({addrspace}) {ptr}, {elem_llty} {v} {scope}monotonic, align {align}"
                );
                Ok((t, elem_llty))
            }
            // Compare-and-swap on a workgroup-local (LDS) array element, returning the old value (spec 138).
            // Integer-only: LLVM `cmpxchg` rejects float operands and Vulkan has no float `OpAtomicCompareExchange`, so
            // this type domain is narrower than the RMW atomics (which support float add); a float element gets a
            // named diagnostic. AieCore is rejected here (in `emit_rvalue`, not `emit_terminator`): a single AIE core has
            // no other CTA to CAS against, as for Barrier.
            //
            // SpirvVulkan is also rejected: LLVM 22's SPIR-V backend crashes lowering generic `cmpxchg`
            // (`SPIRVLegalizePointerCast::legalizePointerCast` hits `llvm_unreachable` on the auto-generated
            // `llvm.spv.cmpxchg` call, which is not in its handled-user list). A directed llc probe (spec 138 Phase 0)
            // confirmed this on three address spaces (a Vulkan-buffer resource pointer, an LDS global, a plain `alloca`),
            // with and without an explicit `syncscope`; a hand-emitted `llvm.spv.cmpxchg` call yields spirv-val-invalid
            // output (the backend inserts an `OpCompositeInsert` into a scalar `OpUndef` instead of an aggregate one).
            // Unlike the RMW atomics, whose CrossDevice scope is invalid but still produces a module, there is no module
            // to postprocess. NVPTX/AMDGCN lower `cmpxchg` cleanly with the default scope
            // (`atom.relaxed.sys.global.cas.b32` / `global_atomic_cmpswap_b32`), so no per-target syncscope is needed.
            Rvalue::WorkgroupLocalCompareExchange {
                idx,
                expected,
                desired,
                array,
            } => {
                if self.target == CodegenTarget::AieCore {
                    return Err(AieCoreGap::CompareExchange.into());
                }
                if self.target == CodegenTarget::SpirvVulkan {
                    return Err(EmitRefusal::CompareExchangeOnSpirv.into());
                }
                let elem = self.body.workgroup_locals[*array as usize].elem_ty.clone();
                if elem.is_float() {
                    return Err(EmitRefusal::FloatCompareExchange {
                        workgroup: true,
                        element: elem,
                    }
                    .into());
                }
                let (i, _) = self.operand(idx, w)?;
                let (e, _) = self.operand(expected, w)?;
                let (d, _) = self.operand(desired, w)?;
                let (p, elem_llty) = self.lds_elem_ptr(*array, &i, w)?;
                let agg = self.fresh();
                let align = align_of(&elem_llty);
                let _ = writeln!(
                    w,
                    "  {agg} = cmpxchg ptr addrspace(3) {p}, {elem_llty} {e}, {elem_llty} {d} monotonic monotonic, align {align}"
                );
                let t = self.fresh();
                let _ = writeln!(w, "  {t} = extractvalue {{ {elem_llty}, i1 }} {agg}, 0");
                Ok((t, elem_llty))
            }
            // Compare-and-swap on a global slice element, returning the old value (spec 138): the
            // worker-queue / task-tail counter primitive, where `Exchange` cannot express
            // read-compare-conditional-write. Same integer-only, per-target gating as the workgroup-local sibling above
            // (see its comment for the SpirvVulkan crash).
            Rvalue::GlobalCompareExchange {
                place,
                expected,
                desired,
            } => {
                if self.target == CodegenTarget::AieCore {
                    return Err(AieCoreGap::CompareExchange.into());
                }
                if self.target == CodegenTarget::SpirvVulkan {
                    return Err(EmitRefusal::CompareExchangeOnSpirv.into());
                }
                let elem = self.slice_elem(place.local)?;
                if elem.is_float() {
                    return Err(EmitRefusal::FloatCompareExchange {
                        workgroup: false,
                        element: elem,
                    }
                    .into());
                }
                let (ptr, elem_llty, addrspace) = self.element_ptr(place, w)?;
                let (e, _) = self.operand(expected, w)?;
                let (d, _) = self.operand(desired, w)?;
                let agg = self.fresh();
                let align = align_of(&elem_llty);
                let _ = writeln!(
                    w,
                    "  {agg} = cmpxchg ptr addrspace({addrspace}) {ptr}, {elem_llty} {e}, {elem_llty} {d} monotonic monotonic, align {align}"
                );
                let t = self.fresh();
                let _ = writeln!(w, "  {t} = extractvalue {{ {elem_llty}, i1 }} {agg}, 0");
                Ok((t, elem_llty))
            }
            // spec 134 P1 (FR-001, read side): load `lanes` contiguous elements of a scalar-element slice as one
            // `Ty::Vec` from `place`'s element index. `dest_ty` (the Assign's LHS local) supplies `elem`/`lanes`;
            // `emit_vector_load` picks the per-target lowering from the proven `align_bytes`.
            Rvalue::VectorLoad { place, align_bytes } => {
                self.emit_vector_load(place, *align_bytes, dest_ty, w)
            }
            // Broadcast: insert the scalar into lane 0 of a poison vector, then `shufflevector` with an all-zero mask to
            // splat it (the same insertelement/extractelement style the WMMA fragment-build code uses).
            Rvalue::VectorSplat(op) => {
                let Ty::Vec { lanes, .. } = dest_ty else {
                    return Err(EmitRefusal::VectorDestination { op: "VectorSplat" }.into());
                };
                // `scalar_llty` refuses `Ty::Vec` on a target without vector codegen.
                let vecty = self.scalar_llty(dest_ty)?;
                // The operand's llty (`sllty`) already reflects `dest_ty`'s scalar elem type.
                let (v, sllty) = self.operand(op, w)?;
                let tmp = self.fresh();
                let _ = writeln!(
                    w,
                    "  {tmp} = insertelement {vecty} poison, {sllty} {v}, i32 0"
                );
                let mask = format!("<{lanes} x i32> zeroinitializer");
                let out = self.fresh();
                let _ = writeln!(
                    w,
                    "  {out} = shufflevector {vecty} {tmp}, {vecty} poison, {mask}"
                );
                Ok((out, vecty))
            }
            Rvalue::VectorExtract { vector, lane } => {
                let (v, vecty) = self.operand(vector, w)?;
                let Ty::Vec { elem, .. } = self.operand_ty(vector)? else {
                    return Err(EmitRefusal::VectorExtractOperand.into());
                };
                let elem_llty = self.scalar_llty(&elem)?;
                let out = self.fresh();
                let _ = writeln!(w, "  {out} = extractelement {vecty} {v}, i32 {lane}");
                Ok((out, elem_llty))
            }
            Rvalue::SubgroupShuffleXor { value, mask } => {
                self.emit_subgroup_shuffle_xor(value, *mask, w)
            }
        }
    }

    /// Refuse an operator on a bf16 value ([`AieCoreGap::Bf16Operator`]). Loading, storing, selecting and
    /// converting a bf16 value compute nothing with it, and a matrix fragment's multiply is not an rvalue.
    fn refuse_aie_bf16_operator(&self, rv: &Rvalue) -> Result<(), EmitError> {
        let operand_ty = match rv {
            Rvalue::BinaryOp(_, a, _) | Rvalue::UnaryOp(_, a) | Rvalue::MathUnary(_, a) => {
                self.operand_ty(a)?
            }
            Rvalue::GlobalAtomic { place, .. } => self.place_ty(place)?,
            _ => return Ok(()),
        };
        if operand_ty == Ty::BF16 {
            return Err(AieCoreGap::Bf16Operator.into());
        }
        Ok(())
    }

    /// Value-converting numeric cast: int<->float and int width changes (the LLVM conv ops).
    pub(super) fn emit_cast(
        &mut self,
        to: &Ty,
        operand: &Operand,
        w: &mut String,
    ) -> Result<(String, String), EmitError> {
        let (v, from_llty) = self.operand(operand, w)?;
        let from = self.operand_ty(operand)?;
        let to_llty = self.scalar_llty(to)?;
        if from_llty == to_llty {
            return Ok((v, to_llty)); // no-op (e.g. usize->u32 on a backend where both are i32)
        }
        let from_float = from.is_float();
        let to_float = to.is_float();
        let from_signed = from.is_signed_int();
        let to_signed = to.is_signed_int();
        let op = match (from_float, to_float) {
            (true, false) => {
                if to_signed {
                    "fptosi"
                } else {
                    "fptoui"
                }
            }
            (false, true) => {
                if from_signed {
                    "sitofp"
                } else {
                    "uitofp"
                }
            }
            (true, true) => {
                // float<->float: widen (fpext) or narrow (fptrunc) by bit width; covers bf16/f16 (16) <-> f32 (32) <-> f64
                // (64), i.e. the bf16 load (widen) and store (narrow).
                if float_bits(&to_llty) > float_bits(&from_llty) {
                    "fpext"
                } else {
                    "fptrunc"
                }
            }
            (false, false) => {
                // int width change: pick by target width vs source width.
                let w_to = int_bits(&to_llty);
                let w_from = int_bits(&from_llty);
                if w_to > w_from {
                    if from_signed { "sext" } else { "zext" }
                } else {
                    "trunc"
                }
            }
        };
        // NVPTX: a direct float->i64 conversion (`fptoui/fptosi ... to i64`) is miscompiled by llc and returns garbage
        // (the prefill's embedding gather casts the token id f32->usize=i64 and read wild OOB rows). Go via i32, then
        // widen; poot's float->int casts are small indices (< 2^31), so the i32 step is lossless. (The SPIR-V backend
        // also does f32->i32, where it is correct.)
        if from_float && !to_float && self.target == CodegenTarget::Nvptx && to_llty == "i64" {
            let i32op = if to_signed { "fptosi" } else { "fptoui" };
            let widen = if to_signed { "sext" } else { "zext" };
            let mid = self.fresh();
            let _ = writeln!(w, "  {mid} = {i32op} {from_llty} {v} to i32");
            let t = self.fresh();
            let _ = writeln!(w, "  {t} = {widen} i32 {mid} to i64");
            return Ok((t, to_llty));
        }
        // AMDGPU: scalar bf16<->f32 via fptrunc/fpext lowers to ocml device-lib calls that are absent in this
        // toolchain, so the conversion silently yields 0 (card 045). bf16 is the top 16 bits of an f32, so emit the
        // conversion with integer bit-ops.
        if matches!(self.target, CodegenTarget::AmdGcn(_)) && from_float && to_float {
            if from_llty == "float" && to_llty == "bfloat" {
                // f32 -> bf16, round-to-nearest-even: bias = 0x7FFF + ((bits>>16)&1); (bits+bias)>>16. The bias
                // add is wrong for a NaN (a payload in the low bits carries into the exponent and yields Inf, an
                // all-ones payload wraps to -0.0), so a NaN takes its top 16 bits with the quiet bit forced, the
                // same value `poot_tensor::float::f32_to_bf16` produces on the host.
                let iv = self.fresh();
                let _ = writeln!(w, "  {iv} = bitcast float {v} to i32");
                let sh = self.fresh();
                let _ = writeln!(w, "  {sh} = lshr i32 {iv}, 16");
                let is_nan = self.fresh();
                let _ = writeln!(w, "  {is_nan} = fcmp uno float {v}, {v}");
                let quiet = self.fresh();
                let _ = writeln!(w, "  {quiet} = or i32 {sh}, 64");
                let lsb = self.fresh();
                let _ = writeln!(w, "  {lsb} = and i32 {sh}, 1");
                let bias = self.fresh();
                let _ = writeln!(w, "  {bias} = add i32 {lsb}, 32767");
                let rnd = self.fresh();
                let _ = writeln!(w, "  {rnd} = add i32 {iv}, {bias}");
                let rounded = self.fresh();
                let _ = writeln!(w, "  {rounded} = lshr i32 {rnd}, 16");
                let top = self.fresh();
                let _ = writeln!(
                    w,
                    "  {top} = select i1 {is_nan}, i32 {quiet}, i32 {rounded}"
                );
                let tr = self.fresh();
                let _ = writeln!(w, "  {tr} = trunc i32 {top} to i16");
                let res = self.fresh();
                let _ = writeln!(w, "  {res} = bitcast i16 {tr} to bfloat");
                return Ok((res, to_llty));
            }
            if from_llty == "bfloat" && to_llty == "float" {
                // bf16 -> f32: the 16 bits become the HIGH half of the f32 (lossless).
                let iv = self.fresh();
                let _ = writeln!(w, "  {iv} = bitcast bfloat {v} to i16");
                let z = self.fresh();
                let _ = writeln!(w, "  {z} = zext i16 {iv} to i32");
                let sh = self.fresh();
                let _ = writeln!(w, "  {sh} = shl i32 {z}, 16");
                let res = self.fresh();
                let _ = writeln!(w, "  {res} = bitcast i32 {sh} to float");
                return Ok((res, to_llty));
            }
        }
        let t = self.fresh();
        let _ = writeln!(w, "  {t} = {op} {from_llty} {v} to {to_llty}");
        Ok((t, to_llty))
    }

    /// [`Rvalue::Narrow`]: an f32 that holds a value of `to`, as that value. A value of the narrow type converts
    /// exactly under any rounding mode, so `fptrunc` is exact on every target that lowers it to a conversion
    /// instruction. AMDGCN has none for bf16 (the `fptrunc` is the rounding sequence of [`Self::emit_cast`]), and a
    /// bf16 value is the top half of its f32, so the narrowing there is that half.
    pub(super) fn emit_narrow(
        &mut self,
        to: &Ty,
        operand: &Operand,
        w: &mut String,
    ) -> Result<(String, String), EmitError> {
        let (v, from_llty) = self.operand(operand, w)?;
        let to_llty = self.scalar_llty(to)?;
        if matches!(self.target, CodegenTarget::AmdGcn(_)) && to_llty == "bfloat" {
            let bits = self.fresh();
            let _ = writeln!(w, "  {bits} = bitcast float {v} to i32");
            let top = self.fresh();
            let _ = writeln!(w, "  {top} = lshr i32 {bits}, 16");
            let half = self.fresh();
            let _ = writeln!(w, "  {half} = trunc i32 {top} to i16");
            let res = self.fresh();
            let _ = writeln!(w, "  {res} = bitcast i16 {half} to bfloat");
            return Ok((res, to_llty));
        }
        let res = self.fresh();
        let _ = writeln!(w, "  {res} = fptrunc {from_llty} {v} to {to_llty}");
        Ok((res, to_llty))
    }

    /// [`Rvalue::FromLowBits`]: the two-byte float whose bits are the low half of a `u32`, as `trunc` to `i16`
    /// and a `bitcast`. Emitted only for AMDGPU and NVPTX: a SPIR-V module would need the `Int16` capability for
    /// the `i16`, which the Vulkan devices are not opened with, and no AIE schedule reads a packed lane.
    pub(super) fn emit_from_low_bits(
        &mut self,
        to: &Ty,
        operand: &Operand,
        w: &mut String,
    ) -> Result<(String, String), EmitError> {
        if !matches!(self.target, CodegenTarget::AmdGcn(_) | CodegenTarget::Nvptx) {
            return Err(EmitRefusal::FromLowBits {
                to: to.clone(),
                target: self.target,
            }
            .into());
        }
        let (v, _) = self.operand(operand, w)?;
        let to_llty = self.scalar_llty(to)?;
        let half = self.fresh();
        let _ = writeln!(w, "  {half} = trunc i32 {v} to i16");
        let res = self.fresh();
        let _ = writeln!(w, "  {res} = bitcast i16 {half} to {to_llty}");
        Ok((res, to_llty))
    }

    /// [`Rvalue::PackHalves`]: pack two two-byte floats (`half` or `bfloat`) into one `i32` (`low` in bits
    /// `0..16`, `high` in bits `16..32`) via `<2 x elem>` + `bitcast`. Uses no `i16` type, so SPIR-V emits
    /// `OpCompositeInsert` + `OpBitcast` without the `Int16` capability.
    pub(super) fn emit_pack_halves(
        &mut self,
        low: &Operand,
        high: &Operand,
        w: &mut String,
    ) -> Result<(String, String), EmitError> {
        let (lo, elem_llty) = self.operand(low, w)?;
        let (hi, _) = self.operand(high, w)?;
        let vec_ty = format!("<2 x {elem_llty}>");
        let v0 = self.fresh();
        let _ = writeln!(
            w,
            "  {v0} = insertelement {vec_ty} poison, {elem_llty} {lo}, i32 0"
        );
        let v1 = self.fresh();
        let _ = writeln!(
            w,
            "  {v1} = insertelement {vec_ty} {v0}, {elem_llty} {hi}, i32 1"
        );
        let res = self.fresh();
        let _ = writeln!(w, "  {res} = bitcast {vec_ty} {v1} to i32");
        Ok((res, "i32".into()))
    }

    pub(super) fn emit_fp8_encode(
        &mut self,
        format: Fp8Format,
        operand: &Operand,
        dest_ty: &Ty,
        w: &mut String,
    ) -> Result<(String, String), EmitError> {
        if self.operand_ty(operand)? != Ty::F32 || *dest_ty != Ty::U32 {
            return Err(EmitRefusal::Fp8EncodeTypes {
                source_type: self.operand_ty(operand)?,
                destination: dest_ty.clone(),
            }
            .into());
        }
        match format {
            Fp8Format::E4M3Fn => {}
        }
        let (value, _) = self.operand(operand, w)?;
        let bits = self.fresh();
        let _ = writeln!(w, "  {bits} = bitcast float {value} to i32");
        let sign_bits = self.fresh();
        let _ = writeln!(w, "  {sign_bits} = and i32 {bits}, -2147483648");
        let sign = self.fresh();
        let _ = writeln!(w, "  {sign} = lshr i32 {sign_bits}, 24");
        let magnitude_bits = self.fresh();
        let _ = writeln!(w, "  {magnitude_bits} = and i32 {bits}, 2147483647");
        let magnitude = self.fresh();
        let _ = writeln!(w, "  {magnitude} = bitcast i32 {magnitude_bits} to float");
        let is_nan = self.fresh();
        let _ = writeln!(w, "  {is_nan} = fcmp uno float {value}, {value}");

        let mut selected = "0".to_string();
        for upper in 1u8..=0x7e {
            let lower_value = e4m3fn_to_f32(upper - 1);
            let upper_value = e4m3fn_to_f32(upper);
            let midpoint = (lower_value + upper_value) * 0.5;
            let midpoint_literal = format!("0x{:016X}", (midpoint as f64).to_bits());
            let choose_upper = self.fresh();
            let comparison = if upper & 1 == 0 { "oge" } else { "ogt" };
            let _ = writeln!(
                w,
                "  {choose_upper} = fcmp {comparison} float {magnitude}, {midpoint_literal}"
            );
            let next = self.fresh();
            let _ = writeln!(
                w,
                "  {next} = select i1 {choose_upper}, i32 {upper}, i32 {selected}"
            );
            selected = next;
        }
        let signed = self.fresh();
        let _ = writeln!(w, "  {signed} = or i32 {selected}, {sign}");
        let result = self.fresh();
        let _ = writeln!(w, "  {result} = select i1 {is_nan}, i32 127, i32 {signed}");
        Ok((result, "i32".into()))
    }

    /// Reinterpret an operand's bits as `to` (e.g. `f32::from_bits`: read an f32 packed into a u32 buffer). A no-op
    /// when the LLVM types already match; otherwise an LLVM `bitcast` (same bit width, both backends).
    pub(super) fn emit_bitcast(
        &mut self,
        to: &Ty,
        operand: &Operand,
        w: &mut String,
    ) -> Result<(String, String), EmitError> {
        let (v, from_llty) = self.operand(operand, w)?;
        let to_llty = self.scalar_llty(to)?;
        if from_llty == to_llty {
            return Ok((v, to_llty));
        }
        let t = self.fresh();
        let _ = writeln!(w, "  {t} = bitcast {from_llty} {v} to {to_llty}");
        Ok((t, to_llty))
    }

    /// `select i1 c, T a, T b`: LLVM moves the chosen operand's bits, so a NaN payload passes through at any
    /// float width.
    pub(super) fn emit_select(
        &mut self,
        condition: &Operand,
        if_true: &Operand,
        if_false: &Operand,
        w: &mut String,
    ) -> Result<(String, String), EmitError> {
        let (c, _) = self.operand(condition, w)?;
        let (a, llty) = self.operand(if_true, w)?;
        let (b, _) = self.operand(if_false, w)?;
        let t = self.fresh();
        let _ = writeln!(w, "  {t} = select i1 {c}, {llty} {a}, {llty} {b}");
        Ok((t, llty))
    }

    pub(super) fn emit_unary(
        &mut self,
        op: poot_kernel_ir::UnOp,
        a: &Operand,
        w: &mut String,
    ) -> Result<(String, String), EmitError> {
        use poot_kernel_ir::UnOp;
        let (va, ty) = self.operand(a, w)?;
        let opnd_ty = self.operand_ty(a)?;
        let t = self.fresh();
        match op {
            UnOp::Neg => {
                if opnd_ty.is_float() {
                    let _ = writeln!(w, "  {t} = fneg {ty} {va}");
                } else {
                    let _ = writeln!(w, "  {t} = sub {ty} 0, {va}");
                }
            }
            UnOp::Not => {
                let mask = if opnd_ty == Ty::Bool { "true" } else { "-1" };
                let _ = writeln!(w, "  {t} = xor {ty} {va}, {mask}");
            }
        }
        Ok((t, ty))
    }

    pub(super) fn emit_mathunary(
        &mut self,
        op: poot_kernel_ir::MathOp,
        a: &Operand,
        w: &mut String,
    ) -> Result<(String, String), EmitError> {
        use poot_kernel_ir::MathOp;
        let (va, ty) = self.operand(a, w)?;
        // exp needs a per-backend split (NVPTX has no llvm.exp lowering); the rest use a generic llvm
        // intrinsic that lowers on both. (sin/cos unneeded: RoPE uses precomputed cos/sin tables.)
        if op == MathOp::Exp {
            return self.emit_exp(&va, &ty, w);
        }
        if op == MathOp::Log {
            return self.emit_log(&va, &ty, w);
        }
        if op == MathOp::Sqrt && self.target == CodegenTarget::AieCore {
            return self.emit_sqrt_software(&va, &ty, w);
        }
        let stem = match op {
            MathOp::Sqrt => "sqrt",
            MathOp::Abs => "fabs",
            MathOp::Floor => "floor",
            MathOp::Ceil => "ceil",
            MathOp::Trunc => "trunc",
            MathOp::Round => "round",
            MathOp::Exp | MathOp::Log => unreachable!(),
            MathOp::Sin | MathOp::Cos => {
                return Err(EmitRefusal::Transcendental { op }.into());
            }
        };
        let overload = intrinsic_overload(&ty)?;
        let intrin = format!("llvm.{stem}.{overload}");
        self.declares
            .insert(format!("declare {ty} @{intrin}({ty})"));
        let t = self.fresh();
        let _ = writeln!(w, "  {t} = tail call {ty} @{intrin}({ty} {va})");
        Ok((t, ty))
    }

    /// `sqrt(x)` on the AIE core, which has no square-root unit and aborts Peano's `llvm.sqrt.f32` lowering:
    /// the bit-halving initial estimate `bits(y0) = 0x1FBD1DF5 + bits(x) / 2` (relative error under 3.5%), then
    /// four Newton steps `y = (y + x / y) / 2`, each squaring the relative error, so the last step is limited
    /// by the rounding of the divide and add (a few units in the last place), not by the estimate. Defined
    /// for positive normal `x`; zero, subnormals and negative operands are outside the sequence's domain.
    pub(super) fn emit_sqrt_software(
        &mut self,
        va: &str,
        ty: &str,
        w: &mut String,
    ) -> Result<(String, String), EmitError> {
        if ty != "float" {
            return Err(EmitRefusal::IntrinsicOverload {
                llty: ty.to_string(),
            }
            .into());
        }
        let c = |v: f32| format!("0x{:016X}", (v as f64).to_bits());
        let xi = self.fresh();
        let _ = writeln!(w, "  {xi} = bitcast {ty} {va} to i32");
        let half = self.fresh();
        let _ = writeln!(w, "  {half} = lshr i32 {xi}, 1");
        let guess_bits = self.fresh();
        let _ = writeln!(w, "  {guess_bits} = add i32 {half}, 532487669"); // 0x1FBD1DF5
        let mut y = self.fresh();
        let _ = writeln!(w, "  {y} = bitcast i32 {guess_bits} to {ty}");
        for _ in 0..4 {
            let quotient = self.fresh();
            let _ = writeln!(w, "  {quotient} = fdiv {ty} {va}, {y}");
            let sum = self.fresh();
            let _ = writeln!(w, "  {sum} = fadd {ty} {y}, {quotient}");
            let next = self.fresh();
            let _ = writeln!(w, "  {next} = fmul {ty} {sum}, {}", c(0.5));
            y = next;
        }
        Ok((y, ty.to_string()))
    }

    /// `exp(x)`, per backend. SPIR-V: `llvm.exp.f32` -> GLSL Exp. NVPTX: `ex2.approx(x * log2 e)`.
    /// AIE-core: software sequence (no native exp; Peano libm only has fabs).
    pub(super) fn emit_exp(
        &mut self,
        va: &str,
        ty: &str,
        w: &mut String,
    ) -> Result<(String, String), EmitError> {
        match self.target {
            CodegenTarget::SpirvVulkan => {
                let overload = intrinsic_overload(ty)?;
                let intrin = format!("llvm.exp.{overload}");
                self.declares
                    .insert(format!("declare {ty} @{intrin}({ty})"));
                let t = self.fresh();
                let _ = writeln!(w, "  {t} = tail call {ty} @{intrin}({ty} {va})");
                Ok((t, ty.to_string()))
            }
            CodegenTarget::Nvptx => {
                if ty != "float" {
                    return Err(EmitRefusal::IntrinsicOverload {
                        llty: ty.to_string(),
                    }
                    .into());
                }
                let log2e = format!("0x{:016X}", (std::f32::consts::LOG2_E as f64).to_bits());
                let scaled = self.fresh();
                let _ = writeln!(w, "  {scaled} = fmul {ty} {va}, {log2e}");
                self.declares
                    .insert("declare float @llvm.nvvm.ex2.approx.f32(float)".to_string());
                let t = self.fresh();
                let _ = writeln!(
                    w,
                    "  {t} = tail call float @llvm.nvvm.ex2.approx.f32(float {scaled})"
                );
                Ok((t, ty.to_string()))
            }
            // AIE2p has no native float exp instruction, and Peano's libm only provides fabs variants, so `expf` would be
            // an unresolved symbol at aiecc link time. Lower to a software inline sequence using only ops Peano can lower
            // through the compiler-rt builtins (libclang_rt.builtins.a: __mulsf3, __addsf3, __fixsfsi, __gtsf2, __ltsf2
            // etc.), which the IRON aiecc build always links.
            //
            // Algorithm:
            //   1. Clamp x to [-88, 88] to keep 2^n in normal f32 range.
            //   2. n = round(x * log2e) via the "3*2^22 magic" trick: adding magic = 12582912 = 3*2^22 moves
            //      y = x*log2e into [2^23, 2^24), where f32 ULP = 1, so add-then-subtract rounds to the nearest integer
            //      even for negative y. (The simpler 2^23 magic fails for y < 0: y + 2^23 can land in [2^22, 2^23) where
            //      ULP = 0.5.)
            //   3. r = x - n * ln2 (range-reduced, |r| <= ln2/2 ~= 0.347).
            //   4. Horner poly for exp(r): 6-term Taylor 1 + r*(1 + r*(1/2 + ...)).
            //   5. Scale by 2^n: set the float exponent bits via i32 add + shl + bitcast.
            //
            // Accuracy: max_rel_err < 1e-5 for x in [-88, 88]; max_abs_err < 1e-6 for silu inputs in [-5, 5].
            CodegenTarget::AieCore => {
                if ty != "float" {
                    return Err(EmitRefusal::IntrinsicOverload {
                        llty: ty.to_string(),
                    }
                    .into());
                }
                // Encode an f32 constant as the double-hex literal LLVM IR requires.
                let c = |v: f32| format!("0x{:016X}", (v as f64).to_bits());
                // Clamp x to [-88, 88].
                let clamp_hi = self.fresh();
                let _ = writeln!(w, "  {clamp_hi} = fcmp ogt {ty} {va}, {}", c(88.0_f32));
                let x1 = self.fresh();
                let _ = writeln!(
                    w,
                    "  {x1} = select i1 {clamp_hi}, {ty} {}, {ty} {va}",
                    c(88.0_f32)
                );
                let clamp_lo = self.fresh();
                let _ = writeln!(w, "  {clamp_lo} = fcmp olt {ty} {x1}, {}", c(-88.0_f32));
                let x2 = self.fresh();
                let _ = writeln!(
                    w,
                    "  {x2} = select i1 {clamp_lo}, {ty} {}, {ty} {x1}",
                    c(-88.0_f32)
                );
                // n = round(x * log2e) via 3*2^22 magic.
                let y = self.fresh();
                let _ = writeln!(w, "  {y} = fmul {ty} {x2}, {}", c(std::f32::consts::LOG2_E));
                let yp = self.fresh();
                let _ = writeln!(w, "  {yp} = fadd {ty} {y}, {}", c(12582912.0_f32)); // 3*2^22
                let n_f = self.fresh();
                let _ = writeln!(w, "  {n_f} = fsub {ty} {yp}, {}", c(12582912.0_f32));
                let n_i = self.fresh();
                let _ = writeln!(w, "  {n_i} = fptosi {ty} {n_f} to i32");
                // r = x - n * ln2.
                let rh = self.fresh();
                let _ = writeln!(w, "  {rh} = fmul {ty} {n_f}, {}", c(std::f32::consts::LN_2));
                let r = self.fresh();
                let _ = writeln!(w, "  {r} = fsub {ty} {x2}, {rh}");
                // Horner polynomial: 1 + r*(1 + r*(0.5 + r*(1/6 + r*(1/24 + r/120)))).
                let s5 = self.fresh();
                let _ = writeln!(w, "  {s5} = fmul {ty} {r}, {}", c(1.0_f32 / 120.0_f32));
                let s4 = self.fresh();
                let _ = writeln!(w, "  {s4} = fadd {ty} {s5}, {}", c(1.0_f32 / 24.0_f32));
                let s3 = self.fresh();
                let _ = writeln!(w, "  {s3} = fmul {ty} {r}, {s4}");
                let s3a = self.fresh();
                let _ = writeln!(w, "  {s3a} = fadd {ty} {s3}, {}", c(1.0_f32 / 6.0_f32));
                let s2 = self.fresh();
                let _ = writeln!(w, "  {s2} = fmul {ty} {r}, {s3a}");
                let s2a = self.fresh();
                let _ = writeln!(w, "  {s2a} = fadd {ty} {s2}, {}", c(0.5_f32));
                let s1 = self.fresh();
                let _ = writeln!(w, "  {s1} = fmul {ty} {r}, {s2a}");
                let s1a = self.fresh();
                let _ = writeln!(w, "  {s1a} = fadd {ty} {s1}, {}", c(1.0_f32));
                let s0 = self.fresh();
                let _ = writeln!(w, "  {s0} = fmul {ty} {r}, {s1a}");
                let poly = self.fresh();
                let _ = writeln!(w, "  {poly} = fadd {ty} {s0}, {}", c(1.0_f32));
                // Scale by 2^n: adjust the float exponent bits.
                let exp_adj = self.fresh();
                let _ = writeln!(w, "  {exp_adj} = add i32 {n_i}, 127");
                let scale_bits = self.fresh();
                let _ = writeln!(w, "  {scale_bits} = shl i32 {exp_adj}, 23");
                let scale = self.fresh();
                let _ = writeln!(w, "  {scale} = bitcast i32 {scale_bits} to {ty}");
                let t = self.fresh();
                let _ = writeln!(w, "  {t} = fmul {ty} {poly}, {scale}");
                Ok((t, ty.to_string()))
            }
            // AMDGPU: clang + --rocm-device-lib-path links ocml, which resolves llvm.exp.* (same
            // intrinsic as SPIR-V).
            CodegenTarget::AmdGcn(_) => {
                let overload = intrinsic_overload(ty)?;
                let intrin = format!("llvm.exp.{overload}");
                self.declares
                    .insert(format!("declare {ty} @{intrin}({ty})"));
                let t = self.fresh();
                let _ = writeln!(w, "  {t} = tail call {ty} @{intrin}({ty} {va})");
                Ok((t, ty.to_string()))
            }
        }
    }

    /// `ln(x)`. SPIR-V uses the generic `llvm.log.f32`; NVPTX has no llvm.log lowering, so it uses the hardware
    /// `lg2.approx` (log base 2) scaled by `ln(2)`: `ln(x) = log2(x) * ln(2)`. AIE-core uses a software sequence
    /// (see `emit_exp`).
    pub(super) fn emit_log(
        &mut self,
        va: &str,
        ty: &str,
        w: &mut String,
    ) -> Result<(String, String), EmitError> {
        match self.target {
            CodegenTarget::SpirvVulkan => {
                let overload = intrinsic_overload(ty)?;
                let intrin = format!("llvm.log.{overload}");
                self.declares
                    .insert(format!("declare {ty} @{intrin}({ty})"));
                let t = self.fresh();
                let _ = writeln!(w, "  {t} = tail call {ty} @{intrin}({ty} {va})");
                Ok((t, ty.to_string()))
            }
            CodegenTarget::Nvptx => {
                if ty != "float" {
                    return Err(EmitRefusal::IntrinsicOverload {
                        llty: ty.to_string(),
                    }
                    .into());
                }
                // NOTE: the single-precision lg2 intrinsic is `.f`, not `.f32` (unlike ex2.approx.f32); LLVM's NVVM naming is
                // inconsistent. With `.f32` llc emits an extern call instead of the hardware `lg2.approx`, and the driver
                // rejects the PTX (CUDA_ERROR_INVALID_PTX).
                self.declares
                    .insert("declare float @llvm.nvvm.lg2.approx.f(float)".to_string());
                let lg2 = self.fresh();
                let _ = writeln!(
                    w,
                    "  {lg2} = tail call float @llvm.nvvm.lg2.approx.f(float {va})"
                );
                let ln2 = format!("0x{:016X}", (std::f32::consts::LN_2 as f64).to_bits());
                let t = self.fresh();
                let _ = writeln!(w, "  {t} = fmul {ty} {lg2}, {ln2}");
                Ok((t, ty.to_string()))
            }
            // AIE2p: software ln(x) via IEEE bit decomposition + atanh-series poly.
            //
            // Algorithm:
            //   1. Extract the integer exponent n from the float bits: n = (bits >> 23) & 0xFF - 127.
            //   2. Set the exponent to 127: m = x * 2^(-n), m in [1, 2).
            //   3. ln(m) via the atanh series: u = (m-1)/(m+1), ln(m) = 2*atanh(u)
            //      = 2*u*(1 + u^2/3 + u^4/5 + u^6/7 + u^8/9). u is in [0, 1/3), so 5 terms give f32-accurate results
            //      (max_rel_err < 1e-4; abs_err < 1e-6 near x=1).
            //   4. ln(x) = n * ln(2) + ln(m).
            //
            // Accuracy: max_rel_err < 1e-4 for x in (0, inf); better away from x~=1, where |ln(x)| is tiny and relative
            // error magnifies.
            CodegenTarget::AieCore => {
                if ty != "float" {
                    return Err(EmitRefusal::IntrinsicOverload {
                        llty: ty.to_string(),
                    }
                    .into());
                }
                let c = |v: f32| format!("0x{:016X}", (v as f64).to_bits());
                // Extract exponent bits: e_field = (bits >> 23) & 0xFF; n = e_field - 127.
                let xi = self.fresh();
                let _ = writeln!(w, "  {xi} = bitcast {ty} {va} to i32");
                let xi_shr = self.fresh();
                let _ = writeln!(w, "  {xi_shr} = lshr i32 {xi}, 23");
                let e_field = self.fresh();
                let _ = writeln!(w, "  {e_field} = and i32 {xi_shr}, 255");
                let n_i = self.fresh();
                let _ = writeln!(w, "  {n_i} = sub i32 {e_field}, 127");
                // m = x with exponent set to 127: bits = (bits & 0x7FFFFF) | 0x3F800000.
                let mantissa = self.fresh();
                let _ = writeln!(w, "  {mantissa} = and i32 {xi}, 8388607"); // 0x7FFFFF
                let m_bits = self.fresh();
                let _ = writeln!(w, "  {m_bits} = or i32 {mantissa}, 1065353216"); // 0x3F800000
                let m = self.fresh();
                let _ = writeln!(w, "  {m} = bitcast i32 {m_bits} to {ty}");
                // t = m - 1; u = t / (t + 2); ln(m) = 2*atanh(u).
                let t = self.fresh();
                let _ = writeln!(w, "  {t} = fsub {ty} {m}, {}", c(1.0_f32));
                let t2 = self.fresh();
                let _ = writeln!(w, "  {t2} = fadd {ty} {t}, {}", c(2.0_f32));
                let u = self.fresh();
                let _ = writeln!(w, "  {u} = fdiv {ty} {t}, {t2}");
                let u2 = self.fresh();
                let _ = writeln!(w, "  {u2} = fmul {ty} {u}, {u}");
                // Horner: 1 + u^2*(1/3 + u^2*(1/5 + u^2*(1/7 + u^2/9))).
                let p9 = self.fresh();
                let _ = writeln!(w, "  {p9} = fmul {ty} {u2}, {}", c(1.0_f32 / 9.0_f32));
                let p7 = self.fresh();
                let _ = writeln!(w, "  {p7} = fadd {ty} {p9}, {}", c(1.0_f32 / 7.0_f32));
                let p6 = self.fresh();
                let _ = writeln!(w, "  {p6} = fmul {ty} {u2}, {p7}");
                let p5 = self.fresh();
                let _ = writeln!(w, "  {p5} = fadd {ty} {p6}, {}", c(1.0_f32 / 5.0_f32));
                let p4 = self.fresh();
                let _ = writeln!(w, "  {p4} = fmul {ty} {u2}, {p5}");
                let p3 = self.fresh();
                let _ = writeln!(w, "  {p3} = fadd {ty} {p4}, {}", c(1.0_f32 / 3.0_f32));
                let p2 = self.fresh();
                let _ = writeln!(w, "  {p2} = fmul {ty} {u2}, {p3}");
                let p1 = self.fresh();
                let _ = writeln!(w, "  {p1} = fadd {ty} {p2}, {}", c(1.0_f32));
                let atanh_half = self.fresh();
                let _ = writeln!(w, "  {atanh_half} = fmul {ty} {u}, {p1}");
                let ln_m = self.fresh();
                let _ = writeln!(w, "  {ln_m} = fadd {ty} {atanh_half}, {atanh_half}"); // * 2
                // ln(x) = n * ln(2) + ln(m).
                let n_f = self.fresh();
                let _ = writeln!(w, "  {n_f} = sitofp i32 {n_i} to {ty}");
                let n_ln2 = self.fresh();
                let _ = writeln!(
                    w,
                    "  {n_ln2} = fmul {ty} {n_f}, {}",
                    c(std::f32::consts::LN_2)
                );
                let t_final = self.fresh();
                let _ = writeln!(w, "  {t_final} = fadd {ty} {n_ln2}, {ln_m}");
                Ok((t_final, ty.to_string()))
            }
            // AMDGPU: clang + ocml resolves llvm.log.* (same as SPIR-V).
            CodegenTarget::AmdGcn(_) => {
                let overload = intrinsic_overload(ty)?;
                let intrin = format!("llvm.log.{overload}");
                self.declares
                    .insert(format!("declare {ty} @{intrin}({ty})"));
                let t = self.fresh();
                let _ = writeln!(w, "  {t} = tail call {ty} @{intrin}({ty} {va})");
                Ok((t, ty.to_string()))
            }
        }
    }

    pub(super) fn emit_binop(
        &mut self,
        op: BinOp,
        a: &Operand,
        b: &Operand,
        w: &mut String,
    ) -> Result<(String, String), EmitError> {
        let (va, tya) = self.operand(a, w)?;
        let (vb, _tyb) = self.operand(b, w)?;
        let opnd_ty = self.operand_ty(a)?;
        let is_float = opnd_ty.is_float();
        let signed = opnd_ty.is_signed_int();
        // Min/Max lower to a scalar-named intrinsic call (`llvm.minnum.f32`, not a `.v4f32` variant), so reject them
        // on a `Ty::Vec` operand instead of emitting a bogus declare/call (FR-007). Add/Sub/Mul/etc reuse the plain
        // mnemonic path below, which LLVM applies lanewise on `<N x T>` (spec 134 P1: no vector-specific opcodes).
        if matches!(op, BinOp::Min | BinOp::Max) && tya.starts_with('<') {
            return Err(EmitRefusal::VectorBinOp { op, llty: tya }.into());
        }
        // The AIE core aborts Peano's `llvm.minnum`/`llvm.maxnum` lowering, so a float Min/Max is the compare
        // and select it means (NaN operands are outside the contract: the select returns the second operand).
        if is_float
            && self.target == CodegenTarget::AieCore
            && matches!(op, BinOp::Min | BinOp::Max)
        {
            let predicate = if op == BinOp::Max { "ogt" } else { "olt" };
            let wins = self.fresh();
            let _ = writeln!(w, "  {wins} = fcmp {predicate} {tya} {va}, {vb}");
            let t = self.fresh();
            let _ = writeln!(w, "  {t} = select i1 {wins}, {tya} {va}, {tya} {vb}");
            return Ok((t, tya));
        }
        // Min/Max lower to an intrinsic call, not a plain binary instruction.
        if matches!(op, BinOp::Min | BinOp::Max) {
            // The intrinsic is overloaded on the operand type, so its name carries that type's width.
            let overload = intrinsic_overload(&tya)?;
            let stem = match (op, is_float) {
                (BinOp::Min, true) => "minnum",
                (BinOp::Max, true) => "maxnum",
                (BinOp::Min, false) if signed => "smin",
                (BinOp::Min, false) => "umin",
                (BinOp::Max, false) if signed => "smax",
                (BinOp::Max, false) => "umax",
                _ => unreachable!(),
            };
            let intrin = format!("llvm.{stem}.{overload}");
            self.declares
                .insert(format!("declare {tya} @{intrin}({tya}, {tya})"));
            let t = self.fresh();
            let _ = writeln!(
                w,
                "  {t} = tail call {tya} @{intrin}({tya} {va}, {tya} {vb})"
            );
            return Ok((t, tya));
        }
        // NVPTX has no native integer remainder; llc software-emulates i64 `urem`/`srem` and miscompiles it for large
        // dividends, returning wrong values. That corrupted index math (unraveling a linear thread id into tensor
        // coords via `i % shape`) at large shapes (prefill garbled at n=864, fine at n<=421; a power-of-2 modulus was
        // safe because llc lowers it to AND). `udiv`/`sdiv` are correct, so lower integer remainder as
        // `a - (a/b)*b`.
        if matches!(op, BinOp::Rem) && !is_float && self.target == CodegenTarget::Nvptx {
            let divi = if signed { "sdiv" } else { "udiv" };
            let q = self.fresh();
            let _ = writeln!(w, "  {q} = {divi} {tya} {va}, {vb}");
            let m = self.fresh();
            let _ = writeln!(w, "  {m} = mul {tya} {q}, {vb}");
            let t = self.fresh();
            let _ = writeln!(w, "  {t} = sub {tya} {va}, {m}");
            return Ok((t, tya));
        }
        let t = self.fresh();
        let (inst, result_ty) = binop_inst(op, is_float, signed);
        // comparison instructions take the operand type but yield i1.
        let _ = writeln!(w, "  {t} = {inst} {tya} {va}, {vb}", tya = tya);
        let res_llty = match result_ty {
            ResultTy::Bool => "i1".to_string(),
            ResultTy::Same => tya,
        };
        Ok((t, res_llty))
    }

    /// Emit a marked no-contraction float `Add`/`Sub`/`Mul` (card 628): `op` and the operand
    /// type are already float/Add-Sub-Mul by construction (`Body::verify`'s `BinaryOpNoContract` arm), so
    /// this only needs the per-target lowering, not a redundant re-check.
    ///
    /// - `SpirvVulkan`: the ordinary plain instruction (`fadd`/`fsub`/`fmul`), whose result then goes
    ///   through a call to the identity stub [`NO_CONTRACT_MARKER`]. llc's SPIR-V backend does not translate
    ///   any LLVM-level fast-math flag, metadata or intrinsic into a `NoContraction` decoration (checked
    ///   directly: a `contract`-flagged and a plain `fmul`/`fsub` compile to byte-identical SPIR-V, neither
    ///   decorated; `!spirv.Decorations` on an instruction is ignored, and value names are dropped), and it
    ///   lays blocks out in an order of its own, so an instruction's position in the compiled stream does
    ///   not identify it. The stub call survives as an `OpFunctionCall` whose argument is exactly the
    ///   marked instruction, and `spirv_postprocess::fix_no_contraction` decorates that argument and
    ///   rewrites the call into an `OpCopyObject`, so the marker names its instruction whatever else
    ///   (an epilogue, an unrolled loop) surrounds it.
    /// - `Nvptx`/`AmdGcn`: an `llvm.experimental.constrained.{fadd,fsub,fmul}.f32` call, which needs the
    ///   `strictfp` function attribute (`strictfp_needed`, consumed by `emit_signature`/`emit_footer`).
    ///   LLVM's DAG combiner never forms an FMA from a constrained node, independent of the backend's own
    ///   contraction default - checked directly: a plain, unflagged `fmul`+`fsub` pair stays two
    ///   instructions on both backends' default (`-mcpu=sm_80`/`gfx1151`) already, but a `contract`-flagged
    ///   pair fuses into `fma.rn.f32` (NVPTX) / `s_fmac_f32` (AMDGCN); the constrained form stays unfused
    ///   the same way the plain form does today, immune to a future default change since it does not rely
    ///   on flag absence. The compiled AMDGCN HSACO is the device's final ISA (ahead-of-time, no further
    ///   JIT), so this is a complete fix there; NVPTX's compiled `.ptx` is JIT-recompiled by the CUDA
    ///   driver's `ptxas` at kernel launch (outside poot-codegen's own toolchain and this box's hardware -
    ///   SC-001 runs on the PTX pod), so this is poot-codegen's best available per-instruction
    ///   signal there; its `.ptx` text is confirmed unfused today, matching the plain path.
    /// - `AieCore`: not in this card's scope (Owns: SpirvVulkan/AmdGcn/Nvptx only) - a named `Unsupported`
    ///   rather than a silently-wrong lowering, matching this crate's other per-target rejections.
    pub(super) fn emit_binop_no_contract(
        &mut self,
        op: BinOp,
        a: &Operand,
        b: &Operand,
        w: &mut String,
    ) -> Result<(String, String), EmitError> {
        if self.target == CodegenTarget::AieCore {
            return Err(AieCoreGap::NoContractBinaryOp.into());
        }
        let (va, tya) = self.operand(a, w)?;
        let (vb, _tyb) = self.operand(b, w)?;
        let (inst, _) = binop_inst(op, true, false);
        let t = self.fresh();
        if self.target == CodegenTarget::SpirvVulkan {
            let marker = format!("{NO_CONTRACT_MARKER}.{tya}");
            self.declares
                .insert(format!("declare {tya} @{marker}({tya})"));
            let unmarked = t;
            let _ = writeln!(w, "  {unmarked} = {inst} {tya} {va}, {vb}");
            let t = self.fresh();
            let _ = writeln!(w, "  {t} = call {tya} @{marker}({tya} {unmarked})");
            return Ok((t, tya));
        } else {
            let overload = intrinsic_overload(&tya)?;
            let intrin = format!("llvm.experimental.constrained.{inst}.{overload}");
            self.declares.insert(format!(
                "declare {tya} @{intrin}({tya}, {tya}, metadata, metadata)"
            ));
            self.strictfp_needed = true;
            let _ = writeln!(
                w,
                "  {t} = call {tya} @{intrin}({tya} {va}, {tya} {vb}, metadata !\"round.tonearest\", \
                 metadata !\"fpexcept.ignore\") #{NO_CONTRACT_STRICTFP_ATTR}"
            );
        }
        Ok((t, tya))
    }

    /// Emit a fused multiply-add `a * b + c` ([`Rvalue::MulAdd`]): `llvm.fma.<overload>`, one rounding, on every GPU
    /// target (`v_fma_f32`/`v_fmac_f32` on AMDGCN, `fma.rn.f32` on NVPTX, `OpExtInst Fma` on SPIR-V).
    fn emit_mul_add(
        &mut self,
        a: &Operand,
        b: &Operand,
        c: &Operand,
        w: &mut String,
    ) -> Result<(String, String), EmitError> {
        if self.target == CodegenTarget::AieCore {
            return Err(AieCoreGap::MulAdd.into());
        }
        let (va, ty) = self.operand(a, w)?;
        let (vb, _) = self.operand(b, w)?;
        let (vc, _) = self.operand(c, w)?;
        let overload = intrinsic_overload(&ty)?;
        let intrin = format!("llvm.fma.{overload}");
        self.declares
            .insert(format!("declare {ty} @{intrin}({ty}, {ty}, {ty})"));
        let t = self.fresh();
        let _ = writeln!(
            w,
            "  {t} = call {ty} @{intrin}({ty} {va}, {ty} {vb}, {ty} {vc})"
        );
        Ok((t, ty))
    }

    /// Emit a 4-way signed 8-bit dot-accumulate (`Rvalue::Dot4I8Signed`):
    /// - NVPTX (`sm_61+`): `@llvm.nvvm.idp4a.s.s(i32 %a, i32 %b, i32 %acc)` (`dp4a.s32.s32`)
    /// - AMDGCN GFX11+/GFX12+: `@llvm.amdgcn.sudot4(i1 true, i32 %a, i1 true, i32 %b, i32 %acc, i1 false)`
    ///   (`v_dot4_i32_iu8`)
    /// - AMDGCN pre-GFX11 `dot1-insts` (`gfx906`/`gfx908`/`gfx90a`/`gfx94*`/`gfx103*`):
    ///   `@llvm.amdgcn.sdot4(i32 %a, i32 %b, i32 %acc, i1 false)` (`v_dot4_i32_i8`)
    /// - SPIR-V Vulkan (`SPV_KHR_integer_dot_product`): `@llvm.spv.dot4add.i8packed(i32 %acc, i32 %a, i32 %b)`
    ///   (note: operand 0 is `%acc`, following LLVM 22 / DXIL convention).
    fn emit_dot4_i8_signed(
        &mut self,
        a: &Operand,
        b: &Operand,
        acc: &Operand,
        w: &mut String,
    ) -> Result<(String, String), EmitError> {
        let (va, _) = self.operand(a, w)?;
        let (vb, _) = self.operand(b, w)?;
        let (vacc, _) = self.operand(acc, w)?;
        let t = self.fresh();
        match self.target {
            CodegenTarget::Nvptx => {
                self.declares
                    .insert("declare i32 @llvm.nvvm.idp4a.s.s(i32, i32, i32)".into());
                let _ = writeln!(
                    w,
                    "  {t} = call i32 @llvm.nvvm.idp4a.s.s(i32 {va}, i32 {vb}, i32 {vacc})"
                );
            }
            CodegenTarget::AmdGcn(arch) => {
                if !arch.supports_integer_dot_product() {
                    return Err(EmitRefusal::IntegerDotUnsupported {
                        target: self.target,
                    }
                    .into());
                }
                let mcpu = arch.mcpu();
                if mcpu.starts_with("gfx11") || mcpu.starts_with("gfx12") {
                    self.declares.insert(
                        "declare i32 @llvm.amdgcn.sudot4(i1 immarg, i32, i1 immarg, i32, i32, i1 immarg)"
                            .into(),
                    );
                    let _ = writeln!(
                        w,
                        "  {t} = call i32 @llvm.amdgcn.sudot4(i1 true, i32 {va}, i1 true, i32 {vb}, i32 {vacc}, i1 false)"
                    );
                } else {
                    self.declares
                        .insert("declare i32 @llvm.amdgcn.sdot4(i32, i32, i32, i1 immarg)".into());
                    let _ = writeln!(
                        w,
                        "  {t} = call i32 @llvm.amdgcn.sdot4(i32 {va}, i32 {vb}, i32 {vacc}, i1 false)"
                    );
                }
            }
            CodegenTarget::SpirvVulkan => {
                // LLVM 22 `@llvm.spv.dot4add.i8packed(i32 %acc, i32 %a, i32 %b)` takes `%acc` first.
                self.declares
                    .insert("declare i32 @llvm.spv.dot4add.i8packed(i32, i32, i32)".into());
                let _ = writeln!(
                    w,
                    "  {t} = call i32 @llvm.spv.dot4add.i8packed(i32 {vacc}, i32 {va}, i32 {vb})"
                );
            }
            CodegenTarget::AieCore => {
                return Err(EmitRefusal::IntegerDotUnsupported {
                    target: self.target,
                }
                .into());
            }
        }
        Ok((t, "i32".into()))
    }
}

#[cfg(test)]
mod overload_tests {
    use super::*;
    use crate::emit_llvm_ir;
    use poot_kernel_ir::{
        BasicBlock, BlockId, Body, IndexAxis, Local, LocalDecl, MathOp, Place, ProjectionElem,
        Statement, Terminator,
    };
    use poot_target::AmdArch;

    fn slice_ty(elem: Ty, mutable: bool) -> Ty {
        Ty::Ref {
            mutable,
            pointee: Box::new(Ty::Slice(Box::new(elem))),
        }
    }

    fn elem_place(param: u32, idx: u32) -> Place {
        Place {
            local: Local { index: param },
            projection: vec![
                ProjectionElem::Deref,
                ProjectionElem::Index(Local { index: idx }),
            ],
        }
    }

    fn math_unary_body(ty: Ty, op: MathOp) -> Body {
        let locals = vec![
            LocalDecl {
                ty: Ty::Unit,
                mutable: false,
            },
            LocalDecl {
                ty: slice_ty(ty.clone(), false),
                mutable: false,
            }, // 1: a
            LocalDecl {
                ty: slice_ty(ty.clone(), true),
                mutable: true,
            }, // 2: out
            LocalDecl {
                ty: Ty::Usize,
                mutable: false,
            }, // 3: i
            LocalDecl { ty, mutable: false }, // 4: y
        ];
        let bb0 = BasicBlock {
            statements: vec![],
            terminator: Terminator::ThreadIndexCall {
                destination: Place::local(Local { index: 3 }),
                dim: IndexAxis::X,
                target: BlockId { index: 1 },
            },
        };
        let bb1 = BasicBlock {
            statements: vec![
                Statement::Assign(
                    Place::local(Local { index: 4 }),
                    Rvalue::MathUnary(op, Operand::Copy(elem_place(1, 3))),
                ),
                Statement::Assign(
                    elem_place(2, 3),
                    Rvalue::Use(Operand::Copy(Place::local(Local { index: 4 }))),
                ),
            ],
            terminator: Terminator::Return,
        };
        Body::new("math_unary", 2, locals, vec![bb0, bb1])
    }

    fn no_contract_body(ty: Ty, op: BinOp) -> Body {
        let locals = vec![
            LocalDecl {
                ty: Ty::Unit,
                mutable: false,
            },
            LocalDecl {
                ty: slice_ty(ty.clone(), false),
                mutable: false,
            }, // 1: a
            LocalDecl {
                ty: slice_ty(ty.clone(), false),
                mutable: false,
            }, // 2: b
            LocalDecl {
                ty: slice_ty(ty.clone(), true),
                mutable: true,
            }, // 3: out
            LocalDecl {
                ty: Ty::Usize,
                mutable: false,
            }, // 4: i
            LocalDecl { ty, mutable: false }, // 5: y
        ];
        let bb0 = BasicBlock {
            statements: vec![],
            terminator: Terminator::ThreadIndexCall {
                destination: Place::local(Local { index: 4 }),
                dim: IndexAxis::X,
                target: BlockId { index: 1 },
            },
        };
        let bb1 = BasicBlock {
            statements: vec![
                Statement::Assign(
                    Place::local(Local { index: 5 }),
                    Rvalue::BinaryOpNoContract(
                        op,
                        Operand::Copy(elem_place(1, 4)),
                        Operand::Copy(elem_place(2, 4)),
                    ),
                ),
                Statement::Assign(
                    elem_place(3, 4),
                    Rvalue::Use(Operand::Copy(Place::local(Local { index: 5 }))),
                ),
            ],
            terminator: Terminator::Return,
        };
        Body::new("no_contract", 3, locals, vec![bb0, bb1])
    }

    /// POOT-1749 (P2-18): `emit_mathunary` derives the intrinsic suffix via `intrinsic_overload`
    /// instead of hard-coding `.f32`, so `Ty::F64` and `Ty::F16` emit matching LLVM intrinsic
    /// declarations and calls (and f32-only sequences reject non-f32 cleanly).
    ///
    /// Mutation: hard-code `.f32` in `emit_mathunary`; non-f32 math ops emit `.f32` and this row
    /// goes red.
    #[test]
    fn emit_mathunary_uses_intrinsic_overload_for_non_f32_types() {
        let amd = CodegenTarget::AmdGcn(AmdArch::gfx1151());
        for (ty, llty, suffix) in [(Ty::F64, "double", "f64"), (Ty::F16, "half", "f16")] {
            for (op, stem) in [
                (MathOp::Sqrt, "sqrt"),
                (MathOp::Abs, "fabs"),
                (MathOp::Floor, "floor"),
                (MathOp::Ceil, "ceil"),
                (MathOp::Trunc, "trunc"),
                (MathOp::Round, "round"),
            ] {
                let body = math_unary_body(ty.clone(), op);
                for target in [CodegenTarget::Nvptx, amd, CodegenTarget::SpirvVulkan] {
                    let ir = emit_llvm_ir(&body, target)
                        .unwrap_or_else(|e| panic!("{target:?} {ty:?} {op:?}: {e}"));
                    let expected_call = format!("tail call {llty} @llvm.{stem}.{suffix}({llty}");
                    let expected_decl = format!("declare {llty} @llvm.{stem}.{suffix}({llty})");
                    assert!(
                        ir.contains(&expected_call) && ir.contains(&expected_decl),
                        "{target:?} {ty:?} {op:?}:\n{ir}"
                    );
                    assert!(
                        !ir.contains(&format!("@llvm.{stem}.f32")),
                        "{target:?} {ty:?} {op:?} emitted stale .f32:\n{ir}"
                    );
                }
            }
            for (op, stem) in [(MathOp::Exp, "exp"), (MathOp::Log, "log")] {
                let body = math_unary_body(ty.clone(), op);
                for target in [amd, CodegenTarget::SpirvVulkan] {
                    let ir = emit_llvm_ir(&body, target)
                        .unwrap_or_else(|e| panic!("{target:?} {ty:?} {op:?}: {e}"));
                    assert!(
                        ir.contains(&format!("@llvm.{stem}.{suffix}({llty}")),
                        "{target:?} {ty:?} {op:?}:\n{ir}"
                    );
                    assert!(!ir.contains(&format!("@llvm.{stem}.f32")), "{ir}");
                }
                for target in [CodegenTarget::Nvptx, CodegenTarget::AieCore] {
                    // Use an index-0 body for AieCore (which rejects ThreadIndexCall before reaching math ops).
                    let test_body = if target == CodegenTarget::AieCore {
                        let mut b = body.clone();
                        b.blocks[0] = BasicBlock {
                            statements: vec![Statement::Assign(
                                Place::local(Local { index: 3 }),
                                Rvalue::Use(Operand::Const(poot_kernel_ir::Constant::Usize(0))),
                            )],
                            terminator: Terminator::Goto {
                                target: BlockId { index: 1 },
                            },
                        };
                        b
                    } else {
                        body.clone()
                    };
                    let err = emit_llvm_ir(&test_body, target).unwrap_err();
                    assert!(
                        matches!(
                            err,
                            EmitError::Unsupported(EmitRefusal::IntrinsicOverload { .. })
                        ),
                        "{target:?} {ty:?} {op:?} should refuse cleanly, got {err:?}"
                    );
                }
            }
        }
    }

    /// POOT-1749 (P2-18): `emit_binop_no_contract` derives the constrained intrinsic suffix via
    /// `intrinsic_overload` instead of hard-coding `.f32`.
    ///
    /// Mutation: hard-code `.f32` in `emit_binop_no_contract`; `F64`/`F16` emit `.f32` and this
    /// row goes red.
    #[test]
    fn emit_binop_no_contract_uses_intrinsic_overload_for_non_f32_types() {
        let amd = CodegenTarget::AmdGcn(AmdArch::gfx1151());
        for (ty, llty, suffix) in [(Ty::F64, "double", "f64"), (Ty::F16, "half", "f16")] {
            for (op, inst) in [
                (BinOp::Add, "fadd"),
                (BinOp::Sub, "fsub"),
                (BinOp::Mul, "fmul"),
            ] {
                let body = no_contract_body(ty.clone(), op);
                for target in [CodegenTarget::Nvptx, amd] {
                    let ir = emit_llvm_ir(&body, target)
                        .unwrap_or_else(|e| panic!("{target:?} {ty:?} {op:?}: {e}"));
                    let expected = format!("@llvm.experimental.constrained.{inst}.{suffix}({llty}");
                    assert!(ir.contains(&expected), "{target:?} {ty:?} {op:?}:\n{ir}");
                    assert!(
                        !ir.contains(&format!("@llvm.experimental.constrained.{inst}.f32")),
                        "{target:?} {ty:?} {op:?} emitted stale .f32:\n{ir}"
                    );
                }
            }
        }
    }

    /// POOT-1749 (P2-18): `emit_mul_add` derives the `llvm.fma` intrinsic suffix via
    /// `intrinsic_overload` instead of hard-coding `.f32`.
    ///
    /// Mutation: hard-code `@llvm.fma.f32` in `emit_mul_add`; `F64`/`F16` emit `.f32` and this row
    /// goes red.
    #[test]
    fn emit_mul_add_uses_intrinsic_overload_for_non_f32_types() {
        let amd = CodegenTarget::AmdGcn(AmdArch::gfx1151());
        for (ty, llty, suffix) in [(Ty::F64, "double", "f64"), (Ty::F16, "half", "f16")] {
            let locals = vec![
                LocalDecl {
                    ty: Ty::Unit,
                    mutable: false,
                },
                LocalDecl {
                    ty: ty.clone(),
                    mutable: false,
                }, // 1: a
                LocalDecl {
                    ty: ty.clone(),
                    mutable: false,
                }, // 2: b
                LocalDecl {
                    ty: ty.clone(),
                    mutable: false,
                }, // 3: c
            ];
            let body = Body::new("mul_add_overload", 0, locals, vec![]);
            for target in [CodegenTarget::Nvptx, amd, CodegenTarget::SpirvVulkan] {
                let mut emitter = Emitter::new(&body, target, None);
                let mut w = String::new();
                let (_, res_ty) = emitter
                    .emit_mul_add(
                        &Operand::Copy(Place::local(Local { index: 1 })),
                        &Operand::Copy(Place::local(Local { index: 2 })),
                        &Operand::Copy(Place::local(Local { index: 3 })),
                        &mut w,
                    )
                    .unwrap_or_else(|e| panic!("{target:?} {ty:?}: {e}"));
                assert_eq!(res_ty, llty);
                let expected_call = format!("call {llty} @llvm.fma.{suffix}({llty}");
                let expected_decl =
                    format!("declare {llty} @llvm.fma.{suffix}({llty}, {llty}, {llty})");
                assert!(w.contains(&expected_call), "{target:?} {ty:?}:\n{w}");
                assert!(
                    emitter.declares.contains(&expected_decl),
                    "{target:?} {ty:?}: {:?}",
                    emitter.declares
                );
                assert!(!w.contains("@llvm.fma.f32"), "{target:?} {ty:?}:\n{w}");
            }
        }
    }
}
