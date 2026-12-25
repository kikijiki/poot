use std::fmt::Write as _;

use poot_kernel_ir::{
    FragmentMajor, FragmentRole, FragmentTy, Operand, Ty, WmmaDtype, WmmaMat, WmmaShape,
    accumulator_map,
};
use poot_target::AmdTensorCore;

use super::{
    AieCoreGap, CodegenTarget, EmitError, EmitRefusal, Emitter, Local, Place, PlaceAccess,
    ProjectionElem, aie_fragments::aie_fragment_llty,
};

/// The fragment locals of one `dst = a * b + accumulator` matrix multiply.
#[derive(Clone, Copy)]
pub(super) struct MmaOperands {
    pub(super) a: Local,
    pub(super) b: Local,
    pub(super) accumulator: Local,
    pub(super) dst: Local,
}

impl<'a> Emitter<'a> {
    // ---- WMMA tensor-core intrinsics (spec 025, NVPTX + AMDGPU) ------------------------------------
    // m16n16k16, row-major, f32 accumulate. Fragments are register-group aggregates/vectors, alloca'd like
    // any other local at the physical type `fragment_llty` picks (see `emit_entry`); the load/store
    // intrinsics handle the fragment<->lane layout via (ptr, stride). See the llc-22 feasibility probe in
    // specs/025. Card 110 adds AMDGPU WMMA via `llvm.amdgcn.wmma.*` intrinsics; card 530 makes F16 the
    // dtype every GPU target shares (NVPTX/AMDGCN also keep Bf16 for the production tiled dequant/matmul
    // path; SPIR-V/RADV has no BF16 coopmat). The AIE core's m4n8k8 lowering is in `aie_fragments`.

    /// The support matrix of the matrix-fragment ops: which (target, operand dtype, tile shape) lower (cards
    /// 154, 530). Each target lowers the one tile of its matrix unit, since a lowering hard-codes it
    /// (register counts, intrinsic names, per-lane offset arithmetic): m16n16k16 on the GPU targets, where
    /// `F16` lowers everywhere and `Bf16` on NVPTX and AMDGCN only (RADV has no
    /// `VK_KHR_shader_bfloat16`), and the one-core m4n8k8 in `Bf16` on the AIE core. Every other combination
    /// is a typed refusal before any tool runs, never another unit's fragment layout or intrinsic.
    pub(super) fn wmma_check_target(
        &self,
        dtype: poot_kernel_ir::WmmaDtype,
        shape: WmmaShape,
    ) -> Result<(), EmitError> {
        use poot_kernel_ir::WmmaDtype;
        let unit = match self.target {
            CodegenTarget::Nvptx | CodegenTarget::AmdGcn(_) | CodegenTarget::SpirvVulkan => {
                WmmaShape::M16N16K16
            }
            CodegenTarget::AieCore => WmmaShape::M4N8K8,
        };
        if shape != unit {
            return Err(EmitRefusal::WmmaShape {
                shape,
                target: self.target,
            }
            .into());
        }
        match (self.target, dtype) {
            (
                CodegenTarget::Nvptx | CodegenTarget::AmdGcn(_) | CodegenTarget::SpirvVulkan,
                WmmaDtype::F16,
            ) => Ok(()),
            (
                CodegenTarget::Nvptx | CodegenTarget::AmdGcn(_) | CodegenTarget::AieCore,
                WmmaDtype::Bf16,
            ) => Ok(()),
            (CodegenTarget::Nvptx, WmmaDtype::S8) => Ok(()),
            (CodegenTarget::AmdGcn(arch), WmmaDtype::S8) => {
                if arch.matrix_units().int8_m16n16k16().is_some() {
                    Ok(())
                } else {
                    Err(EmitRefusal::IntMatrixUnsupported {
                        target: self.target,
                    }
                    .into())
                }
            }
            (CodegenTarget::SpirvVulkan | CodegenTarget::AieCore, WmmaDtype::S8) => {
                Err(EmitRefusal::IntMatrixUnsupported {
                    target: self.target,
                }
                .into())
            }
            (CodegenTarget::SpirvVulkan, WmmaDtype::Bf16) => {
                Err(EmitRefusal::Bf16FragmentOnSpirv.into())
            }
            (CodegenTarget::AieCore, WmmaDtype::F16) => Err(AieCoreGap::F16Fragments.into()),
        }
    }

    /// Cross-check a `WmmaLoad`/`WmmaLoadLds` statement's `dtype` against the fragment source's actual
    /// element type (card 530). AMDGCN's load derives its per-lane element type from the
    /// tile place and ignores `dtype`; NVPTX's load derives the intrinsic (and so the bit width it reads)
    /// from `dtype` and never looks at the tile. Before this card, that combination was unreachable
    /// (NVPTX/AMDGCN only ever saw `Bf16`); `wmma_check_target` now legalises `F16` on those targets too,
    /// so a future generator could produce `WmmaLoad { dtype: F16 }` over a bf16 slice (or the reverse) and
    /// silently reinterpret bits with no error. Comparing `dtype` against the element `Ty` this codegen
    /// already resolves for the tile turns that into a typed refusal.
    pub(super) fn check_wmma_dtype_matches(
        &self,
        elem_ty: &poot_kernel_ir::Ty,
        dtype: poot_kernel_ir::WmmaDtype,
    ) -> Result<(), EmitError> {
        use poot_kernel_ir::{Ty, WmmaDtype};
        let expected = match dtype {
            WmmaDtype::Bf16 => Ty::BF16,
            WmmaDtype::F16 => Ty::F16,
            WmmaDtype::S8 => Ty::U32,
        };
        if *elem_ty == expected {
            Ok(())
        } else {
            Err(EmitRefusal::FragmentElement {
                dtype,
                element: elem_ty.clone(),
                expected,
            }
            .into())
        }
    }

    /// [`Self::check_wmma_dtype_matches`] for a global tile place (`WmmaLoad`'s `tile`).
    pub(super) fn check_wmma_load_dtype(
        &self,
        tile: &Place,
        dtype: poot_kernel_ir::WmmaDtype,
    ) -> Result<(), EmitError> {
        let elem_ty = self.place_ty(tile)?;
        self.check_wmma_dtype_matches(&elem_ty, dtype)
    }

    /// [`Self::check_wmma_dtype_matches`] for a workgroup-local (LDS) array (`WmmaLoadLds`'s `array`): an
    /// A/B operand tile holds `dtype` (or packed pairs of `dtype` in a `Ty::U32` word pool when `stride` is
    /// even), and an accumulator tile holds `Ty::F32` (or `Ty::U32` word storage).
    pub(super) fn check_wmma_load_lds_dtype(
        &self,
        array: u8,
        role: FragmentRole,
        dtype: poot_kernel_ir::WmmaDtype,
        stride: u32,
    ) -> Result<(), EmitError> {
        let elem_ty = self.body.workgroup_locals[array as usize].elem_ty.clone();
        match role {
            FragmentRole::Matrix(_) if dtype == WmmaDtype::S8 => {
                self.check_wmma_dtype_matches(&elem_ty, dtype)
            }
            FragmentRole::Matrix(_) if elem_ty == Ty::U32 && stride.is_multiple_of(2) => Ok(()),
            FragmentRole::Matrix(_) => self.check_wmma_dtype_matches(&elem_ty, dtype),
            FragmentRole::Accumulator => self.check_wmma_lds_accumulator_array(array, dtype),
        }
    }

    /// An accumulator tile staged in LDS is f32 (or i32 for `WmmaDtype::S8`), or raw 32-bit words
    /// (`Ty::U32`) in an aliased scratch pool: any other element type would convert silently or
    /// reinterpret bits.
    pub(super) fn check_wmma_lds_accumulator_array(
        &self,
        array: u8,
        dtype: WmmaDtype,
    ) -> Result<(), EmitError> {
        let elem_ty = &self.body.workgroup_locals[array as usize].elem_ty;
        let ok = match dtype {
            WmmaDtype::S8 => matches!(*elem_ty, Ty::I32 | Ty::U32),
            WmmaDtype::F16 | WmmaDtype::Bf16 => matches!(*elem_ty, Ty::F32 | Ty::U32),
        };
        if ok {
            Ok(())
        } else {
            Err(EmitRefusal::AccumulatorArray {
                array,
                element: elem_ty.clone(),
            }
            .into())
        }
    }

    /// The AMD arch descriptor when the target is AMDGPU, else `None`; WMMA emit uses it to gate the tensor-core
    /// intrinsic on the detected capability family (spec 120).
    pub(super) fn amd_arch(&self) -> Option<crate::AmdArch> {
        match self.target {
            CodegenTarget::AmdGcn(arch) => Some(arch),
            _ => None,
        }
    }

    /// Guard the AMDGPU WMMA path on the arch's matrix units. Only the RDNA3/3.5 (gfx11xx) WMMA 16x16x16
    /// layout is emitted; RDNA4 (128b) and CDNA (MFMA) report no unit, so they get a typed "unsupported target"
    /// error instead of the wrong intrinsic or a backend "cannot select" crash (FR-003).
    pub(super) fn require_amd_wmma(&self) -> Result<(), EmitError> {
        if let Some(arch) = self.amd_arch()
            && arch.matrix_units().is_empty()
        {
            return Err(EmitRefusal::AmdMatrixUnit { arch }.into());
        }
        Ok(())
    }

    // ---- fragment storage (cards 530/663) -----------------------------------------------------------
    // A fragment `Local` is an ordinary alloca'd local on every target: `emit_entry` allocas it at the
    // physical type its declared `Ty::Fragment` names (below) instead of a scalar size, and every op
    // reads/writes it through the normal `load_place`/`store_place` path. Being a plain variable is what lets a
    // fragment, the accumulator above all, carry across a loop back-edge on every target with no phi
    // machinery.

    /// The alloca'd LLVM type of a fragment local. The accumulator/D fragment is always f32; an A/B operand
    /// fragment carries `dtype`.
    ///
    /// - AMDGCN packs every dtype into the same `<8 x i32>` raw-bits vector (16 lanes of a 2-byte element,
    ///   bitcast to the dtype-typed vector only at the point of use - see `emit_wmma_load_amdgcn`); the
    ///   accumulator is `<8 x float>`.
    /// - NVPTX's paired `mma.sync.aligned.m16n8k16` packs an A or B 16x16 operand across 32 lanes into
    ///   `<4 x i32>` (two 16-bit elements per register, for both f16 and bf16) and the f32 accumulator into
    ///   `<8 x float>` (left 16x8 half in lanes 0..4, right 16x8 half in lanes 4..8).
    /// - SPIR-V's is the opaque `OpTypeCooperativeMatrixKHR` of the fragment's `Use`, held in a `Function`
    ///   variable.
    /// - The AIE core holds the whole tile: `<m*k x bfloat>` for `A`, `<k*n x bfloat>` for `B` and
    ///   `<m*n x float>` for the accumulator, each row-major.
    pub(super) fn fragment_llty(&self, fragment: FragmentTy) -> Result<String, EmitError> {
        self.wmma_check_target(fragment.dtype, fragment.shape)?;
        let is_acc = fragment.role == FragmentRole::Accumulator;
        if fragment.dtype == WmmaDtype::S8 {
            return match self.target {
                CodegenTarget::AmdGcn(_) => Ok(if is_acc {
                    "<8 x i32>".into()
                } else {
                    "<4 x i32>".into()
                }),
                CodegenTarget::Nvptx => Ok(if is_acc {
                    "<8 x i32>".into()
                } else {
                    "<2 x i32>".into()
                }),
                CodegenTarget::SpirvVulkan | CodegenTarget::AieCore => {
                    Err(EmitRefusal::IntMatrixUnsupported {
                        target: self.target,
                    }
                    .into())
                }
            };
        }
        match self.target {
            CodegenTarget::AmdGcn(arch) => Ok(match arch.tensor_core {
                AmdTensorCore::CdnaMfma => {
                    if is_acc {
                        "<4 x float>".into()
                    } else {
                        "<2 x i32>".into()
                    }
                }
                AmdTensorCore::Rdna3Wmma | AmdTensorCore::None => {
                    if is_acc {
                        "<8 x float>".into()
                    } else {
                        "<8 x i32>".into()
                    }
                }
            }),
            CodegenTarget::Nvptx => Ok(if is_acc {
                "<8 x float>".into()
            } else {
                "<4 x i32>".into()
            }),
            CodegenTarget::SpirvVulkan => Ok(match fragment.role {
                FragmentRole::Matrix(WmmaMat::A) => self.coopmat_ty("half", 0),
                FragmentRole::Matrix(WmmaMat::B) => self.coopmat_ty("half", 1),
                FragmentRole::Accumulator => self.coopmat_ty("float", 2),
            }),
            CodegenTarget::AieCore => Ok(aie_fragment_llty(fragment)),
        }
    }

    // ---- SPIR-V cooperative-matrix (card 154) --------------------------------------------------
    // RADV config 13: F16xF16->F32, 16x16x16, Subgroup scope. A coopmat value is one opaque
    // `OpTypeCooperativeMatrixKHR` with no addressable components; a fragment local holds it in a `Function`
    // variable (see `fragment_llty`), so a K-loop carries the accumulator through that variable.
    // `spirv_postprocess::fix_coopmat_calls` rewrites the Import-linkage stub calls that LLVM's Vulkan-mode
    // SPIR-V backend emits for these `__spirv_*` builtins into the real
    // `OpCooperativeMatrix{Load,Store,MulAdd}KHR`/`OpCompositeConstruct` instructions (in `compile()`'s
    // post-process pipeline). The mangled name does not matter under Vulkan mode (llc recognizes none of these
    // builtins there, mangled correctly or not, and always emits a generic Import-linked declaration), so the
    // `_N` suffixes below only need to be distinct per call site with a different result type.

    /// The LLVM type text for a `16x16x16` Subgroup-scope coopmat value of component type
    /// `component_llty` (`"half"` for A/B, `"float"` for the accumulator) and `Use` (0=MatrixA,
    /// 1=MatrixB, 2=MatrixAccumulator).
    pub(super) fn coopmat_ty(&self, component_llty: &str, use_: u32) -> String {
        format!("target(\"spirv.CooperativeMatrixKHR\", {component_llty}, 3, 16, 16, {use_})")
    }

    /// A `[0 x i8]` (byte-array) `spirv.VulkanBuffer` type + its `llvm.spv.resource.*` mangle suffix, following
    /// `spirv_buf`'s naming for `half`/`float`/`i32` (`tspirv.VulkanBuffer_a0<elem>_12_<writable>t`) with `i8` as
    /// the element.
    pub(super) fn coopmat_byte_buf(&self, writable: bool) -> (String, String) {
        let wbit = if writable { 1 } else { 0 };
        (
            format!("target(\"spirv.VulkanBuffer\", [0 x i8], 12, {wbit})"),
            format!("tspirv.VulkanBuffer_a0i8_12_{wbit}t"),
        )
    }

    /// A byte-addressed `StorageBuffer` pointer to `(*tile.local)[idx] * elem_bytes` for a coopmat Load/Store's
    /// Pointer operand.
    ///
    /// This does not reuse `element_ptr`, which returns a `half`/`float`-typed pointer via the param's normal
    /// resource binding. Under Vulkan/Shader mode these coopmat builtins are unrecognized external declarations
    /// (see the section comment), and an opaque `ptr` parameter of such a declaration defaults to a `uchar` (byte)
    /// pointee regardless of the argument's type or the mangled name (an Itanium-mangled name encoding `half
    /// addrspace(11)*` made no difference). A `half`/`float`-typed pointer forces an `OpBitcast`, which `spirv-val`
    /// rejects for `OpCooperativeMatrix{Load,Store}KHR`'s Pointer operand ("is not a logical pointer": Vulkan's
    /// Logical addressing requires the pointer to trace back through only `OpVariable`/`OpAccessChain`). So bind a
    /// separate `[0 x i8]` view of the same descriptor slot as the param's typed resource handle (a legal aliased
    /// binding that validates alongside the one `emit_entry` creates for every param) and GEP into that at the byte
    /// offset; its `uchar` pointee matches the callee's default, so no bitcast is inserted.
    pub(super) fn coopmat_byte_ptr(
        &mut self,
        tile: &Place,
        elem_bytes: u32,
        w: &mut String,
    ) -> Result<String, EmitError> {
        let idx_local = match tile.projection.as_slice() {
            [ProjectionElem::Deref, ProjectionElem::Index(i)] => *i,
            other => {
                return Err(EmitRefusal::Projection {
                    access: PlaceAccess::CoopmatTile,
                    projection: other.to_vec(),
                }
                .into());
            }
        };
        let (idx_val, _) = self.load_place(&Place::local(idx_local), w)?;
        let byte_idx = self.fresh();
        let _ = writeln!(w, "  {byte_idx} = mul i32 {idx_val}, {elem_bytes}");
        let (bufty, mangle) = self.coopmat_byte_buf(self.param_writable(tile.local));
        let bind = tile.local.index - 1;
        let h = self.fresh();
        let _ = writeln!(
            w,
            "  {h} = tail call {bufty} @llvm.spv.resource.handlefrombinding.{mangle}(i32 0, i32 {bind}, i32 1, i32 0, ptr nonnull @.pn{bind})"
        );
        self.declares.insert(format!(
            "declare {bufty} @llvm.spv.resource.handlefrombinding.{mangle}(i32, i32, i32, i32, ptr)"
        ));
        self.declares.insert(format!(
            "declare ptr addrspace(11) @llvm.spv.resource.getpointer.p11.{mangle}({bufty}, i32)"
        ));
        let p = self.fresh();
        let _ = writeln!(
            w,
            "  {p} = tail call ptr addrspace(11) @llvm.spv.resource.getpointer.p11.{mangle}({bufty} {h}, i32 {byte_idx})"
        );
        Ok(p)
    }

    /// `OpCooperativeMatrixLoadKHR`, RowMajor. `which` selects the component type (`half`) and `Use`
    /// (MatrixA/MatrixB); accumulators are seeded by `WmmaZero`, not loaded, so this loads only A/B. `stride`
    /// is in elements (as in the NVPTX/AMDGCN WMMA convention); because the pointer is byte-addressed (see
    /// `coopmat_byte_ptr`), the element index and the Stride operand are both scaled to bytes (2 bytes/half).
    pub(super) fn emit_wmma_load_coopmat(
        &mut self,
        which: poot_kernel_ir::WmmaMat,
        tile: &Place,
        stride: u32,
        dst: Local,
        w: &mut String,
    ) -> Result<(), EmitError> {
        let use_ = match which {
            poot_kernel_ir::WmmaMat::A => 0,
            poot_kernel_ir::WmmaMat::B => 1,
        };
        let ty = self.coopmat_ty("half", use_);
        const ELEM_BYTES: u32 = 2; // half
        let ptr = self.coopmat_byte_ptr(tile, ELEM_BYTES, w)?;
        let stride_bytes = stride * ELEM_BYTES;
        let mangled = match which {
            poot_kernel_ir::WmmaMat::A => "_Z32__spirv_CooperativeMatrixLoadKHR_1",
            poot_kernel_ir::WmmaMat::B => "_Z32__spirv_CooperativeMatrixLoadKHR_2",
        };
        self.declares.insert(format!(
            "declare dso_local spir_func {ty} @{mangled}(ptr addrspace(11), i32, i64, i32)"
        ));
        let d = self.fresh();
        let _ = writeln!(
            w,
            "  {d} = tail call spir_func {ty} @{mangled}(ptr addrspace(11) {ptr}, i32 0, i64 {stride_bytes}, i32 0)"
        );
        self.store_place(&Place::local(dst), &d, &ty, w)
    }

    /// Seed a zero-valued `float` accumulator fragment via `OpCompositeConstruct` (the coopmat
    /// scalar-broadcast constructor - see `WmmaZero`'s doc).
    pub(super) fn emit_wmma_zero_coopmat(
        &mut self,
        dst: Local,
        w: &mut String,
    ) -> Result<(), EmitError> {
        let ty = self.coopmat_ty("float", 2);
        let mangled = "_Z27__spirv_CompositeConstruct";
        self.declares.insert(format!(
            "declare dso_local spir_func {ty} @{mangled}(float)"
        ));
        let d = self.fresh();
        let _ = writeln!(
            w,
            "  {d} = tail call spir_func {ty} @{mangled}(float 0.000000e+00)"
        );
        self.store_place(&Place::local(dst), &d, &ty, w)
    }

    /// `OpCooperativeMatrixMulAddKHR`: `dst = a * b + c` (fused).
    pub(super) fn emit_wmma_mma_coopmat(
        &mut self,
        operands: MmaOperands,
        w: &mut String,
    ) -> Result<(), EmitError> {
        let MmaOperands {
            a,
            b,
            accumulator: c,
            dst,
        } = operands;
        let (a_reg, a_ty) = self.load_place(&Place::local(a), w)?;
        let (b_reg, b_ty) = self.load_place(&Place::local(b), w)?;
        let (c_reg, c_ty) = self.load_place(&Place::local(c), w)?;
        let d_ty = c_ty.clone(); // the accumulator shape is unchanged by MulAdd
        let mangled = "_Z34__spirv_CooperativeMatrixMulAddKHR";
        self.declares.insert(format!(
            "declare dso_local spir_func {d_ty} @{mangled}({a_ty}, {b_ty}, {c_ty}, i32)"
        ));
        let d = self.fresh();
        let _ = writeln!(
            w,
            "  {d} = tail call spir_func {d_ty} @{mangled}({a_ty} {a_reg}, {b_ty} {b_reg}, {c_ty} {c_reg}, i32 0)"
        );
        self.store_place(&Place::local(dst), &d, &d_ty, w)
    }

    /// `OpCooperativeMatrixStoreKHR`, RowMajor.
    pub(super) fn emit_wmma_store_coopmat(
        &mut self,
        tile: &Place,
        stride: u32,
        src: Local,
        w: &mut String,
    ) -> Result<(), EmitError> {
        let (v_reg, v_ty) = self.load_place(&Place::local(src), w)?;
        const ELEM_BYTES: u32 = 4; // float (the accumulator/D fragment is always F32 - config 13)
        let ptr = self.coopmat_byte_ptr(tile, ELEM_BYTES, w)?;
        let stride_bytes = stride * ELEM_BYTES;
        let mangled = "_Z33__spirv_CooperativeMatrixStoreKHR";
        self.declares.insert(format!(
            "declare dso_local spir_func void @{mangled}(ptr addrspace(11), {v_ty}, i32, i64, i32)"
        ));
        let _ = writeln!(
            w,
            "  tail call spir_func void @{mangled}(ptr addrspace(11) {ptr}, {v_ty} {v_reg}, i32 0, i64 {stride_bytes}, i32 0)"
        );
        Ok(())
    }

    /// The `CooperativeMatrixLayout` operand of a coopmat load/store: `RowMajorKHR` is 0, `ColumnMajorKHR` 1.
    fn coopmat_layout(major: FragmentMajor) -> u32 {
        match major {
            FragmentMajor::Row => 0,
            FragmentMajor::Col => 1,
        }
    }

    /// `OpCooperativeMatrixLoadKHR` from workgroup (LDS) storage: an A/B operand tile of f16, or an f32
    /// accumulator tile, at element `base` of `array`, in tile layout `major`. `stride` is in elements of the
    /// array's element type (the pointer addresses elements, not bytes: the LDS arrays are typed). The
    /// cooperative matrix is logical, so a column-major tile loads into the same fragment a row-major one
    /// would.
    #[expect(
        clippy::too_many_arguments,
        reason = "a WMMA fragment emitter: role, dtype, shape, memory operand, stride, destination and the output writer are independent emission inputs"
    )]
    pub(super) fn emit_wmma_load_lds_coopmat(
        &mut self,
        role: FragmentRole,
        array: u8,
        base: &Operand,
        major: FragmentMajor,
        stride: u32,
        dst: Local,
        w: &mut String,
    ) -> Result<(), EmitError> {
        let (ty, mangled) = match role {
            FragmentRole::Matrix(WmmaMat::A) => (
                self.coopmat_ty("half", 0),
                "_Z32__spirv_CooperativeMatrixLoadKHR_4",
            ),
            FragmentRole::Matrix(WmmaMat::B) => (
                self.coopmat_ty("half", 1),
                "_Z32__spirv_CooperativeMatrixLoadKHR_5",
            ),
            FragmentRole::Accumulator => (
                self.coopmat_ty("float", 2),
                "_Z32__spirv_CooperativeMatrixLoadKHR_3",
            ),
        };
        let (ptr, _) = self.lds_tile_ptr(array, base, w)?;
        let layout = Self::coopmat_layout(major);
        // SPIR-V's Stride operand is in units of the Pointer's pointee type: a `Ty::U32` pool holds two
        // 16-bit matrix elements per 32-bit word (or one 32-bit accumulator float per word).
        let coopmat_stride = if matches!(role, FragmentRole::Matrix(_))
            && self.body.workgroup_locals[array as usize].elem_ty == Ty::U32
        {
            stride / 2
        } else {
            stride
        };
        self.declares.insert(format!(
            "declare dso_local spir_func {ty} @{mangled}(ptr addrspace(3), i32, i64, i32)"
        ));
        let d = self.fresh();
        let _ = writeln!(
            w,
            "  {d} = tail call spir_func {ty} @{mangled}(ptr addrspace(3) {ptr}, i32 {layout}, i64 {coopmat_stride}, i32 0)"
        );
        self.store_place(&Place::local(dst), &d, &ty, w)
    }

    /// `OpCooperativeMatrixStoreKHR` of the f32 accumulator to workgroup (LDS) storage at element `base` of
    /// the f32 `array`, in tile layout `major`.
    pub(super) fn emit_wmma_store_lds_coopmat(
        &mut self,
        array: u8,
        base: &Operand,
        major: FragmentMajor,
        stride: u32,
        src: Local,
        w: &mut String,
    ) -> Result<(), EmitError> {
        let (v_reg, v_ty) = self.load_place(&Place::local(src), w)?;
        let (ptr, _) = self.lds_tile_ptr(array, base, w)?;
        let layout = Self::coopmat_layout(major);
        let mangled = "_Z33__spirv_CooperativeMatrixStoreKHR_1";
        self.declares.insert(format!(
            "declare dso_local spir_func void @{mangled}(ptr addrspace(3), {v_ty}, i32, i64, i32)"
        ));
        let _ = writeln!(
            w,
            "  tail call spir_func void @{mangled}(ptr addrspace(3) {ptr}, {v_ty} {v_reg}, i32 {layout}, i64 {stride}, i32 0)"
        );
        Ok(())
    }

    // ---- dispatch (target-neutral entry points, card 530) -------------------------------------------

    #[expect(
        clippy::too_many_arguments,
        reason = "a WMMA fragment emitter: role, dtype, shape, memory operand, stride, destination and the output writer are independent emission inputs"
    )]
    pub(super) fn emit_wmma_load(
        &mut self,
        role: FragmentRole,
        dtype: poot_kernel_ir::WmmaDtype,
        shape: WmmaShape,
        tile: &Place,
        stride: u32,
        dst: Local,
        w: &mut String,
    ) -> Result<(), EmitError> {
        self.wmma_check_target(dtype, shape)?;
        let which = match role {
            FragmentRole::Matrix(which) => {
                self.check_wmma_load_dtype(tile, dtype)?;
                which
            }
            // The verifier holds an accumulator's tile to f32.
            FragmentRole::Accumulator => {
                return match self.target {
                    CodegenTarget::AieCore => self.emit_wmma_load_aie(tile, stride, dst, w),
                    CodegenTarget::Nvptx
                    | CodegenTarget::AmdGcn(_)
                    | CodegenTarget::SpirvVulkan => Err(EmitRefusal::AccumulatorLoad {
                        target: self.target,
                    }
                    .into()),
                };
            }
        };
        match self.target {
            CodegenTarget::SpirvVulkan => self.emit_wmma_load_coopmat(which, tile, stride, dst, w),
            CodegenTarget::AmdGcn(arch) => match arch.tensor_core {
                AmdTensorCore::None => Err(EmitRefusal::AmdMatrixUnit { arch }.into()),
                AmdTensorCore::Rdna3Wmma => {
                    self.emit_wmma_load_amdgcn(which, dtype, tile, stride, dst, w)
                }
                AmdTensorCore::CdnaMfma => self.emit_mfma_load_global(which, tile, stride, dst, w),
            },
            CodegenTarget::Nvptx => {
                let (ptr, _, addr) = self.element_ptr(tile, w)?;
                let ptr_ty = if addr == 0 {
                    "ptr".to_string()
                } else {
                    format!("ptr addrspace({addr})")
                };
                if dtype == WmmaDtype::S8 {
                    self.emit_wmma_load_ab_scalar_s8_nvptx(
                        which,
                        FragmentMajor::Row,
                        StridedTile {
                            ptr_ty: &ptr_ty,
                            ptr: &ptr,
                            stride,
                        },
                        dst,
                        w,
                    )
                } else {
                    self.emit_wmma_load_ab_scalar_nvptx(
                        which,
                        dtype,
                        FragmentMajor::Row,
                        StridedTile {
                            ptr_ty: &ptr_ty,
                            ptr: &ptr,
                            stride,
                        },
                        dst,
                        w,
                    )
                }
            }
            CodegenTarget::AieCore => self.emit_wmma_load_aie(tile, stride, dst, w),
        }
    }

    /// The element pointer of workgroup-local array `array` at index `base`, and the array's element LLVM type.
    /// The pointer is in LDS (`addrspace(3)`).
    fn lds_tile_ptr(
        &mut self,
        array: u8,
        base: &Operand,
        w: &mut String,
    ) -> Result<(String, String), EmitError> {
        let (base_idx, _) = self.operand(base, w)?;
        self.lds_elem_ptr(array, &base_idx, w)
    }

    /// Load a fragment from a workgroup-local (LDS) array: the tile's first element at index `base`, tile
    /// layout `major` (the fragment-IR contract: LDS fragment ops with a base and a major, on every target).
    /// An A/B role fills an operand fragment; the accumulator role reloads an f32 tile, which is how an
    /// `Opaque`-layout target applies a per-row scale to an accumulator.
    #[expect(
        clippy::too_many_arguments,
        reason = "a WMMA fragment emitter: role, dtype, shape, memory operand, stride, destination and the output writer are independent emission inputs"
    )]
    pub(super) fn emit_wmma_load_lds(
        &mut self,
        role: FragmentRole,
        dtype: poot_kernel_ir::WmmaDtype,
        shape: WmmaShape,
        array: u8,
        base: &Operand,
        major: FragmentMajor,
        stride: u32,
        dst: Local,
        w: &mut String,
    ) -> Result<(), EmitError> {
        self.wmma_check_target(dtype, shape)?;
        self.check_wmma_load_lds_dtype(array, role, dtype, stride)?;
        match self.target {
            CodegenTarget::AieCore => Err(AieCoreGap::WorkgroupMemory.into()),
            CodegenTarget::SpirvVulkan => {
                self.emit_wmma_load_lds_coopmat(role, array, base, major, stride, dst, w)
            }
            CodegenTarget::AmdGcn(arch) => {
                let (ptr, elem) = self.lds_tile_ptr(array, base, w)?;
                let elem_ty = &self.body.workgroup_locals[array as usize].elem_ty;
                match arch.tensor_core {
                    AmdTensorCore::None => Err(EmitRefusal::AmdMatrixUnit { arch }.into()),
                    AmdTensorCore::Rdna3Wmma => match role {
                        FragmentRole::Matrix(which) if dtype == WmmaDtype::S8 => {
                            let base_aligned = match base {
                                Operand::Const(poot_kernel_ir::Constant::Usize(v)) => {
                                    v.is_multiple_of(4)
                                }
                                _ => true,
                            };
                            self.emit_wmma_load_ab_s8_amdgcn(
                                which,
                                major,
                                StridedTile {
                                    ptr_ty: "ptr addrspace(3)",
                                    ptr: &ptr,
                                    stride,
                                },
                                stride.is_multiple_of(4) && base_aligned,
                                dst,
                                w,
                            )
                        }
                        FragmentRole::Matrix(which) => {
                            let mat_elem = if *elem_ty == Ty::U32 {
                                match dtype {
                                    WmmaDtype::F16 => "half",
                                    WmmaDtype::Bf16 => "bfloat",
                                    WmmaDtype::S8 => unreachable!("handled above"),
                                }
                            } else {
                                &elem
                            };
                            self.emit_wmma_load_ab_amdgcn(
                                which,
                                major,
                                stride,
                                AmdTilePtr::lds(&ptr, mat_elem),
                                dst,
                                w,
                            )
                        }
                        FragmentRole::Accumulator => {
                            let acc_elem = if *elem_ty == Ty::U32 {
                                Self::acc_elem_llty(dtype)
                            } else {
                                &elem
                            };
                            self.emit_wmma_load_acc_amdgcn(
                                dtype,
                                major,
                                stride,
                                AmdTilePtr::lds(&ptr, acc_elem),
                                dst,
                                w,
                            )
                        }
                    },
                    AmdTensorCore::CdnaMfma => match role {
                        FragmentRole::Matrix(which) => {
                            let mat_elem = if *elem_ty == Ty::U32 {
                                match dtype {
                                    WmmaDtype::F16 => "half",
                                    WmmaDtype::Bf16 => "bfloat",
                                    WmmaDtype::S8 => {
                                        return Err(EmitRefusal::IntMatrixUnsupported {
                                            target: self.target,
                                        }
                                        .into());
                                    }
                                }
                            } else {
                                &elem
                            };
                            self.emit_mfma_load_ab(
                                which,
                                major,
                                stride,
                                AmdTilePtr::lds(&ptr, mat_elem),
                                dst,
                                w,
                            )
                        }
                        FragmentRole::Accumulator => {
                            let acc_elem = if *elem_ty == Ty::U32 {
                                Self::acc_elem_llty(dtype)
                            } else {
                                &elem
                            };
                            self.emit_mfma_load_acc(
                                major,
                                stride,
                                AmdTilePtr::lds(&ptr, acc_elem),
                                dst,
                                w,
                            )
                        }
                    },
                }
            }
            CodegenTarget::Nvptx => {
                let (ptr, _) = self.lds_tile_ptr(array, base, w)?;
                match role {
                    FragmentRole::Matrix(which) if dtype == WmmaDtype::S8 => {
                        let base_aligned = match base {
                            Operand::Const(poot_kernel_ir::Constant::Usize(v)) => {
                                v.is_multiple_of(4)
                            }
                            _ => true,
                        };
                        let k_contiguous = matches!(
                            (which, major),
                            (WmmaMat::A, FragmentMajor::Row) | (WmmaMat::B, FragmentMajor::Col)
                        );
                        if k_contiguous && stride.is_multiple_of(4) && base_aligned {
                            self.emit_wmma_load_lds_ab_s8_nvptx(&ptr, stride, dst, w)
                        } else {
                            self.emit_wmma_load_ab_scalar_s8_nvptx(
                                which,
                                major,
                                StridedTile {
                                    ptr_ty: "ptr addrspace(3)",
                                    ptr: &ptr,
                                    stride,
                                },
                                dst,
                                w,
                            )
                        }
                    }
                    FragmentRole::Matrix(which) => {
                        let packed_u32 =
                            self.body.workgroup_locals[array as usize].elem_ty == Ty::U32;
                        // Runtime `Operand::Copy`/`Move` locals rely on every `WmmaLoadLds` producer
                        // (`microtile.rs` and `fragment_probe.rs`) keeping dynamic fragment bases 16-byte
                        // aligned (multiples of 8 two-byte elements, or multiples of 4 `u32` words in a
                        // packed `Ty::U32` LDS pool).
                        let base_aligned = match base {
                            Operand::Const(poot_kernel_ir::Constant::Usize(v)) => {
                                if packed_u32 {
                                    v.is_multiple_of(4)
                                } else {
                                    v.is_multiple_of(8)
                                }
                            }
                            _ => true,
                        };
                        if stride.is_multiple_of(8) && base_aligned {
                            self.emit_wmma_load_lds_ab_nvptx(
                                which, dtype, major, &ptr, stride, dst, w,
                            )
                        } else {
                            self.emit_wmma_load_ab_scalar_nvptx(
                                which,
                                dtype,
                                major,
                                StridedTile {
                                    ptr_ty: "ptr addrspace(3)",
                                    ptr: &ptr,
                                    stride,
                                },
                                dst,
                                w,
                            )
                        }
                    }
                    FragmentRole::Accumulator => self.emit_wmma_load_acc_nvptx(
                        dtype,
                        major,
                        StridedTile {
                            ptr_ty: "ptr addrspace(3)",
                            ptr: &ptr,
                            stride,
                        },
                        dst,
                        w,
                    ),
                }
            }
        }
    }

    /// The lane id within its 32-lane NVPTX warp (`%laneid`, `0..32`).
    pub(super) fn nvptx_lane(&mut self, w: &mut String) -> String {
        self.declares
            .insert("declare i32 @llvm.nvvm.read.ptx.sreg.laneid()".into());
        let lane = self.fresh();
        let _ = writeln!(
            w,
            "  {lane} = tail call i32 @llvm.nvvm.read.ptx.sreg.laneid()"
        );
        lane
    }

    /// `(group, 2 * tid)` where `group = lane / 4` (`0..8`) and `tid = lane % 4` (`0..4`): the per-lane row
    /// and column base of NVPTX `mma.sync.aligned.m16n8k16` (`LaneMap::NvptxM16N8K16`).
    fn nvptx_acc_lane_parts(&mut self, w: &mut String) -> (String, String) {
        let lane = self.nvptx_lane(w);
        let group = self.fresh();
        let _ = writeln!(w, "  {group} = lshr i32 {lane}, 2");
        let tid = self.fresh();
        let _ = writeln!(w, "  {tid} = and i32 {lane}, 3");
        let tid2 = self.fresh();
        let _ = writeln!(w, "  {tid2} = shl i32 {tid}, 1");
        (group, tid2)
    }

    /// Convert an `i32` lane-local tile offset to `self.usize_llty()` (`i32` under `IndexWidth::U32`, else `i64`).
    pub(super) fn nvptx_i32_as_usize(&mut self, val: &str, w: &mut String) -> String {
        let us = self.usize_llty();
        if us == "i32" {
            val.to_string()
        } else {
            let wide = self.fresh();
            let _ = writeln!(w, "  {wide} = zext i32 {val} to {us}");
            wide
        }
    }

    /// Memory offset (in elements) of NVPTX paired `m16n8k16` accumulator element `ev in 0..8` in a 16x16 tile
    /// of layout `major` and `stride`:
    /// - `ev in 0..4` (left half `cols 0..8`):  `(group + 8*(ev/2), 2*tid + (ev%2))`
    /// - `ev in 4..8` (right half `cols 8..16`): `(group + 8*((ev-4)/2), 2*tid + 8 + (ev%2))`
    fn nvptx_acc_offset(
        &mut self,
        ev: u32,
        group: &str,
        tid2: &str,
        major: FragmentMajor,
        stride: u32,
        w: &mut String,
    ) -> String {
        let row_off = ((ev & 2) >> 1) * 8;
        let col_off = (ev & 4) * 2 + (ev & 1);
        let row = if row_off == 0 {
            group.to_string()
        } else {
            let r = self.fresh();
            let _ = writeln!(w, "  {r} = add i32 {group}, {row_off}");
            r
        };
        let col = if col_off == 0 {
            tid2.to_string()
        } else {
            let c = self.fresh();
            let _ = writeln!(w, "  {c} = add i32 {tid2}, {col_off}");
            c
        };
        let (major_idx, minor_idx) = match major {
            FragmentMajor::Row => (row.as_str(), col.as_str()),
            FragmentMajor::Col => (col.as_str(), row.as_str()),
        };
        let scaled = self.fresh();
        let _ = writeln!(w, "  {scaled} = mul i32 {major_idx}, {stride}");
        let offset = self.fresh();
        let _ = writeln!(w, "  {offset} = add i32 {scaled}, {minor_idx}");
        offset
    }

    /// NVPTX `ldmatrix.sync.aligned.m8n8.x4{.trans}.shared.b16` load of a 16x16 A or B operand tile from
    /// 16-byte-aligned shared memory (`stride % 8 == 0`) into `<4 x i32>` matching paired
    /// `mma.sync.aligned.m16n8k16.row.col`.
    ///
    /// - `(A, Row)` / `(B, Row)`: `outer = lane & 15`, `inner = (lane >> 4) << 3`, offset `outer * stride + inner`
    ///   (no `.trans` for A; `.trans` for B).
    /// - `(A, Col)` / `(B, Col)`: `outer = (lane & 7) | ((lane & 16) >> 1)`, `inner = lane & 8`, offset
    ///   `outer * stride + inner` (`.trans` for A; no `.trans` for B).
    #[expect(
        clippy::too_many_arguments,
        reason = "a WMMA fragment emitter: matrix role, dtype, layout, LDS base pointer, stride, destination and output writer"
    )]
    fn emit_wmma_load_lds_ab_nvptx(
        &mut self,
        which: WmmaMat,
        dtype: poot_kernel_ir::WmmaDtype,
        major: FragmentMajor,
        lds_ptr: &str,
        stride: u32,
        dst: Local,
        w: &mut String,
    ) -> Result<(), EmitError> {
        let elem_llty = match dtype {
            WmmaDtype::F16 => "half",
            WmmaDtype::Bf16 => "bfloat",
            WmmaDtype::S8 => unreachable!("S8 uses emit_wmma_load_lds_ab_s8_nvptx"),
        };
        let lane = self.nvptx_lane(w);
        let (outer, inner) = match major {
            FragmentMajor::Row => {
                let outer = self.fresh();
                let _ = writeln!(w, "  {outer} = and i32 {lane}, 15");
                let hi = self.fresh();
                let _ = writeln!(w, "  {hi} = lshr i32 {lane}, 4");
                let inner = self.fresh();
                let _ = writeln!(w, "  {inner} = shl i32 {hi}, 3");
                (outer, inner)
            }
            FragmentMajor::Col => {
                let lo = self.fresh();
                let _ = writeln!(w, "  {lo} = and i32 {lane}, 7");
                let hi16 = self.fresh();
                let _ = writeln!(w, "  {hi16} = and i32 {lane}, 16");
                let hi8 = self.fresh();
                let _ = writeln!(w, "  {hi8} = lshr i32 {hi16}, 1");
                let outer = self.fresh();
                let _ = writeln!(w, "  {outer} = or i32 {lo}, {hi8}");
                let inner = self.fresh();
                let _ = writeln!(w, "  {inner} = and i32 {lane}, 8");
                (outer, inner)
            }
        };
        let scaled = self.fresh();
        let _ = writeln!(w, "  {scaled} = mul i32 {outer}, {stride}");
        let offset = self.fresh();
        let _ = writeln!(w, "  {offset} = add i32 {scaled}, {inner}");
        let offset_us = self.nvptx_i32_as_usize(&offset, w);
        let us = self.usize_llty();
        let lane_ptr = self.fresh();
        let _ = writeln!(
            w,
            "  {lane_ptr} = getelementptr {elem_llty}, ptr addrspace(3) {lds_ptr}, {us} {offset_us}"
        );
        let trans = matches!(
            (which, major),
            (WmmaMat::A, FragmentMajor::Col) | (WmmaMat::B, FragmentMajor::Row)
        );
        let intrin = if trans {
            "llvm.nvvm.ldmatrix.sync.aligned.m8n8.x4.trans.b16.p3"
        } else {
            "llvm.nvvm.ldmatrix.sync.aligned.m8n8.x4.b16.p3"
        };
        self.declares.insert(format!(
            "declare {{ i32, i32, i32, i32 }} @{intrin}(ptr addrspace(3))"
        ));
        let loaded = self.fresh();
        let _ = writeln!(
            w,
            "  {loaded} = call {{ i32, i32, i32, i32 }} @{intrin}(ptr addrspace(3) {lane_ptr})"
        );
        let mut vec = "poison".to_string();
        for i in 0..4 {
            let word = self.fresh();
            let _ = writeln!(
                w,
                "  {word} = extractvalue {{ i32, i32, i32, i32 }} {loaded}, {i}"
            );
            let next = self.fresh();
            let _ = writeln!(
                w,
                "  {next} = insertelement <4 x i32> {vec}, i32 {word}, i32 {i}"
            );
            vec = next;
        }
        self.store_place(&Place::local(dst), &vec, "<4 x i32>", w)
    }

    /// Scalar-pack NVPTX A/B fragment load (global `WmmaLoad` and misaligned-stride LDS fallback) matching the
    /// exact paired `mma.sync.aligned.m16n8k16.row.col` register layout (`<4 x i32>`).
    fn emit_wmma_load_ab_scalar_nvptx(
        &mut self,
        which: WmmaMat,
        dtype: poot_kernel_ir::WmmaDtype,
        major: FragmentMajor,
        tile: StridedTile<'_>,
        dst: Local,
        w: &mut String,
    ) -> Result<(), EmitError> {
        let StridedTile {
            ptr_ty,
            ptr,
            stride,
        } = tile;
        let elem_llty = match dtype {
            WmmaDtype::F16 => "half",
            WmmaDtype::Bf16 => "bfloat",
            WmmaDtype::S8 => unreachable!("S8 uses emit_wmma_load_ab_scalar_s8_nvptx"),
        };
        let (group, tid2) = self.nvptx_acc_lane_parts(w);
        let us = self.usize_llty();
        let pair_ty = format!("<2 x {elem_llty}>");
        let mut frag = "poison".to_string();
        for r in 0..4u32 {
            let mut halves = [String::new(), String::new()];
            for half_idx in 0..2u32 {
                let (row_base, row_off, col_base, col_off) = match which {
                    WmmaMat::A => (
                        group.as_str(),
                        (r & 1) * 8,
                        tid2.as_str(),
                        ((r >> 1) & 1) * 8 + half_idx,
                    ),
                    WmmaMat::B => (
                        tid2.as_str(),
                        (r & 1) * 8 + half_idx,
                        group.as_str(),
                        ((r >> 1) & 1) * 8,
                    ),
                };
                let row = if row_off == 0 {
                    row_base.to_string()
                } else {
                    let t = self.fresh();
                    let _ = writeln!(w, "  {t} = add i32 {row_base}, {row_off}");
                    t
                };
                let col = if col_off == 0 {
                    col_base.to_string()
                } else {
                    let t = self.fresh();
                    let _ = writeln!(w, "  {t} = add i32 {col_base}, {col_off}");
                    t
                };
                let (major_idx, minor_idx) = match major {
                    FragmentMajor::Row => (row.as_str(), col.as_str()),
                    FragmentMajor::Col => (col.as_str(), row.as_str()),
                };
                let scaled = self.fresh();
                let _ = writeln!(w, "  {scaled} = mul i32 {major_idx}, {stride}");
                let offset = self.fresh();
                let _ = writeln!(w, "  {offset} = add i32 {scaled}, {minor_idx}");
                let offset_us = self.nvptx_i32_as_usize(&offset, w);
                let addr = self.fresh();
                let _ = writeln!(
                    w,
                    "  {addr} = getelementptr {elem_llty}, {ptr_ty} {ptr}, {us} {offset_us}"
                );
                let val = self.fresh();
                let _ = writeln!(w, "  {val} = load {elem_llty}, {ptr_ty} {addr}, align 2");
                halves[half_idx as usize] = val;
            }
            let p0 = self.fresh();
            let _ = writeln!(
                w,
                "  {p0} = insertelement {pair_ty} poison, {elem_llty} {}, i32 0",
                halves[0]
            );
            let p1 = self.fresh();
            let _ = writeln!(
                w,
                "  {p1} = insertelement {pair_ty} {p0}, {elem_llty} {}, i32 1",
                halves[1]
            );
            let word = self.fresh();
            let _ = writeln!(w, "  {word} = bitcast {pair_ty} {p1} to i32");
            let next = self.fresh();
            let _ = writeln!(
                w,
                "  {next} = insertelement <4 x i32> {frag}, i32 {word}, i32 {r}"
            );
            frag = next;
        }
        self.store_place(&Place::local(dst), &frag, "<4 x i32>", w)
    }

    /// Accumulator element LLVM type (`"i32"` for `S8`, `"float"` for `F16`/`Bf16`).
    fn acc_elem_llty(dtype: WmmaDtype) -> &'static str {
        match dtype {
            WmmaDtype::S8 => "i32",
            WmmaDtype::F16 | WmmaDtype::Bf16 => "float",
        }
    }

    /// Accumulator vector LLVM type (`"<8 x i32>"` for `S8`, `"<8 x float>"` for `F16`/`Bf16`).
    fn acc_vec_llty(dtype: WmmaDtype) -> &'static str {
        match dtype {
            WmmaDtype::S8 => "<8 x i32>",
            WmmaDtype::F16 | WmmaDtype::Bf16 => "<8 x float>",
        }
    }

    /// NVPTX accumulator load (`<8 x float>` or `<8 x i32>`) from `tile` under
    /// [`poot_target::LaneMap::NvptxM16N8K16`], tile layout `major`.
    fn emit_wmma_load_acc_nvptx(
        &mut self,
        dtype: WmmaDtype,
        major: FragmentMajor,
        tile: StridedTile<'_>,
        dst: Local,
        w: &mut String,
    ) -> Result<(), EmitError> {
        let StridedTile {
            ptr_ty,
            ptr,
            stride,
        } = tile;
        let elem_llty = Self::acc_elem_llty(dtype);
        let vec_llty = Self::acc_vec_llty(dtype);
        let (group, tid2) = self.nvptx_acc_lane_parts(w);
        let us = self.usize_llty();
        let mut cur = "poison".to_string();
        for ev in 0..accumulator_map::ELEMENTS_PER_LANE {
            let offset = self.nvptx_acc_offset(ev, &group, &tid2, major, stride, w);
            let offset_us = self.nvptx_i32_as_usize(&offset, w);
            let addr = self.fresh();
            let _ = writeln!(
                w,
                "  {addr} = getelementptr {elem_llty}, {ptr_ty} {ptr}, {us} {offset_us}"
            );
            let val = self.fresh();
            let _ = writeln!(w, "  {val} = load {elem_llty}, {ptr_ty} {addr}, align 4");
            let next = self.fresh();
            let _ = writeln!(
                w,
                "  {next} = insertelement {vec_llty} {cur}, {elem_llty} {val}, i32 {ev}"
            );
            cur = next;
        }
        self.store_place(&Place::local(dst), &cur, vec_llty, w)
    }

    /// AMDGPU WMMA fragment load from a global tile.
    pub(super) fn emit_wmma_load_amdgcn(
        &mut self,
        which: poot_kernel_ir::WmmaMat,
        dtype: WmmaDtype,
        tile: &Place,
        stride: u32,
        dst: Local,
        w: &mut String,
    ) -> Result<(), EmitError> {
        let (base_ptr, elem_llty, addr) = self.element_ptr(tile, w)?;
        let gptr = self.wmma_generic_ptr(&base_ptr, addr, w);
        if dtype == WmmaDtype::S8 {
            return self.emit_wmma_load_ab_s8_amdgcn(
                which,
                FragmentMajor::Row,
                StridedTile {
                    ptr_ty: "ptr",
                    ptr: &gptr,
                    stride,
                },
                false,
                dst,
                w,
            );
        }
        self.emit_wmma_load_ab_amdgcn(
            which,
            FragmentMajor::Row,
            stride,
            AmdTilePtr::generic(&gptr, &elem_llty),
            dst,
            w,
        )
    }

    /// The lane id within its wave32 (`workitem.id.x & 31`).
    pub(super) fn amdgcn_lane(&mut self, w: &mut String) -> String {
        self.declares
            .insert("declare i32 @llvm.amdgcn.workitem.id.x()".into());
        let lane_raw = self.fresh();
        let _ = writeln!(w, "  {lane_raw} = call i32 @llvm.amdgcn.workitem.id.x()");
        let lane = self.fresh();
        let _ = writeln!(w, "  {lane} = and i32 {lane_raw}, 31");
        lane
    }

    /// AMDGPU WMMA A/B fragment load (GFX11 wave32, 16x16x16) from `tile`, in tile layout `major`. Each lane
    /// holds 16 values of the tile's element type, those of one row of A (`m = lane % 16`, all 16 `k`) or one
    /// column of B (`n = lane % 16`, all 16 `k`); the two half-waves replicate. Which memory axis a lane's
    /// 16 values step along follows from the layout: `k` is contiguous for A row-major and B column-major
    /// (`r * stride + j`), strided for A column-major and B row-major (`j * stride + r`). Builds the native
    /// `<16 x elem>` vector, bitcasts it once to the fragment's raw-bits alloca type `<8 x i32>` and stores
    /// that: one store, no per-lane spill.
    pub(super) fn emit_wmma_load_ab_amdgcn(
        &mut self,
        which: WmmaMat,
        major: FragmentMajor,
        stride: u32,
        tile: AmdTilePtr<'_>,
        dst: Local,
        w: &mut String,
    ) -> Result<(), EmitError> {
        let AmdTilePtr {
            ptr_ty,
            ptr,
            elem: elem_llty,
        } = tile;
        let lane = self.amdgcn_lane(w);
        let r = self.fresh();
        let _ = writeln!(w, "  {r} = and i32 {lane}, 15");
        let us = self.usize_llty();
        let k_contiguous = matches!(
            (which, major),
            (WmmaMat::A, FragmentMajor::Row) | (WmmaMat::B, FragmentMajor::Col)
        );
        // `k` contiguous: one `r * stride` (the lane's row/column start), then `+ j`. `k` strided: `r + j *
        // stride`, a constant per element.
        let r_stride = if k_contiguous {
            let o = self.fresh();
            let _ = writeln!(w, "  {o} = mul i32 {r}, {stride}");
            o
        } else {
            String::new()
        };

        let vec_ty = format!("<16 x {elem_llty}>");
        let mut cur_vec = String::new();
        for j in 0..16u32 {
            let offset = if k_contiguous {
                let o = self.fresh();
                let _ = writeln!(w, "  {o} = add i32 {r_stride}, {j}");
                o
            } else {
                let o = self.fresh();
                let _ = writeln!(w, "  {o} = add i32 {r}, {}", j * stride);
                o
            };
            let offset_us = self.fresh();
            let _ = writeln!(w, "  {offset_us} = zext i32 {offset} to {us}");
            let addr_j = self.fresh();
            let _ = writeln!(
                w,
                "  {addr_j} = getelementptr {elem_llty}, {ptr_ty} {ptr}, {us} {offset_us}"
            );
            let val = self.fresh();
            let _ = writeln!(w, "  {val} = load {elem_llty}, {ptr_ty} {addr_j}");
            let new_vec = self.fresh();
            let prev = if j == 0 { "poison" } else { cur_vec.as_str() };
            let _ = writeln!(
                w,
                "  {new_vec} = insertelement {vec_ty} {prev}, {elem_llty} {val}, i32 {j}"
            );
            cur_vec = new_vec;
        }

        let frag_ty = "<8 x i32>";
        let frag = self.fresh();
        let _ = writeln!(w, "  {frag} = bitcast {vec_ty} {cur_vec} to {frag_ty}");
        self.store_place(&Place::local(dst), &frag, frag_ty, w)
    }

    /// The memory offset (in elements) of accumulator element `i` of this lane in a 16x16 tile of layout
    /// `major` and `stride`, under the declared [`accumulator_map`]: row `2 i + lane / 16`, column
    /// `lane % 16`. `half` is `lane / 16`, `col` is `lane % 16`.
    fn amdgcn_acc_offset(
        &mut self,
        i: u32,
        half: &str,
        col: &str,
        major: FragmentMajor,
        stride: u32,
        w: &mut String,
    ) -> String {
        let row = self.fresh();
        let _ = writeln!(
            w,
            "  {row} = add i32 {half}, {}",
            accumulator_map::position(0, i).0
        );
        let (major_idx, minor_idx) = match major {
            FragmentMajor::Row => (row.as_str(), col),
            FragmentMajor::Col => (col, row.as_str()),
        };
        let scaled = self.fresh();
        let _ = writeln!(w, "  {scaled} = mul i32 {major_idx}, {stride}");
        let offset = self.fresh();
        let _ = writeln!(w, "  {offset} = add i32 {scaled}, {minor_idx}");
        offset
    }

    /// `(lane / 16, lane % 16)`: the row-set and the column every [`accumulator_map`] element of this lane uses.
    fn amdgcn_acc_lane_parts(&mut self, w: &mut String) -> (String, String) {
        let lane = self.amdgcn_lane(w);
        let col = self.fresh();
        let _ = writeln!(
            w,
            "  {col} = and i32 {lane}, {}",
            accumulator_map::LANES_PER_ROW_SET - 1
        );
        let half = self.fresh();
        let _ = writeln!(w, "  {half} = lshr i32 {lane}, 4");
        (half, col)
    }

    /// AMDGPU accumulator load: lane l's `<8 x float>` or `<8 x i32>` registers from `tile` under the
    /// declared [`accumulator_map`], tile layout `major`.
    pub(super) fn emit_wmma_load_acc_amdgcn(
        &mut self,
        dtype: WmmaDtype,
        major: FragmentMajor,
        stride: u32,
        tile: AmdTilePtr<'_>,
        dst: Local,
        w: &mut String,
    ) -> Result<(), EmitError> {
        let AmdTilePtr {
            ptr_ty,
            ptr,
            elem: elem_llty,
        } = tile;
        let acc_elem = Self::acc_elem_llty(dtype);
        let acc_vec = Self::acc_vec_llty(dtype);
        let (half, col) = self.amdgcn_acc_lane_parts(w);
        let us = self.usize_llty();
        let mut cur = "poison".to_string();
        for i in 0..accumulator_map::ELEMENTS_PER_LANE {
            let offset = self.amdgcn_acc_offset(i, &half, &col, major, stride, w);
            let offset_us = self.fresh();
            let _ = writeln!(w, "  {offset_us} = zext i32 {offset} to {us}");
            let addr_i = self.fresh();
            let _ = writeln!(
                w,
                "  {addr_i} = getelementptr {elem_llty}, {ptr_ty} {ptr}, {us} {offset_us}"
            );
            let val = self.fresh();
            let _ = writeln!(w, "  {val} = load {elem_llty}, {ptr_ty} {addr_i}");
            let next = self.fresh();
            let _ = writeln!(
                w,
                "  {next} = insertelement {acc_vec} {cur}, {acc_elem} {val}, i32 {i}"
            );
            cur = next;
        }
        self.store_place(&Place::local(dst), &cur, acc_vec, w)
    }

    /// Accumulator element read: `dst = acc[idx]` of this lane, under the declared [`accumulator_map`]
    /// (or 4-element wave64 layout on `CdnaMfma`).
    pub(super) fn emit_wmma_elem_read(
        &mut self,
        src: Local,
        idx: u8,
        dst: Local,
        w: &mut String,
    ) -> Result<(), EmitError> {
        self.require_declared_fragment_layout("WmmaElemRead")?;
        if let CodegenTarget::AmdGcn(arch) = self.target
            && arch.tensor_core == AmdTensorCore::CdnaMfma
        {
            return self.emit_mfma_elem_read(src, idx, dst, w);
        }
        let dtype = match self.body.local_ty(src) {
            Ty::Fragment(f) => f.dtype,
            _ => WmmaDtype::F16,
        };
        let acc_elem = Self::acc_elem_llty(dtype);
        let acc_vec = Self::acc_vec_llty(dtype);
        let (acc, _) = self.load_place(&Place::local(src), w)?;
        let v = self.fresh();
        let _ = writeln!(w, "  {v} = extractelement {acc_vec} {acc}, i32 {idx}");
        self.store_place(&Place::local(dst), &v, acc_elem, w)
    }

    /// Accumulator element write: `acc[idx] = value` of this lane, under the declared [`accumulator_map`]
    /// (or 4-element wave64 layout on `CdnaMfma`).
    pub(super) fn emit_wmma_elem_write(
        &mut self,
        dst: Local,
        idx: u8,
        value: &Operand,
        w: &mut String,
    ) -> Result<(), EmitError> {
        self.require_declared_fragment_layout("WmmaElemWrite")?;
        if let CodegenTarget::AmdGcn(arch) = self.target
            && arch.tensor_core == AmdTensorCore::CdnaMfma
        {
            return self.emit_mfma_elem_write(dst, idx, value, w);
        }
        let dtype = match self.body.local_ty(dst) {
            Ty::Fragment(f) => f.dtype,
            _ => WmmaDtype::F16,
        };
        let acc_elem = Self::acc_elem_llty(dtype);
        let acc_vec = Self::acc_vec_llty(dtype);
        let (v, _) = self.operand(value, w)?;
        let (acc, _) = self.load_place(&Place::local(dst), w)?;
        let next = self.fresh();
        let _ = writeln!(
            w,
            "  {next} = insertelement {acc_vec} {acc}, {acc_elem} {v}, i32 {idx}"
        );
        self.store_place(&Place::local(dst), &next, acc_vec, w)
    }

    /// Element access names `(lane, element)`, which only a `Declared` fragment layout defines. AMDGCN gfx11
    /// (`Rdna3`) and NVPTX sm_80+ (`NvptxM16N8K16`) publish one; SPIR-V cooperative matrices and the AIE2p core
    /// are opaque, so they refuse (typed) and the schedule stages the accumulator through LDS.
    fn require_declared_fragment_layout(&self, op: &'static str) -> Result<(), EmitError> {
        match self.target {
            CodegenTarget::AmdGcn(_) => self.require_amd_wmma(),
            CodegenTarget::Nvptx => Ok(()),
            CodegenTarget::SpirvVulkan | CodegenTarget::AieCore => {
                Err(EmitRefusal::OpaqueFragmentLayout {
                    op,
                    target: self.target,
                }
                .into())
            }
        }
    }

    pub(super) fn emit_wmma_mma(
        &mut self,
        dtype: poot_kernel_ir::WmmaDtype,
        shape: WmmaShape,
        operands: MmaOperands,
        w: &mut String,
    ) -> Result<(), EmitError> {
        self.wmma_check_target(dtype, shape)?;
        match self.target {
            CodegenTarget::SpirvVulkan => self.emit_wmma_mma_coopmat(operands, w),
            CodegenTarget::AmdGcn(arch) => match arch.tensor_core {
                AmdTensorCore::None => Err(EmitRefusal::AmdMatrixUnit { arch }.into()),
                AmdTensorCore::Rdna3Wmma => self.emit_wmma_mma_amdgcn(dtype, operands, w),
                AmdTensorCore::CdnaMfma => self.emit_mfma_mma(dtype, operands, w),
            },
            CodegenTarget::Nvptx => self.emit_wmma_mma_nvptx(dtype, operands, w),
            CodegenTarget::AieCore => self.emit_wmma_mma_aie(operands, w),
        }
    }

    /// NVPTX paired `mma.sync.aligned.m16n8k16.row.col.f32.{f16.f16,bf16.bf16}.f32` forming one 16x16x16
    /// multiply: left half (`cols 0..8`) uses `(a0..a3, b0..b1, c0..c3) -> d0..d3` and right half (`cols 8..16`)
    /// uses `(a0..a3, b2..b3, c4..c7) -> d4..d7`.
    pub(super) fn emit_wmma_mma_nvptx(
        &mut self,
        dtype: poot_kernel_ir::WmmaDtype,
        operands: MmaOperands,
        w: &mut String,
    ) -> Result<(), EmitError> {
        if dtype == WmmaDtype::S8 {
            return self.emit_wmma_mma_s8_nvptx(operands, w);
        }
        let MmaOperands {
            a,
            b,
            accumulator: c,
            dst,
        } = operands;
        let (a_val, _) = self.load_place(&Place::local(a), w)?;
        let (b_val, _) = self.load_place(&Place::local(b), w)?;
        let (c_val, _) = self.load_place(&Place::local(c), w)?;
        let (op_ty, intrin) = match dtype {
            WmmaDtype::F16 => ("<2 x half>", "llvm.nvvm.mma.m16n8k16.row.col.f32.f32"),
            WmmaDtype::Bf16 => ("i32", "llvm.nvvm.mma.m16n8k16.row.col.bf16"),
            WmmaDtype::S8 => unreachable!("handled above"),
        };
        let mut extract_ab = |src: &str| -> [String; 4] {
            std::array::from_fn(|i| {
                let raw = self.fresh();
                let _ = writeln!(w, "  {raw} = extractelement <4 x i32> {src}, i32 {i}");
                if op_ty == "i32" {
                    raw
                } else {
                    let cast = self.fresh();
                    let _ = writeln!(w, "  {cast} = bitcast i32 {raw} to {op_ty}");
                    cast
                }
            })
        };
        let a_regs = extract_ab(&a_val);
        let b_regs = extract_ab(&b_val);
        let c_regs: [String; 8] = std::array::from_fn(|i| {
            let e = self.fresh();
            let _ = writeln!(w, "  {e} = extractelement <8 x float> {c_val}, i32 {i}");
            e
        });
        let ret_ty = "{ float, float, float, float }";
        self.declares.insert(format!(
            "declare {ret_ty} @{intrin}({op_ty}, {op_ty}, {op_ty}, {op_ty}, {op_ty}, {op_ty}, float, float, float, float)"
        ));
        let mut d_vec = "poison".to_string();
        for half in 0..2usize {
            let b0 = &b_regs[half * 2];
            let b1 = &b_regs[half * 2 + 1];
            let c0 = &c_regs[half * 4];
            let c1 = &c_regs[half * 4 + 1];
            let c2 = &c_regs[half * 4 + 2];
            let c3 = &c_regs[half * 4 + 3];
            let res = self.fresh();
            let _ = writeln!(
                w,
                "  {res} = call {ret_ty} @{intrin}({op_ty} {}, {op_ty} {}, {op_ty} {}, {op_ty} {}, {op_ty} {b0}, {op_ty} {b1}, float {c0}, float {c1}, float {c2}, float {c3})",
                a_regs[0], a_regs[1], a_regs[2], a_regs[3]
            );
            for i in 0..4usize {
                let lane_val = self.fresh();
                let _ = writeln!(w, "  {lane_val} = extractvalue {ret_ty} {res}, {i}");
                let next = self.fresh();
                let _ = writeln!(
                    w,
                    "  {next} = insertelement <8 x float> {d_vec}, float {lane_val}, i32 {}",
                    half * 4 + i
                );
                d_vec = next;
            }
        }
        self.store_place(&Place::local(dst), &d_vec, "<8 x float>", w)
    }

    /// AMDGPU WMMA MMA: `a`/`b` are already alloca'd as the raw-bits `<8 x i32>` fragment type for
    /// f16/bf16 (or `<4 x i32>` for `S8`); bitcast f16/bf16 to the dtype-typed vector and call
    /// `llvm.amdgcn.wmma.*`.
    pub(super) fn emit_wmma_mma_amdgcn(
        &mut self,
        dtype: poot_kernel_ir::WmmaDtype,
        operands: MmaOperands,
        w: &mut String,
    ) -> Result<(), EmitError> {
        let MmaOperands {
            a,
            b,
            accumulator: c,
            dst,
        } = operands;
        let (a_raw, _) = self.load_place(&Place::local(a), w)?;
        let (b_raw, _) = self.load_place(&Place::local(b), w)?;
        let (c_val, _) = self.load_place(&Place::local(c), w)?;
        if dtype == WmmaDtype::S8 {
            let intrin = "llvm.amdgcn.wmma.i32.16x16x16.iu8.v8i32.v4i32";
            self.declares.insert(format!(
                "declare <8 x i32> @{intrin}(i1 immarg, <4 x i32>, i1 immarg, <4 x i32>, <8 x i32>, i1 immarg)"
            ));
            let d = self.fresh();
            let _ = writeln!(
                w,
                "  {d} = call <8 x i32> @{intrin}(i1 true, <4 x i32> {a_raw}, i1 true, <4 x i32> {b_raw}, <8 x i32> {c_val}, i1 false)"
            );
            return self.store_place(&Place::local(dst), &d, "<8 x i32>", w);
        }
        let (op_ty, intrin) = match dtype {
            WmmaDtype::Bf16 => (
                "<16 x i16>",
                "llvm.amdgcn.wmma.f32.16x16x16.bf16.v8f32.v16i16",
            ),
            WmmaDtype::F16 => (
                "<16 x half>",
                "llvm.amdgcn.wmma.f32.16x16x16.f16.v8f32.v16f16",
            ),
            WmmaDtype::S8 => unreachable!("handled above"),
        };
        let a_vec = self.fresh();
        let _ = writeln!(w, "  {a_vec} = bitcast <8 x i32> {a_raw} to {op_ty}");
        let b_vec = self.fresh();
        let _ = writeln!(w, "  {b_vec} = bitcast <8 x i32> {b_raw} to {op_ty}");

        let ret_ty = "<8 x float>";
        self.declares.insert(format!(
            "declare {ret_ty} @{intrin}({op_ty}, {op_ty}, <8 x float>)"
        ));
        let d = self.fresh();
        let _ = writeln!(
            w,
            "  {d} = call {ret_ty} @{intrin}({op_ty} {a_vec}, {op_ty} {b_vec}, <8 x float> {c_val})"
        );
        self.store_place(&Place::local(dst), &d, ret_ty, w)
    }

    pub(super) fn emit_wmma_store(
        &mut self,
        dtype: poot_kernel_ir::WmmaDtype,
        shape: WmmaShape,
        tile: &Place,
        stride: u32,
        src: Local,
        w: &mut String,
    ) -> Result<(), EmitError> {
        self.wmma_check_target(dtype, shape)?;
        match self.target {
            CodegenTarget::SpirvVulkan => self.emit_wmma_store_coopmat(tile, stride, src, w),
            CodegenTarget::AmdGcn(arch) => match arch.tensor_core {
                AmdTensorCore::None => Err(EmitRefusal::AmdMatrixUnit { arch }.into()),
                AmdTensorCore::Rdna3Wmma => {
                    self.emit_wmma_store_amdgcn(dtype, tile, stride, src, w)
                }
                AmdTensorCore::CdnaMfma => self.emit_mfma_store_global(tile, stride, src, w),
            },
            CodegenTarget::Nvptx => self.emit_wmma_store_nvptx(dtype, tile, stride, src, w),
            CodegenTarget::AieCore => self.emit_wmma_store_aie(tile, stride, src, w),
        }
    }

    /// NVPTX accumulator store to a global tile (row-major) under [`poot_target::LaneMap::NvptxM16N8K16`].
    pub(super) fn emit_wmma_store_nvptx(
        &mut self,
        dtype: WmmaDtype,
        tile: &Place,
        stride: u32,
        src: Local,
        w: &mut String,
    ) -> Result<(), EmitError> {
        let (ptr, _, addr) = self.element_ptr(tile, w)?;
        let ptr_ty = if addr == 0 {
            "ptr".to_string()
        } else {
            format!("ptr addrspace({addr})")
        };
        self.emit_wmma_store_acc_nvptx(
            dtype,
            FragmentMajor::Row,
            StridedTile {
                ptr_ty: &ptr_ty,
                ptr: &ptr,
                stride,
            },
            src,
            w,
        )
    }

    /// Store the NVPTX accumulator (`<8 x float>` or `<8 x i32>`) `src` to `tile` in tile layout
    /// `major`, element `ev` of this lane at its [`poot_target::LaneMap::NvptxM16N8K16`] coordinate.
    fn emit_wmma_store_acc_nvptx(
        &mut self,
        dtype: WmmaDtype,
        major: FragmentMajor,
        tile: StridedTile<'_>,
        src: Local,
        w: &mut String,
    ) -> Result<(), EmitError> {
        let StridedTile {
            ptr_ty,
            ptr,
            stride,
        } = tile;
        let elem_llty = Self::acc_elem_llty(dtype);
        let vec_llty = Self::acc_vec_llty(dtype);
        let (src_val, _) = self.load_place(&Place::local(src), w)?;
        let (group, tid2) = self.nvptx_acc_lane_parts(w);
        let us = self.usize_llty();
        for ev in 0..accumulator_map::ELEMENTS_PER_LANE {
            let v = self.fresh();
            let _ = writeln!(w, "  {v} = extractelement {vec_llty} {src_val}, i32 {ev}");
            let offset = self.nvptx_acc_offset(ev, &group, &tid2, major, stride, w);
            let offset_us = self.nvptx_i32_as_usize(&offset, w);
            let addr = self.fresh();
            let _ = writeln!(
                w,
                "  {addr} = getelementptr {elem_llty}, {ptr_ty} {ptr}, {us} {offset_us}"
            );
            let _ = writeln!(w, "  store {elem_llty} {v}, {ptr_ty} {addr}, align 4");
        }
        Ok(())
    }

    /// AMDGPU WMMA store to a global tile (row-major): each wave32 lane stores its 8 accumulator
    /// elements at the position the declared [`accumulator_map`] gives (lanes 0-15 the even rows,
    /// lanes 16-31 the odd).
    pub(super) fn emit_wmma_store_amdgcn(
        &mut self,
        dtype: WmmaDtype,
        tile: &Place,
        stride: u32,
        src: Local,
        w: &mut String,
    ) -> Result<(), EmitError> {
        let (base_ptr, elem_llty, addr) = self.element_ptr(tile, w)?;
        let gptr = self.wmma_generic_ptr(&base_ptr, addr, w);
        self.emit_wmma_store_acc_amdgcn(
            dtype,
            FragmentMajor::Row,
            stride,
            AmdTilePtr::generic(&gptr, &elem_llty),
            src,
            w,
        )
    }

    /// Store the accumulator `src` to `tile` in tile layout `major`, element `i` of this lane at the
    /// [`accumulator_map`] position.
    fn emit_wmma_store_acc_amdgcn(
        &mut self,
        dtype: WmmaDtype,
        major: FragmentMajor,
        stride: u32,
        tile: AmdTilePtr<'_>,
        src: Local,
        w: &mut String,
    ) -> Result<(), EmitError> {
        let AmdTilePtr {
            ptr_ty,
            ptr,
            elem: elem_llty,
        } = tile;
        let vec_llty = Self::acc_vec_llty(dtype);
        let (src_val, _) = self.load_place(&Place::local(src), w)?;
        let (half, col) = self.amdgcn_acc_lane_parts(w);
        let us = self.usize_llty();
        for i in 0..accumulator_map::ELEMENTS_PER_LANE {
            let v = self.fresh();
            let _ = writeln!(w, "  {v} = extractelement {vec_llty} {src_val}, i32 {i}");
            let offset = self.amdgcn_acc_offset(i, &half, &col, major, stride, w);
            let offset_us = self.fresh();
            let _ = writeln!(w, "  {offset_us} = zext i32 {offset} to {us}");
            let addr_i = self.fresh();
            let _ = writeln!(
                w,
                "  {addr_i} = getelementptr {elem_llty}, {ptr_ty} {ptr}, {us} {offset_us}"
            );
            let _ = writeln!(w, "  store {elem_llty} {v}, {ptr_ty} {addr_i}");
        }
        Ok(())
    }

    /// Store the accumulator fragment to a workgroup-local (LDS) `array`: the tile's first element
    /// at index `base`, tile layout `major`.
    #[expect(
        clippy::too_many_arguments,
        reason = "a WMMA fragment emitter: role, dtype, shape, memory operand, stride, destination and the output writer are independent emission inputs"
    )]
    pub(super) fn emit_wmma_store_lds(
        &mut self,
        dtype: poot_kernel_ir::WmmaDtype,
        shape: WmmaShape,
        array: u8,
        base: &Operand,
        major: FragmentMajor,
        stride: u32,
        src: Local,
        w: &mut String,
    ) -> Result<(), EmitError> {
        self.wmma_check_target(dtype, shape)?;
        self.check_wmma_lds_accumulator_array(array, dtype)?;
        match self.target {
            CodegenTarget::AieCore => Err(AieCoreGap::WorkgroupMemory.into()),
            CodegenTarget::SpirvVulkan => {
                self.emit_wmma_store_lds_coopmat(array, base, major, stride, src, w)
            }
            CodegenTarget::AmdGcn(arch) => {
                let (ptr, elem) = self.lds_tile_ptr(array, base, w)?;
                let acc_elem = if self.body.workgroup_locals[array as usize].elem_ty == Ty::U32 {
                    Self::acc_elem_llty(dtype)
                } else {
                    &elem
                };
                match arch.tensor_core {
                    AmdTensorCore::None => Err(EmitRefusal::AmdMatrixUnit { arch }.into()),
                    AmdTensorCore::Rdna3Wmma => self.emit_wmma_store_acc_amdgcn(
                        dtype,
                        major,
                        stride,
                        AmdTilePtr::lds(&ptr, acc_elem),
                        src,
                        w,
                    ),
                    AmdTensorCore::CdnaMfma => self.emit_mfma_store_acc(
                        major,
                        stride,
                        AmdTilePtr::lds(&ptr, acc_elem),
                        src,
                        w,
                    ),
                }
            }
            CodegenTarget::Nvptx => {
                let (ptr, _) = self.lds_tile_ptr(array, base, w)?;
                self.emit_wmma_store_acc_nvptx(
                    dtype,
                    major,
                    StridedTile {
                        ptr_ty: "ptr addrspace(3)",
                        ptr: &ptr,
                        stride,
                    },
                    src,
                    w,
                )
            }
        }
    }

    /// Seed a zero-valued f32 accumulator fragment (card 154; every target, card 530). SPIR-V builds it
    /// through `OpCompositeConstruct` (no addressable components to zero directly); AMDGCN/NVPTX store a
    /// plain `zeroinitializer` aggregate/vector constant into the alloca - no device instruction, the
    /// fragment starts as literal zero bits.
    pub(super) fn emit_wmma_zero(
        &mut self,
        dtype: poot_kernel_ir::WmmaDtype,
        shape: WmmaShape,
        dst: Local,
        w: &mut String,
    ) -> Result<(), EmitError> {
        self.wmma_check_target(dtype, shape)?;
        if self.target == CodegenTarget::SpirvVulkan {
            return self.emit_wmma_zero_coopmat(dst, w);
        }
        let llty = self.local_llty(dst)?;
        self.store_place(&Place::local(dst), "zeroinitializer", &llty, w)
    }

    /// addrspacecast a (global/shared) pointer to generic (addrspace 0) for the wmma `.p0` intrinsics; a
    /// no-op string if already generic.
    pub(super) fn wmma_generic_ptr(&mut self, ptr: &str, addr: u32, w: &mut String) -> String {
        if addr == 0 {
            return ptr.to_string();
        }
        let g = self.fresh();
        let _ = writeln!(
            w,
            "  {g} = addrspacecast ptr addrspace({addr}) {ptr} to ptr"
        );
        g
    }
}

/// A tile's base pointer for the AMDGCN fragment loads and stores: the pointer value, its address space
/// (`ptr` for generic/global, `ptr addrspace(3)` for LDS) and the tile's element LLVM type.
#[derive(Clone, Copy)]
pub(super) struct AmdTilePtr<'p> {
    pub(super) ptr_ty: &'static str,
    pub(super) ptr: &'p str,
    pub(super) elem: &'p str,
}

impl<'p> AmdTilePtr<'p> {
    /// A generic (flat) pointer, as the global tile paths use.
    pub(super) fn generic(ptr: &'p str, elem: &'p str) -> Self {
        Self {
            ptr_ty: "ptr",
            ptr,
            elem,
        }
    }

    /// A workgroup-local (LDS, `addrspace(3)`) pointer.
    pub(super) fn lds(ptr: &'p str, elem: &'p str) -> Self {
        Self {
            ptr_ty: "ptr addrspace(3)",
            ptr,
            elem,
        }
    }
}

/// A strided tile base pointer: the pointer's LLVM address-space type (`ptr`, `ptr addrspace(1)`,
/// or `ptr addrspace(3)`), its SSA value, and element row/col stride.
#[derive(Clone, Copy)]
pub(super) struct StridedTile<'p> {
    pub(super) ptr_ty: &'p str,
    pub(super) ptr: &'p str,
    pub(super) stride: u32,
}
