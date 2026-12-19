use std::fmt::Write as _;

use super::{
    AIE_CORE_PROLOGUE, AIE_CORE_PROLOGUE_DECL, AieCoreGap, BTreeSet, BlockId, Body, CodegenTarget,
    EmitError, EmitRefusal, Emitter, Local, MemoryOrdering, MemoryScope, Operand, Place, Statement,
    Terminator, Ty, align_of, async_copy::AsyncCopySpec, nvptx_dynamic_shared_bytes,
    nvptx_lds_layout, wmma::MmaOperands,
};

/// The LLVM integer type of `usize` on `target`: `i32` on SPIR-V for Vulkan and the AIE core, `i64` on NVPTX,
/// OpenCL-flavoured SPIR-V and AMDGPU (the flat kernarg ABI declares lengths as `i64`, see `emit_signature`).
/// Every element and `u32`-word offset a kernel computes in `usize` is this wide, so a `u32` here wraps a
/// word index past `u32::MAX` (a packed source past ~16 GiB). The planner reads the same fact as
/// [`poot_target::Backend::index_bits`], and a test keeps the two equal.
pub(super) fn usize_llty_of(target: CodegenTarget) -> &'static str {
    match target {
        CodegenTarget::SpirvVulkan | CodegenTarget::AieCore => "i32",
        CodegenTarget::Nvptx | CodegenTarget::AmdGcn(_) => "i64",
    }
}

impl<'a> Emitter<'a> {
    pub(super) fn new(body: &'a Body, target: CodegenTarget, error_accum: Option<Local>) -> Self {
        Emitter {
            body,
            target,
            out: String::new(),
            tmp: 0,
            declares: BTreeSet::new(),
            uses_len: false,
            error_accum,
            strictfp_needed: false,
            block: 0,
            loops_not_unrolled: false,
        }
    }

    pub(super) fn fresh(&mut self) -> String {
        let t = format!("%t{}", self.tmp);
        self.tmp += 1;
        t
    }

    // ---- type lowering -------------------------------------------------------------------------

    /// LLVM scalar type for a poot scalar `Ty`. `usize` is i32 on SPIR-V, i64 on NVPTX.
    pub(super) fn scalar_llty(&self, ty: &Ty) -> Result<String, EmitError> {
        Ok(match ty {
            Ty::Bool => "i1".into(),
            Ty::I32 | Ty::U32 => "i32".into(),
            Ty::Usize => self.usize_llty().into(),
            Ty::F16 => "half".into(),
            // The LLVM SPIR-V backend rejects `bfloat` without SPV_KHR_bfloat16, which the Vulkan target does
            // not implement (spec 024 probe). Reject with a diagnostic instead of an opaque llc error; the
            // SPIR-V/wgpu path stays f32/f16.
            Ty::BF16 => match self.target {
                CodegenTarget::Nvptx => "bfloat".into(),
                CodegenTarget::SpirvVulkan => {
                    return Err(EmitRefusal::Bf16OnSpirv.into());
                }
                // The AIE core loads, stores and converts bf16, and multiplies it in a matrix fragment; every
                // scalar operator over it is refused (`refuse_aie_bf16_operator`). A float converts once, as
                // `AIE_CORE_PROLOGUE` set it (Peano's scalar `fptrunc` is the vector unit's conversion); an
                // integer converts through f32 first, so one above 2^24 rounds twice.
                CodegenTarget::AieCore => "bfloat".into(),
                // AMDGPU (gfx1151) supports bf16 via WMMA (card 110). The backend accepts `bfloat` on GFX11+; ocml bf16
                // arithmetic is absent, but WMMA does not need it.
                CodegenTarget::AmdGcn(_) => "bfloat".into(),
            },
            Ty::F32 => "float".into(),
            Ty::F64 => "double".into(),
            // spec 134 P1: `Ty::Vec` lowers to an LLVM `<lanes x elem>` on SpirvVulkan (the vector-typed-resource path,
            // `spirv_buf`), NVPTX (`ld.global.v4`) and AMDGCN (`global_load_dwordx4`); the AIE core has no vector types, so
            // an un-lowered vector rvalue is rejected by name instead of reaching its llc.
            Ty::Vec { elem, lanes } => match self.target {
                CodegenTarget::SpirvVulkan | CodegenTarget::Nvptx | CodegenTarget::AmdGcn(_) => {
                    let inner = self.scalar_llty(elem)?;
                    format!("<{lanes} x {inner}>")
                }
                CodegenTarget::AieCore => {
                    return Err(EmitRefusal::VectorOnAieCore {
                        elem: (**elem).clone(),
                        lanes: *lanes,
                    }
                    .into());
                }
            },
            other => return Err(EmitRefusal::ScalarType { ty: other.clone() }.into()),
        })
    }

    /// The body's `usize` type: the target's own ([`usize_llty_of`]), or i32 for a body the planner narrowed on
    /// a target that lowers that ([`crate::CodegenSupport::narrow_index`]).
    pub(super) fn usize_llty(&self) -> &'static str {
        if self.narrowed() {
            "i32"
        } else {
            usize_llty_of(self.target)
        }
    }

    /// Whether this body's `usize` is i32 on a target whose own index type is i64.
    pub(super) fn narrowed(&self) -> bool {
        matches!(self.body.index_width, poot_kernel_ir::IndexWidth::U32(_))
            && crate::capability(self.target).narrow_index
    }

    /// The `atomicrmw` syncscope prefix (with trailing space) spliced in before the ordering keyword, per target.
    /// SpirvVulkan needs an explicit `syncscope("device")`: without one, LLVM's SPIR-V backend emits `OpAtomic*`'s
    /// Memory Scope as `CrossDevice` (0), which `spirv-val --target-env vulkan1.3` rejects
    /// (VUID-StandaloneSpirv-None-04638). `syncscope("device")` emits `Device` (1), which validates and is the
    /// right scope (card 147 probe: integer `atomicrmw add` and float `atomicrmw fadd`, via `llc` + `spirv-dis`).
    /// NVPTX/AMDGCN keep the default (SYSTEM scope), which `atom.global.*` / `global_atomic_*` already lower
    /// correctly.
    pub(super) fn atomic_syncscope(&self) -> &'static str {
        match self.target {
            CodegenTarget::SpirvVulkan => "syncscope(\"device\") ",
            CodegenTarget::Nvptx | CodegenTarget::AmdGcn(_) | CodegenTarget::AieCore => "",
        }
    }

    /// The `atomicrmw` syncscope prefix (with trailing space) for an atomic on workgroup-local (LDS, addrspace 3)
    /// memory. Only the workgroup's threads can reach LDS, so the ordering scope is the workgroup, not the device
    /// (`atomic_syncscope`): the target's workgroup scope name is the one `fence_syncscope` gives
    /// `MemoryScope::Workgroup`. AieCore keeps the default scope, as for every other atomic on it.
    pub(super) fn workgroup_atomic_syncscope(&self) -> String {
        match self.target {
            CodegenTarget::AieCore => String::new(),
            CodegenTarget::Nvptx | CodegenTarget::AmdGcn(_) | CodegenTarget::SpirvVulkan => {
                format!(
                    "syncscope(\"{}\") ",
                    self.fence_syncscope(MemoryScope::Workgroup)
                )
            }
        }
    }

    /// The `fence` syncscope name (bare, no quotes) for `scope` on this target (spec 138 Phase 2; directed `llc`
    /// probes on LLVM 22.1.5):
    ///
    /// - NVPTX names scopes by hardware granularity: `"block"` (not `"workgroup"`, which is a fatal `LLVM ERROR:
    ///   NVPTX backend does not support syncscope "workgroup"`) lowers to `fence.acq_rel.cta`; `"device"` lowers to
    ///   `fence.acq_rel.gpu`, tighter than the unscoped default (`fence.acq_rel.sys`: host + every peer device), so
    ///   every NVPTX fence gets an explicit syncscope.
    /// - AMDGCN uses `"workgroup"` for the LDS-fence-before-barrier idiom (see the `Barrier` terminator's
    ///   `CodegenTarget::AmdGcn` arm); the device-scope name is `"agent"` (card 106's ROCm HSA precedent). On a single-GPU
    ///   gfx1151 it lowers to the same `buffer_gl1_inv`+`buffer_gl0_inv` pair as the unscoped default.
    /// - SpirvVulkan: `"workgroup"` makes the backend emit `OpMemoryBarrier`'s Memory Scope as `Workgroup` (2) and
    ///   `"device"` as `Device` (1). Without a syncscope the scope operand is `OpConstantNull` = `CrossDevice` (0),
    ///   invalid on Vulkan without `VulkanMemoryModel` (the same defect and fix as `atomic_syncscope`), so no
    ///   binary-rewrite postprocess is needed. This resolves spec 138's FR-008/S1: always pass an explicit
    ///   syncscope.
    pub(super) fn fence_syncscope(&self, scope: MemoryScope) -> &'static str {
        match (self.target, scope) {
            (CodegenTarget::Nvptx, MemoryScope::Workgroup) => "block",
            (CodegenTarget::Nvptx, MemoryScope::Device) => "device",
            (CodegenTarget::AmdGcn(_), MemoryScope::Workgroup) => "workgroup",
            (CodegenTarget::AmdGcn(_), MemoryScope::Device) => "agent",
            (CodegenTarget::SpirvVulkan, MemoryScope::Workgroup) => "workgroup",
            (CodegenTarget::SpirvVulkan, MemoryScope::Device) => "device",
            // AieCore never reaches here - Statement::Fence rejects it before calling this.
            (CodegenTarget::AieCore, _) => "singlethread",
        }
    }

    /// The alloca'd LLVM type for `l`. A matrix fragment (cards 530/663) takes its physical type from its
    /// declared [`Ty::Fragment`] (`wmma::fragment_llty`) instead of a scalar size; every other local uses
    /// its declared scalar `Ty`.
    pub(super) fn local_llty(&self, l: Local) -> Result<String, EmitError> {
        match &self.body.locals[l.index as usize].ty {
            Ty::Fragment(fragment) => self.fragment_llty(*fragment),
            other => self.scalar_llty(other),
        }
    }

    pub(super) fn is_param(&self, l: Local) -> bool {
        l.index >= 1 && l.index <= self.body.param_count
    }

    /// The element `Ty` of a slice param local (`Ref{ Slice(elem) }`).
    pub(super) fn slice_elem(&self, l: Local) -> Result<Ty, EmitError> {
        match &self.body.locals[l.index as usize].ty {
            Ty::Ref { pointee, .. } => match &**pointee {
                Ty::Slice(elem) => Ok((**elem).clone()),
                other => Err(EmitRefusal::ParamPointee {
                    pointee: other.clone(),
                }
                .into()),
            },
            other => Err(EmitRefusal::ParamType { ty: other.clone() }.into()),
        }
    }

    /// Whether slice param `l` is a `&mut [T]`. A SPIR-V buffer is declared `NonWritable` exactly when its
    /// param is a shared slice, so WebGPU's rule on overlapping writable bindings never applies to a
    /// kernel's inputs (POOT-1575).
    pub(super) fn param_writable(&self, l: Local) -> bool {
        matches!(
            self.body.locals[l.index as usize].ty,
            Ty::Ref { mutable: true, .. }
        )
    }

    // ---- driver --------------------------------------------------------------------------------

    pub(super) fn run(&mut self) -> Result<(), EmitError> {
        // params must be slices for now (by-value scalar params are a later addition).
        for p in self.body.params() {
            self.slice_elem(p)?;
        }
        // Emit the body into a temporary so the header/footer, which depend on declares + uses_len found during
        // emission, can be written around it.
        let mut block_ir = String::new();
        // entry block: handles (spirv) + allocas + jump to bb0.
        self.emit_entry(&mut block_ir)?;
        for (i, _) in self.body.blocks.iter().enumerate() {
            self.emit_block(BlockId { index: i as u32 }, &mut block_ir)?;
        }

        self.emit_header();
        self.emit_lds_globals()?;
        self.emit_constant_table_globals()?;
        self.emit_signature();
        self.out.push_str(&block_ir);
        self.out.push_str("}\n\n");
        self.emit_footer();
        Ok(())
    }

    pub(super) fn emit_header(&mut self) {
        match self.target {
            CodegenTarget::SpirvVulkan => {
                self.out.push_str(
                    "target datalayout = \"e-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-n8:16:32:64-G10\"\n",
                );
                self.out
                    .push_str("target triple = \"spirv-unknown-vulkan1.3-compute\"\n\n");
                // Resource name constants (handlefrombinding needs a non-null name or llc crashes); they follow
                // datalayout/triple, matching the clang reference order.
                let slots = self.body.param_count
                    + if self.uses_len { 1 } else { 0 }
                    + if self.error_accum.is_some() { 1 } else { 0 };
                for b in 0..slots {
                    let n = b as usize;
                    let len = "buf".len() + n.to_string().len() + 1;
                    let _ = writeln!(
                        self.out,
                        "@.pn{b} = private unnamed_addr constant [{len} x i8] c\"buf{b}\\00\", align 1"
                    );
                }
                self.out.push('\n');
            }
            CodegenTarget::Nvptx => {
                self.out
                    .push_str("target triple = \"nvptx64-nvidia-cuda\"\n\n");
            }
            // AIE core: no datalayout/triple in the IR text; Peano supplies them from `--march=aie2p` (plain scalar IR
            // with no triple lowers cleanly). A comment marks the target.
            CodegenTarget::AieCore => {
                self.out
                    .push_str("; poot AIE-core kernel (lowered by Peano, llc --march=aie2p)\n\n");
            }
            // AMDGPU: the standard amdgcn datalayout (what clang and the ROCm LLVM fork emit for
            // `-mtriple=amdgcn-amd-amdhsa`). The `A5` and `G1` tokens set the alloca and global address spaces; without a
            // datalayout the backend rejects pointer GEPs that lack a datalayout-compliant element stride. The triple is
            // matched in `llc_args()`.
            CodegenTarget::AmdGcn(_) => {
                self.out.push_str("target datalayout = \"e-p:64:64-p1:64:64-p2:32:32-p3:32:32-p4:64:64-p5:32:32-p6:32:32-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-v2048:2048-n32:64-S32-A5-G1-ni:7:8:9\"\n");
                self.out
                    .push_str("target triple = \"amdgcn-amd-amdhsa\"\n\n");
            }
        }
    }

    /// Whether this body uses opt-in NVPTX dynamic shared memory (`@__poot_dyn_lds`) because its aligned
    /// `workgroup_locals` footprint exceeds the 48 KiB static `.shared` ceiling.
    pub(super) fn uses_nvptx_dynamic_lds(&self) -> bool {
        self.target == CodegenTarget::Nvptx && nvptx_dynamic_shared_bytes(self.body) > 0
    }

    /// Element pointer in workgroup-local (`addrspace(3)`) array `array` at element index `idx_val`, and the
    /// array's scalar LLVM element type. Indexes `@__poot_dyn_lds` at the array's 16-byte-aligned byte offset
    /// when NVPTX dynamic shared memory is active, or the static `@{name}_lds{array}` global otherwise.
    pub(super) fn lds_elem_ptr(
        &mut self,
        array: u8,
        idx_val: &str,
        w: &mut String,
    ) -> Result<(String, String), EmitError> {
        let decl = &self.body.workgroup_locals[array as usize];
        let (n, elem) = (decl.len, self.scalar_llty(&decl.elem_ty)?);
        let us = self.usize_llty();
        let p = self.fresh();
        if self.uses_nvptx_dynamic_lds() {
            let (offsets, _) = nvptx_lds_layout(self.body);
            let byte_off = offsets[array as usize];
            let base = if byte_off == 0 {
                "@__poot_dyn_lds".to_string()
            } else {
                let b = self.fresh();
                let _ = writeln!(
                    w,
                    "  {b} = getelementptr i8, ptr addrspace(3) @__poot_dyn_lds, {us} {byte_off}"
                );
                b
            };
            let _ = writeln!(
                w,
                "  {p} = getelementptr {elem}, ptr addrspace(3) {base}, {us} {idx_val}"
            );
        } else {
            let name = self.body.name.clone();
            let _ = writeln!(
                w,
                "  {p} = getelementptr [{n} x {elem}], ptr addrspace(3) @{name}_lds{array}, {us} 0, {us} {idx_val}"
            );
        }
        Ok((p, elem))
    }

    /// Module-scope workgroup-local (LDS) arrays, one `addrspace(3)` global per declaration (or one
    /// `@__poot_dyn_lds` external dynamic shared-memory symbol on NVPTX when total aligned size exceeds
    /// 48 KiB). The LLVM SPIR-V backend lowers `addrspace(3)` to an `OpVariable ... Workgroup`; NVPTX lowers
    /// it to `.shared` (or `.extern .shared`). Emitted before `define` so the kernel body can `getelementptr`
    /// into them.
    pub(super) fn emit_lds_globals(&mut self) -> Result<(), EmitError> {
        if self.body.workgroup_locals.is_empty() {
            return Ok(());
        }
        // GPU workgroup memory (LDS / .shared / Workgroup) is uninitialized at kernel launch across every
        // target, and AMDGPU LLVM rejects `zeroinitializer` for addrspace(3) globals ("unsupported initializer
        // for address space"). Emit `undef` uniformly across AMDGCN, NVPTX and SPIR-V so NVPTX/Vulkan do not
        // zero-initialize LDS or mask uninitialized-LDS bugs.
        let init = match self.target {
            CodegenTarget::AieCore => return Err(AieCoreGap::WorkgroupMemory.into()),
            CodegenTarget::AmdGcn(_) | CodegenTarget::Nvptx | CodegenTarget::SpirvVulkan => "undef",
        };
        if self.uses_nvptx_dynamic_lds() {
            for decl in &self.body.workgroup_locals {
                let _ = self.scalar_llty(&decl.elem_ty)?;
            }
            self.out
                .push_str("@__poot_dyn_lds = external addrspace(3) global [0 x i8], align 16\n\n");
            return Ok(());
        }
        for (i, decl) in self.body.workgroup_locals.iter().enumerate() {
            let elem = self.scalar_llty(&decl.elem_ty)?;
            let _ = writeln!(
                self.out,
                "@{}_lds{i} = internal addrspace(3) global [{} x {elem}] {init}, align 16",
                self.body.name, decl.len
            );
        }
        self.out.push('\n');
        Ok(())
    }

    /// The LLVM address space a constant table lives in, per target: the backend's constant space on
    /// AMDGPU (`addrspace(4)`), the global space on NVPTX (`addrspace(1)`), and
    /// the Private storage class on Vulkan SPIR-V (`addrspace(10)`), whose `OpVariable` initializer is the table.
    /// Vulkan has no constant memory a shader can index dynamically by other means.
    ///
    /// NVPTX's `.const` space is served by the constant cache, which broadcasts one address per
    /// warp and replays the load once per distinct address: a table every lane indexes by its own
    /// decoded code (the lattice grids of the i-quants) serializes up to 32-fold. An initialized
    /// `.global` read is a parallel `ld.global.nc` through the L1/texture path.
    pub(super) fn constant_table_addrspace(&self) -> Result<u32, EmitError> {
        match self.target {
            CodegenTarget::AmdGcn(_) => Ok(4),
            CodegenTarget::Nvptx => Ok(1),
            CodegenTarget::SpirvVulkan => Ok(10),
            CodegenTarget::AieCore => Err(AieCoreGap::ConstantTables.into()),
        }
    }

    /// Module-scope constant tables, one initialized global per declaration, indexed by
    /// [`Rvalue::ConstantTableRead`]. Emitted before `define`, like the LDS arrays.
    pub(super) fn emit_constant_table_globals(&mut self) -> Result<(), EmitError> {
        if self.body.constant_tables.is_empty() {
            return Ok(());
        }
        let space = self.constant_table_addrspace()?;
        // Vulkan's Private storage class is a variable, not a constant, in SPIR-V; the others are
        // read-only constants.
        let kind = match self.target {
            CodegenTarget::SpirvVulkan => "global",
            _ => "constant",
        };
        for (i, table) in self.body.constant_tables.iter().enumerate() {
            let words: Vec<String> = table
                .words
                .iter()
                .map(|&word| format!("i32 {}", word as i32))
                .collect();
            let _ = writeln!(
                self.out,
                "@{}_ct{i} = internal unnamed_addr addrspace({space}) {kind} [{} x i32] [{}], align 16",
                self.body.name,
                table.words.len(),
                words.join(", ")
            );
        }
        self.out.push('\n');
        Ok(())
    }

    pub(super) fn emit_signature(&mut self) {
        match self.target {
            CodegenTarget::SpirvVulkan => {
                self.out.push_str("define void @main() #0 {\n");
            }
            CodegenTarget::Nvptx => {
                let mut args = Vec::new();
                for p in self.body.params() {
                    args.push(format!("ptr addrspace(1) %p{}, i64 %n{}", p.index, p.index));
                }
                let attr = self.strictfp_attr_suffix();
                let [x, y, z] = self.body.workgroup_size;
                // The body's workgroup is the largest block it is launched with: without the bound, ptxas
                // budgets registers for a 1024-thread block and spills a register-tiled body.
                let _ = writeln!(
                    self.out,
                    "define ptx_kernel void @{}({}) \"nvvm.maxntid\"=\"{x},{y},{z}\"{attr} {{",
                    self.body.name,
                    args.join(", ")
                );
            }
            // AIE core: a plain `extern "C"`-shape function the IRON harness links by symbol name, with flat `ptr` args
            // (default addrspace), i32 lengths (32-bit core), and no `ptx_kernel` cc. IRON's `external_func` binds the
            // ObjectFifo-acquired buffers to it (bare-pointer ABI).
            CodegenTarget::AieCore => {
                let mut args = Vec::new();
                for p in self.body.params() {
                    args.push(format!("ptr %p{}, i32 %n{}", p.index, p.index));
                }
                let _ = writeln!(
                    self.out,
                    "define void @{}({}) {{",
                    self.body.name,
                    args.join(", ")
                );
            }
            // AMDGPU M1 deliberately mirrors NVPTX: the kernel takes `(ptr addrspace(1), i64)` per slice. AMDGPU's
            // idiomatic ABI is a single flat kernarg buffer pointer (`@llvm.amdgcn.kernarg.segment.ptr`) with each scalar
            // at a fixed byte offset; that is needed once the per-op executor mixes pointers, scalars, and i32 shape
            // metadata (M2). M1 handles only the elementwise add case (3 slices of `ptr addrspace(1)` + `i64` length).
            // The `amdgpu_kernel` calling conv marks the symbol as an HSA kernel (`STT_AMDGPU_HSA_KERNEL` after
            // lowering).
            CodegenTarget::AmdGcn(_) => {
                let mut args = Vec::new();
                for p in self.body.params() {
                    args.push(format!("ptr addrspace(1) %p{}, i64 %n{}", p.index, p.index));
                }
                let attr = self.strictfp_attr_suffix();
                // The body's workgroup is the largest it is launched with: without the bound, the AMDGPU
                // backend budgets registers for a 1024-lane workgroup (192 VGPRs on gfx11) and spills a
                // register-tiled body to scratch.
                let lanes: u32 = self.body.workgroup_size.iter().product();
                let _ = writeln!(
                    self.out,
                    "define amdgpu_kernel void @{}({}) \"amdgpu-flat-work-group-size\"=\"1,{lanes}\"{attr} {{",
                    self.body.name,
                    args.join(", ")
                );
            }
        }
    }

    /// The ` #0` suffix `emit_signature` and `emit_binop_no_contract` append to a Nvptx/AmdGcn `define`
    /// or constrained-intrinsic call when the body needs `strictfp` (card 628); empty otherwise, and empty
    /// on every other target (SpirvVulkan's `#0`/`#1` are unrelated attribute groups; AieCore never emits
    /// `BinaryOpNoContract`).
    pub(super) fn strictfp_attr_suffix(&self) -> &'static str {
        if self.strictfp_needed { " #0" } else { "" }
    }

    pub(super) fn emit_entry(&mut self, w: &mut String) -> Result<(), EmitError> {
        w.push_str("entry:\n");
        if self.target == CodegenTarget::AieCore {
            let _ = writeln!(w, "  {AIE_CORE_PROLOGUE}");
            self.declares.insert(AIE_CORE_PROLOGUE_DECL.to_string());
        }
        // SPIR-V: bind a resource handle for each slice param (and the length buffer if used).
        if self.target == CodegenTarget::SpirvVulkan {
            for p in self.body.params() {
                let elem = self.param_bind_ty(p)?;
                let (bufty, mangle) = self.spirv_buf(&elem, self.param_writable(p))?;
                let _ = writeln!(
                    w,
                    "  %h{} = tail call {bufty} @llvm.spv.resource.handlefrombinding.{mangle}(i32 0, i32 {bind}, i32 1, i32 0, ptr nonnull @.pn{bind})",
                    p.index,
                    bind = p.index - 1
                );
                self.declares.insert(format!(
                    "declare {bufty} @llvm.spv.resource.handlefrombinding.{mangle}(i32, i32, i32, i32, ptr)"
                ));
                self.declares.insert(format!(
                    "declare ptr addrspace(11) @llvm.spv.resource.getpointer.p11.{mangle}({bufty}, i32)"
                ));
            }
            // Length handle: either `Rvalue::Len` slots or the X-thread extent for folded
            // `thread_index(X)` reconstruction (see `body_needs_length_buffer`).
            if self.body_needs_length_buffer() {
                self.uses_len = true;
                let bind = self.body.param_count;
                let (bufty, mangle) = self.spirv_len_buf();
                let _ = writeln!(
                    w,
                    "  %hlen = tail call {bufty} @llvm.spv.resource.handlefrombinding.{mangle}(i32 0, i32 {bind}, i32 1, i32 0, ptr nonnull @.pn{bind})"
                );
                self.declares.insert(format!(
                    "declare {bufty} @llvm.spv.resource.handlefrombinding.{mangle}(i32, i32, i32, i32, ptr)"
                ));
                self.declares.insert(format!(
                    "declare ptr addrspace(11) @llvm.spv.resource.getpointer.p11.{mangle}({bufty}, i32)"
                ));
            }
            // Error-word handle: one writable u32 slot, bound only when `debranch` gave this body a fault
            // accumulator (the pre-debranch body had a Trap: a failed Assert or a reached Unreachable),
            // right after the params and the length buffer if either used a slot (card 531c).
            // `Terminator::Return`'s SpirvVulkan lowering flushes the accumulator through `%herr`.
            if self.error_accum.is_some() {
                let bind = self.body.param_count
                    + if self.body_needs_length_buffer() {
                        1
                    } else {
                        0
                    };
                let (bufty, mangle) = self.spirv_buf(&Ty::U32, true)?;
                let _ = writeln!(
                    w,
                    "  %herr = tail call {bufty} @llvm.spv.resource.handlefrombinding.{mangle}(i32 0, i32 {bind}, i32 1, i32 0, ptr nonnull @.pn{bind})"
                );
                self.declares.insert(format!(
                    "declare {bufty} @llvm.spv.resource.handlefrombinding.{mangle}(i32, i32, i32, i32, ptr)"
                ));
                self.declares.insert(format!(
                    "declare ptr addrspace(11) @llvm.spv.resource.getpointer.p11.{mangle}({bufty}, i32)"
                ));
            }
        } else if self.body_uses_len() {
            self.uses_len = true; // nvptx: len is a kernel arg, nothing to bind here.
        }
        // Allocas for every non-param scalar local (skip _0 unit return, slice params, and reference/slice-typed
        // locals; an imported body's reborrow-alias temporaries are folded to their source param by normalize and
        // left unused here).
        for (idx, decl) in self.body.locals.iter().enumerate() {
            let l = Local { index: idx as u32 };
            if l.index == 0
                || self.is_param(l)
                || decl.ty == Ty::Unit
                || matches!(decl.ty, Ty::Ref { .. } | Ty::Slice(_))
            {
                continue;
            }
            // A fixed-size private array (flash attention's o[D] accumulator) is `alloca [N x elem]`. The LLVM SPIR-V
            // backend crashes on a dynamically-indexed private array (poot-legacy spec-076), so such a kernel is
            // NVPTX-only; reject it on SpirvVulkan with a named diagnostic.
            if let Ty::Array { elem, len } = &decl.ty {
                if matches!(self.target, CodegenTarget::SpirvVulkan) {
                    return Err(EmitRefusal::PrivateArrayOnSpirv {
                        local: idx,
                        len: *len,
                    }
                    .into());
                }
                let elem_llty = self.scalar_llty(elem)?;
                if matches!(self.target, CodegenTarget::AmdGcn(_)) {
                    // AMDGPU IR requires allocas in addrspace(5) (private); the verifier rejects unadorned `alloca`s during
                    // `llvm-as`, so the alloca text needs the explicit space.
                    let _ = writeln!(w, "  %l{idx} = alloca [{len} x {elem_llty}], addrspace(5)");
                } else {
                    let _ = writeln!(w, "  %l{idx} = alloca [{len} x {elem_llty}]");
                }
                continue;
            }
            // A matrix-fragment handle (card 530) gets its real register-group aggregate/vector alloca type
            // here too, via `local_llty` (see its doc) - the same type `load_place`/`store_place` use.
            let llty = self.local_llty(l)?;
            if matches!(self.target, CodegenTarget::AmdGcn(_)) {
                let _ = writeln!(w, "  %l{} = alloca {llty}, addrspace(5)", idx);
            } else {
                let _ = writeln!(w, "  %l{} = alloca {llty}", idx);
            }
        }
        w.push_str("  br label %bb0\n");
        Ok(())
    }

    pub(super) fn emit_block(&mut self, id: BlockId, w: &mut String) -> Result<(), EmitError> {
        let block = &self.body.blocks[id.index as usize];
        self.block = id.index;
        let _ = writeln!(w, "bb{}:", id.index);
        // clone the small bits we need to avoid borrow conflicts with &mut self.
        let stmts = block.statements.clone();
        let term = block.terminator.clone();
        for s in &stmts {
            self.emit_statement(s, w)?;
        }
        self.emit_terminator(&term, w)?;
        Ok(())
    }

    pub(super) fn emit_statement(
        &mut self,
        s: &Statement,
        w: &mut String,
    ) -> Result<(), EmitError> {
        match s {
            Statement::Assign(place, rvalue) => {
                // Most rvalues ignore this; `VectorSplat`/`VectorLoad` read lanes/elem off the assignment target's declared
                // `Ty::Vec` (spec 134 P1), since a splat of a bare scalar operand has no other source.
                let dest_ty = self.body.locals[place.local.index as usize].ty.clone();
                let (val, llty) = self.emit_rvalue(rvalue, &dest_ty, w)?;
                self.store_place(place, &val, &llty, w)?;
                Ok(())
            }
            Statement::StorageLive(_) | Statement::StorageDead(_) => Ok(()), // no-op (allocas live whole fn)
            // spec 134 P1 (FR-001, write side): store a `Ty::Vec` operand as `lanes` contiguous elements at `place`'s
            // vector-group index; `vector_element_ptr` picks the vec4-typed resource declared for this param by
            // `param_bind_ty`.
            Statement::VectorStore { place, value } => {
                let vec_ty = self.operand_ty(value)?;
                let (v, llty) = self.operand(value, w)?;
                let (ptr, elem_llty, addrspace) = self.vector_element_ptr(place, &vec_ty, w)?;
                debug_assert_eq!(
                    llty, elem_llty,
                    "VectorStore operand llty must match the vector buffer element llty"
                );
                let align = align_of(&elem_llty);
                let _ = writeln!(
                    w,
                    "  store {elem_llty} {v}, ptr addrspace({addrspace}) {ptr}, align {align}"
                );
                Ok(())
            }
            Statement::WorkgroupLocalWrite { idx, value, array } => {
                let (i, _) = self.operand(idx, w)?;
                let (v, _) = self.operand(value, w)?;
                let (p, elem) = self.lds_elem_ptr(*array, &i, w)?;
                // card 045: a hardcoded `align 4` on 2-byte-elem (bf16) storage is UB and made the AMDGPU backend miscompile
                // bf16 scalar accesses to 0. The atomic LDS paths already use align_of(); this plain write/read pair was the
                // last place hardcoding it.
                let align = align_of(&elem);
                let _ = writeln!(w, "  store {elem} {v}, ptr addrspace(3) {p}, align {align}");
                Ok(())
            }
            Statement::WmmaLoad {
                role,
                dtype,
                shape,
                tile,
                stride,
                dst,
            } => self.emit_wmma_load(*role, *dtype, *shape, tile, *stride, *dst, w),
            Statement::WmmaMma {
                dtype,
                shape,
                a,
                b,
                c,
                dst,
            } => {
                let operands = MmaOperands {
                    a: *a,
                    b: *b,
                    accumulator: *c,
                    dst: *dst,
                };
                self.emit_wmma_mma(*dtype, *shape, operands, w)
            }
            Statement::WmmaStore {
                dtype,
                shape,
                tile,
                stride,
                src,
            } => self.emit_wmma_store(*dtype, *shape, tile, *stride, *src, w),
            Statement::WmmaZero { dtype, shape, dst } => {
                self.emit_wmma_zero(*dtype, *shape, *dst, w)
            }
            Statement::WmmaStoreLds {
                dtype,
                shape,
                array,
                base,
                major,
                stride,
                src,
            } => self.emit_wmma_store_lds(*dtype, *shape, *array, base, *major, *stride, *src, w),
            Statement::WmmaLoadLds {
                role,
                dtype,
                shape,
                array,
                base,
                major,
                stride,
                dst,
            } => self.emit_wmma_load_lds(
                *role, *dtype, *shape, *array, base, *major, *stride, *dst, w,
            ),
            Statement::WmmaPackS8 {
                which,
                layout,
                words,
                dst,
            } => self.emit_wmma_pack_s8(*which, *layout, words, *dst, w),
            Statement::WmmaElemRead { src, idx, dst } => {
                self.emit_wmma_elem_read(*src, *idx, *dst, w)
            }
            Statement::WmmaElemWrite { dst, idx, value } => {
                self.emit_wmma_elem_write(*dst, *idx, value, w)
            }
            // Spec 138 Phase 2: a scoped memory-ordering fence with no control-flow effect. AieCore is rejected here (in
            // `emit_statement`, not `emit_terminator`): a single AIE core has no other core to fence against (as for the
            // Barrier/CAS rejections). Every other target gets an explicit syncscope (see
            // `fence_syncscope`); an explicit `syncscope("device")` already emits a valid `Device` scope, so no SPIR-V
            // postprocess rewrite is needed (spec 138 FR-008, as for `atomic_syncscope`).
            Statement::Fence { scope, ordering } => {
                if self.target == CodegenTarget::AieCore {
                    return Err(AieCoreGap::MemoryFence.into());
                }
                let scope_kw = self.fence_syncscope(*scope);
                let ord_kw = match ordering {
                    MemoryOrdering::Acquire => "acquire",
                    MemoryOrdering::Release => "release",
                    MemoryOrdering::AcqRel => "acq_rel",
                };
                let _ = writeln!(w, "  fence syncscope(\"{scope_kw}\") {ord_kw}");
                Ok(())
            }
            // An instruction-scheduling boundary. AMDGCN: `sched.barrier` with an empty mask lets no instruction
            // cross it in the machine scheduler. No other target's compiler takes such an order from the IR
            // (NVPTX's `ptxas` schedules the PTX itself, a SPIR-V driver its own ISA, the AIE core runs one scalar
            // loop), and the boundary changes no value, so they emit nothing.
            Statement::SchedulingBoundary => {
                if matches!(self.target, CodegenTarget::AmdGcn(_)) {
                    self.declares
                        .insert("declare void @llvm.amdgcn.sched.barrier(i32 immarg)".into());
                    let _ = writeln!(w, "  call void @llvm.amdgcn.sched.barrier(i32 0)");
                }
                Ok(())
            }
            Statement::AsyncCopyGlobalToLds {
                dst_array,
                dst_idx,
                src,
                bytes,
                cache,
                predicate,
            } => self.emit_async_copy_global_to_lds(
                AsyncCopySpec {
                    dst_array: *dst_array,
                    dst_idx,
                    src,
                    bytes: *bytes,
                    cache: *cache,
                    predicate: predicate.as_ref(),
                },
                w,
            ),
            Statement::AsyncCommitGroup => self.emit_async_commit_group(w),
            Statement::AsyncWaitGroup { max_pending } => {
                self.emit_async_wait_group(*max_pending, w)
            }
        }
    }

    pub(super) fn emit_terminator(
        &mut self,
        t: &Terminator,
        w: &mut String,
    ) -> Result<(), EmitError> {
        match t {
            Terminator::Goto { target } => {
                // A branch to an earlier block closes a loop. AMDGCN: where the generator unrolled the body
                // itself, tell LLVM not to unroll it again (`Unrolling::Generator`).
                let owns_unrolling = matches!(self.target, CodegenTarget::AmdGcn(_))
                    && self.body.unrolling == poot_kernel_ir::Unrolling::Generator;
                if owns_unrolling && target.index <= self.block {
                    self.loops_not_unrolled = true;
                    let _ = writeln!(w, "  br label %bb{}, !llvm.loop !0", target.index);
                } else {
                    let _ = writeln!(w, "  br label %bb{}", target.index);
                }
                Ok(())
            }
            Terminator::Return => {
                // SpirvVulkan, when `debranch` gave this body a fault accumulator (card 531c): flush its
                // current value into the reserved error word before returning. Every `Return` needs this,
                // not just ones `debranch` itself introduced for an `Unreachable` site - an `Assert`'s
                // failure bit must reach the word even on the kernel's own, pre-existing early exits.
                if let Some(accum) = self.error_accum {
                    let (val, _) = self.operand(&Operand::Copy(Place::local(accum)), w)?;
                    let (bufty, mangle) = self.spirv_buf(&Ty::U32, true)?;
                    let p = self.fresh();
                    let _ = writeln!(
                        w,
                        "  {p} = tail call ptr addrspace(11) @llvm.spv.resource.getpointer.p11.{mangle}({bufty} %herr, i32 0)"
                    );
                    self.declares.insert(format!(
                        "declare ptr addrspace(11) @llvm.spv.resource.getpointer.p11.{mangle}({bufty}, i32)"
                    ));
                    let old = self.fresh();
                    let scope = self.atomic_syncscope();
                    let _ = writeln!(
                        w,
                        "  {old} = atomicrmw or ptr addrspace(11) {p}, i32 {val} {scope}monotonic, align 4"
                    );
                }
                w.push_str("  ret void\n");
                Ok(())
            }
            Terminator::SwitchInt { discr, targets } => {
                let (val, ty) = self.operand(discr, w)?;
                // 2-way bool guard shape (an i1 discr, value 0 -> branch, otherwise -> the other): a conditional branch, as
                // `guard()` emits and the corpus relies on.
                if ty == "i1" && targets.branches.len() == 1 && targets.branches[0].0 == 0 {
                    let els = targets.branches[0].1.index;
                    let then = targets.otherwise.index;
                    let _ = writeln!(w, "  br i1 {val}, label %bb{then}, label %bb{els}");
                    Ok(())
                } else {
                    // General multi-way switch on an integer discriminant (e.g. the M2 scheduler's per-task op dispatch): one
                    // `switch` instruction, `otherwise` is the default. NVPTX handles this directly; SPIR-V would need
                    // structurization, so multi-way switch kernels are NVPTX-only for now.
                    let _ = write!(
                        w,
                        "  switch {ty} {val}, label %bb{} [",
                        targets.otherwise.index
                    );
                    for (v, target) in &targets.branches {
                        let _ = write!(w, " {ty} {v}, label %bb{}", target.index);
                    }
                    let _ = writeln!(w, " ]");
                    Ok(())
                }
            }
            Terminator::ThreadIndexCall {
                destination,
                dim,
                target,
            } => {
                let v = self.emit_thread_index(*dim, w)?;
                // store into the destination local (usize-width).
                let llty = self.usize_llty().to_string();
                self.store_place(destination, &v, &llty, w)?;
                let _ = writeln!(w, "  br label %bb{}", target.index);
                Ok(())
            }
            Terminator::Barrier { target } => {
                // Workgroup-scope control + memory barrier. SPIR-V: OpControlBarrier via the spv intrinsic; NVPTX: bar.sync 0
                // via the nvvm intrinsic.
                match self.target {
                    CodegenTarget::SpirvVulkan => {
                        // The barrier must be `convergent` (attr group #1): otherwise LLVM's SPIR-V backend mis-places it relative to
                        // loop merge blocks, so a barrier inside a loop (e.g. the per-k-chunk barrier of a tiled GEMM) hangs or faults
                        // the GPU. Not a `tail` call: a barrier is never in tail position (a branch follows) and `tail` confuses the
                        // backend.
                        self.declares.insert(
                            "declare void @llvm.spv.group.memory.barrier.with.group.sync() #1"
                                .into(),
                        );
                        let _ = writeln!(
                            w,
                            "  call void @llvm.spv.group.memory.barrier.with.group.sync() #1"
                        );
                    }
                    CodegenTarget::Nvptx => {
                        self.declares
                            .insert("declare void @llvm.nvvm.barrier0()".into());
                        let _ = writeln!(w, "  call void @llvm.nvvm.barrier0()");
                    }
                    // A single AIE core has no workgroup to synchronize; a barrier is a GPU/SPMD construct. Reject by name:
                    // an AIE kernel must be a barrier-free sequential loop.
                    CodegenTarget::AieCore => {
                        return Err(AieCoreGap::Barrier.into());
                    }
                    // AMDGPU: `@llvm.amdgcn.s.barrier` lowers to `s_barrier`, which synchronizes wave execution but does not by
                    // itself guarantee cross-wave LDS memory visibility. Without an `s_waitcnt lgkmcnt(0)` before the barrier, one
                    // wave's LDS stores may not be visible to another wave after it: a data race when more than one wave does
                    // cross-wave LDS communication (e.g. GEMV_WIDTH=128 = 4 wave32s on gfx1151; the Q6_K dequant_gemv_lds LDS-tree
                    // combine was nondeterministic, cards 171/174). A `fence syncscope("workgroup") release` before the barrier
                    // makes the AMDGPU backend insert that waitcnt, so every SPMD wave has completed its LDS writes once any wave
                    // passes the shared barrier. A matching `acquire` fence after the barrier is not needed on RDNA: LDS is direct
                    // SRAM (not per-wave cached), so a post-barrier `ds_read` sees the fresh writes, and the barrier is a
                    // scheduling fence so reads are not hoisted above it. The `acquire` half was also where nearly all the cost
                    // lived (card 176: release+acquire ~2x ROCm decode slowdown; release-only is full speed and still
                    // deterministic on the q6k race repro and the capture/tiled-GEMM LDS fuzzers).
                    //
                    // Scoped (card 176): the release waitcnt is pointless with no cross-wave LDS to protect, so emit it only when
                    // the kernel uses LDS (`workgroup_locals`) and the workgroup spans more than one wave (`threads > arch.wave`).
                    // Otherwise a bare barrier is correct and fastest.
                    CodegenTarget::AmdGcn(arch) => {
                        self.declares
                            .insert("declare void @llvm.amdgcn.s.barrier()".into());
                        let threads: u32 = self.body.workgroup_size.iter().product();
                        let needs_lds_fence =
                            !self.body.workgroup_locals.is_empty() && threads > arch.wave;
                        if needs_lds_fence {
                            let _ = writeln!(w, "  fence syncscope(\"workgroup\") release");
                            let _ = writeln!(w, "  call void @llvm.amdgcn.s.barrier()");
                        } else {
                            let _ = writeln!(w, "  call void @llvm.amdgcn.s.barrier()");
                        }
                    }
                }
                let _ = writeln!(w, "  br label %bb{}", target.index);
                Ok(())
            }
            // A kernel-subset fault (a failed Assert or a reached Unreachable): abort instead of letting
            // the thread continue with whatever it had computed so far (card 531c, R468-007). ROCm and PTX
            // have a real device trap instruction (`llvm.trap`, generic across both backends). SpirvVulkan
            // never reaches this arm at all: `debranch::debranch_traps_for_spirv` runs before
            // structurization and rewrites every `Trap` into branchless fault accumulation (Vulkan compute
            // has no trap instruction), so a `Trap` surviving to emission on that target is an internal
            // error, not a legitimate shape to lower.
            Terminator::Trap { code: _ } => match self.target {
                CodegenTarget::AmdGcn(_) | CodegenTarget::Nvptx => {
                    self.declares.insert("declare void @llvm.trap()".into());
                    let _ = writeln!(w, "  call void @llvm.trap()");
                    w.push_str("  unreachable\n");
                    Ok(())
                }
                CodegenTarget::SpirvVulkan => Err(EmitError::UnremovedTrap),
                CodegenTarget::AieCore => Err(AieCoreGap::Trap.into()),
            },
        }
    }

    pub(super) fn finish(self) -> String {
        self.out
    }
}

#[cfg(test)]
mod usize_width_tests {
    use super::usize_llty_of;
    use crate::CodegenTarget;
    use poot_target::{AmdArch, Backend};

    /// POOT-1317: the width the planner refuses a packed source against ([`Backend::index_bits`]) is the
    /// width the emitter gives `usize`, for every GPU backend. A kernel's word offset is `usize` arithmetic,
    /// so the two disagreeing is a silent wrap (or a refusal the backend does not need).
    ///
    /// Mutation: lower `usize` to `i32` on NVPTX in [`usize_llty_of`]; the NVPTX assertion goes red.
    #[test]
    fn the_planners_index_width_is_the_emitters_usize_width() {
        for backend in [
            Backend::Nvptx,
            Backend::SpirvVulkan,
            Backend::AmdGcn(AmdArch::gfx1151()),
        ] {
            let emitted = match usize_llty_of(CodegenTarget::from(backend)) {
                "i32" => 32,
                "i64" => 64,
                other => panic!("{backend:?}: usize lowers to {other}"),
            };
            assert_eq!(backend.index_bits(), emitted, "{backend:?}");
        }
    }

    /// POOT-1749 (P2-19): AMDGCN barrier elision compares workgroup thread count against
    /// `arch.wave`, not a literal 32, so a single-wave workgroup elides the release fence on both
    /// wave32 (<= 32 threads) and wave64 (<= 64 threads) parts, while multi-wave workgroups emit it.
    ///
    /// Mutation: replace `arch.wave` with literal `32` in the `Barrier` terminator arm; wave64 at
    /// 64 threads emits an unnecessary release fence and this row goes red.
    #[test]
    fn amdgcn_barrier_elision_uses_arch_wave() {
        let wave32 = CodegenTarget::AmdGcn(AmdArch::new("gfx1151", 32));
        let wave64 = CodegenTarget::AmdGcn(AmdArch::new("gfx942", 64));
        let fence = "fence syncscope(\"workgroup\") release";

        for (target, threads, expect_fence) in [
            (wave32, 32usize, false),
            (wave32, 64, true),
            (wave64, 64, false),
            (wave64, 128, true),
        ] {
            let body = poot_kernel_ir::test_support::wg_sum("barrier_wave_probe", threads);
            let ir = crate::emit_llvm_ir(&body, target)
                .unwrap_or_else(|e| panic!("{target:?} threads={threads}: {e}"));
            assert_eq!(
                ir.contains(fence),
                expect_fence,
                "{target:?} threads={threads} expect_fence={expect_fence}:\n{ir}"
            );
            assert!(ir.contains("call void @llvm.amdgcn.s.barrier()"), "{ir}");
        }
    }

    /// POOT-1749 (P2-19): LDS (`addrspace(3)`) globals are emitted with `undef` uniformly across
    /// AMDGCN, NVPTX, and SPIR-V so no target masks uninitialized-LDS bugs with `zeroinitializer`.
    #[test]
    fn lds_globals_emit_undef_across_all_gpu_targets() {
        let body = poot_kernel_ir::test_support::wg_sum("lds_init_probe", 64);
        for target in [
            CodegenTarget::AmdGcn(AmdArch::gfx1151()),
            CodegenTarget::Nvptx,
            CodegenTarget::SpirvVulkan,
        ] {
            let ir =
                crate::emit_llvm_ir(&body, target).unwrap_or_else(|e| panic!("{target:?}: {e}"));
            assert!(
                ir.contains("@lds_init_probe_lds0 = internal addrspace(3) global [64 x float] undef, align 16"),
                "{target:?}:\n{ir}"
            );
            assert!(
                !ir.contains("addrspace(3) global [64 x float] zeroinitializer"),
                "{target:?} must not zero-initialize LDS:\n{ir}"
            );
        }
    }

    /// POOT-1760 (SC-002): `nvptx_dynamic_shared_bytes` is `0` up to the 48 KiB (`49,152` B) static `.shared`
    /// ceiling (emitting static `@{name}_lds{i}`) and switches to `@__poot_dyn_lds` (`.extern .shared .align 16
    /// .b8 __poot_dyn_lds[];`) above `49,152` B with 16-byte-aligned array offsets. Mutation: return `0`
    /// unconditionally from `nvptx_dynamic_shared_bytes`; the `> 48 KiB` assertions go red.
    #[test]
    fn nvptx_dynamic_shared_bytes_boundary_and_extern_shared_emission() {
        use poot_kernel_ir::{Ty, WorkgroupLocalDecl};

        let mut at_limit = poot_kernel_ir::test_support::wg_sum("lds_at_48k", 64);
        at_limit.workgroup_locals = vec![WorkgroupLocalDecl {
            elem_ty: Ty::F32,
            len: 12_288, // 49_152 B exact
        }];
        assert_eq!(crate::nvptx_dynamic_shared_bytes(&at_limit), 0);
        let ir_static = crate::emit_llvm_ir(&at_limit, CodegenTarget::Nvptx).unwrap();
        assert!(
            ir_static.contains("@lds_at_48k_lds0 = internal addrspace(3) global [12288 x float]")
        );
        assert!(!ir_static.contains("@__poot_dyn_lds"));

        let mut over_limit = poot_kernel_ir::test_support::wg_sum("lds_over_48k", 64);
        over_limit.workgroup_locals = vec![
            WorkgroupLocalDecl {
                elem_ty: Ty::F32,
                len: 12_289, // 49_156 B -> rounds to 49_168 B for next array
            },
            WorkgroupLocalDecl {
                elem_ty: Ty::F16,
                len: 3, // 6 B -> total aligned = 49_184 B
            },
        ];
        assert_eq!(crate::nvptx_dynamic_shared_bytes(&over_limit), 49_184);
        let ir_dyn = crate::emit_llvm_ir(&over_limit, CodegenTarget::Nvptx).unwrap();
        assert!(
            ir_dyn.contains("@__poot_dyn_lds = external addrspace(3) global [0 x i8], align 16"),
            "{ir_dyn}"
        );
        assert!(
            !ir_dyn.contains("@lds_over_48k_lds"),
            "dynamic shared mode must not emit static LDS globals:\n{ir_dyn}"
        );
        // Non-NVPTX targets keep static LDS globals even above 48 KiB.
        let ir_amd =
            crate::emit_llvm_ir(&over_limit, CodegenTarget::AmdGcn(AmdArch::gfx1151())).unwrap();
        assert!(ir_amd.contains("@lds_over_48k_lds0 = internal addrspace(3)"));
        assert!(!ir_amd.contains("@__poot_dyn_lds"));

        // Verify `compile_kernel` + `kernel_handle` threads `dynamic_shared_bytes` and lowers to `.extern .shared`.
        if std::process::Command::new("llc")
            .arg("--version")
            .output()
            .is_ok()
        {
            let dir =
                std::env::temp_dir().join(format!("poot-nvptx-dyn-lds-{}", std::process::id()));
            std::fs::create_dir_all(&dir).unwrap();
            let out_static = dir.join("static.ptx");
            let art_static = crate::compile_kernel(&at_limit, Backend::Nvptx, &out_static).unwrap();
            let k_static = crate::kernel_handle(&at_limit, &art_static).unwrap();
            assert_eq!(k_static.dynamic_shared_bytes(), 0);
            let ptx_static = std::fs::read_to_string(&out_static).unwrap();
            assert!(!ptx_static.contains(".extern .shared"));

            let out_dyn = dir.join("dyn.ptx");
            let art_dyn = crate::compile_kernel(&over_limit, Backend::Nvptx, &out_dyn).unwrap();
            let k_dyn = crate::kernel_handle(&over_limit, &art_dyn).unwrap();
            assert_eq!(k_dyn.dynamic_shared_bytes(), 49_184);
            let ptx_dyn = std::fs::read_to_string(&out_dyn).unwrap();
            assert!(
                ptx_dyn.contains(".extern .shared .align 16 .b8 __poot_dyn_lds[];"),
                "{ptx_dyn}"
            );
            let _ = std::fs::remove_dir_all(&dir);
        }
    }

    /// POOT-1760: a `WmmaLoadLds` with an unaligned stride (`!stride.is_multiple_of(8)`) falls back safely
    /// to per-lane scalar packing instead of emitting a misaligned `ldmatrix`, while still lowering `WmmaMma`
    /// to `mma.sync.aligned.m16n8k16`.
    #[test]
    fn nvptx_wmma_load_lds_misaligned_stride_falls_back_from_ldmatrix() {
        use poot_kernel_ir::{
            BasicBlock, Body, Constant, FragmentMajor, FragmentRole, FragmentTy, Local, LocalDecl,
            Operand, Place, ProjectionElem, Rvalue, Statement, Terminator, Ty, WmmaDtype, WmmaMat,
            WmmaShape, WorkgroupLocalDecl,
        };

        let slice_f32 = Ty::Ref {
            mutable: true,
            pointee: Box::new(Ty::Slice(Box::new(Ty::F32))),
        };
        let shape = WmmaShape::M16N16K16;
        let locals = vec![
            LocalDecl {
                ty: Ty::Unit,
                mutable: false,
            },
            LocalDecl {
                ty: slice_f32,
                mutable: true,
            },
            LocalDecl {
                ty: Ty::Usize,
                mutable: false,
            },
            LocalDecl {
                ty: Ty::Fragment(FragmentTy::matrix_major(
                    WmmaMat::A,
                    WmmaDtype::F16,
                    shape,
                    FragmentMajor::Row,
                )),
                mutable: false,
            },
            LocalDecl {
                ty: Ty::Fragment(FragmentTy::matrix_major(
                    WmmaMat::B,
                    WmmaDtype::F16,
                    shape,
                    FragmentMajor::Col,
                )),
                mutable: false,
            },
            LocalDecl {
                ty: Ty::Fragment(FragmentTy::accumulator(WmmaDtype::F16, shape)),
                mutable: false,
            },
        ];
        let zero = Operand::Const(Constant::Usize(0));
        let mut body = Body::new(
            "misaligned_lds_probe",
            1,
            locals,
            vec![BasicBlock {
                statements: vec![
                    Statement::Assign(Place::local(Local { index: 2 }), Rvalue::Use(zero.clone())),
                    Statement::WmmaZero {
                        dtype: WmmaDtype::F16,
                        shape,
                        dst: Local { index: 5 },
                    },
                    Statement::WmmaLoadLds {
                        role: FragmentRole::Matrix(WmmaMat::A),
                        dtype: WmmaDtype::F16,
                        shape,
                        array: 0,
                        base: zero.clone(),
                        major: FragmentMajor::Row,
                        stride: 17,
                        dst: Local { index: 3 },
                    },
                    Statement::WmmaLoadLds {
                        role: FragmentRole::Matrix(WmmaMat::B),
                        dtype: WmmaDtype::F16,
                        shape,
                        array: 0,
                        base: zero,
                        major: FragmentMajor::Col,
                        stride: 17,
                        dst: Local { index: 4 },
                    },
                    Statement::WmmaMma {
                        dtype: WmmaDtype::F16,
                        shape,
                        a: Local { index: 3 },
                        b: Local { index: 4 },
                        c: Local { index: 5 },
                        dst: Local { index: 5 },
                    },
                    Statement::WmmaStore {
                        dtype: WmmaDtype::F16,
                        shape,
                        tile: Place {
                            local: Local { index: 1 },
                            projection: vec![
                                ProjectionElem::Deref,
                                ProjectionElem::Index(Local { index: 2 }),
                            ],
                        },
                        stride: 16,
                        src: Local { index: 5 },
                    },
                ],
                terminator: Terminator::Return,
            }],
        );
        body.workgroup_size = [32, 1, 1];
        body.workgroup_locals = vec![WorkgroupLocalDecl {
            elem_ty: Ty::F16,
            len: 512,
        }];
        let ir = crate::emit_llvm_ir(&body, CodegenTarget::Nvptx).unwrap();
        assert!(
            !ir.contains("ldmatrix"),
            "stride 17 must not emit ldmatrix:\n{ir}"
        );
        assert!(
            ir.contains("llvm.nvvm.mma.m16n8k16.row.col.f32.f32"),
            "{ir}"
        );
        assert!(!ir.contains("llvm.nvvm.wmma"), "{ir}");
    }
}
