//! Async global-to-LDS copy lowering (`Statement::AsyncCopyGlobalToLds`, `AsyncCommitGroup`,
//! `AsyncWaitGroup`):
//! - NVPTX (`sm_80+`): emits `llvm.nvvm.cp.async.{ca,cg}.shared.global.{4,8,16}[.s]`,
//!   `llvm.nvvm.cp.async.commit.group`, and `llvm.nvvm.cp.async.wait.group`. Predicated global GEPs omit
//!   `inbounds` so out-of-bounds tail addresses when `%src_size == 0` never become `poison` under `opt -O2`.
//! - SPIR-V and AMDGCN: [`lower_async_copies_to_sync`] rewrites async copy statements into structured
//!   synchronous global loads + `WorkgroupLocalWrite` (with a `SwitchInt` diamond for predicated copies so
//!   out-of-bounds global indices are never dereferenced) before `debranch_traps_for_spirv` and `structurize`.
//! - AIE core: refuses with [`AieCoreGap::WorkgroupMemory`].

use std::fmt::Write as _;

use poot_kernel_ir::{
    AsyncCopyCache, BasicBlock, BinOp, BlockId, Body, Constant, Local, LocalDecl, Operand, Place,
    ProjectionElem, Rvalue, Statement, SwitchTargets, Terminator, Ty,
};

use super::{AieCoreGap, CodegenTarget, EmitError, EmitRefusal, Emitter, PlaceAccess};

/// Borrowed operands of a [`Statement::AsyncCopyGlobalToLds`] passed to NVPTX emission.
pub(super) struct AsyncCopySpec<'a> {
    pub(super) dst_array: u8,
    pub(super) dst_idx: &'a Operand,
    pub(super) src: &'a Place,
    pub(super) bytes: u8,
    pub(super) cache: AsyncCopyCache,
    pub(super) predicate: Option<&'a Operand>,
}

/// Rewrite all async global-to-LDS copy statements in `body` into synchronous global loads and
/// `WorkgroupLocalWrite` statements (and drop `AsyncCommitGroup`/`AsyncWaitGroup`).
///
/// Predicated copies become a structured `SwitchInt` diamond (`cond != 0 -> copy_bb`, `0 -> zero_bb`,
/// both jumping to `join_bb`) so out-of-bounds global indices are never dereferenced and `structurize`
/// emits valid structured SPIR-V.
pub(super) fn lower_async_copies_to_sync(body: &mut Body) {
    let has_async = body.blocks.iter().any(|bb| {
        bb.statements.iter().any(|stmt| {
            matches!(
                stmt,
                Statement::AsyncCopyGlobalToLds { .. }
                    | Statement::AsyncCommitGroup
                    | Statement::AsyncWaitGroup { .. }
            )
        })
    });
    if !has_async {
        return;
    }

    let mut b = 0usize;
    while b < body.blocks.len() {
        let stmts = std::mem::take(&mut body.blocks[b].statements);
        let mut kept = Vec::with_capacity(stmts.len());
        let mut iter = stmts.into_iter();

        while let Some(stmt) = iter.next() {
            match stmt {
                Statement::AsyncCommitGroup | Statement::AsyncWaitGroup { .. } => {}
                Statement::AsyncCopyGlobalToLds {
                    dst_array,
                    dst_idx,
                    src,
                    bytes,
                    predicate: None,
                    ..
                } => {
                    let dst_base = bind_usize(body, dst_idx, &mut kept);
                    emit_sync_copy_from_base(body, dst_array, dst_base, &src, bytes, &mut kept);
                }
                Statement::AsyncCopyGlobalToLds {
                    dst_array,
                    dst_idx,
                    src,
                    bytes,
                    predicate: Some(pred),
                    ..
                } => {
                    let dst_base = bind_usize(body, dst_idx, &mut kept);
                    let mut copy_stmts = Vec::new();
                    emit_sync_copy_from_base(
                        body,
                        dst_array,
                        dst_base,
                        &src,
                        bytes,
                        &mut copy_stmts,
                    );
                    let mut zero_stmts = Vec::new();
                    emit_zero_fill_from_base(body, dst_array, dst_base, bytes, &mut zero_stmts);

                    let next = body.blocks.len() as u32;
                    let copy_bb = BlockId { index: next };
                    let zero_bb = BlockId { index: next + 1 };
                    let join_bb = BlockId { index: next + 2 };

                    let rest: Vec<Statement> = iter.collect();
                    let orig_term = std::mem::replace(
                        &mut body.blocks[b].terminator,
                        Terminator::SwitchInt {
                            discr: pred,
                            targets: SwitchTargets {
                                branches: vec![(0, zero_bb)],
                                otherwise: copy_bb,
                            },
                        },
                    );
                    body.blocks.push(BasicBlock {
                        statements: copy_stmts,
                        terminator: Terminator::Goto { target: join_bb },
                    });
                    body.blocks.push(BasicBlock {
                        statements: zero_stmts,
                        terminator: Terminator::Goto { target: join_bb },
                    });
                    body.blocks.push(BasicBlock {
                        statements: rest,
                        terminator: orig_term,
                    });
                    break;
                }
                other => kept.push(other),
            }
        }
        body.blocks[b].statements = kept;
        b += 1;
    }
}

fn push_local(body: &mut Body, ty: Ty) -> Local {
    let local = Local {
        index: body.locals.len() as u32,
    };
    body.locals.push(LocalDecl { ty, mutable: true });
    local
}

fn bind_usize(body: &mut Body, value: Operand, stmts: &mut Vec<Statement>) -> Local {
    let local = push_local(body, Ty::Usize);
    stmts.push(Statement::Assign(Place::local(local), Rvalue::Use(value)));
    local
}

fn offset_usize(body: &mut Body, base: Local, offset: usize, stmts: &mut Vec<Statement>) -> Local {
    if offset == 0 {
        return base;
    }
    let idx = push_local(body, Ty::Usize);
    stmts.push(Statement::Assign(
        Place::local(idx),
        Rvalue::BinaryOp(
            BinOp::Add,
            Operand::Copy(Place::local(base)),
            Operand::Const(Constant::Usize(offset as u64)),
        ),
    ));
    idx
}

fn slice_elem_ty(body: &Body, param: Local) -> Ty {
    match &body.locals[param.index as usize].ty {
        Ty::Ref { pointee, .. } => match &**pointee {
            Ty::Slice(elem) => (**elem).clone(),
            other => unreachable!("verified async copy param is a slice, got {other:?}"),
        },
        other => unreachable!("verified async copy param is a slice ref, got {other:?}"),
    }
}

fn emit_sync_copy_from_base(
    body: &mut Body,
    dst_array: u8,
    dst_base: Local,
    src: &Place,
    bytes: u8,
    stmts: &mut Vec<Statement>,
) {
    let [ProjectionElem::Deref, ProjectionElem::Index(src_base)] = src.projection.as_slice() else {
        unreachable!("verified async copy source has [Deref, Index] projection");
    };
    let src_elem = slice_elem_ty(body, src.local);
    let dst_elem = body.workgroup_locals[dst_array as usize].elem_ty.clone();
    let dst_elem_bytes = dst_elem
        .buffer_element_bytes()
        .expect("verified async copy destination has static element byte width")
        as usize;
    let dst_count = usize::from(bytes) / dst_elem_bytes;

    let load_elem = |body: &mut Body, elem_idx: Local, stmts: &mut Vec<Statement>| -> Local {
        let tmp = push_local(body, src_elem.clone());
        stmts.push(Statement::Assign(
            Place::local(tmp),
            Rvalue::Use(Operand::Copy(Place {
                local: src.local,
                projection: vec![ProjectionElem::Deref, ProjectionElem::Index(elem_idx)],
            })),
        ));
        tmp
    };

    if dst_elem == src_elem {
        for k in 0..dst_count {
            let s_idx = offset_usize(body, *src_base, k, stmts);
            let d_idx = offset_usize(body, dst_base, k, stmts);
            let val = load_elem(body, s_idx, stmts);
            stmts.push(Statement::WorkgroupLocalWrite {
                array: dst_array,
                idx: Operand::Copy(Place::local(d_idx)),
                value: Operand::Copy(Place::local(val)),
            });
        }
    } else {
        debug_assert!(dst_elem == Ty::U32 && matches!(src_elem, Ty::F16 | Ty::BF16));
        for k in 0..dst_count {
            let s_lo = offset_usize(body, *src_base, 2 * k, stmts);
            let s_hi = offset_usize(body, *src_base, 2 * k + 1, stmts);
            let d_idx = offset_usize(body, dst_base, k, stmts);
            let lo = load_elem(body, s_lo, stmts);
            let hi = load_elem(body, s_hi, stmts);
            let packed = push_local(body, Ty::U32);
            stmts.push(Statement::Assign(
                Place::local(packed),
                Rvalue::PackHalves {
                    low: Operand::Copy(Place::local(lo)),
                    high: Operand::Copy(Place::local(hi)),
                },
            ));
            stmts.push(Statement::WorkgroupLocalWrite {
                array: dst_array,
                idx: Operand::Copy(Place::local(d_idx)),
                value: Operand::Copy(Place::local(packed)),
            });
        }
    }
}

fn emit_zero_fill_from_base(
    body: &mut Body,
    dst_array: u8,
    dst_base: Local,
    bytes: u8,
    stmts: &mut Vec<Statement>,
) {
    let dst_elem = body.workgroup_locals[dst_array as usize].elem_ty.clone();
    let dst_elem_bytes = dst_elem
        .buffer_element_bytes()
        .expect("verified async copy destination has static element byte width")
        as usize;
    let dst_count = usize::from(bytes) / dst_elem_bytes;
    let zero_op = match dst_elem {
        Ty::F32 => Operand::Const(Constant::F32(0.0)),
        Ty::F64 => Operand::Const(Constant::F64(0.0)),
        Ty::I32 => Operand::Const(Constant::I32(0)),
        Ty::U32 => Operand::Const(Constant::U32(0)),
        Ty::F16 | Ty::BF16 => {
            let z = push_local(body, dst_elem.clone());
            stmts.push(Statement::Assign(
                Place::local(z),
                Rvalue::Narrow {
                    to: dst_elem,
                    operand: Operand::Const(Constant::F32(0.0)),
                },
            ));
            Operand::Copy(Place::local(z))
        }
        other => unreachable!("verified async copy destination type {other:?}"),
    };
    for k in 0..dst_count {
        let d_idx = offset_usize(body, dst_base, k, stmts);
        stmts.push(Statement::WorkgroupLocalWrite {
            array: dst_array,
            idx: Operand::Copy(Place::local(d_idx)),
            value: zero_op.clone(),
        });
    }
}

impl<'a> Emitter<'a> {
    pub(super) fn emit_async_copy_global_to_lds(
        &mut self,
        spec: AsyncCopySpec<'_>,
        w: &mut String,
    ) -> Result<(), EmitError> {
        if self.target == CodegenTarget::AieCore {
            return Err(AieCoreGap::WorkgroupMemory.into());
        }
        debug_assert_eq!(
            self.target,
            CodegenTarget::Nvptx,
            "non-NVPTX GPU targets must lower AsyncCopyGlobalToLds before LLVM emission"
        );
        let (dst_i, _) = self.operand(spec.dst_idx, w)?;
        let (dst_ptr, _) = self.lds_elem_ptr(spec.dst_array, &dst_i, w)?;

        let idx_local = match spec.src.projection.as_slice() {
            [ProjectionElem::Deref, ProjectionElem::Index(i)] => *i,
            other => {
                return Err(EmitRefusal::Projection {
                    access: PlaceAccess::SliceElement,
                    projection: other.to_vec(),
                }
                .into());
            }
        };
        let elem = self.slice_elem(spec.src.local)?;
        let elem_llty = self.scalar_llty(&elem)?;
        let (idx_val, _) = self.load_place(&Place::local(idx_local), w)?;
        let src_ptr = self.fresh();
        let us = self.usize_llty();
        // Omit `inbounds` whenever predicated so out-of-bounds tail indices when `%src_size == 0`
        // never produce `poison` under `opt -passes=default<O2>`.
        let inbounds = if spec.predicate.is_some() {
            ""
        } else {
            "inbounds "
        };
        let _ = writeln!(
            w,
            "  {src_ptr} = getelementptr {inbounds}{elem_llty}, ptr addrspace(1) %p{}, {us} {idx_val}",
            spec.src.local.index
        );

        let policy = match spec.cache {
            AsyncCopyCache::CacheAll => "ca",
            AsyncCopyCache::BypassL1 => "cg",
        };
        if let Some(pred) = spec.predicate {
            let (cond, _) = self.operand(pred, w)?;
            let src_sz = self.fresh();
            let _ = writeln!(
                w,
                "  {src_sz} = select i1 {cond}, i32 {}, i32 0",
                spec.bytes
            );
            let name = format!("llvm.nvvm.cp.async.{policy}.shared.global.{}.s", spec.bytes);
            self.declares.insert(format!(
                "declare void @{name}(ptr addrspace(3), ptr addrspace(1), i32)"
            ));
            let _ = writeln!(
                w,
                "  call void @{name}(ptr addrspace(3) {dst_ptr}, ptr addrspace(1) {src_ptr}, i32 {src_sz})"
            );
        } else {
            let name = format!("llvm.nvvm.cp.async.{policy}.shared.global.{}", spec.bytes);
            self.declares.insert(format!(
                "declare void @{name}(ptr addrspace(3), ptr addrspace(1))"
            ));
            let _ = writeln!(
                w,
                "  call void @{name}(ptr addrspace(3) {dst_ptr}, ptr addrspace(1) {src_ptr})"
            );
        }
        Ok(())
    }

    pub(super) fn emit_async_commit_group(&mut self, w: &mut String) -> Result<(), EmitError> {
        if self.target == CodegenTarget::AieCore {
            return Err(AieCoreGap::WorkgroupMemory.into());
        }
        debug_assert_eq!(self.target, CodegenTarget::Nvptx);
        self.declares
            .insert("declare void @llvm.nvvm.cp.async.commit.group()".into());
        let _ = writeln!(w, "  call void @llvm.nvvm.cp.async.commit.group()");
        Ok(())
    }

    pub(super) fn emit_async_wait_group(
        &mut self,
        max_pending: u8,
        w: &mut String,
    ) -> Result<(), EmitError> {
        if self.target == CodegenTarget::AieCore {
            return Err(AieCoreGap::WorkgroupMemory.into());
        }
        debug_assert_eq!(self.target, CodegenTarget::Nvptx);
        self.declares
            .insert("declare void @llvm.nvvm.cp.async.wait.group(i32 immarg)".into());
        let _ = writeln!(
            w,
            "  call void @llvm.nvvm.cp.async.wait.group(i32 {max_pending})"
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use poot_kernel_ir::interp::{Buffer, run};
    use poot_kernel_ir::{IndexAxis, WorkgroupLocalDecl};

    use super::*;

    fn l(index: u32) -> Local {
        Local { index }
    }

    fn slice_ty(elem: Ty, mutable: bool) -> Ty {
        Ty::Ref {
            mutable,
            pointee: Box::new(Ty::Slice(Box::new(elem))),
        }
    }

    fn elem_place(param: u32, idx_local: u32) -> Place {
        Place {
            local: l(param),
            projection: vec![ProjectionElem::Deref, ProjectionElem::Index(l(idx_local))],
        }
    }

    /// Lowering a predicated OOB `F16 -> U32` async copy produces a verified body whose interpreter output
    /// matches the native async-copy semantics bit-for-bit without dereferencing OOB indices.
    #[test]
    fn sync_lowering_matches_interp_including_predicated_oob_packed_f16() {
        // _1: &[f16] (len 8), _2: &mut [u32] (len 8), _3: lane, _4: src_idx, _5: dst_idx,
        // _6: pred, _7: val, _8: out_idx
        let locals = vec![
            Ty::Unit,
            slice_ty(Ty::F16, false),
            slice_ty(Ty::U32, true),
            Ty::Usize,
            Ty::Usize,
            Ty::Usize,
            Ty::Bool,
            Ty::U32,
            Ty::Usize,
        ]
        .into_iter()
        .map(|ty| LocalDecl { ty, mutable: true })
        .collect();

        // Lane 0: src_idx = 0, dst_idx = 0, pred = true (copies 8 f16 -> 4 u32).
        // Lane 1: src_idx = 100 (OOB!), dst_idx = 4, pred = false (zero-fills 4 u32).
        let blocks = vec![
            BasicBlock {
                statements: vec![],
                terminator: Terminator::ThreadIndexCall {
                    destination: Place::local(l(3)),
                    dim: IndexAxis::LocalX,
                    target: BlockId { index: 1 },
                },
            },
            BasicBlock {
                statements: vec![
                    // Pre-poison LDS slots with sentinel 0xDEAD_BEEF so zero-fill is observable.
                    Statement::Assign(
                        Place::local(l(5)),
                        Rvalue::BinaryOp(
                            BinOp::Mul,
                            Operand::Copy(Place::local(l(3))),
                            Operand::Const(Constant::Usize(4)),
                        ),
                    ),
                    Statement::WorkgroupLocalWrite {
                        array: 0,
                        idx: Operand::Copy(Place::local(l(5))),
                        value: Operand::Const(Constant::U32(0xDEAD_BEEF)),
                    },
                    Statement::Assign(
                        Place::local(l(4)),
                        Rvalue::BinaryOp(
                            BinOp::Mul,
                            Operand::Copy(Place::local(l(3))),
                            Operand::Const(Constant::Usize(100)),
                        ),
                    ),
                    Statement::Assign(
                        Place::local(l(6)),
                        Rvalue::BinaryOp(
                            BinOp::Eq,
                            Operand::Copy(Place::local(l(3))),
                            Operand::Const(Constant::Usize(0)),
                        ),
                    ),
                    Statement::AsyncCopyGlobalToLds {
                        dst_array: 0,
                        dst_idx: Operand::Copy(Place::local(l(5))),
                        src: elem_place(1, 4),
                        bytes: 16,
                        cache: AsyncCopyCache::BypassL1,
                        predicate: Some(Operand::Copy(Place::local(l(6)))),
                    },
                    Statement::AsyncCommitGroup,
                    Statement::AsyncWaitGroup { max_pending: 0 },
                ],
                terminator: Terminator::Barrier {
                    target: BlockId { index: 2 },
                },
            },
            BasicBlock {
                statements: (0..4u64)
                    .flat_map(|k| {
                        vec![
                            Statement::Assign(
                                Place::local(l(8)),
                                Rvalue::BinaryOp(
                                    BinOp::Add,
                                    Operand::Copy(Place::local(l(5))),
                                    Operand::Const(Constant::Usize(k)),
                                ),
                            ),
                            Statement::Assign(
                                Place::local(l(7)),
                                Rvalue::WorkgroupLocalRead {
                                    array: 0,
                                    idx: Operand::Copy(Place::local(l(8))),
                                },
                            ),
                            Statement::Assign(
                                elem_place(2, 8),
                                Rvalue::Use(Operand::Copy(Place::local(l(7)))),
                            ),
                        ]
                    })
                    .collect(),
                terminator: Terminator::Return,
            },
        ];
        let mut body = Body::new("async_sync_equiv", 2, locals, blocks);
        body.workgroup_size = [2, 1, 1];
        body.workgroup_locals.push(WorkgroupLocalDecl {
            elem_ty: Ty::U32,
            len: 8,
        });
        body.verify().expect("original async body verifies");

        let mut lowered = body.clone();
        lower_async_copies_to_sync(&mut lowered);
        lowered.verify().expect("sync-lowered body verifies");

        let input = [1.0f32, -2.5, 0.25, 3.5, 4.0, -0.5, 7.0, 8.25];
        let mut want = [
            Buffer::from_halves(Ty::F16, &input),
            Buffer::from_u32s(&[0xFFFF_FFFF; 8]),
        ];
        let mut got = [
            Buffer::from_halves(Ty::F16, &input),
            Buffer::from_u32s(&[0xFFFF_FFFF; 8]),
        ];
        run(&body, [1, 1, 1], &mut want).expect("async interp runs");
        run(&lowered, [1, 1, 1], &mut got).expect("sync-lowered interp runs");
        assert_eq!(got[1].to_u32s().unwrap(), want[1].to_u32s().unwrap());
        assert_eq!(&got[1].to_u32s().unwrap()[4..8], &[0, 0, 0, 0]);
    }
}
