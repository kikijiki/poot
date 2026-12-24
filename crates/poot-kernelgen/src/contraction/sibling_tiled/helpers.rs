//! Structured sibling dispatch and weight-load staging helpers for [`super::sibling_tiled_contraction`].

use std::collections::HashSet;

use poot_kernel_ir::{
    BasicBlock, BinOp, BlockId, Local, Operand, Place, Rvalue, Statement, Terminator, Ty,
};

use super::super::tiled::{goto, split_reads_for_pipeline};
use crate::emit::{Emit, bin, copy, cu};
use crate::helpers::{Alloc, guard};

/// Emit a SPIR-V-structurable chain of 2-way `i1` guards dispatching `sibling_id in 0..siblings` to `siblings`
/// arms built by `emit_arm(s, al, blocks) -> exit_block_index`, patching every arm's exit block to jump to the
/// returned `merge_block` index (`blocks.len() as u32`).
pub(super) fn emit_sibling_dispatch(
    al: &mut Alloc,
    blocks: &mut Vec<BasicBlock>,
    sibling_id: Local,
    siblings: usize,
    mut emit_arm: impl FnMut(usize, &mut Alloc, &mut Vec<BasicBlock>) -> usize,
) -> u32 {
    debug_assert!(siblings >= 2);
    let dispatch_base = blocks.len();
    for s in 0..(siblings - 1) {
        let mut check = Emit::new(al);
        let is_s = bin(&mut check, Ty::Bool, BinOp::Eq, copy(sibling_id), cu(s));
        blocks.push(BasicBlock {
            statements: check.take(),
            terminator: guard(is_s, 0, 0),
        });
    }
    let mut arm_starts = Vec::with_capacity(siblings);
    let mut arm_exits = Vec::with_capacity(siblings);
    for s in 0..siblings {
        let start = blocks.len() as u32;
        arm_starts.push(start);
        let exit = emit_arm(s, al, blocks);
        arm_exits.push(exit);
    }
    let merge_block = blocks.len() as u32;
    for s in 0..(siblings - 1) {
        let next_check = if s + 2 < siblings {
            (dispatch_base + s + 1) as u32
        } else {
            arm_starts[siblings - 1]
        };
        if let Terminator::SwitchInt { targets, .. } = &mut blocks[dispatch_base + s].terminator {
            targets.branches[0].1 = BlockId { index: next_check };
            targets.otherwise = BlockId {
                index: arm_starts[s],
            };
        }
    }
    for exit in arm_exits {
        blocks[exit].terminator = goto(merge_block);
    }
    merge_block
}

// Split one sibling-0 weight-staging statement list into (address, load, consume) stages where:
// - address statements contain pure address arithmetic independent of the weight buffer parameter(s),
// - load statements contain only global memory reads from `w0_params`, and
// - consume statements decode the loaded values and are 100% independent of `w0_params`.
// Returns `None` if consume reads `w0_params` or if any load result is consumed before decode.
pub(super) fn split_weight_loads(
    stmts: Vec<Statement>,
    w0_params: &[Local],
) -> Option<(Vec<Statement>, Vec<Statement>, Vec<Statement>)> {
    let w0_set: HashSet<Local> = w0_params.iter().copied().collect();
    let reads_w0 = |stmt: &Statement| {
        let mut hit = false;
        stmt.for_each_read(|l| hit |= w0_set.contains(&l));
        hit
    };
    let (issue, consume) = split_reads_for_pipeline(stmts);
    if consume.iter().any(reads_w0) {
        return None;
    }
    let mut addr = Vec::new();
    let mut loads = Vec::new();
    let mut load_defs: HashSet<Local> = HashSet::new();
    for stmt in issue {
        if reads_w0(&stmt) {
            let Statement::Assign(place, _) = &stmt else {
                return None;
            };
            if !place.projection.is_empty() {
                return None;
            };
            load_defs.insert(place.local);
            loads.push(stmt);
        } else {
            addr.push(stmt);
        }
    }
    for stmt in addr.iter().chain(&loads) {
        let mut dep = false;
        stmt.for_each_read(|l| dep |= load_defs.contains(&l));
        if dep {
            return None;
        }
    }
    Some((addr, loads, consume))
}

pub(super) fn mark_defs_mutable(al: &mut Alloc, stmts: &[Statement]) {
    for stmt in stmts {
        stmt.for_each_def(|l| {
            al.locals[l.index as usize].mutable = true;
        });
    }
}

/// Rewrite every read of `w0_params[j]` in `stmts` to `ws_params[j]`.
pub(super) fn substitute_weight_params(
    stmts: &[Statement],
    w0_params: &[Local],
    ws_params: &[Local],
) -> Vec<Statement> {
    debug_assert_eq!(w0_params.len(), ws_params.len());
    let map_local = |l: Local| -> Local {
        w0_params
            .iter()
            .position(|&p| p == l)
            .map_or(l, |idx| ws_params[idx])
    };
    let map_place = |place: &Place| -> Place {
        Place {
            local: map_local(place.local),
            projection: place.projection.clone(),
        }
    };
    stmts
        .iter()
        .map(|stmt| match stmt {
            Statement::Assign(dst, rvalue) => {
                let mapped = match rvalue {
                    Rvalue::Use(Operand::Copy(place)) => {
                        Rvalue::Use(Operand::Copy(map_place(place)))
                    }
                    Rvalue::Use(Operand::Move(place)) => {
                        Rvalue::Use(Operand::Move(map_place(place)))
                    }
                    Rvalue::VectorLoad { place, align_bytes } => Rvalue::VectorLoad {
                        place: map_place(place),
                        align_bytes: *align_bytes,
                    },
                    Rvalue::Len(place) => Rvalue::Len(map_place(place)),
                    other => other.clone(),
                };
                Statement::Assign(dst.clone(), mapped)
            }
            other => other.clone(),
        })
        .collect()
}
