//! I32 step emission.

use super::{
    Alloc, BinOp, Constant, Emitter, FusedScalarOp, KernelGenError, Local, Operand, Place, Rvalue,
    Statement, Ty, UnOp, canonical_binary_operands, copy, is_cmp, is_commutative_i32_binop,
};

pub(super) fn emit_scalar_op_i32(
    dst: Local,
    op: FusedScalarOp,
    operands: &[Operand],
    al: &mut Alloc,
    stmts: &mut Vec<Statement>,
) -> Result<(), KernelGenError> {
    let rv = match op {
        FusedScalarOp::Unary(UnOp::Not) => Rvalue::UnaryOp(UnOp::Not, operands[0].clone()),
        FusedScalarOp::GeU => emit_i32_cmp(
            al,
            stmts,
            BinOp::Ge,
            operands[0].clone(),
            operands[1].clone(),
            true,
        ),
        FusedScalarOp::RemU => emit_i32_rem_u(operands[0].clone(), operands[1].clone(), al, stmts),
        FusedScalarOp::Binary(b) if is_cmp(b) => {
            let (lhs, rhs) =
                canonical_binary_operands(is_commutative_i32_binop(b), &operands[0], &operands[1]);
            emit_i32_cmp(al, stmts, b, lhs, rhs, false)
        }
        FusedScalarOp::Binary(b @ (BinOp::Shl | BinOp::Shr)) => {
            emit_i32_shift(b, operands[0].clone(), operands[1].clone(), al, stmts)
        }
        FusedScalarOp::Binary(b) => {
            let (lhs, rhs) =
                canonical_binary_operands(is_commutative_i32_binop(b), &operands[0], &operands[1]);
            Rvalue::BinaryOp(b, lhs, rhs)
        }
        FusedScalarOp::Select => emit_select(
            al,
            stmts,
            operands[0].clone(),
            operands[1].clone(),
            operands[2].clone(),
        ),
        other => {
            return Err(KernelGenError::ForeignToRegion {
                generator: "emit_scalar_op_i32",
                what: format!("the float op {other:?} over I32 values"),
            });
        }
    };
    stmts.push(Statement::Assign(Place::local(dst), rv));
    Ok(())
}

/// The one kernel definition of `Select`: a hardware select of the branch whose condition word is nonzero, so
/// the chosen branch's bits reach the result and the other is never read as a number. `branch` is the
/// branches' type (`F32`, `I32`, `BF16` or `F16`): no arithmetic ever touches a branch and a NaN, Inf or
/// `-0.0` passes through (or stays out) bit for bit at every width. Returns the rvalue that writes the result.
pub(super) fn emit_select(
    al: &mut Alloc,
    stmts: &mut Vec<Statement>,
    condition: Operand,
    if_true: Operand,
    if_false: Operand,
) -> Rvalue {
    let mut em = Emitter { al, stmts };
    let selected = em.typed(
        Ty::Bool,
        Rvalue::BinaryOp(BinOp::Ne, condition, Operand::Const(Constant::I32(0))),
    );
    Rvalue::Select {
        condition: selected,
        if_true,
        if_false,
    }
}

pub(super) fn emit_i32_cmp(
    al: &mut Alloc,
    stmts: &mut Vec<Statement>,
    op: BinOp,
    mut left: Operand,
    mut right: Operand,
    unsigned: bool,
) -> Rvalue {
    if unsigned {
        let left_u = al.add(Ty::U32, false);
        stmts.push(Statement::Assign(
            Place::local(left_u),
            Rvalue::Bitcast {
                to: Ty::U32,
                operand: left,
            },
        ));
        let right_u = al.add(Ty::U32, false);
        stmts.push(Statement::Assign(
            Place::local(right_u),
            Rvalue::Bitcast {
                to: Ty::U32,
                operand: right,
            },
        ));
        left = copy(Place::local(left_u));
        right = copy(Place::local(right_u));
    }
    let flag = al.add(Ty::Bool, false);
    stmts.push(Statement::Assign(
        Place::local(flag),
        Rvalue::BinaryOp(op, left, right),
    ));
    Rvalue::Cast {
        to: Ty::I32,
        operand: copy(Place::local(flag)),
    }
}

/// Unsigned remainder over I32 storage bits: bitcast both operands to U32, `Rem`, then bitcast the
/// u32 result back to the I32 storage pattern. Codegen picks `urem` (or the NVPTX `a-(a/b)*b`
/// expansion) from the U32 operand type.
pub(super) fn emit_i32_rem_u(
    value: Operand,
    divisor: Operand,
    al: &mut Alloc,
    stmts: &mut Vec<Statement>,
) -> Rvalue {
    let value_u = al.add(Ty::U32, false);
    stmts.push(Statement::Assign(
        Place::local(value_u),
        Rvalue::Bitcast {
            to: Ty::U32,
            operand: value,
        },
    ));
    let divisor_u = al.add(Ty::U32, false);
    stmts.push(Statement::Assign(
        Place::local(divisor_u),
        Rvalue::Bitcast {
            to: Ty::U32,
            operand: divisor,
        },
    ));
    let rem = al.add(Ty::U32, false);
    stmts.push(Statement::Assign(
        Place::local(rem),
        Rvalue::BinaryOp(
            BinOp::Rem,
            copy(Place::local(value_u)),
            copy(Place::local(divisor_u)),
        ),
    ));
    Rvalue::Bitcast {
        to: Ty::I32,
        operand: copy(Place::local(rem)),
    }
}

/// Mask the I32 shift amount with 31. `Shr` bitcasts through U32 so codegen emits `lshr` rather than
/// `ashr`; graph I32 `Shr` is logical on storage bits.
pub(crate) fn emit_i32_shift(
    op: BinOp,
    value: Operand,
    amount: Operand,
    al: &mut Alloc,
    stmts: &mut Vec<Statement>,
) -> Rvalue {
    debug_assert!(matches!(op, BinOp::Shl | BinOp::Shr));
    let masked = al.add(Ty::I32, false);
    stmts.push(Statement::Assign(
        Place::local(masked),
        Rvalue::BinaryOp(BinOp::BitAnd, amount, Operand::Const(Constant::I32(31))),
    ));
    let amount = copy(Place::local(masked));
    if op == BinOp::Shl {
        return Rvalue::BinaryOp(BinOp::Shl, value, amount);
    }
    let value_u = al.add(Ty::U32, false);
    stmts.push(Statement::Assign(
        Place::local(value_u),
        Rvalue::Bitcast {
            to: Ty::U32,
            operand: value,
        },
    ));
    let amount_u = al.add(Ty::U32, false);
    stmts.push(Statement::Assign(
        Place::local(amount_u),
        Rvalue::Bitcast {
            to: Ty::U32,
            operand: amount,
        },
    ));
    let shifted = al.add(Ty::U32, false);
    stmts.push(Statement::Assign(
        Place::local(shifted),
        Rvalue::BinaryOp(
            BinOp::Shr,
            copy(Place::local(value_u)),
            copy(Place::local(amount_u)),
        ),
    ));
    Rvalue::Bitcast {
        to: Ty::I32,
        operand: copy(Place::local(shifted)),
    }
}
