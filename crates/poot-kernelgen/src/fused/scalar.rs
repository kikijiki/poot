//! The scalar operators of a fused step and their emission in the float synthesizer.

use super::{
    Alloc, BinOp, Constant, Emit, FragmentDtype, KernelGenError, Local, MathOp, Operand, Place,
    RoundingConversions, Rvalue, Statement, Ty, UnOp, copy, emit_select, round_to_fragment,
};

/// A scalar op inside a fused elementwise kernel (G5), already lowered to kernel-ir ops by the caller
/// (`poot_graph_plan` translates the graph-ir region). Unary covers `neg`; Math covers the float
/// intrinsics (exp/sqrt); Binary covers the arithmetic ops.
///
/// Deliberately not `poot_graph_ir::FusedOp`: that is the semantic op set a region is typed with (a `Cast`, a
/// `Unary` of any `UnOp`), this is the set a kernel body has an emitter for (`Widen` is the lane decode of a
/// `Cast` to F32, `Recip`, `Tanh` and `Erf` are the unary ops with a synthesized body). Kernelgen does not
/// depend on the graph IR, and the one translation, `poot_graph_plan`'s `map_fused_op`, is total over the graph
/// ops: each is lowered or refused by name (`FusedStepGap`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FusedScalarOp {
    /// A kernel-ir unary op.
    Unary(UnOp),
    /// A kernel-ir math intrinsic.
    Math(MathOp),
    /// A kernel-ir binary op.
    Binary(BinOp),
    /// Reciprocal `1 / x`. Kernel-ir `UnOp` has no Recip variant, so it is expanded inline as a division
    /// (numerator 1.0). Lets Gated-DeltaNet normalization (`x * recip(sum)`) fuse into one kernel.
    Recip,
    /// Hyperbolic tangent. Kernel-ir has no tanh, so it is expanded inline in the overflow-free
    /// `sign(x) * (1 - t) / (1 + t)`, `t = exp(-2|x|)` form.
    Tanh,
    /// Error function. Kernel-ir has no erf, so it is expanded inline with an abs-folded
    /// Abramowitz-Stegun 7.1.26 polynomial (about 1.5e-7 max abs error).
    Erf,
    /// Pointwise select `(cond, if_true, if_false)`: the bit pattern of `if_true` where the I32 condition
    /// word is nonzero, else of `if_false` ([`emit_select`]). The condition is an I32 leaf; the
    /// branches are F32 or a two-byte float in a float region and I32 in an exact-I32 region.
    Select,
    /// Unsigned `>=` over I32 storage bits, writing I32 0 or 1. I32 fused regions only.
    GeU,
    /// Unsigned remainder of I32 storage bits (`(a as u32) % (b as u32)`), writing the I32 bit pattern
    /// of the u32 result. I32 fused regions only.
    RemU,
    /// `Cast` of a narrow leaf to f32. The leaf's lane ([`RowKernel::leaf_storage`](crate::RowKernel::leaf_storage), an epilogue's
    /// `leaf_storage`) already decodes its elements to f32 as it reads them, so the step is the register
    /// copy that names the widened value; no f32 copy of the stored leaf exists.
    Widen,
    /// `Cast` of an I32 value (a leaf, or an I32 step) to f32, rounding to nearest like the standalone cast
    /// kernel. The one step that takes an I32 word into a float region: the words are read in place and
    /// converted in a register, so neither a producer nor a consumer of the cast needs a kernel for it.
    I32ToF32,
    /// `Cast` of an f32 value to a fragment dtype (POOT-1448): the value rounded to nearest even, the rounding every
    /// narrowed operand read applies (one emitter for both). A body whose output is this step stores elements of
    /// the dtype, so the value is rounded once, where it is computed, and its readers read it as stored.
    Narrow(FragmentDtype),
}

/// The fragment dtype a body whose output is `op` stores its elements in: `Some` exactly for a
/// [`FusedScalarOp::Narrow`] output, `None` for an f32 store.
pub(crate) fn narrow_store(op: FusedScalarOp) -> Option<FragmentDtype> {
    match op {
        FusedScalarOp::Narrow(dtype) => Some(dtype),
        _ => None,
    }
}

/// A kernel-ir comparison op: yields i1, so when it appears in an f32 pipeline its result is cast to f32
/// (1.0 / 0.0). The graph IR currently produces only `Ge`; the others are handled for completeness.
pub(crate) fn is_cmp(op: BinOp) -> bool {
    matches!(
        op,
        BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge | BinOp::Eq | BinOp::Ne
    )
}

/// Whether `op` is a commutative floating-point binary op whose operand order the LLVM backend
/// canonicalizes (`fadd`, `fmul`, `fcmp oeq`, `fcmp une`). `BinOp::Min` and `BinOp::Max` are
/// excluded because signed-zero and NaN tie-breaking depend on operand order on AIE and in
/// `Body::interp`.
pub(crate) fn is_commutative_float_binop(op: BinOp) -> bool {
    matches!(op, BinOp::Add | BinOp::Mul | BinOp::Eq | BinOp::Ne)
}

/// Whether `op` is a commutative integer binary op whose operand order the LLVM backend
/// canonicalizes (`add`, `mul`, `and`, `or`, `xor`, `icmp eq`, `icmp ne`).
pub(super) fn is_commutative_i32_binop(op: BinOp) -> bool {
    matches!(
        op,
        BinOp::Add
            | BinOp::Mul
            | BinOp::BitAnd
            | BinOp::BitOr
            | BinOp::BitXor
            | BinOp::Eq
            | BinOp::Ne
    )
}

fn cmp_place(a: &Place, b: &Place) -> std::cmp::Ordering {
    use poot_kernel_ir::ProjectionElem;
    a.local
        .index
        .cmp(&b.local.index)
        .then_with(|| a.projection.len().cmp(&b.projection.len()))
        .then_with(|| {
            for (pa, pb) in a.projection.iter().zip(&b.projection) {
                let ord = match (pa, pb) {
                    (ProjectionElem::Deref, ProjectionElem::Deref) => std::cmp::Ordering::Equal,
                    (ProjectionElem::Deref, ProjectionElem::Index(_)) => std::cmp::Ordering::Less,
                    (ProjectionElem::Index(_), ProjectionElem::Deref) => {
                        std::cmp::Ordering::Greater
                    }
                    (ProjectionElem::Index(la), ProjectionElem::Index(lb)) => {
                        la.index.cmp(&lb.index)
                    }
                };
                if !ord.is_eq() {
                    return ord;
                }
            }
            std::cmp::Ordering::Equal
        })
}

fn constant_order_key(c: &Constant) -> (u8, u64) {
    match *c {
        Constant::Bool(b) => (0, u64::from(b)),
        Constant::Usize(u) => (1, u),
        Constant::I32(i) => (2, u64::from(i as u32)),
        Constant::U32(u) => (3, u64::from(u)),
        Constant::F32(f) => (4, u64::from(f.to_bits())),
        Constant::F64(f) => (5, f.to_bits()),
    }
}

fn cmp_operand(a: &Operand, b: &Operand) -> std::cmp::Ordering {
    match (a, b) {
        (Operand::Copy(pa), Operand::Copy(pb)) => cmp_place(pa, pb),
        (Operand::Copy(_), _) => std::cmp::Ordering::Less,
        (_, Operand::Copy(_)) => std::cmp::Ordering::Greater,
        (Operand::Move(pa), Operand::Move(pb)) => cmp_place(pa, pb),
        (Operand::Move(_), Operand::Const(_)) => std::cmp::Ordering::Less,
        (Operand::Const(_), Operand::Move(_)) => std::cmp::Ordering::Greater,
        (Operand::Const(ca), Operand::Const(cb)) => {
            constant_order_key(ca).cmp(&constant_order_key(cb))
        }
    }
}

/// Canonical `(lhs, rhs)` order for commutative binary ops (places by ascending `Local` index
/// before constants, matching LLVM operand canonicalization), so commuted spellings emit one
/// `Body` and one `KernelId`.
pub(super) fn canonical_binary_operands(
    is_commutative: bool,
    a: &Operand,
    b: &Operand,
) -> (Operand, Operand) {
    if is_commutative && cmp_operand(a, b).is_gt() {
        (b.clone(), a.clone())
    } else {
        (a.clone(), b.clone())
    }
}

pub(super) fn f32_lit(v: f32) -> Operand {
    Operand::Const(Constant::F32(v))
}

/// Straight-line emitter of f32 temporaries for the multi-instruction scalar expansions.
pub(super) struct Emitter<'a> {
    pub(super) al: &'a mut Alloc,
    pub(super) stmts: &'a mut Vec<Statement>,
}

impl Emitter<'_> {
    /// `tmp = rv` into a fresh f32 local; returns a copy-operand of it.
    fn rv(&mut self, rv: Rvalue) -> Operand {
        self.typed(Ty::F32, rv)
    }

    /// `tmp = rv` into a fresh local of `ty`; returns a copy-operand of it.
    pub(super) fn typed(&mut self, ty: Ty, rv: Rvalue) -> Operand {
        let d = self.al.add(ty, false);
        self.stmts.push(Statement::Assign(Place::local(d), rv));
        copy(Place::local(d))
    }

    fn bin(&mut self, a: Operand, op: BinOp, b: Operand) -> Operand {
        self.rv(Rvalue::BinaryOp(op, a, b))
    }

    fn math(&mut self, op: MathOp, x: Operand) -> Operand {
        self.rv(Rvalue::MathUnary(op, x))
    }

    /// `+1.0` where `x >= 0`, `-1.0` where `x < 0`; NaN maps to `-1.0`, harmless because the magnitude
    /// it multiplies is already NaN.
    fn sign(&mut self, x: Operand) -> Operand {
        let ge = self.al.add(Ty::Bool, false);
        self.stmts.push(Statement::Assign(
            Place::local(ge),
            Rvalue::BinaryOp(BinOp::Ge, x, f32_lit(0.0)),
        ));
        let one_or_zero = self.rv(Rvalue::Cast {
            to: Ty::F32,
            operand: copy(Place::local(ge)),
        });
        let twice = self.bin(one_or_zero, BinOp::Mul, f32_lit(2.0));
        self.bin(twice, BinOp::Sub, f32_lit(1.0))
    }
}

/// A [`FusedScalarOp`] with an f32 form: every op but the I32-only [`FusedScalarOp::GeU`] and
/// [`FusedScalarOp::RemU`]. What the f32 synthesizers and a contraction epilogue emit, so neither can be handed
/// an op it has no body for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FloatOp(FusedScalarOp);

impl FloatOp {
    /// `op`, if it has an f32 form.
    ///
    /// # Errors
    ///
    /// [`KernelGenError::ForeignToRegion`] for an I32-only op.
    pub fn new(op: FusedScalarOp) -> Result<Self, KernelGenError> {
        match op {
            FusedScalarOp::GeU | FusedScalarOp::RemU => Err(KernelGenError::ForeignToRegion {
                generator: "FloatOp",
                what: format!("the I32 op {op:?} over f32 values"),
            }),
            _ => Ok(Self(op)),
        }
    }

    /// The scalar op.
    pub fn get(self) -> FusedScalarOp {
        self.0
    }
}

/// The rvalue of `tanh(x)`, with the temporaries it needs pushed into `stmts`.
pub(crate) fn emit_tanh(x: Operand, al: &mut Alloc, stmts: &mut Vec<Statement>) -> Rvalue {
    // tanh(x) = sign(x) * (1 - t) / (1 + t), t = exp(-2|x|). The exponent is never positive, so
    // `exp` cannot overflow: tanh(+-100) and tanh(+-inf) are exactly +-1 (the textbook
    // `(e^x - e^-x) / (e^x + e^-x)` is inf/inf = NaN there).
    let mut em = Emitter { al, stmts };
    let ax = em.math(MathOp::Abs, x.clone());
    let m2a = em.bin(ax, BinOp::Mul, f32_lit(-2.0));
    let t = em.math(MathOp::Exp, m2a);
    let num = em.bin(f32_lit(1.0), BinOp::Sub, t.clone());
    let den = em.bin(f32_lit(1.0), BinOp::Add, t);
    let mag = em.bin(num, BinOp::Div, den);
    let sign = em.sign(x);
    Rvalue::BinaryOp(BinOp::Mul, mag, sign)
}

/// Emit `dst = op(operands...)` into `stmts`, allocating any temporaries from `al`. Most ops are a single
/// instruction; `Tanh` and `Erf` expand to inline sequences, and `Narrow` rounds as `conversions` says (the
/// device's, POOT-1458). Shared by both fused synthesizers.
pub(crate) fn emit_scalar_op(
    dst: Local,
    op: FloatOp,
    operands: &[Operand],
    conversions: RoundingConversions,
    al: &mut Alloc,
    stmts: &mut Vec<Statement>,
) {
    let rv = match op.get() {
        FusedScalarOp::Unary(u) => Rvalue::UnaryOp(u, operands[0].clone()),
        FusedScalarOp::Math(m) => Rvalue::MathUnary(m, operands[0].clone()),
        FusedScalarOp::Binary(b) if is_cmp(b) => {
            // a comparison yields i1; compute the bool then cast to f32 (1.0 / 0.0) to stay in the f32 chain.
            let (lhs, rhs) = canonical_binary_operands(
                is_commutative_float_binop(b),
                &operands[0],
                &operands[1],
            );
            let bcmp = al.add(Ty::Bool, false);
            stmts.push(Statement::Assign(
                Place::local(bcmp),
                Rvalue::BinaryOp(b, lhs, rhs),
            ));
            Rvalue::Cast {
                to: Ty::F32,
                operand: copy(Place::local(bcmp)),
            }
        }
        FusedScalarOp::Binary(b) => {
            let (lhs, rhs) = canonical_binary_operands(
                is_commutative_float_binop(b),
                &operands[0],
                &operands[1],
            );
            Rvalue::BinaryOp(b, lhs, rhs)
        }
        FusedScalarOp::Widen => Rvalue::Use(operands[0].clone()),
        FusedScalarOp::I32ToF32 => Rvalue::Cast {
            to: Ty::F32,
            operand: operands[0].clone(),
        },
        FusedScalarOp::Recip => Rvalue::BinaryOp(
            BinOp::Div,
            Operand::Const(Constant::F32(1.0)),
            operands[0].clone(),
        ),
        FusedScalarOp::Tanh => emit_tanh(operands[0].clone(), al, stmts),
        FusedScalarOp::Erf => {
            // erf(x) = sign(x) * E(a), a = |x|, with Abramowitz-Stegun 7.1.26 (no branch):
            //   t = 1/(1 + p*a),  E(a) = 1 - poly(t)*exp(-a^2),
            //   poly(t) = t*(a1 + t*(a2 + t*(a3 + t*(a4 + t*a5))))  (Horner).
            const P: f32 = 0.327_591_1;
            const A1: f32 = 0.254_829_6;
            const A2: f32 = -0.284_496_72;
            const A3: f32 = 1.421_413_8;
            const A4: f32 = -1.453_152_1;
            const A5: f32 = 1.061_405_4;
            let x = operands[0].clone();
            let mut em = Emitter { al, stmts };
            let ax = em.math(MathOp::Abs, x.clone());
            let pa = em.bin(ax, BinOp::Mul, f32_lit(P));
            let den = em.bin(pa, BinOp::Add, f32_lit(1.0));
            let t = em.bin(f32_lit(1.0), BinOp::Div, den);
            let mut h = em.rv(Rvalue::Use(f32_lit(A5)));
            for &ak in &[A4, A3, A2, A1] {
                let th = em.bin(t.clone(), BinOp::Mul, h);
                h = em.bin(f32_lit(ak), BinOp::Add, th);
            }
            let poly = em.bin(t, BinOp::Mul, h);
            let x2 = em.bin(x.clone(), BinOp::Mul, x.clone());
            let na2 = em.bin(x2, BinOp::Mul, f32_lit(-1.0));
            let e = em.math(MathOp::Exp, na2);
            let pe = em.bin(poly, BinOp::Mul, e);
            let mag = em.bin(f32_lit(1.0), BinOp::Sub, pe);
            let sign = em.sign(x);
            Rvalue::BinaryOp(BinOp::Mul, mag, sign)
        }
        FusedScalarOp::Select => emit_select(
            al,
            stmts,
            operands[0].clone(),
            operands[1].clone(),
            operands[2].clone(),
        ),
        FusedScalarOp::Narrow(dtype) => {
            let mut e = Emit::new(al);
            let x = e.let_(Ty::F32, Rvalue::Use(operands[0].clone()));
            let rounded = round_to_fragment(&mut e, conversions, dtype, x);
            stmts.extend(e.take());
            Rvalue::Use(copy(Place::local(rounded)))
        }
        FusedScalarOp::GeU | FusedScalarOp::RemU => unreachable!("FloatOp holds no I32-only op"),
    };
    stmts.push(Statement::Assign(Place::local(dst), rv));
}
