//! `fold_unit_indexed_matmuls`: rewrite `K == 1` unit-activation `IndexedMatMul` bias lookups into
//! `Gather` or `DenseRowGather`, eliminating barrier GEMVs and dead `ones` broadcasts.
//!
//! MoE tracers with per-expert bias emit `bias[ids[m]]` as a `K == 1` `IndexedMatMul` against a
//! broadcast column of `+1.0f32` so pre-`compile` staged passes (`host_gather_tables` and
//! `pool_experts`) keep bias tables on device and pool them alongside expert weights. Inside
//! `compile`, this pass canonicalizes proven unit-activation `K == 1` indexed contractions into
//! axis-0 row gathers (`Gather` or packed `DenseRowGather`) with bit-exact IEEE-754 semantics.

use std::collections::{HashMap, HashSet};

use poot_graph_ir::{
    Atom, ComputedConst, EditError, ElementwiseBinOp, ElementwiseUnOp, Eqn, ExpertRows, Graph,
    IndexRange, OpKind, OperandPrecision, Scalar, Storage, TensorType, ValueId, ValueMeta,
    ValueTable, value_ranges,
};
use poot_tensor::DType;

const UNIT_F32_BITS: u32 = 1.0f32.to_bits();
const POS_ZERO_F32_BITS: u32 = 0.0f32.to_bits();
const NEG_ZERO_F32_BITS: u32 = (-0.0f32).to_bits();

/// Upper bound on materialized elements when constant-folding a computed table or iota.
const MAX_CONST_EVAL_ELEMS: usize = 4096;

/// Compile-time F32 value proved by pure graph structure (computed constants and exact F32 ops).
#[derive(Clone, Debug, PartialEq, Eq)]
enum ConstF32 {
    /// Every element has this exact IEEE-754 f32 bit pattern.
    Splat(u32),
    /// Non-empty exact IEEE-754 f32 bit patterns in row-major order (not all identical).
    Values(Vec<u32>),
    /// Every element is a finite non-negative f32 (used for large `Iota` ranges without allocating).
    NonNegFinite,
}

impl ConstF32 {
    fn from_bits(bits: Vec<u32>) -> Option<Self> {
        let &first = bits.first()?;
        if bits.iter().all(|&b| b == first) {
            Some(Self::Splat(first))
        } else {
            Some(Self::Values(bits))
        }
    }

    fn is_all_nonneg_finite(&self) -> bool {
        match self {
            Self::NonNegFinite => true,
            Self::Splat(b) => {
                let f = f32::from_bits(*b);
                f.is_finite() && !f.is_sign_negative()
            }
            Self::Values(vs) => vs.iter().all(|&b| {
                let f = f32::from_bits(b);
                f.is_finite() && !f.is_sign_negative()
            }),
        }
    }
}

fn eval_iota_f32(len: usize) -> Option<ConstF32> {
    if len == 0 {
        return None;
    }
    if len == 1 {
        return Some(ConstF32::Splat(POS_ZERO_F32_BITS));
    }
    if len <= MAX_CONST_EVAL_ELEMS {
        let bits = (0..len).map(|i| (i as f32).to_bits()).collect();
        return ConstF32::from_bits(bits);
    }
    (len <= (1 << f32::MANTISSA_DIGITS)).then_some(ConstF32::NonNegFinite)
}

fn eval_bin_f32(op: ElementwiseBinOp, a: f32, b: f32) -> Option<f32> {
    match op {
        ElementwiseBinOp::Add => Some(a + b),
        ElementwiseBinOp::Sub => Some(a - b),
        ElementwiseBinOp::Mul => Some(a * b),
        ElementwiseBinOp::Div => Some(a / b),
        _ => None,
    }
}

fn eval_atom_f32(
    g: &Graph,
    producer: &ValueTable<Option<usize>>,
    atom: Atom,
    cache: &mut HashMap<ValueId, Option<ConstF32>>,
) -> Option<ConstF32> {
    match atom {
        Atom::Lit(Scalar::F32(x)) => Some(ConstF32::Splat(x.to_bits())),
        Atom::Lit(_) => None,
        Atom::Value(v) => eval_const_f32(g, producer, v, cache),
    }
}

fn eval_const_f32(
    g: &Graph,
    producer: &ValueTable<Option<usize>>,
    value: ValueId,
    cache: &mut HashMap<ValueId, Option<ConstF32>>,
) -> Option<ConstF32> {
    if let Some(cached) = cache.get(&value) {
        return cached.clone();
    }
    if g.aval(value).dtype != DType::F32 {
        cache.insert(value, None);
        return None;
    }
    let result = match producer[value] {
        None => match g.meta(value).storage {
            Storage::Computed(ComputedConst::Iota {
                len,
                dtype: DType::F32,
            }) => eval_iota_f32(len),
            Storage::Computed(computed @ ComputedConst::Table(table)) => {
                let numel: usize = table.shape().iter().product();
                if numel == 0 || numel > MAX_CONST_EVAL_ELEMS {
                    None
                } else {
                    computed
                        .tensor()
                        .ok()
                        .and_then(|t| t.to_f32().ok().map(|s| s.to_vec()))
                        .and_then(|vals| {
                            ConstF32::from_bits(vals.into_iter().map(f32::to_bits).collect())
                        })
                }
            }
            _ => None,
        },
        Some(idx) => {
            let eqn = &g.eqns()[idx];
            match (&eqn.op, eqn.inputs.as_slice()) {
                (
                    OpKind::Iota {
                        len,
                        dtype: DType::F32,
                    },
                    [],
                ) => eval_iota_f32(*len),
                (OpKind::Reshape { .. }, [input]) => eval_atom_f32(g, producer, *input, cache),
                (OpKind::Broadcast { .. } | OpKind::Transpose { .. }, [input]) => {
                    match eval_atom_f32(g, producer, *input, cache)? {
                        ConstF32::Splat(b) => Some(ConstF32::Splat(b)),
                        other if other.is_all_nonneg_finite() => Some(ConstF32::NonNegFinite),
                        _ => None,
                    }
                }
                (OpKind::Slice { axis, start, end }, [input]) => {
                    match eval_atom_f32(g, producer, *input, cache)? {
                        ConstF32::Splat(b) => Some(ConstF32::Splat(b)),
                        ConstF32::Values(vs)
                            if matches!(input, Atom::Value(src) if g.aval(*src).rank() == 1)
                                && *axis == 0
                                && *start < *end
                                && *end <= vs.len() =>
                        {
                            ConstF32::from_bits(vs[*start..*end].to_vec())
                        }
                        other if other.is_all_nonneg_finite() => Some(ConstF32::NonNegFinite),
                        _ => None,
                    }
                }
                (OpKind::Concat { .. }, inputs) if !inputs.is_empty() => {
                    let mut splat: Option<u32> = None;
                    for &input in inputs {
                        match eval_atom_f32(g, producer, input, cache) {
                            Some(ConstF32::Splat(b)) => match splat {
                                None => splat = Some(b),
                                Some(prev) if prev == b => {}
                                Some(_) => {
                                    splat = None;
                                    break;
                                }
                            },
                            _ => {
                                splat = None;
                                break;
                            }
                        }
                    }
                    splat.map(ConstF32::Splat)
                }
                (OpKind::Unary(ElementwiseUnOp::Neg), [input]) => {
                    match eval_atom_f32(g, producer, *input, cache)? {
                        ConstF32::Splat(a) => Some(ConstF32::Splat((-f32::from_bits(a)).to_bits())),
                        ConstF32::Values(vs) => ConstF32::from_bits(
                            vs.into_iter()
                                .map(|a| (-f32::from_bits(a)).to_bits())
                                .collect(),
                        ),
                        ConstF32::NonNegFinite => None,
                    }
                }
                (OpKind::Binary(op), [lhs, rhs]) => {
                    let a = eval_atom_f32(g, producer, *lhs, cache)?;
                    let b = eval_atom_f32(g, producer, *rhs, cache)?;
                    match (a, b) {
                        (ConstF32::Splat(la), ConstF32::Splat(rb)) => {
                            eval_bin_f32(*op, f32::from_bits(la), f32::from_bits(rb))
                                .map(|r| ConstF32::Splat(r.to_bits()))
                        }
                        (ConstF32::Values(va), ConstF32::Splat(rb)) => {
                            let rb_f = f32::from_bits(rb);
                            let out: Option<Vec<u32>> = va
                                .into_iter()
                                .map(|la| {
                                    eval_bin_f32(*op, f32::from_bits(la), rb_f).map(f32::to_bits)
                                })
                                .collect();
                            out.and_then(ConstF32::from_bits)
                        }
                        (ConstF32::Splat(la), ConstF32::Values(vb)) => {
                            let la_f = f32::from_bits(la);
                            let out: Option<Vec<u32>> = vb
                                .into_iter()
                                .map(|rb| {
                                    eval_bin_f32(*op, la_f, f32::from_bits(rb)).map(f32::to_bits)
                                })
                                .collect();
                            out.and_then(ConstF32::from_bits)
                        }
                        (ConstF32::Values(va), ConstF32::Values(vb)) if va.len() == vb.len() => {
                            let out: Option<Vec<u32>> = va
                                .into_iter()
                                .zip(vb)
                                .map(|(la, rb)| {
                                    eval_bin_f32(*op, f32::from_bits(la), f32::from_bits(rb))
                                        .map(f32::to_bits)
                                })
                                .collect();
                            out.and_then(ConstF32::from_bits)
                        }
                        (ConstF32::NonNegFinite, ConstF32::Splat(z))
                        | (ConstF32::Splat(z), ConstF32::NonNegFinite)
                            if *op == ElementwiseBinOp::Mul
                                && (z == POS_ZERO_F32_BITS || z == NEG_ZERO_F32_BITS) =>
                        {
                            Some(ConstF32::Splat(z))
                        }
                        _ => None,
                    }
                }
                _ => None,
            }
        }
    };
    cache.insert(value, result.clone());
    result
}

fn is_liveness_root(g: &Graph, value: ValueId) -> bool {
    g.liveness_roots().any(|root| root == value)
}

/// Whether `table` (`[experts, n]`, `BF16` or `E4M3FN`) can be read directly by `DenseRowGather`
/// without violating any backend's packed-lane storage invariants.
fn can_use_dense_row_gather(
    g: &Graph,
    table: ValueId,
    consumers: &ValueTable<Vec<usize>>,
    replacing_consumer: usize,
) -> bool {
    if is_liveness_root(g, table) {
        return false;
    }
    match g.aval(table).dtype {
        DType::BF16 => {
            if !g.meta(table).storage.holds_weight_bytes() {
                return false;
            }
            // Every remaining consumer of `table` must also be a packed BF16 reader so
            // `bf16_const_lane` stays `Bf16ConstLane::Packed` on native-BF16 GPUs (ROCm/PTX).
            consumers[table].iter().all(|&c| {
                if c == replacing_consumer {
                    return true;
                }
                let eqn = &g.eqns()[c];
                eqn.inputs.iter().enumerate().all(|(pos, operand)| {
                    !matches!(operand, Atom::Value(v) if *v == table)
                        || match &eqn.op {
                            OpKind::Cast { to: DType::F32 } | OpKind::DenseRowGather { .. } => {
                                pos == 0
                            }
                            op if op.dense_weight().is_some()
                                || matches!(op, OpKind::IndexedMatMul { .. }) =>
                            {
                                pos == 1
                            }
                            _ => false,
                        }
                })
            })
        }
        DType::E4M3FN => {
            // `e4m3_row_gather_table_storages` requires a non-escaping `Storage::Const` whose sole
            // reader is `DenseRowGather { source: E4M3FN }` at position 0.
            g.meta(table).storage == Storage::Const
                && consumers[table].len() == 1
                && consumers[table][0] == replacing_consumer
        }
        _ => false,
    }
}

/// Whether equation `idx` is an F32 contraction whose accumulator starts at `+0.0f32` and therefore
/// can never produce `-0.0f32` under IEEE-754 round-to-nearest-even.
fn is_non_neg_zero_f32_contraction(g: &Graph, idx: usize) -> bool {
    let eqn = &g.eqns()[idx];
    g.aval(eqn.out).dtype == DType::F32
        && matches!(
            eqn.op,
            OpKind::MatMul { .. }
                | OpKind::IndexedMatMul { .. }
                | OpKind::DenseContraction { .. }
                | OpKind::GroupedDenseContraction { .. }
                | OpKind::PackedContraction { .. }
        )
}

enum WeightPlan {
    /// Gather directly from a rank-2 narrow table (`BF16` or `E4M3FN`) into F32 via `DenseRowGather`.
    DenseRow {
        table: ValueId,
        source: DType,
        remove: Vec<usize>,
    },
    /// Gather from a rank-2 `[experts, n]` table via `Gather { axis: 0 }`, optionally widening to F32.
    Direct {
        table: ValueId,
        widen: bool,
        remove: Vec<usize>,
    },
    /// Reshape `[experts, 1, n]` to `[experts, n]`, gather on axis 0, optionally widen to F32.
    Reshape {
        w: ValueId,
        experts: usize,
        n: usize,
        widen: bool,
    },
}

struct Candidate {
    eqn_idx: usize,
    ids: ValueId,
    weight: WeightPlan,
}

fn classify_weight(
    g: &Graph,
    producer: &ValueTable<Option<usize>>,
    consumers: &ValueTable<Vec<usize>>,
    w: ValueId,
    experts: usize,
    n: usize,
) -> Option<WeightPlan> {
    let w_dtype = g.aval(w).dtype;
    if let Some(reshape_idx) = producer[w]
        && let (OpKind::Reshape { .. }, [Atom::Value(table_2d)]) = (
            &g.eqns()[reshape_idx].op,
            g.eqns()[reshape_idx].inputs.as_slice(),
        )
        && g.aval(*table_2d).shape == [experts, n]
        && g.aval(*table_2d).dtype == w_dtype
    {
        let table_2d = *table_2d;
        let reshape_removable = consumers[w].len() == 1 && !is_liveness_root(g, w);
        if reshape_removable
            && w_dtype == DType::F32
            && consumers[table_2d].len() == 1
            && !is_liveness_root(g, table_2d)
            && let Some(cast_idx) = producer[table_2d]
            && let (OpKind::Cast { to: DType::F32 }, [Atom::Value(narrow_2d)]) =
                (&g.eqns()[cast_idx].op, g.eqns()[cast_idx].inputs.as_slice())
            && g.aval(*narrow_2d).shape == [experts, n]
            && matches!(g.aval(*narrow_2d).dtype, DType::BF16 | DType::E4M3FN)
            && can_use_dense_row_gather(g, *narrow_2d, consumers, cast_idx)
        {
            return Some(WeightPlan::DenseRow {
                table: *narrow_2d,
                source: g.aval(*narrow_2d).dtype,
                remove: vec![reshape_idx, cast_idx],
            });
        }
        let remove = if reshape_removable {
            vec![reshape_idx]
        } else {
            Vec::new()
        };
        return match w_dtype {
            DType::F32 => Some(WeightPlan::Direct {
                table: table_2d,
                widen: false,
                remove,
            }),
            DType::F16 => Some(WeightPlan::Direct {
                table: table_2d,
                widen: true,
                remove,
            }),
            DType::BF16 => {
                if reshape_removable
                    && can_use_dense_row_gather(g, table_2d, consumers, reshape_idx)
                {
                    Some(WeightPlan::DenseRow {
                        table: table_2d,
                        source: DType::BF16,
                        remove,
                    })
                } else if g.meta(table_2d).storage == Storage::Device {
                    Some(WeightPlan::Direct {
                        table: table_2d,
                        widen: true,
                        remove,
                    })
                } else {
                    None
                }
            }
            _ => None,
        };
    }

    match w_dtype {
        DType::F32 => Some(WeightPlan::Reshape {
            w,
            experts,
            n,
            widen: false,
        }),
        DType::F16 => Some(WeightPlan::Reshape {
            w,
            experts,
            n,
            widen: true,
        }),
        // A direct `[E, 1, N]` BF16 weight cannot safely route through a newly inserted `Reshape`
        // into `DenseRowGather` on native-BF16 GPUs (`bf16_const_lane` treats a non-view `Reshape`
        // as a native reader). Leave it as `IndexedMatMul`.
        _ => None,
    }
}

/// Whether `eqn_out` is consumed solely by `Add(contraction, eqn_out)` (in either operand order)
/// where `contraction` is an F32 contraction that is not itself rewritten by this pass.
///
/// Under IEEE-754 RNE, an F32 contraction accumulator starts at `+0.0f32` and can never produce
/// `-0.0f32`, so `y + b` is bit-identical to `y + (b + 0.0f32)` for every `b` (including `-0.0f32`
/// and `sNaN`). Eliding the canonical `+ 0.0f32` lets `fuse_contraction_epilogues` fuse the bias
/// add directly into the contraction store with zero extra pointwise dispatches.
fn can_elide_zero_add(
    g: &Graph,
    eqn_out: ValueId,
    producer: &ValueTable<Option<usize>>,
    consumers: &ValueTable<Vec<usize>>,
    rewritten: &HashSet<usize>,
) -> bool {
    if is_liveness_root(g, eqn_out) || consumers[eqn_out].is_empty() {
        return false;
    }
    consumers[eqn_out].iter().all(|&c_idx| {
        let consumer = &g.eqns()[c_idx];
        if consumer.op != OpKind::Binary(ElementwiseBinOp::Add)
            || g.aval(consumer.out).dtype != DType::F32
        {
            return false;
        }
        let other = match consumer.inputs.as_slice() {
            [Atom::Value(a), Atom::Value(b)] if *a == eqn_out && *b != eqn_out => *b,
            [Atom::Value(a), Atom::Value(b)] if *b == eqn_out && *a != eqn_out => *a,
            _ => return false,
        };
        producer[other].is_some_and(|p_idx| {
            !rewritten.contains(&p_idx) && is_non_neg_zero_f32_contraction(g, p_idx)
        })
    })
}

fn infer_eqn(g: &Graph, op: &OpKind, inputs: &[Atom]) -> Option<TensorType> {
    let types: Vec<TensorType> = inputs
        .iter()
        .map(|atom| match atom {
            Atom::Value(v) => g.aval(*v).clone(),
            Atom::Lit(s) => s.ty(),
        })
        .collect();
    op.infer(&types).ok()
}

struct Emitter<'a> {
    draft: &'a mut poot_graph_ir::GraphEdit,
    rebuilt: Vec<Eqn>,
    layer: Option<poot_graph_ir::LayerIndex>,
    target_out: ValueId,
    expected_aval: TensorType,
}

impl Emitter<'_> {
    fn temp(&mut self, op: OpKind, inputs: Vec<Atom>) -> Option<ValueId> {
        let aval = infer_eqn(self.draft, &op, &inputs)?;
        let id = self
            .draft
            .push_value(ValueMeta::new(aval, Storage::Device, None));
        self.rebuilt.push(Eqn {
            op,
            inputs,
            out: id,
            layer: self.layer,
        });
        Some(id)
    }

    fn finish(&mut self, op: OpKind, inputs: Vec<Atom>) -> bool {
        if infer_eqn(self.draft, &op, &inputs).as_ref() != Some(&self.expected_aval) {
            return false;
        }
        self.rebuilt.push(Eqn {
            op,
            inputs,
            out: self.target_out,
            layer: self.layer,
        });
        true
    }

    fn gather_tail(
        &mut self,
        table_2d: ValueId,
        ids: ValueId,
        widen: bool,
        elide_zero: bool,
    ) -> bool {
        let gather_op = OpKind::Gather { axis: 0 };
        let gather_in = vec![Atom::Value(table_2d), Atom::Value(ids)];
        if !widen && elide_zero {
            return self.finish(gather_op, gather_in);
        }
        let Some(gathered) = self.temp(gather_op, gather_in) else {
            return false;
        };
        let f32_val = if widen {
            let cast_op = OpKind::Cast { to: DType::F32 };
            let cast_in = vec![Atom::Value(gathered)];
            if elide_zero {
                return self.finish(cast_op, cast_in);
            }
            let Some(widened) = self.temp(cast_op, cast_in) else {
                return false;
            };
            widened
        } else {
            gathered
        };
        self.finish(
            OpKind::Binary(ElementwiseBinOp::Add),
            vec![Atom::Value(f32_val), Atom::Lit(Scalar::F32(0.0))],
        )
    }
}

/// Rewrite every `K == 1` unit-activation `IndexedMatMul` whose indices are proven in-bounds into
/// `Gather` / `DenseRowGather` (plus canonical `+ 0.0f32` whenever required for `-0.0f32` bit
/// equivalence).
///
/// Value ids of every surviving equation are preserved; dead `ones` chains are left for `dce`.
/// Idempotent: a rewritten graph has no matching `K == 1` unit-activation `IndexedMatMul` left.
pub(crate) fn fold_unit_indexed_matmuls(g: &Graph) -> Result<Graph, EditError> {
    // Fast path: skip all analyses when no `K == 1` per-row exact `IndexedMatMul` exists.
    let has_k1 = g.eqns().iter().any(|eqn| {
        matches!(
            (&eqn.op, eqn.inputs.as_slice()),
            (
                OpKind::IndexedMatMul {
                    rows: ExpertRows::PerRow,
                    precision: OperandPrecision::Exact,
                },
                [Atom::Value(_), Atom::Value(w), Atom::Value(_)],
            ) if matches!(g.aval(*w).shape.as_slice(), [_, 1, _])
        )
    });
    if !has_k1 {
        return Ok(g.clone());
    }

    let mut producer: ValueTable<Option<usize>> = ValueTable::filled(g.values().len(), None);
    let mut consumers: ValueTable<Vec<usize>> = ValueTable::filled(g.values().len(), Vec::new());
    for (idx, eqn) in g.eqns().iter().enumerate() {
        producer[eqn.out] = Some(idx);
        for operand in &eqn.inputs {
            if let Atom::Value(v) = operand {
                consumers[*v].push(idx);
            }
        }
    }

    let ranges = value_ranges(g);
    let mut const_cache: HashMap<ValueId, Option<ConstF32>> = HashMap::new();
    let mut candidates: Vec<Candidate> = Vec::new();

    for (eqn_idx, eqn) in g.eqns().iter().enumerate() {
        if !matches!(
            eqn.op,
            OpKind::IndexedMatMul {
                rows: ExpertRows::PerRow,
                precision: OperandPrecision::Exact,
            }
        ) {
            continue;
        }
        let [Atom::Value(x), Atom::Value(w), Atom::Value(ids)] = eqn.inputs.as_slice() else {
            continue;
        };
        let (x, w, ids) = (*x, *w, *ids);

        let out_aval = g.aval(eqn.out);
        if out_aval.dtype != DType::F32 {
            continue;
        }
        let &[m, n] = out_aval.shape.as_slice() else {
            continue;
        };
        if m == 0 || n == 0 {
            continue;
        }
        if g.aval(x).dtype != DType::F32 || g.aval(x).shape != [m, 1] {
            continue;
        }
        let &[experts, 1, w_n] = g.aval(w).shape.as_slice() else {
            continue;
        };
        if experts == 0
            || w_n != n
            || !matches!(g.aval(w).dtype, DType::F32 | DType::BF16 | DType::F16)
        {
            continue;
        }
        if g.aval(ids).dtype != DType::I32 || g.aval(ids).shape != [m] {
            continue;
        }

        // Fail closed unless `ids` is proven in `[0, experts)`.
        let proven = ranges[ids].unwrap_or(IndexRange::I32);
        if !IndexRange::below(experts).is_some_and(|valid| proven.within(&valid)) {
            continue;
        }

        // Fail closed unless every element of `x` is proven bit-identical to `+1.0f32`.
        if eval_const_f32(g, &producer, x, &mut const_cache) != Some(ConstF32::Splat(UNIT_F32_BITS))
        {
            continue;
        }

        let Some(weight) = classify_weight(g, &producer, &consumers, w, experts, n) else {
            continue;
        };
        candidates.push(Candidate {
            eqn_idx,
            ids,
            weight,
        });
    }

    if candidates.is_empty() {
        return Ok(g.clone());
    }

    let rewritten_set: HashSet<usize> = candidates.iter().map(|c| c.eqn_idx).collect();
    let mut out = g.edit();
    let mut replacements: HashMap<usize, Vec<Eqn>> = HashMap::new();
    let mut removed: HashSet<usize> = HashSet::new();

    for cand in candidates {
        let orig = &g.eqns()[cand.eqn_idx];
        let layer = orig.layer;
        let target_out = orig.out;
        let expected_aval = g.aval(target_out).clone();
        let elide_zero = can_elide_zero_add(g, target_out, &producer, &consumers, &rewritten_set);

        let values_before = out.values().len();
        let mut emitter = Emitter {
            draft: &mut out,
            rebuilt: Vec::new(),
            layer,
            target_out,
            expected_aval,
        };

        let (ok, to_remove) = match cand.weight {
            WeightPlan::DenseRow {
                table,
                source,
                remove,
            } => {
                let op = OpKind::DenseRowGather { source };
                let inputs = vec![Atom::Value(table), Atom::Value(cand.ids)];
                let ok = if elide_zero {
                    emitter.finish(op, inputs)
                } else if let Some(gathered) = emitter.temp(op, inputs) {
                    emitter.finish(
                        OpKind::Binary(ElementwiseBinOp::Add),
                        vec![Atom::Value(gathered), Atom::Lit(Scalar::F32(0.0))],
                    )
                } else {
                    false
                };
                (ok, remove)
            }
            WeightPlan::Direct {
                table,
                widen,
                remove,
            } => (
                emitter.gather_tail(table, cand.ids, widen, elide_zero),
                remove,
            ),
            WeightPlan::Reshape {
                w,
                experts,
                n,
                widen,
            } => {
                let reshape_op = OpKind::Reshape {
                    shape: vec![experts, n],
                };
                let ok = if let Some(table_2d) = emitter.temp(reshape_op, vec![Atom::Value(w)]) {
                    emitter.gather_tail(table_2d, cand.ids, widen, elide_zero)
                } else {
                    false
                };
                (ok, Vec::new())
            }
        };

        let rebuilt = emitter.rebuilt;
        if !ok {
            out.truncate_values(values_before);
            continue;
        }
        removed.extend(to_remove);
        replacements.insert(cand.eqn_idx, rebuilt);
    }

    if replacements.is_empty() {
        return Ok(g.clone());
    }

    out.set_eqns(
        g.eqns()
            .iter()
            .enumerate()
            .filter_map(|(idx, eqn)| {
                replacements
                    .get(&idx)
                    .cloned()
                    .or_else(|| (!removed.contains(&idx)).then(|| vec![eqn.clone()]))
            })
            .flatten()
            .collect(),
    );
    out.commit()
}

#[cfg(test)]
mod tests {
    use super::*;
    use poot_eval::{EvalOptions, Value, eval};
    use poot_graph_ir::{Builder, ConstTable, TableConst, ValidationId};
    use poot_tensor::{HostTensor, float::f32_to_bf16};
    use std::collections::HashMap;

    #[derive(Debug, PartialEq, Eq, Hash)]
    struct FixedF32Table {
        shape: Vec<usize>,
        bits: Vec<u32>,
    }

    impl ConstTable for FixedF32Table {
        fn shape(&self) -> Vec<usize> {
            self.shape.clone()
        }

        fn values(&self) -> Vec<f32> {
            self.bits.iter().map(|&b| f32::from_bits(b)).collect()
        }
    }

    fn eval_f32_bits(g: &Graph, named_inputs: &HashMap<String, HostTensor>) -> Vec<u32> {
        let mut inputs: HashMap<ValueId, Value> = HashMap::new();
        for &id in g.inputs() {
            match g.meta(id).storage {
                Storage::Computed(payload) => {
                    inputs.insert(id, Value::from(payload.tensor().expect("computed const")));
                }
                _ => {
                    let name = g
                        .meta(id)
                        .name()
                        .expect("test input has a name")
                        .into_owned();
                    let tensor = named_inputs
                        .get(&name)
                        .unwrap_or_else(|| panic!("missing test input {name:?}"))
                        .clone();
                    inputs.insert(id, Value::from(tensor));
                }
            }
        }
        let out = eval(g, &inputs, EvalOptions::default()).expect("eval succeeds");
        out.output
            .into_host()
            .expect("host output")
            .to_f32()
            .expect("f32 output")
            .iter()
            .map(|&v| v.to_bits())
            .collect()
    }

    fn ranged_ids(b: &Builder, name: &str, m: usize, experts: usize) -> poot_graph_ir::Traced {
        b.constant_ranged(
            name,
            TensorType::new(vec![m], DType::I32),
            IndexRange::below(experts).expect("non-empty experts"),
        )
        .unwrap()
    }

    fn expert_rows_ones(b: &Builder, m: usize) -> poot_graph_ir::Traced {
        let one = b
            .binary_scalar(
                ElementwiseBinOp::Add,
                b.binary_scalar(ElementwiseBinOp::Mul, b.iota(1).unwrap(), Scalar::F32(0.0))
                    .unwrap(),
                Scalar::F32(1.0),
            )
            .unwrap();
        b.broadcast(b.reshape(one, vec![1, 1]).unwrap(), vec![m, 1])
            .unwrap()
    }

    fn has_indexed_matmul(g: &Graph) -> bool {
        g.eqns()
            .iter()
            .any(|e| matches!(e.op, OpKind::IndexedMatMul { .. }))
    }

    /// IEEE-754 bit-exact equivalence for standalone F32 and BF16 bias tables containing `+0.0`,
    /// `-0.0` (must become `+0.0` = `0x0000_0000`), subnormals, normals, `+/-inf`, and `qNaN`.
    ///
    /// Mutation: drop the canonical `+ 0.0f32` emission in `fold_unit_indexed_matmuls` for
    /// standalone outputs; the `-0.0f32` element returns `0x8000_0000` instead of `0x0000_0000`
    /// and this test goes red.
    #[test]
    fn standalone_f32_and_bf16_bit_exact_including_neg_zero_and_specials() {
        const EXPERTS: usize = 2;
        const N: usize = 8;
        const M: usize = 3;

        let special_f32: Vec<f32> = vec![
            0.0f32,
            -0.0f32,
            f32::from_bits(1),           // smallest positive subnormal
            f32::from_bits(0x8000_0001), // smallest negative subnormal
            1.5f32,
            -2.25f32,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            -0.0f32,
            0.0f32,
            42.0f32,
            -0.0f32,
            f32::MIN_POSITIVE,
            -f32::MAX,
            f32::MAX,
        ];
        let ids_data = vec![0i32, 1, 0];

        // 1. F32 bias table
        let b = Builder::for_tests();
        let bias = b
            .constant("bias", TensorType::f32(vec![EXPERTS, N]))
            .unwrap();
        let ids = ranged_ids(&b, "ids", M, EXPERTS);
        let ones = expert_rows_ones(&b, M);
        let out = b
            .indexed_matmul(ones, b.reshape(bias, vec![EXPERTS, 1, N]).unwrap(), ids)
            .unwrap();
        let before = crate::passes::fold_iota(&b.finish(out).unwrap()).unwrap();
        let after = fold_unit_indexed_matmuls(&before).unwrap();

        assert!(!has_indexed_matmul(&after), "K=1 IndexedMatMul must fold");
        assert!(
            after
                .eqns()
                .iter()
                .any(|e| matches!(e.op, OpKind::Gather { axis: 0 })),
            "F32 bias must rewrite to Gather"
        );
        assert!(
            after
                .eqns()
                .iter()
                .any(|e| matches!(e.op, OpKind::Binary(ElementwiseBinOp::Add))),
            "standalone output must keep canonical +0.0f32"
        );

        let mut inputs = HashMap::new();
        inputs.insert(
            "bias".to_string(),
            HostTensor::f32(vec![EXPERTS, N], special_f32.clone()),
        );
        inputs.insert(
            "ids".to_string(),
            HostTensor::i32(vec![M], ids_data.clone()),
        );

        let before_bits = eval_f32_bits(&before, &inputs);
        let after_bits = eval_f32_bits(&after, &inputs);
        assert_eq!(after_bits, before_bits, "F32 bit-exact parity failed");
        // Verify row 0 col 1 (`-0.0f32` in bias) was canonicalized to `+0.0f32` (`0x0000_0000`).
        assert_eq!(
            after_bits[1], 0x0000_0000,
            "-0.0f32 must canonicalize to +0.0f32"
        );

        // 2. BF16 bias table (Cast(F32) -> Reshape([E, 1, N]))
        let b = Builder::for_tests();
        let bias = b
            .constant("bias", TensorType::new(vec![EXPERTS, N], DType::BF16))
            .unwrap();
        let ids = ranged_ids(&b, "ids", M, EXPERTS);
        let ones = expert_rows_ones(&b, M);
        let bias_f32 = b.cast(bias, DType::F32).unwrap();
        let out = b
            .indexed_matmul(ones, b.reshape(bias_f32, vec![EXPERTS, 1, N]).unwrap(), ids)
            .unwrap();
        let before = crate::passes::fold_iota(&b.finish(out).unwrap()).unwrap();
        let after = fold_unit_indexed_matmuls(&before).unwrap();

        assert!(
            !has_indexed_matmul(&after),
            "BF16 K=1 IndexedMatMul must fold"
        );
        assert!(
            after.eqns().iter().any(|e| matches!(
                e.op,
                OpKind::DenseRowGather {
                    source: DType::BF16
                }
            )),
            "BF16 bias must fold directly to DenseRowGather"
        );

        let bf16_vals: Vec<f32> = vec![
            0.0f32,
            -0.0f32,
            1.0f32,
            -2.0f32,
            0.5f32,
            -0.25f32,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            -0.0f32,
            0.0f32,
            3.5f32,
            -0.0f32,
            1e-38f32,
            -1e38f32,
            1e38f32,
        ];
        let mut bf16_inputs = HashMap::new();
        bf16_inputs.insert(
            "bias".to_string(),
            HostTensor::bf16(
                vec![EXPERTS, N],
                bf16_vals.iter().map(|&v| f32_to_bf16(v)).collect(),
            ),
        );
        bf16_inputs.insert("ids".to_string(), HostTensor::i32(vec![M], ids_data));

        let before_bits = eval_f32_bits(&before, &bf16_inputs);
        let after_bits = eval_f32_bits(&after, &bf16_inputs);
        assert_eq!(after_bits, before_bits, "BF16 bit-exact parity failed");
        assert_eq!(
            after_bits[1], 0x0000_0000,
            "BF16 -0.0 must canonicalize to +0.0f32"
        );
    }

    /// Adding two rewritten unit `IndexedMatMul`s whose biases both hold `-0.0f32` must keep
    /// `+ 0.0f32` on both so `(+0.0) + (+0.0) == +0.0` (not `(-0.0) + (-0.0) == -0.0`).
    ///
    /// Mutation: remove `!rewritten.contains(&p_idx)` in `can_elide_zero_add`; both elide `+ 0.0`
    /// and the output bit flips from `0x0000_0000` to `0x8000_0000`.
    #[test]
    fn two_unit_indexed_matmuls_added_together_preserve_positive_zero() {
        let b = Builder::for_tests();
        let b1 = b.constant("b1", TensorType::f32(vec![2, 4])).unwrap();
        let b2 = b.constant("b2", TensorType::f32(vec![2, 4])).unwrap();
        let ids = ranged_ids(&b, "ids", 2, 2);
        let ones = expert_rows_ones(&b, 2);
        let r1 = b
            .indexed_matmul(ones, b.reshape(b1, vec![2, 1, 4]).unwrap(), ids)
            .unwrap();
        let r2 = b
            .indexed_matmul(ones, b.reshape(b2, vec![2, 1, 4]).unwrap(), ids)
            .unwrap();
        let out = b.binary(ElementwiseBinOp::Add, r1, r2).unwrap();
        let before = crate::passes::fold_iota(&b.finish(out).unwrap()).unwrap();
        let after = fold_unit_indexed_matmuls(&before).unwrap();

        let mut inputs = HashMap::new();
        inputs.insert("b1".to_string(), HostTensor::f32(vec![2, 4], vec![-0.0; 8]));
        inputs.insert("b2".to_string(), HostTensor::f32(vec![2, 4], vec![-0.0; 8]));
        inputs.insert("ids".to_string(), HostTensor::i32(vec![2], vec![0, 1]));

        let before_bits = eval_f32_bits(&before, &inputs);
        let after_bits = eval_f32_bits(&after, &inputs);
        assert_eq!(after_bits, before_bits);
        assert!(after_bits.iter().all(|&bits| bits == 0x0000_0000));
    }

    /// Metamorphic check (Rule P3): commuted and refactored unit-activation spellings all fold
    /// identically.
    ///
    /// Mutation: restrict `eval_const_f32` to only the literal `Add(Mul(iota(1), 0.0), 1.0)` tree;
    /// the commuted, `iota(1) + 1.0`, `1.0 - iota(1)`, and `TableConst` cases fail to fold.
    #[test]
    fn metamorphic_unit_activation_spellings_all_fold() {
        let build = |make_ones: fn(&Builder) -> poot_graph_ir::Traced| {
            let b = Builder::for_tests();
            let bias = b.constant("bias", TensorType::f32(vec![2, 4])).unwrap();
            let ids = ranged_ids(&b, "ids", 3, 2);
            let ones = make_ones(&b);
            let out = b
                .indexed_matmul(ones, b.reshape(bias, vec![2, 1, 4]).unwrap(), ids)
                .unwrap();
            crate::passes::fold_iota(&b.finish(out).unwrap()).unwrap()
        };

        type MakeOnes = fn(&Builder) -> poot_graph_ir::Traced;
        let spellings: [(&str, MakeOnes); 4] = [
            ("iota(1) + 1", |b| {
                let one = b
                    .binary_scalar(ElementwiseBinOp::Add, b.iota(1).unwrap(), Scalar::F32(1.0))
                    .unwrap();
                b.broadcast(b.reshape(one, vec![1, 1]).unwrap(), vec![3, 1])
                    .unwrap()
            }),
            ("-(iota(1) - 1)", |b| {
                let neg_one = b
                    .binary_scalar(ElementwiseBinOp::Sub, b.iota(1).unwrap(), Scalar::F32(1.0))
                    .unwrap();
                let one = b.unary(ElementwiseUnOp::Neg, neg_one).unwrap();
                b.broadcast(b.reshape(one, vec![1, 1]).unwrap(), vec![3, 1])
                    .unwrap()
            }),
            ("iota(3) * 0 + 1 reshaped directly", |b| {
                let ones = b
                    .binary_scalar(
                        ElementwiseBinOp::Add,
                        b.binary_scalar(
                            ElementwiseBinOp::Mul,
                            b.iota(3).unwrap(),
                            Scalar::F32(0.0),
                        )
                        .unwrap(),
                        Scalar::F32(1.0),
                    )
                    .unwrap();
                b.reshape(ones, vec![3, 1]).unwrap()
            }),
            ("TableConst all ones", |b| {
                let tbl = TableConst::intern(FixedF32Table {
                    shape: vec![3, 1],
                    bits: vec![1.0f32.to_bits(); 3],
                });
                b.computed(ComputedConst::Table(tbl)).unwrap()
            }),
        ];

        for (label, make_ones) in spellings {
            let g = build(make_ones);
            let after = fold_unit_indexed_matmuls(&g).unwrap();
            assert!(!has_indexed_matmul(&after), "{label}: must fold");
        }
    }

    /// Near-miss refusals: unproven ids, non-unit activations, mixed constant tables, runtime
    /// `x * 0.0 + 1.0`, and `K > 1` are all left untouched.
    ///
    /// Mutation: remove the `UNIT_F32_BITS` check or the `IndexRange::below` check; at least one
    /// near-miss case folds and this test goes red.
    #[test]
    fn near_misses_are_left_untouched() {
        // 1. Unproven ids (no declared range)
        let b = Builder::for_tests();
        let bias = b.constant("bias", TensorType::f32(vec![2, 4])).unwrap();
        let ids = b
            .constant("ids", TensorType::new(vec![3], DType::I32))
            .unwrap();
        let out = b
            .indexed_matmul(
                expert_rows_ones(&b, 3),
                b.reshape(bias, vec![2, 1, 4]).unwrap(),
                ids,
            )
            .unwrap();
        let g = crate::passes::fold_iota(&b.finish(out).unwrap()).unwrap();
        assert!(
            has_indexed_matmul(&fold_unit_indexed_matmuls(&g).unwrap()),
            "unproven ids must not fold"
        );

        // 2. Non-unit scalars: 2.0, -1.0, 0.0
        for scalar in [2.0f32, -1.0f32, 0.0f32] {
            let b = Builder::for_tests();
            let bias = b.constant("bias", TensorType::f32(vec![2, 4])).unwrap();
            let ids = ranged_ids(&b, "ids", 3, 2);
            let val = b
                .binary_scalar(
                    ElementwiseBinOp::Add,
                    b.binary_scalar(ElementwiseBinOp::Mul, b.iota(1).unwrap(), Scalar::F32(0.0))
                        .unwrap(),
                    Scalar::F32(scalar),
                )
                .unwrap();
            let x = b
                .broadcast(b.reshape(val, vec![1, 1]).unwrap(), vec![3, 1])
                .unwrap();
            let out = b
                .indexed_matmul(x, b.reshape(bias, vec![2, 1, 4]).unwrap(), ids)
                .unwrap();
            let g = crate::passes::fold_iota(&b.finish(out).unwrap()).unwrap();
            assert!(
                has_indexed_matmul(&fold_unit_indexed_matmuls(&g).unwrap()),
                "scalar {scalar} must not fold"
            );
        }

        // 3. Mixed constant table `[1.0, 2.0]`
        let b = Builder::for_tests();
        let bias = b.constant("bias", TensorType::f32(vec![2, 4])).unwrap();
        let ids = ranged_ids(&b, "ids", 2, 2);
        let tbl = TableConst::intern(FixedF32Table {
            shape: vec![2, 1],
            bits: vec![1.0f32.to_bits(), 2.0f32.to_bits()],
        });
        let x = b.computed(ComputedConst::Table(tbl)).unwrap();
        let out = b
            .indexed_matmul(x, b.reshape(bias, vec![2, 1, 4]).unwrap(), ids)
            .unwrap();
        let g = b.finish(out).unwrap();
        assert!(
            has_indexed_matmul(&fold_unit_indexed_matmuls(&g).unwrap()),
            "mixed [1.0, 2.0] table must not fold"
        );

        // 4. Runtime `x * 0.0 + 1.0` (unsound when runtime x is NaN or inf)
        let b = Builder::for_tests();
        let bias = b.constant("bias", TensorType::f32(vec![2, 4])).unwrap();
        let ids = ranged_ids(&b, "ids", 2, 2);
        let runtime = b.constant("runtime", TensorType::f32(vec![2, 1])).unwrap();
        let x = b
            .binary_scalar(
                ElementwiseBinOp::Add,
                b.binary_scalar(ElementwiseBinOp::Mul, runtime, Scalar::F32(0.0))
                    .unwrap(),
                Scalar::F32(1.0),
            )
            .unwrap();
        let out = b
            .indexed_matmul(x, b.reshape(bias, vec![2, 1, 4]).unwrap(), ids)
            .unwrap();
        let g = b.finish(out).unwrap();
        assert!(
            has_indexed_matmul(&fold_unit_indexed_matmuls(&g).unwrap()),
            "runtime * 0.0 + 1.0 must not fold"
        );

        // 5. K > 1 (`[M, 2]` x `[E, 2, N]`)
        let b = Builder::for_tests();
        let w = b.constant("w", TensorType::f32(vec![2, 2, 4])).unwrap();
        let ids = ranged_ids(&b, "ids", 2, 2);
        let one = b
            .binary_scalar(ElementwiseBinOp::Add, b.iota(1).unwrap(), Scalar::F32(1.0))
            .unwrap();
        let x = b
            .broadcast(b.reshape(one, vec![1, 1]).unwrap(), vec![2, 2])
            .unwrap();
        let out = b.indexed_matmul(x, w, ids).unwrap();
        let g = crate::passes::fold_iota(&b.finish(out).unwrap()).unwrap();
        assert!(
            has_indexed_matmul(&fold_unit_indexed_matmuls(&g).unwrap()),
            "K=2 must not fold"
        );
    }

    /// An observed (validation-witnessed) `Reshape` or `Cast` intermediate stays in the graph
    /// while the `K == 1` `IndexedMatMul` still folds soundly.
    ///
    /// Mutation: ignore `is_liveness_root(g, w)` when dropping `Reshape`; `out.commit()` fails
    /// with a dangling witness reference.
    #[test]
    fn observed_reshape_and_cast_intermediates_are_preserved() {
        let b = Builder::for_tests();
        let bias = b
            .constant("bias", TensorType::new(vec![2, 4], DType::BF16))
            .unwrap();
        let ids = ranged_ids(&b, "ids", 2, 2);
        let cast = b.cast(bias, DType::F32).unwrap();
        let reshaped = b.reshape(cast, vec![2, 1, 4]).unwrap();
        let out = b
            .indexed_matmul(expert_rows_ones(&b, 2), reshaped, ids)
            .unwrap();
        let mut edit = b.finish(out).unwrap().edit();
        edit.push_witness(ValidationId(1), "observed_cast".to_string(), cast.id());
        let g =
            crate::passes::fold_iota(&edit.commit_adding_witnesses(&[ValidationId(1)]).unwrap())
                .unwrap();

        let after = fold_unit_indexed_matmuls(&g).unwrap();
        assert!(!has_indexed_matmul(&after));
        assert!(
            after.eqns().iter().any(|e| e.out == cast.id()),
            "observed Cast must survive"
        );
    }
}
