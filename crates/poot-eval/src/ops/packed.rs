//! Packed-quant ops: `PackedDequant` and `PackedRowGather`, and the shared carrier
//! binding contract (card 642) every packed equation and its executors' pre-upload check share.
//!
//! `walk.rs` reports every packed output's allocation to the caller's `EvalObserver`.

use poot_graph_ir::{Atom, Graph, OpKind, OperandPrecision, ValueId, ValueTable, q8_1_row_words};
use poot_quant::{
    BlockLayout, Field, FieldEncoding, FloatFormat, MinSign, OperandRole, OperandStorage,
    PackedComponentRef, PackedPayload, PackedStack, SourceRole, ValueMap,
};

use crate::value::PackedEvalError;
use poot_tensor::float::{bf16_to_f32, e4m3fn_to_f32, f16_to_f32, f32_to_f16};
use poot_tensor::{DType, HostData, HostTensor};

use crate::{EvalError, Value};

pub(crate) fn checked_packed_oracle_product(
    left: usize,
    right: usize,
    field: &'static str,
) -> Result<usize, EvalError> {
    left.checked_mul(right)
        .ok_or(PackedEvalError::OracleArithmeticOverflow { field }.into())
}

/// Bind a `PackedDequant`/`PackedRowGather` equation's carrier operands by role and return the
/// shared payload owner every source resolves to.
///
/// Operand `i` binds `descriptor.sources()[i]`'s role (no positional slots): a block format has one
/// carrier, a registered E4M3/E2M1 cell has two, and GPTQ/AWQ have three or four. Every carrier must
/// share one `Arc<PackedPayload>` owner and one linear id, so this decodes only through that one
/// `poot-quant` payload - never a second, ad hoc decode.
pub(crate) fn packed_components<'a>(
    g: &Graph,
    eqn: &poot_graph_ir::Eqn,
    env: &'a ValueTable<Option<Value>>,
    descriptor: poot_quant::PackedWeight,
) -> Result<&'a std::sync::Arc<PackedPayload>, EvalError> {
    let owner = bind_packed_carriers(g, eqn, descriptor, |value_id| {
        env[value_id]
            .as_ref()
            .map(Some)
            .ok_or(EvalError::UseBeforeDef(value_id))
    })?;
    Ok(owner.expect("every carrier was bound, so there is a first component"))
}

/// The shared binding contract of [`packed_components`]. `bound`
/// resolves a carrier to its bound value, `None` when it is not supplied (skipped). Returns the
/// payload owner of the first supplied carrier, `None` when none was supplied.
fn bind_packed_carriers<'a>(
    g: &Graph,
    eqn: &poot_graph_ir::Eqn,
    descriptor: poot_quant::PackedWeight,
    bound: impl Fn(ValueId) -> Result<Option<&'a Value>, EvalError>,
) -> Result<Option<&'a std::sync::Arc<PackedPayload>>, EvalError> {
    let carrier_ids = match eqn.op {
        OpKind::PackedDequant { .. } => eqn.inputs.as_slice(),
        OpKind::PackedRowGather { .. } => &eqn.inputs[..eqn.inputs.len().saturating_sub(1)],
        OpKind::PackedContraction {
            rows: poot_graph_ir::ContractionRows::Blocks(_),
            ..
        } => eqn.inputs.get(1..).unwrap_or_default(),
        _ => unreachable!("bind_packed_carriers called for another operation"),
    };
    let roles = descriptor.sources();
    if carrier_ids.len() != roles.len() {
        return Err(PackedEvalError::Binding { field: "operands" }.into());
    }
    let mut components: Vec<(&PackedComponentRef, ValueId, SourceRole)> =
        Vec::with_capacity(roles.len());
    for (operand, role) in carrier_ids.iter().zip(roles.iter().copied()) {
        let Atom::Value(value_id) = operand else {
            return Err(PackedEvalError::Binding { field: "operands" }.into());
        };
        if g.meta(*value_id).storage != poot_graph_ir::Storage::Const {
            return Err(PackedEvalError::Binding {
                field: "source.storage",
            }
            .into());
        }
        let Some(bound) = bound(*value_id)? else {
            continue;
        };
        let Value::Packed(component) = bound else {
            return Err(PackedEvalError::Binding {
                field: "source.storage",
            }
            .into());
        };
        if component.role() != role {
            return Err(PackedEvalError::Binding {
                field: "source.role",
            }
            .into());
        }
        if component.weight() != descriptor {
            return Err(PackedEvalError::Binding {
                field: "descriptor",
            }
            .into());
        }
        if component.bytes().len() != descriptor.source_bytes(role) {
            return Err(PackedEvalError::Binding {
                field: "source.byte_length",
            }
            .into());
        }
        components.push((component, *value_id, role));
    }
    let Some(&(owner_component, _, _)) = components.first() else {
        return Ok(None);
    };
    if components[1..]
        .iter()
        .any(|(component, _, _)| !component.same_owner(owner_component))
    {
        return Err(PackedEvalError::OwnerIdentity.into());
    }
    let source_name = |value_id: ValueId, role: SourceRole| {
        g.meta(value_id)
            .name()
            .as_deref()
            .and_then(crate::PackedSourceName::parse)
            .filter(|name| name.role() == role)
    };
    let mut linear_id: Option<String> = None;
    for &(_, value_id, role) in &components {
        let name = source_name(value_id, role).ok_or(PackedEvalError::Binding { field: "name" })?;
        match &linear_id {
            None => linear_id = Some(name.linear_id().to_string()),
            Some(existing) if existing != name.linear_id() => {
                return Err(PackedEvalError::Binding { field: "name" }.into());
            }
            _ => {}
        }
    }
    Ok(Some(owner_component.owner()))
}

pub(crate) fn evaluate_packed_dequant(
    owner: &PackedPayload,
    descriptor: poot_quant::PackedWeight,
) -> Result<HostTensor, EvalError> {
    let [out, k] = descriptor.shape();
    let logical_values = checked_packed_oracle_product(out, k, "logical_values")?;
    let mut values = vec![0.0; logical_values];
    if k > 0 {
        for (row, decoded) in values.chunks_exact_mut(k).enumerate() {
            decode_packed_row(owner, row, decoded)?;
        }
    }
    Ok(HostTensor::f32(vec![out, k], values))
}

/// One logical weight row through the payload's row decoder (`O(K)`, dquant.md R5).
fn decode_packed_row(owner: &PackedPayload, row: usize, out: &mut [f32]) -> Result<(), EvalError> {
    owner.decode_row(row, out).map_err(|error| {
        PackedEvalError::Decode {
            row,
            detail: error.to_string(),
        }
        .into()
    })
}

/// The row ids operand of a `PackedRowGather` (its last input), dense F32 or I32.
pub(crate) fn packed_row_ids<'a>(
    eqn: &poot_graph_ir::Eqn,
    env: &'a ValueTable<Option<Value>>,
) -> Result<&'a HostTensor, EvalError> {
    let Some(Atom::Value(ids)) = eqn.inputs.last() else {
        return Err(PackedEvalError::Binding { field: "operands" }.into());
    };
    match env[*ids].as_ref().ok_or(EvalError::UseBeforeDef(*ids))? {
        Value::Host(ids) => Ok(ids),
        _ => Err(PackedEvalError::Binding {
            field: "row_ids.storage",
        }
        .into()),
    }
}

/// `out[r, :] = decode(ids[r], :)`: a packed weight's rows, each through the payload's row decoder
/// (card 545a). Not capped: it decodes only the rows it gathers.
pub(crate) fn evaluate_packed_row_gather(
    ids: &HostTensor,
    owner: &PackedPayload,
    descriptor: poot_quant::PackedWeight,
) -> Result<HostTensor, EvalError> {
    let [out, k] = descriptor.shape();
    // An f32 id must be a finite whole number (a NaN or fractional id names no row; it is refused
    // like an out-of-range one, never rounded to a neighbour or to row 0).
    let range = || -> EvalError {
        PackedEvalError::Binding {
            field: "row_ids.range",
        }
        .into()
    };
    let id_values: Vec<i64> = match ids.data() {
        HostData::I32(ints) => ints.iter().map(|&id| i64::from(id)).collect(),
        HostData::F32(data) => data
            .iter()
            .map(|&id| {
                (id.is_finite() && id.fract() == 0.0)
                    .then_some(id as i64)
                    .ok_or_else(range)
            })
            .collect::<Result<_, _>>()?,
        _ => return Err(range()),
    };
    let rows: Vec<usize> = id_values
        .into_iter()
        .map(|id| {
            usize::try_from(id)
                .ok()
                .filter(|&row| row < out)
                .ok_or_else(range)
        })
        .collect::<Result<_, _>>()?;
    let elements = checked_packed_oracle_product(rows.len(), k, "rows_k")?;
    let mut values = vec![0.0; elements];
    if k > 0 {
        for (row, decoded) in rows.iter().zip(values.chunks_exact_mut(k)) {
            decode_packed_row(owner, *row, decoded)?;
        }
    }
    let mut shape = ids.shape().to_vec();
    shape.push(k);
    Ok(HostTensor::f32(shape, values))
}

/// Bind an indexed `PackedContraction`'s stacked carriers (operands `2..`) by role and return the one
/// [`PackedStack`] every source resolves to. The stacked counterpart of [`packed_components`]: each
/// carrier must be a [`Value::PackedStack`] of its role, of `descriptor` and `experts` experts, over one
/// shared stack, and named after one stack id.
pub(crate) fn packed_stack_components<'a>(
    g: &Graph,
    eqn: &poot_graph_ir::Eqn,
    env: &'a ValueTable<Option<Value>>,
    descriptor: poot_quant::PackedWeight,
    experts: usize,
) -> Result<&'a std::sync::Arc<PackedStack>, EvalError> {
    let roles = descriptor.sources();
    let carriers = eqn.inputs.get(2..).unwrap_or_default();
    if carriers.len() != roles.len() {
        return Err(PackedEvalError::Binding { field: "operands" }.into());
    }
    let mut first: Option<&poot_quant::PackedStackComponentRef> = None;
    let mut linear_id: Option<String> = None;
    for (operand, role) in carriers.iter().zip(roles.iter().copied()) {
        let Atom::Value(value_id) = operand else {
            return Err(PackedEvalError::Binding { field: "operands" }.into());
        };
        if g.meta(*value_id).storage != poot_graph_ir::Storage::Const {
            return Err(PackedEvalError::Binding {
                field: "source.storage",
            }
            .into());
        }
        let Some(Value::PackedStack(component)) = env[*value_id].as_ref() else {
            return Err(PackedEvalError::Binding {
                field: "source.storage",
            }
            .into());
        };
        if component.role() != role {
            return Err(PackedEvalError::Binding {
                field: "source.role",
            }
            .into());
        }
        if component.weight() != descriptor {
            return Err(PackedEvalError::Binding {
                field: "descriptor",
            }
            .into());
        }
        if component.stack().experts() != experts {
            return Err(PackedEvalError::Binding { field: "experts" }.into());
        }
        if first.is_some_and(|first| !first.same_owner(component)) {
            return Err(PackedEvalError::OwnerIdentity.into());
        }
        first.get_or_insert(component);
        let name = g
            .meta(*value_id)
            .name()
            .as_deref()
            .and_then(crate::PackedSourceName::parse)
            .filter(|name| name.role() == role)
            .ok_or(PackedEvalError::Binding { field: "name" })?;
        match &linear_id {
            None => linear_id = Some(name.linear_id().to_string()),
            Some(existing) if existing != name.linear_id() => {
                return Err(PackedEvalError::Binding { field: "name" }.into());
            }
            _ => {}
        }
    }
    first
        .map(|component| component.stack())
        .ok_or(PackedEvalError::Binding { field: "operands" }.into())
}

/// `out[m, n] = sum over k of x[m, k] * decode(expert ids[m], n, k)`: the indexed packed contraction, evaluated
/// by decoding only the experts the ids select. Rows are grouped by expert; each distinct selected expert is
/// decoded once (`allocated` is called per decode, so the caller's observer sees exactly the experts
/// read, never the whole table), and the unselected experts' bytes are never touched. Accumulation is the
/// sequential `k` sum of the dense `IndexedMatMul` oracle over the same decoded weight, bit for bit.
pub(crate) fn evaluate_packed_indexed(
    x: &HostTensor,
    (ids, select): (&HostTensor, poot_graph_ir::ExpertRows),
    stack: &PackedStack,
    out_shape: &[usize],
    eqn: ValueId,
    precision: OperandPrecision,
    mut allocated: impl FnMut(),
) -> Result<HostTensor, EvalError> {
    let [out, k] = stack.weight().shape();
    let divisor = select.row_divisor();
    let m = checked_packed_oracle_product(x.shape()[0], divisor, "routed_rows")?;
    let x_view = x.to_f32()?;
    // The activation as the products read it, once; each decoded expert's weight is read through the same precision below.
    let x_read = if precision.is_exact() {
        x_view.to_vec()
    } else {
        super::precision::narrowed_operand(&x_view, x.dtype(), precision)
    };
    let selected = super::index::row_experts(ids, select, m, stack.experts(), eqn)?;
    let mut by_expert: std::collections::BTreeMap<usize, Vec<usize>> = Default::default();
    for (row, &expert) in selected.iter().enumerate() {
        by_expert.entry(expert).or_default().push(row);
    }
    let mut data = vec![0.0f32; checked_packed_oracle_product(m, out, "rows_out")?];
    let mut weight = vec![0.0f32; checked_packed_oracle_product(out, k, "logical_values")?];
    for (expert, rows) in by_expert {
        allocated();
        for (row, decoded) in weight.chunks_exact_mut(k).enumerate() {
            stack.decode_row(expert, row, decoded).map_err(|error| {
                EvalError::from(PackedEvalError::Decode {
                    row,
                    detail: error.to_string(),
                })
            })?;
        }
        // A decoded packed weight is f32, never stored in the fragment dtype, so a non-exact precision rounds it.
        let weight_read = if precision.is_exact() {
            weight.clone()
        } else {
            super::precision::narrowed_operand(&weight, DType::F32, precision)
        };
        for mm in rows {
            let x_row = mm / divisor;
            for nn in 0..out {
                let mut acc = 0.0f32;
                for kk in 0..k {
                    acc += x_read[x_row * k + kk] * weight_read[nn * k + kk];
                }
                data[mm * out + nn] = acc;
            }
        }
    }
    Ok(HostTensor::f32(out_shape.to_vec(), data))
}

/// Evaluate [`OpKind::QuantizeActivationQ8_1`] (FR-005, FR-006): encode each contiguous 32-element `K`
/// block of an `F32`, `BF16`, or `F16` activation row into a 16-byte-aligned planar-row `I32` buffer:
/// - Plane 0 (`row[0 .. 8 * B]`): 32 RNE `int8` codes (`[-127, 127]`) packed 4 per little-endian word.
/// - Plane 1 (`row[8 * B .. W_row]`): 2 metadata words per 32-element block:
///   - word 0: `(d_x_f16_bits) | (s_32_f16_bits << 16)`
///   - word 1: `(s_lo16_f16_bits) | (s_hi16_f16_bits << 16)`
///
/// Non-finite inputs (`NaN`, `+-Inf`, or `amax / 127.0 > 65504.0`) store non-finite binary16 `d_x`
/// without clamping or zeroing so downstream `Q8_1` contractions propagate non-finite values.
pub(crate) fn evaluate_quantize_activation_q8_1(x: &HostTensor) -> Result<HostTensor, EvalError> {
    let shape = x.shape();
    let Some((&k, leading)) = shape.split_last() else {
        return Err(EvalError::unsupported(
            "quantize_activation_q8_1",
            "activation must have rank >= 1".to_string(),
        ));
    };
    if k == 0 || !k.is_multiple_of(32) {
        return Err(EvalError::unsupported(
            "quantize_activation_q8_1",
            format!("last axis K={k} must be a positive multiple of 32"),
        ));
    }
    let b_blocks = k / 32;
    let w_row = q8_1_row_words(k);
    let rows = super::element_count(leading)?;
    let out_elems = checked_packed_oracle_product(rows, w_row, "q8_1_words")?;
    let x_f32 = x.to_f32()?;
    let mut out = vec![0i32; out_elems];

    for r in 0..rows {
        let src_row = &x_f32[r * k..(r + 1) * k];
        let dst_row = &mut out[r * w_row..(r + 1) * w_row];
        let meta_base = 8 * b_blocks;
        for b in 0..b_blocks {
            let blk = &src_row[b * 32..(b + 1) * 32];
            let mut amax = 0.0f32;
            let mut has_nan = false;
            for &v in blk {
                if v.is_nan() {
                    has_nan = true;
                } else {
                    let a = v.abs();
                    if a > amax {
                        amax = a;
                    }
                }
            }
            if has_nan {
                amax = f32::NAN;
            }
            let d_bits = f32_to_f16(amax / 127.0f32);
            let d_x = f16_to_f32(d_bits);
            let inv_d = 127.0f32 / amax;
            let scale_valid = amax > 0.0 && amax.is_finite() && inv_d.is_finite();

            let mut qs = [0i8; 32];
            for (dst, &v) in qs.iter_mut().zip(blk.iter()) {
                let scaled = if scale_valid {
                    (v * inv_d).clamp(-127.0, 127.0)
                } else {
                    0.0
                };
                *dst = scaled.round_ties_even() as i8;
            }
            for w in 0..8 {
                let packed = u32::from_le_bytes([
                    qs[w * 4] as u8,
                    qs[w * 4 + 1] as u8,
                    qs[w * 4 + 2] as u8,
                    qs[w * 4 + 3] as u8,
                ]);
                dst_row[8 * b + w] = packed as i32;
            }
            let sum_lo16: i32 = qs[..16].iter().map(|&q| i32::from(q)).sum();
            let sum_hi16: i32 = qs[16..].iter().map(|&q| i32::from(q)).sum();
            let sum_32: i32 = sum_lo16 + sum_hi16;
            let s_32_bits = f32_to_f16(d_x * (sum_32 as f32));
            let s_lo16_bits = f32_to_f16(d_x * (sum_lo16 as f32));
            let s_hi16_bits = f32_to_f16(d_x * (sum_hi16 as f32));

            let meta0 = u32::from(d_bits) | (u32::from(s_32_bits) << 16);
            let meta1 = u32::from(s_lo16_bits) | (u32::from(s_hi16_bits) << 16);
            dst_row[meta_base + 2 * b] = meta0 as i32;
            dst_row[meta_base + 2 * b + 1] = meta1 as i32;
        }
    }

    let mut out_shape = leading.to_vec();
    out_shape.push(w_row);
    Ok(HostTensor::i32(out_shape, out))
}

/// Evaluate `PackedContraction { rows: Blocks(blocks), precision: QuantizedActivation(Q8_1) }` (FR-007).
pub(crate) fn evaluate_packed_blocks_q8_1(
    x: &HostTensor,
    owner: &PackedPayload,
    blocks: usize,
    out_shape: &[usize],
) -> Result<HostTensor, EvalError> {
    let x_words = super::i32_lane(x, "packed_contraction")?;
    let [out, k] = owner.weight().shape();
    let w_row = q8_1_row_words(k);
    let out_elems = super::element_count(out_shape)?;
    let mut data = vec![0.0f32; out_elems];
    let block_out = out / blocks;
    let total_m = x_words.len() / w_row;

    if blocks == 1 {
        for m in 0..total_m {
            let x_row = &x_words[m * w_row..(m + 1) * w_row];
            for n in 0..out {
                data[m * out + n] = dot_packed_row_q8_1(owner, n, x_row)?;
            }
        }
    } else {
        let m_per_block = total_m / blocks;
        for blk in 0..blocks {
            for m in 0..m_per_block {
                let x_row =
                    &x_words[(blk * m_per_block + m) * w_row..(blk * m_per_block + m + 1) * w_row];
                for n in 0..block_out {
                    data[(blk * m_per_block + m) * block_out + n] =
                        dot_packed_row_q8_1(owner, blk * block_out + n, x_row)?;
                }
            }
        }
    }

    Ok(HostTensor::f32(out_shape.to_vec(), data))
}

/// Evaluate `PackedContraction { rows: Indexed { .. }, precision: QuantizedActivation(Q8_1) }` (FR-007).
pub(crate) fn evaluate_packed_indexed_q8_1(
    x: &HostTensor,
    (ids, select): (&HostTensor, poot_graph_ir::ExpertRows),
    stack: &PackedStack,
    out_shape: &[usize],
    eqn: ValueId,
) -> Result<HostTensor, EvalError> {
    let x_words = super::i32_lane(x, "packed_contraction")?;
    let [out, k] = stack.weight().shape();
    let divisor = select.row_divisor();
    let m = checked_packed_oracle_product(x.shape()[0], divisor, "routed_rows")?;
    let w_row = q8_1_row_words(k);
    let selected = super::index::row_experts(ids, select, m, stack.experts(), eqn)?;
    let mut data = vec![0.0f32; checked_packed_oracle_product(m, out, "rows_out")?];
    for (mm, &expert) in selected.iter().enumerate() {
        let owner = stack.owner(expert);
        let x_row_idx = mm / divisor;
        let x_row = &x_words[x_row_idx * w_row..(x_row_idx + 1) * w_row];
        for nn in 0..out {
            data[mm * out + nn] = dot_packed_row_q8_1(owner, nn, x_row)?;
        }
    }
    Ok(HostTensor::f32(out_shape.to_vec(), data))
}

/// Sub-block factor run of a block layout, matching `DecodePlan::factor_run`.
fn block_factor_run(layout: &BlockLayout) -> usize {
    [
        OperandRole::Scale,
        OperandRole::SubScale,
        OperandRole::Min,
        OperandRole::SubMin,
    ]
    .into_iter()
    .filter_map(|role| layout.field(role))
    .flat_map(|bf| bf.field.pieces.iter())
    .map(|piece| piece.layout.constant_run() as usize)
    .min()
    .unwrap_or(layout.values)
}

fn read_block_bits(bytes: &[u8], bit: usize, width: u32) -> u32 {
    if width == 0 {
        return 0;
    }
    let byte = bit / 8;
    let shift = bit % 8;
    let mut raw = 0u64;
    for i in 0..8 {
        if let Some(&b) = bytes.get(byte + i) {
            raw |= u64::from(b) << (i * 8);
        }
    }
    let mask = if width == 32 {
        u32::MAX
    } else {
        (1u32 << width) - 1
    };
    ((raw >> shift) as u32) & mask
}

fn read_field_raw(field: &Field, block: &[u8], index: u32) -> (u32, u32) {
    let mut bits = 0u32;
    let mut width = 0u32;
    for piece in field.pieces {
        let v = read_block_bits(block, piece.layout.bit(index) as usize, piece.width);
        bits |= v << width;
        width += piece.width;
    }
    (bits, width)
}

fn decode_field_int(field: &Field, bits: u32, width: u32, row: usize) -> Result<i32, EvalError> {
    match field.encoding {
        FieldEncoding::Unsigned { offset } => Ok((bits as i32) + offset),
        FieldEncoding::Signed => {
            let unused = 32 - width;
            Ok(((bits << unused) as i32) >> unused)
        }
        other => Err(PackedEvalError::Decode {
            row,
            detail: format!("unexpected integer field encoding {other:?}"),
        }
        .into()),
    }
}

fn decode_field_f32(field: &Field, bits: u32, width: u32, row: usize) -> Result<f32, EvalError> {
    let v = match field.encoding {
        FieldEncoding::Float(FloatFormat::F16) => f16_to_f32(bits as u16),
        FieldEncoding::Float(FloatFormat::Bf16) => bf16_to_f32(bits as u16),
        FieldEncoding::Float(FloatFormat::F32) => f32::from_bits(bits),
        FieldEncoding::Float(FloatFormat::E4m3Fn) => e4m3fn_to_f32(bits as u8),
        FieldEncoding::Unsigned { .. } | FieldEncoding::Signed => {
            decode_field_int(field, bits, width, row)? as f32
        }
        other => {
            return Err(PackedEvalError::Decode {
                row,
                detail: format!("unexpected factor encoding {other:?}"),
            }
            .into());
        }
    };
    if v.is_nan() {
        return Err(PackedEvalError::Decode {
            row,
            detail: "stored packed factor is NaN".to_string(),
        }
        .into());
    }
    Ok(v)
}

fn factor_product(lhs: Option<f32>, rhs: Option<f32>) -> Option<f32> {
    match (lhs, rhs) {
        (Some(a), Some(b)) => Some(a * b),
        (Some(a), None) => Some(a),
        (None, Some(b)) => Some(b),
        (None, None) => None,
    }
}

/// Exact `Q8_1` integer-accumulation and per-`K_step` float-rescaling dot product between one
/// packed weight row (`ValueMap::Integer` + `OperandStorage::Blocks`) and one planar-row `Q8_1`
/// activation (`x_row`).
fn dot_packed_row_q8_1(owner: &PackedPayload, row: usize, x_row: &[i32]) -> Result<f32, EvalError> {
    let weight = owner.weight();
    let [_, k] = weight.shape();
    let descriptor = weight.format().descriptor();
    let OperandStorage::Blocks(layout) = descriptor.storage else {
        return Err(PackedEvalError::Decode {
            row,
            detail: format!("Q8_1 requires block storage, got {:?}", weight.format()),
        }
        .into());
    };
    if descriptor.value != ValueMap::Integer {
        return Err(PackedEvalError::Decode {
            row,
            detail: format!("Q8_1 requires integer value map, got {:?}", weight.format()),
        }
        .into());
    }
    let codes_field = layout
        .field(OperandRole::Codes)
        .ok_or(PackedEvalError::Decode {
            row,
            detail: "missing Codes field in block layout".to_string(),
        })?;
    let scale_field = layout.field(OperandRole::Scale);
    let sub_scale_field = layout.field(OperandRole::SubScale);
    let min_field = layout.field(OperandRole::Min);
    let sub_min_field = layout.field(OperandRole::SubMin);

    let k_step = block_factor_run(&layout).min(32);
    let b_blocks = k / 32;
    let meta_base = 8 * b_blocks;
    let [_, row_bytes] = weight.source_shape(SourceRole::Blocks);
    let all_bytes = owner.bytes(SourceRole::Blocks);
    let row_slice = &all_bytes[row * row_bytes..(row + 1) * row_bytes];
    let n_wblocks = k / layout.values;

    let mut acc_f32 = 0.0f32;
    for wb in 0..n_wblocks {
        let block = &row_slice[wb * layout.bytes..(wb + 1) * layout.bytes];
        for local_k0 in (0..layout.values).step_by(k_step) {
            let k0_u32 = local_k0 as u32;
            let s0 = match scale_field {
                Some(f) => {
                    let (bits, width) = read_field_raw(&f.field, block, k0_u32);
                    Some(decode_field_f32(&f.field, bits, width, row)?)
                }
                None => None,
            };
            let s1 = match sub_scale_field {
                Some(f) => {
                    let (bits, width) = read_field_raw(&f.field, block, k0_u32);
                    Some(decode_field_f32(&f.field, bits, width, row)?)
                }
                None => None,
            };
            let scale_w = factor_product(s0, s1).unwrap_or(1.0);

            let m0 = match min_field {
                Some(f) => {
                    let (bits, width) = read_field_raw(&f.field, block, k0_u32);
                    Some(decode_field_f32(&f.field, bits, width, row)?)
                }
                None => None,
            };
            let m1 = match sub_min_field {
                Some(f) => {
                    let (bits, width) = read_field_raw(&f.field, block, k0_u32);
                    Some(decode_field_f32(&f.field, bits, width, row)?)
                }
                None => None,
            };
            let signed_min_w = match (factor_product(m0, m1), descriptor.min_sign) {
                (Some(m), Some(MinSign::Add)) => Some(m),
                (Some(m), Some(MinSign::Subtract)) => Some(-m),
                _ => None,
            };

            let global_k0 = wb * layout.values + local_k0;
            let q8_block = global_k0 / 32;
            let in_q8 = global_k0 % 32;
            let meta0 = x_row[meta_base + 2 * q8_block] as u32;
            let meta1 = x_row[meta_base + 2 * q8_block + 1] as u32;
            let d_x = f16_to_f32((meta0 & 0xffff) as u16);
            let sum_x = if k_step == 32 {
                f16_to_f32((meta0 >> 16) as u16)
            } else if in_q8 == 0 {
                f16_to_f32((meta1 & 0xffff) as u16)
            } else {
                f16_to_f32((meta1 >> 16) as u16)
            };

            let mut acc_i32 = 0i32;
            for i in 0..k_step {
                let (bits, width) =
                    read_field_raw(&codes_field.field, block, (local_k0 + i) as u32);
                let q_w = decode_field_int(&codes_field.field, bits, width, row)?;
                let pos = in_q8 + i;
                let word = x_row[8 * q8_block + pos / 4] as u32;
                let q_x = ((word >> ((pos % 4) * 8)) & 0xff) as i8;
                acc_i32 = acc_i32.wrapping_add(i32::from(q_x) * q_w);
            }

            let term =
                (scale_w * d_x) * (acc_i32 as f32) + signed_min_w.map_or(0.0, |mw| mw * sum_x);
            acc_f32 += term;
        }
    }
    Ok(acc_f32)
}

#[cfg(test)]
mod q8_1_tests {
    use std::collections::HashMap;
    use std::sync::Arc;

    use poot_graph_ir::{
        ActivationQuant, Atom, Builder, ContractionHead, ContractionRows, ElementwiseBinOp,
        FusedOp, FusedOperand, FusedRegion, FusedStep, LocalId, OpKind, OperandPrecision,
        SiblingKind, SiblingOutput, TensorType, packed_source_constants,
    };
    use poot_quant::{
        PackedComponentRef, PackedPayload, PackedStack, PackedStackComponentRef, PackedWeight,
        SourceRole, StoredBytes, WeightFormat,
    };
    use poot_tensor::HostTensor;
    use poot_tensor::float::{f16_to_f32, f32_to_f16};

    use crate::{EvalOptions, Value, eval};

    fn all_int_block_formats() -> Vec<WeightFormat> {
        let formats: Vec<_> = poot_quant::test_support::formats::packed_block_formats()
            .into_iter()
            .filter(|format| format.descriptor().value == poot_quant::ValueMap::Integer)
            .collect();
        assert_eq!(formats.len(), 11);
        formats
    }

    fn make_payload(format: WeightFormat, out: usize, k: usize, seed: u64) -> Arc<PackedPayload> {
        Arc::new(poot_quant::test_support::packed::random_payload(
            format,
            [out, k],
            seed,
        ))
    }

    fn eval_q8_1_blocks(payload: &Arc<PackedPayload>, x: HostTensor, blocks: usize) -> Vec<f32> {
        let descriptor = payload.weight();
        let b = Builder::for_tests();
        let x_val = b
            .constant("x", TensorType::new(x.shape().to_vec(), x.dtype()))
            .unwrap();
        let sources: Vec<_> = packed_source_constants("w", descriptor)
            .into_iter()
            .map(|(name, ty)| b.constant(name.as_str(), ty).unwrap())
            .collect();
        let mut plan = b.append_plan(0).unwrap();
        let qx = plan
            .equation(
                OpKind::QuantizeActivationQ8_1,
                vec![Atom::Value(x_val.id())],
            )
            .unwrap();
        let mut ops = vec![Atom::Value(qx.id())];
        ops.extend(sources.iter().map(|s| Atom::Value(s.id())));
        let out = plan
            .equation(
                OpKind::PackedContraction {
                    descriptor,
                    rows: ContractionRows::Blocks(blocks),
                    precision: OperandPrecision::QuantizedActivation(ActivationQuant::Q8_1),
                },
                ops,
            )
            .unwrap();
        plan.declare_result(out).unwrap();
        let mut prepared = b.preflight_append(plan).unwrap();
        let res = b.commit_append(&mut prepared).unwrap();
        let graph = b.finish(res).unwrap();

        let mut inputs = HashMap::new();
        inputs.insert(x_val.id(), Value::Host(x));
        for (src, role) in sources.iter().zip(descriptor.sources()) {
            inputs.insert(
                src.id(),
                Value::Packed(PackedComponentRef::new(Arc::clone(payload), role)),
            );
        }
        let evaluated = eval(&graph, &inputs, EvalOptions::default()).unwrap();
        let Value::Host(t) = evaluated.output else {
            panic!("expected host tensor");
        };
        t.to_f32().unwrap().to_vec()
    }

    /// FR-005 / FR-007: across all 11 `ValueMap::Integer` + `OperandStorage::Blocks` formats,
    /// `QuantizeActivationQ8_1` + `PackedContraction(QuantizedActivation(Q8_1))` matches the exact
    /// float contraction over decoded weights within Q8_1 quantization error, for both `Blocks` and
    /// `Indexed` MoE contractions.
    #[test]
    fn all_eleven_integer_block_formats_agree_with_decoded_reference() {
        let out = 4usize;
        let k = 256usize;
        let m = 2usize;
        let x_data: Vec<f32> = (0..m * k)
            .map(|i| ((i as f32 * 0.137).sin()) * 1.5 + ((i as f32 * 0.031).cos()) * 0.4)
            .collect();
        for (idx, format) in all_int_block_formats().into_iter().enumerate() {
            let payload = make_payload(format, out, k, 100 + idx as u64);
            let got = eval_q8_1_blocks(&payload, HostTensor::f32(vec![m, k], x_data.clone()), 1);

            let mut w_decoded = vec![0.0f32; out * k];
            for (r, row) in w_decoded.chunks_exact_mut(k).enumerate() {
                payload.decode_row(r, row).unwrap();
            }
            for mm in 0..m {
                for nn in 0..out {
                    let expected: f32 = (0..k)
                        .map(|kk| x_data[mm * k + kk] * w_decoded[nn * k + kk])
                        .sum();
                    let l1: f32 = (0..k)
                        .map(|kk| (x_data[mm * k + kk] * w_decoded[nn * k + kk]).abs())
                        .sum();
                    let actual = got[mm * out + nn];
                    let denom = l1.max(1.0);
                    let rel = (actual - expected).abs() / denom;
                    assert!(
                        rel < 1.5e-2,
                        "{format:?} [{mm},{nn}]: got={actual}, expected={expected}, l1={l1}, rel={rel}"
                    );
                }
            }
        }

        // Also verify `Indexed` MoE contraction on Q4_K + Q2_K with 2 experts.
        for format in [WeightFormat::Q4_K, WeightFormat::Q2_K] {
            let e0 = make_payload(format, out, k, 11);
            let e1 = make_payload(format, out, k, 22);
            let stack =
                Arc::new(PackedStack::try_new(vec![Arc::clone(&e0), Arc::clone(&e1)]).unwrap());
            let descriptor = stack.weight();
            let b = Builder::for_tests();
            let x_val = b.constant("x", TensorType::f32(vec![m, k])).unwrap();
            let ids_val = b
                .constant("ids", TensorType::new(vec![m], poot_tensor::DType::I32))
                .unwrap();
            let sources: Vec<_> = descriptor
                .sources()
                .into_iter()
                .map(|role| {
                    let ty = poot_graph_ir::packed_stack_source_type(descriptor, 2, role);
                    let name = poot_graph_ir::PackedSourceName::new("w", role);
                    b.constant(name.as_str(), ty).unwrap()
                })
                .collect();
            let mut plan = b.append_plan(0).unwrap();
            let qx = plan
                .equation(
                    OpKind::QuantizeActivationQ8_1,
                    vec![Atom::Value(x_val.id())],
                )
                .unwrap();
            let mut ops = vec![Atom::Value(qx.id()), Atom::Value(ids_val.id())];
            ops.extend(sources.iter().map(|s| Atom::Value(s.id())));
            let res_op = plan
                .equation(
                    OpKind::PackedContraction {
                        descriptor,
                        rows: ContractionRows::per_row(2),
                        precision: OperandPrecision::QuantizedActivation(ActivationQuant::Q8_1),
                    },
                    ops,
                )
                .unwrap();
            plan.declare_result(res_op).unwrap();
            let mut prepared = b.preflight_append(plan).unwrap();
            let res = b.commit_append(&mut prepared).unwrap();
            let graph = b.finish(res).unwrap();

            let mut inputs = HashMap::new();
            inputs.insert(
                x_val.id(),
                Value::Host(HostTensor::f32(vec![m, k], x_data.clone())),
            );
            inputs.insert(
                ids_val.id(),
                Value::Host(HostTensor::i32(vec![m], vec![1, 0])),
            );
            for (src, role) in sources.iter().zip(descriptor.sources()) {
                inputs.insert(
                    src.id(),
                    Value::PackedStack(PackedStackComponentRef::new(Arc::clone(&stack), role)),
                );
            }
            let evaluated = eval(&graph, &inputs, EvalOptions::default()).unwrap();
            let Value::Host(t) = evaluated.output else {
                panic!("expected host tensor");
            };
            let got = t.to_f32().unwrap();
            let ref0 = eval_q8_1_blocks(&e1, HostTensor::f32(vec![1, k], x_data[..k].to_vec()), 1);
            let ref1 = eval_q8_1_blocks(&e0, HostTensor::f32(vec![1, k], x_data[k..].to_vec()), 1);
            assert_eq!(&got[..out], ref0.as_slice(), "{format:?} row 0");
            assert_eq!(&got[out..], ref1.as_slice(), "{format:?} row 1");
        }
    }

    /// FR-005 / FR-007: `Q2_K` has 16-element sub-blocks (`factor_run == 16`) with distinct `SubMin`
    /// values `m_0 != m_1`. For an asymmetric-half activation (`x[0..16] = +1.0, x[16..32] = -1.0`),
    /// `s_32 == 0` while `s_lo16 == +16` and `s_hi16 == -16`. Using `0.5 * s_32` instead of
    /// `(s_lo16, s_hi16)` would produce `0.0` instead of the true non-zero sub-min contribution.
    /// Mutation: replace `s_lo16`/`s_hi16` with `0.5 * s_32` in `dot_packed_row_q8_1`; this test fails
    /// by `> 100.0`.
    #[test]
    fn q2_k_asymmetric_half_uses_subblock_sums_not_half_s32() {
        let out = 1usize;
        let k = 256usize;
        // Construct a single Q2_K block (84 bytes):
        // [scales u8[16]][qs u8[64]][d f16][dmin f16]
        // Set all q = 0, d = 0.0, dmin = 1.0, and sub-block 0 min = 15 (hi nibble), sub-block 1 min = 0.
        let mut block = vec![0u8; 84];
        block[0] = 15u8 << 4; // sub-block 0 (k=0..16): sc=0, m=15
        block[1] = 0u8; // sub-block 1 (k=16..32): sc=0, m=0
        let d_bytes = f32_to_f16(0.0).to_le_bytes();
        let dmin_bytes = f32_to_f16(1.0).to_le_bytes();
        block[80..82].copy_from_slice(&d_bytes);
        block[82..84].copy_from_slice(&dmin_bytes);

        let weight = PackedWeight::try_new(WeightFormat::Q2_K, [out, k]).unwrap();
        let payload = Arc::new(
            PackedPayload::try_new(weight, [(SourceRole::Blocks, StoredBytes::from(block))])
                .unwrap(),
        );

        let mut x_data = vec![0.0f32; k];
        for v in &mut x_data[0..16] {
            *v = 1.0;
        }
        for v in &mut x_data[16..32] {
            *v = -1.0;
        }
        // True value: sum_{i=0..16} 1.0 * (-1.0 * 15) + sum_{i=16..32} (-1.0) * 0 = -240.0.
        // With 0.5 * s_32 (= 0.0), this would wrongly compute 0.0!
        let got = eval_q8_1_blocks(&payload, HostTensor::f32(vec![1, k], x_data), 1);
        let d_x = f16_to_f32(f32_to_f16(1.0 / 127.0));
        let s_lo16 = f16_to_f32(f32_to_f16(d_x * (16.0 * 127.0)));
        let expected = -15.0 * s_lo16;
        assert!(
            (got[0] - expected).abs() < 1e-4,
            "got={}, expected={expected}",
            got[0]
        );
        assert!(
            got[0] < -200.0,
            "asymmetric-half Q2_K must reflect distinct sub-mins (got {})",
            got[0]
        );
    }

    /// FR-006 (ADR-0101): non-finite inputs (`NaN`, `+Inf`, `-Inf`) and binary16-overflowing
    /// magnitudes (`1.0e7`, where `amax / 127.0 > 65504.0`) store non-finite binary16 `d_x`
    /// without clamping or zeroing, and downstream `Q8_1` contraction propagates non-finite
    /// outputs.
    #[test]
    fn non_finite_and_f16_overflow_activations_propagate_without_clamping() {
        let out = 2usize;
        let k = 32usize;
        let payload = make_payload(WeightFormat::Q4_0, out, k, 7);

        for (label, bad_val) in [
            ("nan", f32::NAN),
            ("pos_inf", f32::INFINITY),
            ("neg_inf", f32::NEG_INFINITY),
            ("overflow", 1.0e7),
        ] {
            let mut x_data = vec![0.5f32; k];
            x_data[0] = bad_val;
            let qx = super::evaluate_quantize_activation_q8_1(&HostTensor::f32(
                vec![1, k],
                x_data.clone(),
            ))
            .unwrap();
            let words = qx.as_i32().unwrap();
            let d_bits = (words[8] as u32 & 0xffff) as u16;
            let d_x = f16_to_f32(d_bits);
            assert!(
                !d_x.is_finite(),
                "{label}: expected non-finite f16 d_x, got {d_x} (bits {d_bits:#06x})"
            );

            let out_vals = eval_q8_1_blocks(&payload, HostTensor::f32(vec![1, k], x_data), 1);
            assert!(
                out_vals.iter().all(|v| !v.is_finite()),
                "{label}: expected non-finite contraction outputs, got {out_vals:?}"
            );
        }
    }

    /// All-zero (`+0.0`) and negative-zero (`-0.0`) blocks encode cleanly with zero scale/codes
    /// and produce finite `0.0` contraction outputs.
    #[test]
    fn all_zero_and_neg_zero_blocks_encode_and_contract_to_zero() {
        let out = 2usize;
        let k = 32usize;
        let payload = make_payload(WeightFormat::Q4_0, out, k, 7);

        for (label, zero_val) in [("pos_zero", 0.0f32), ("neg_zero", -0.0f32)] {
            let x_data = vec![zero_val; k];
            let qx = super::evaluate_quantize_activation_q8_1(&HostTensor::f32(
                vec![1, k],
                x_data.clone(),
            ))
            .unwrap();
            let words = qx.as_i32().unwrap();
            assert_eq!(words[..8], [0i32; 8], "{label}: expected zero int8 codes");
            let d_bits = (words[8] as u32 & 0xffff) as u16;
            assert_eq!(f16_to_f32(d_bits), 0.0, "{label}: expected zero d_x");

            let out_vals = eval_q8_1_blocks(&payload, HostTensor::f32(vec![1, k], x_data), 1);
            assert_eq!(
                out_vals,
                vec![0.0f32; out],
                "{label}: expected finite zero contraction outputs"
            );
        }
    }

    /// `SiblingContraction(Packed, Separate, epilogue: None, Q8_1)` + `SideOutput` evaluates both
    /// the primary sibling and the projected side sibling through `evaluate_equation` (not
    /// `evaluate_composite`, which would reject primitive `PackedContraction(..., Q8_1)`),
    /// matching standalone `PackedContraction(..., Q8_1)` bit for bit.
    #[test]
    fn sibling_contraction_packed_separate_no_epilogue_q8_1_with_side_output() {
        let k = 64usize;
        let out0 = 4usize;
        let out1 = 6usize;
        let p0 = make_payload(WeightFormat::Q4_0, out0, k, 31);
        let p1 = make_payload(WeightFormat::Q4_0, out1, k, 37);
        let d0 = p0.weight();
        let d1 = p1.weight();
        let x_data: Vec<f32> = (0..k).map(|i| ((i as f32 * 0.21).sin()) * 1.25).collect();

        let b = Builder::for_tests();
        let x_val = b.constant("x", TensorType::f32(vec![1, k])).unwrap();
        let s0_consts: Vec<_> = packed_source_constants("w0", d0)
            .into_iter()
            .map(|(name, ty)| b.constant(name.as_str(), ty).unwrap())
            .collect();
        let s1_consts: Vec<_> = packed_source_constants("w1", d1)
            .into_iter()
            .map(|(name, ty)| b.constant(name.as_str(), ty).unwrap())
            .collect();

        let mut plan = b.append_plan(0).unwrap();
        let qx = plan
            .equation(
                OpKind::QuantizeActivationQ8_1,
                vec![Atom::Value(x_val.id())],
            )
            .unwrap();
        let mut ops = vec![Atom::Value(qx.id())];
        ops.extend(s0_consts.iter().map(|s| Atom::Value(s.id())));
        ops.extend(s1_consts.iter().map(|s| Atom::Value(s.id())));
        let sib0 = plan
            .equation(
                OpKind::SiblingContraction {
                    kind: SiblingKind::Packed {
                        descriptors: vec![d0, d1],
                    },
                    prologue: None,
                    output: SiblingOutput::Separate {
                        epilogues: vec![None, None],
                    },
                    precision: OperandPrecision::QuantizedActivation(ActivationQuant::Q8_1),
                },
                ops,
            )
            .unwrap();
        let sib1 = plan
            .equation(
                OpKind::SideOutput {
                    index: 0,
                    ty: TensorType::f32(vec![1, out1]),
                },
                vec![Atom::Value(sib0.id())],
            )
            .unwrap();
        let joined = plan
            .equation(
                OpKind::Concat { axis: 1 },
                vec![Atom::Value(sib0.id()), Atom::Value(sib1.id())],
            )
            .unwrap();
        plan.declare_result(joined).unwrap();
        let mut prepared = b.preflight_append(plan).unwrap();
        let res = b.commit_append(&mut prepared).unwrap();
        let graph = b.finish(res).unwrap();

        let mut inputs = HashMap::new();
        inputs.insert(
            x_val.id(),
            Value::Host(HostTensor::f32(vec![1, k], x_data.clone())),
        );
        for (src, role) in s0_consts.iter().zip(d0.sources()) {
            inputs.insert(
                src.id(),
                Value::Packed(PackedComponentRef::new(Arc::clone(&p0), role)),
            );
        }
        for (src, role) in s1_consts.iter().zip(d1.sources()) {
            inputs.insert(
                src.id(),
                Value::Packed(PackedComponentRef::new(Arc::clone(&p1), role)),
            );
        }

        let evaluated = eval(&graph, &inputs, EvalOptions::default()).unwrap();
        let Value::Host(t) = evaluated.output else {
            panic!("expected host tensor");
        };
        let got = t.to_f32().unwrap();
        let ref0 = eval_q8_1_blocks(&p0, HostTensor::f32(vec![1, k], x_data.clone()), 1);
        let ref1 = eval_q8_1_blocks(&p1, HostTensor::f32(vec![1, k], x_data), 1);
        assert_eq!(&got[..out0], ref0.as_slice(), "sibling 0 mismatch");
        assert_eq!(
            &got[out0..],
            ref1.as_slice(),
            "sibling 1 side output mismatch"
        );
    }

    /// `ContractionEpilogue(Packed, Q8_1)` evaluates its primitive Q8_1 packed head followed by
    /// the fused pointwise epilogue region, matching standalone `PackedContraction(..., Q8_1)` plus
    /// the same pointwise operation bit for bit.
    #[test]
    fn contraction_epilogue_packed_q8_1_matches_head_plus_epilogue() {
        let out = 4usize;
        let k = 256usize;
        let m = 2usize;
        let payload = make_payload(WeightFormat::Q4_K, out, k, 41);
        let descriptor = payload.weight();
        let x_data: Vec<f32> = (0..m * k)
            .map(|i| ((i as f32 * 0.19).cos()) * 1.1)
            .collect();
        let bias_data = vec![0.25f32, -0.5, 1.0, 0.75];

        let b = Builder::for_tests();
        let x_val = b.constant("x", TensorType::f32(vec![m, k])).unwrap();
        let bias_val = b.constant("bias", TensorType::f32(vec![1, out])).unwrap();
        let sources: Vec<_> = packed_source_constants("w", descriptor)
            .into_iter()
            .map(|(name, ty)| b.constant(name.as_str(), ty).unwrap())
            .collect();

        let region = FusedRegion {
            n_inputs: 2,
            steps: vec![FusedStep {
                op: FusedOp::Binary(ElementwiseBinOp::Add),
                inputs: vec![
                    FusedOperand::Local(LocalId::new(0)),
                    FusedOperand::Local(LocalId::new(1)),
                ],
            }],
            output: LocalId::new(2),
            pack: Vec::new(),
        };

        let mut plan = b.append_plan(0).unwrap();
        let qx = plan
            .equation(
                OpKind::QuantizeActivationQ8_1,
                vec![Atom::Value(x_val.id())],
            )
            .unwrap();
        let mut ops = vec![Atom::Value(qx.id())];
        ops.extend(sources.iter().map(|s| Atom::Value(s.id())));
        ops.push(Atom::Value(bias_val.id()));
        let res_op = plan
            .equation(
                OpKind::ContractionEpilogue {
                    head: ContractionHead::Packed {
                        descriptor,
                        rows: ContractionRows::Blocks(1),
                        precision: OperandPrecision::QuantizedActivation(ActivationQuant::Q8_1),
                    },
                    prologue: None,
                    region,
                },
                ops,
            )
            .unwrap();
        plan.declare_result(res_op).unwrap();
        let mut prepared = b.preflight_append(plan).unwrap();
        let res = b.commit_append(&mut prepared).unwrap();
        let graph = b.finish(res).unwrap();

        let mut inputs = HashMap::new();
        inputs.insert(
            x_val.id(),
            Value::Host(HostTensor::f32(vec![m, k], x_data.clone())),
        );
        inputs.insert(
            bias_val.id(),
            Value::Host(HostTensor::f32(vec![1, out], bias_data.clone())),
        );
        for (src, role) in sources.iter().zip(descriptor.sources()) {
            inputs.insert(
                src.id(),
                Value::Packed(PackedComponentRef::new(Arc::clone(&payload), role)),
            );
        }

        let evaluated = eval(&graph, &inputs, EvalOptions::default()).unwrap();
        let Value::Host(t) = evaluated.output else {
            panic!("expected host tensor");
        };
        let got = t.to_f32().unwrap();
        let head = eval_q8_1_blocks(&payload, HostTensor::f32(vec![m, k], x_data), 1);
        let expected: Vec<f32> = (0..m * out).map(|i| head[i] + bias_data[i % out]).collect();
        assert_eq!(got.as_ref(), expected.as_slice());
    }

    /// `ContractionRows::Blocks(2)` with `Q8_1` contracts each activation block `[m, K]` strictly
    /// against its own contiguous half of the packed weight rows.
    #[test]
    fn packed_contraction_q8_1_blocks_2_matches_per_block_slices() {
        let blocks = 2usize;
        let block_out = 3usize;
        let out = blocks * block_out;
        let m = 2usize;
        let k = 64usize;
        let payload = make_payload(WeightFormat::Q4_0, out, k, 53);
        let x_data: Vec<f32> = (0..blocks * m * k)
            .map(|i| ((i as f32 * 0.17).sin()) * 1.4)
            .collect();

        let got = eval_q8_1_blocks(
            &payload,
            HostTensor::f32(vec![blocks, m, k], x_data.clone()),
            blocks,
        );
        // Evaluate each block's `[m, k]` slice against the whole weight with `Blocks(1)` and take
        // that block's contiguous `[blk * block_out .. (blk + 1) * block_out]` output columns.
        for blk in 0..blocks {
            let x_blk = x_data[blk * m * k..(blk + 1) * m * k].to_vec();
            let full = eval_q8_1_blocks(&payload, HostTensor::f32(vec![m, k], x_blk), 1);
            for row in 0..m {
                let got_row = &got[(blk * m + row) * block_out..(blk * m + row + 1) * block_out];
                let want_row =
                    &full[row * out + blk * block_out..row * out + (blk + 1) * block_out];
                assert_eq!(got_row, want_row, "block {blk} row {row}");
            }
        }
    }
}
