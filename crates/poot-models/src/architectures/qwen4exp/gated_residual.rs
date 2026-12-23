//! Hyper-Connections (`Qwen4ExpTextGatedResidual`): the residual stream is `streams` parallel copies
//! of the hidden state, `[.., streams * width]`, and every block reads a gated mean of them and
//! writes back into each stream with its own weight.
//!
//! ```text
//! normed = grouped_norm(x)                                  // [.., streams * width]
//! gate   = sigmoid(up(silu(down(normed) / streams)))        // low-rank gate, [.., streams * width]
//! mixed  = mean_streams(gate * normed)                      // [.., width]: the block's input
//! inject = 2 * sigmoid(inject_proj(normed) / streams)       // [.., streams]
//! x'     = x + block(mixed)[stream] * inject[stream]        // every stream, from the raw x
//! ```
//!
//! The residual add reads the raw stream, not the normed one. There is no plain pre-norm in the
//! layer: this grouped norm is the block's normalization, and no norm follows the last layer either:
//! the model-level mixer (the same gate without the injection) collapses the streams straight into
//! the head.

use poot_graph_ir::ops::{sigmoid, silu};
use poot_graph_ir::{Builder, ElementwiseBinOp, RedOp, Scalar, Traced};
use poot_weights::{HyperRole, WeightId, WeightMap};

use crate::components::linear::{Weight, WeightError, linear};
use crate::components::norm::NormParams;
use crate::components::ple::grouped_norm;
use crate::components::standard::ParamError;
use crate::model::{ConfigReason, ParamBlock, TraceError, WiringError};

/// Checked Hyper-Connections parameters: the stream width, the stream count, the gate's low rank
/// and the grouped norm (its epsilon, and whether the stored scale is an offset from one).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct HyperParams {
    width: usize,
    streams: usize,
    rank: usize,
    norm: NormParams,
}

impl HyperParams {
    pub(super) fn new(
        width: usize,
        streams: usize,
        rank: usize,
        norm: NormParams,
    ) -> Result<Self, ParamError> {
        for (field, value) in [
            ("hidden_size", width),
            ("hc_count", streams),
            ("hc_lowrank", rank),
        ] {
            if value == 0 {
                return Err(ParamError::new(field, ConfigReason::Zero));
            }
        }
        Ok(Self {
            width,
            streams,
            rank,
            norm,
        })
    }

    pub(super) fn streams(&self) -> usize {
        self.streams
    }

    pub(super) fn rank(&self) -> usize {
        self.rank
    }

    pub(super) fn stream_width(&self) -> usize {
        self.streams * self.width
    }

    pub(super) fn norm(&self) -> NormParams {
        self.norm
    }

    /// The embedding widened to every stream: `[.., width]` tiled `streams` times along the last
    /// axis.
    pub(super) fn widen(&self, b: &Builder, x: Traced) -> Result<Traced, TraceError> {
        let shape = b.aval(x)?.shape;
        let n = shape.len();
        let mut single = shape.clone();
        single.insert(n - 1, 1);
        let mut wide = shape.clone();
        wide.insert(n - 1, self.streams);
        let mut flat = shape;
        flat[n - 1] = self.stream_width();
        Ok(b.reshape(b.broadcast(b.reshape(x, single)?, wide)?, flat)?)
    }

    /// `[.., streams * width]` as `[.., streams, width]`.
    fn grouped(&self, b: &Builder, x: Traced) -> Result<Traced, TraceError> {
        let mut shape = b.aval(x)?.shape;
        let n = shape.len();
        shape[n - 1] = self.streams;
        shape.push(self.width);
        Ok(b.reshape(x, shape)?)
    }
}

/// One gate's weights: the grouped norm scale `[streams * width]`, the low-rank gate projections
/// `[rank, streams * width]` and `[streams * width, rank]`, and for a layer's gate the injection
/// projection `[streams, streams * width]`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct HyperWeights {
    norm: Weight,
    down: Weight,
    up: Weight,
    inject: Option<Weight>,
}

impl HyperWeights {
    pub(super) fn new(
        map: &WeightMap,
        id: impl Fn(HyperRole) -> WeightId,
        p: &HyperParams,
        inject: bool,
    ) -> Result<Self, WeightError> {
        let stream = p.stream_width();
        let w = |role, shape: &[usize]| Weight::new(map, id(role), shape);
        Ok(Self {
            norm: w(HyperRole::Norm, &[stream])?,
            down: w(HyperRole::MixDown, &[p.rank, stream])?,
            up: w(HyperRole::MixUp, &[stream, p.rank])?,
            inject: inject
                .then(|| w(HyperRole::Inject, &[p.streams, stream]))
                .transpose()?,
        })
    }
}

/// The normed stream and the gated mean of it: `([.., streams * width], [.., width])`.
fn mixed(
    b: &Builder,
    x: Traced,
    w: &HyperWeights,
    p: &HyperParams,
) -> Result<(Traced, Traced), TraceError> {
    let normed = grouped_norm(b, x, &w.norm, p.streams, p.norm)?;
    let down = b.binary_scalar(
        ElementwiseBinOp::Mul,
        linear(b, normed, &w.down, None)?,
        Scalar::F32(1.0 / p.streams as f32),
    )?;
    let gate = sigmoid(b, linear(b, silu(b, down)?, &w.up, None)?)?;
    let weighted = b.binary(
        ElementwiseBinOp::Mul,
        p.grouped(b, gate)?,
        p.grouped(b, normed)?,
    )?;
    let axis = b.aval(weighted)?.shape.len() - 2;
    let mean = b.binary_scalar(
        ElementwiseBinOp::Mul,
        b.reduce(RedOp::Sum, weighted, axis, false)?,
        Scalar::F32(1.0 / p.streams as f32),
    )?;
    Ok((normed, mean))
}

/// A layer block's input `[.., width]` from the stream `x`, and the per-stream injection weights
/// `[.., streams]` to hand to [`inject`] with the block's output.
pub(super) fn input(
    b: &Builder,
    x: Traced,
    w: &HyperWeights,
    p: &HyperParams,
) -> Result<(Traced, Traced), TraceError> {
    let (normed, mean) = mixed(b, x, w, p)?;
    let inject = WiringError::require(&w.inject, ParamBlock::Injection)?;
    let logit = b.binary_scalar(
        ElementwiseBinOp::Mul,
        linear(b, normed, inject, None)?,
        Scalar::F32(1.0 / p.streams as f32),
    )?;
    Ok((
        mean,
        b.binary_scalar(ElementwiseBinOp::Mul, sigmoid(b, logit)?, Scalar::F32(2.0))?,
    ))
}

/// The stream `x` plus a block's output `[.., width]` written into every stream by its injection
/// weights.
pub(super) fn inject(
    b: &Builder,
    x: Traced,
    block: Traced,
    weights: Traced,
) -> Result<Traced, TraceError> {
    let x_shape = b.aval(x)?.shape;
    let mut row = b.aval(block)?.shape;
    let width = row[row.len() - 1];
    row.insert(row.len() - 1, 1); // [.., 1, width]
    let weights_shape = b.aval(weights)?.shape;
    let mut column = weights_shape.clone();
    column.push(1); // [.., streams, 1]
    let mut grouped = weights_shape;
    grouped.push(width); // [.., streams, width]
    let injection = b.binary(
        ElementwiseBinOp::Mul,
        b.reshape(block, row)?,
        b.reshape(weights, column)?,
    )?;
    let sum = b.binary(ElementwiseBinOp::Add, b.reshape(x, grouped)?, injection)?;
    Ok(b.reshape(sum, x_shape)?)
}

/// The model-level mixer: the streams collapsed to one `[.., width]` before the head.
pub(super) fn collapse(
    b: &Builder,
    x: Traced,
    w: &HyperWeights,
    p: &HyperParams,
) -> Result<Traced, TraceError> {
    Ok(mixed(b, x, w, p)?.1)
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use poot_eval::{EvalOptions, Value};
    use poot_graph_ir::{MatmulPrecision, OpKind, TensorType};
    use poot_graph_plan::{CompileLimits, CompileOptions, Target, compile};
    use poot_target::{AmdArch, Backend};
    use poot_tensor::HostTensor;

    use super::*;
    use crate::components::standard::oracle::random;

    /// The unreshaped `inject` reference: flattens `injection` back to `x`'s shape before `Add`.
    fn inject_unreshaped(
        b: &Builder,
        x: Traced,
        block: Traced,
        weights: Traced,
    ) -> Result<Traced, TraceError> {
        let mut row = b.aval(block)?.shape;
        row.insert(row.len() - 1, 1);
        let mut column = b.aval(weights)?.shape;
        column.push(1);
        let injection = b.binary(
            ElementwiseBinOp::Mul,
            b.reshape(block, row)?,
            b.reshape(weights, column)?,
        )?;
        Ok(b.binary(
            ElementwiseBinOp::Add,
            x,
            b.reshape(injection, b.aval(x)?.shape)?,
        )?)
    }

    /// POOT-1772 SC-002 (gated_residual::inject): `inject` matches its unreshaped reference
    /// bit-for-bit (`to_bits`) under `poot_eval::eval`, and fuses `Mul` + `Add` into one
    /// `OpKind::Fused` without intermediate `OpKind::Binary` dispatches (including when `x` is an
    /// expanding broadcast at `[.., streams * width]`, where a pre-add reshape cannot be pulled
    /// across by `shape_align`).
    ///
    /// Mutation: restore the pre-add reshape in `inject`; the broadcast-stream fusion plan check
    /// splits into two standalone `OpKind::Binary` dispatches (`Mul` and `Add`) and fails.
    #[test]
    fn inject_matches_unreshaped_oracle_and_fuses_mul_and_add() {
        let (rows, tokens, streams, width) = (2usize, 8usize, 4usize, 16usize);
        let flat = streams * width;
        let x_vals = random(rows * tokens * flat, 0x0017_7205);
        let x_row_vals = random(flat, 0x0017_7206);
        let block_vals = random(rows * tokens * width, 0x0017_7207);
        let weight_vals = random(rows * tokens * streams, 0x0017_7208);

        let rocm = Target::Gpu {
            backend: Backend::AmdGcn(AmdArch::gfx1151()),
            caps: poot_test_util::device_caps::default_caps_for(
                Backend::AmdGcn(AmdArch::gfx1151()),
            ),
        };
        let vulkan = Target::Gpu {
            backend: Backend::SpirvVulkan,
            caps: poot_test_util::device_caps::default_caps_for(Backend::SpirvVulkan),
        };
        let opts = CompileOptions::new(CompileLimits::STANDARD)
            .with_matmul_precision(MatmulPrecision::Exact);

        for (case_label, broadcast_x) in [("dense_x", false), ("broadcast_x", true)] {
            let trace = |unreshaped: bool| {
                let b = Builder::for_tests();
                let x_in = if broadcast_x {
                    b.constant("x", TensorType::f32(vec![flat])).unwrap()
                } else {
                    b.constant("x", TensorType::f32(vec![rows, tokens, flat]))
                        .unwrap()
                };
                let x = if broadcast_x {
                    b.broadcast(x_in, vec![rows, tokens, flat]).unwrap()
                } else {
                    x_in
                };
                let block = b
                    .constant("block", TensorType::f32(vec![rows, tokens, width]))
                    .unwrap();
                let weights = b
                    .constant("weights", TensorType::f32(vec![rows, tokens, streams]))
                    .unwrap();
                let out = if unreshaped {
                    inject_unreshaped(&b, x, block, weights).unwrap()
                } else {
                    inject(&b, x, block, weights).unwrap()
                };
                (b.finish(out).unwrap(), x_in.id(), block.id(), weights.id())
            };

            let eval_bits = |unreshaped: bool| -> Vec<u32> {
                let (g, x_id, block_id, weights_id) = trace(unreshaped);
                let mut env = HashMap::new();
                if broadcast_x {
                    env.insert(
                        x_id,
                        Value::Host(HostTensor::f32(vec![flat], x_row_vals.clone())),
                    );
                } else {
                    env.insert(
                        x_id,
                        Value::Host(HostTensor::f32(vec![rows, tokens, flat], x_vals.clone())),
                    );
                }
                env.insert(
                    block_id,
                    Value::Host(HostTensor::f32(
                        vec![rows, tokens, width],
                        block_vals.clone(),
                    )),
                );
                env.insert(
                    weights_id,
                    Value::Host(HostTensor::f32(
                        vec![rows, tokens, streams],
                        weight_vals.clone(),
                    )),
                );
                poot_eval::eval(&g, &env, EvalOptions::default())
                    .unwrap()
                    .output
                    .into_host()
                    .unwrap()
                    .to_f32()
                    .unwrap()
                    .iter()
                    .map(|v| v.to_bits())
                    .collect()
            };

            assert_eq!(
                eval_bits(false),
                eval_bits(true),
                "{case_label}: bitwise parity failed"
            );

            let (g_fused, _, _, _) = trace(false);
            for (target_label, target) in [("rocm", rocm), ("vulkan", vulkan)] {
                let program = compile(&g_fused, &target, &opts).unwrap();
                let eqns = program.graph().eqns();
                let fused = eqns
                    .iter()
                    .filter(|eqn| matches!(eqn.op, OpKind::Fused(_) | OpKind::FusedRow(_)))
                    .count();
                let binaries: Vec<_> = eqns
                    .iter()
                    .filter(|eqn| matches!(eqn.op, OpKind::Binary { .. }))
                    .map(|eqn| format!("{:?}", eqn.op))
                    .collect();
                assert_eq!(
                    fused, 1,
                    "{case_label} on {target_label}: expected 1 fused op for x + block * weights, got {fused}"
                );
                assert!(
                    binaries.is_empty(),
                    "{case_label} on {target_label}: expected zero standalone Binary dispatches, got {binaries:?}"
                );
            }
        }
    }
}
