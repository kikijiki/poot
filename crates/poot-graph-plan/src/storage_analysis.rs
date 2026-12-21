//! Whole-graph storage representation: every value's physical storage, read from one plan per equation.

use crate::predicates::GraphTables;
use crate::refusal::refusal_at;
use crate::types::{DeviceDType, GraphStorage, StorageKind, ValueStorage};
use poot_tensor::DType;
use std::collections::{HashMap, HashSet};

use poot_graph_ir::Storage;
use poot_target::TargetId;

use crate::passes::dtype_widen::{Bf16ConstLane, bf16_const_lane};
use crate::passes::{KvExtent, kv_extents};
use crate::predicates::{Views, compute_views};
use crate::{Capability, Plan, PlanError, ScratchId, Sink, Source, StorageGap, Target, value_ids};
use poot_graph_ir::OpKind;
use poot_graph_ir::{Atom, Eqn, Graph, ValueId, ValueTable};
use poot_kernel_ir::Ty;

/// Card 526: every value's physical storage (dtype and packing) for one graph on one backend,
/// computed once for the whole graph so `poot-wgpu-device`, `poot-rocm-device` and
/// `poot-ptx-device`'s binders read the packed-vs-native decision from one source.
///
/// Call once per (graph, backend) after `compile`'s dtype passes have run; a const's storage dtype is its
/// declared dtype (Card 1011: no pass retypes a const).
///
/// A value's declared dtype and storage `Const`/`Device`/`Slot`/`State` residency, both already on
/// `poot_graph_ir::ValueMeta`, are not restated here.
///
/// A value's storage is its declared dtype (POOT-725): an I32 value is stored as I32 words, so there is no
/// per-consumer lane to choose. The record is then checked against the program that uses it, and this is the
/// only place a value's storage is refused: every value that needs a buffer of its own has an element lane
/// ([`check_device_lanes`]), and every dispatch param reads and writes its buffer in the buffer's own element
/// type ([`check_param_elements`]).
///
/// Every value's storage, read from one plan per equation (in `g.eqns` order; `None` for an equation that
/// did not plan, which constrains no operand). A pure function of the graph and the plans:
/// it plans nothing.
///
/// Also refuses a dense-contraction weight stored in a layout of its own (packed F16, Card 1007) that another
/// reader shares ([`StorageGap::F16PackedLanes`]).
pub(crate) fn value_storage_of_plans<'p>(
    g: &Graph,
    target: &Target,
    plans: impl Iterator<Item = Option<&'p Plan>>,
) -> Result<GraphStorage, PlanError> {
    let plans: Vec<Option<&Plan>> = plans.collect();
    let mut weights = dense_contraction_weight_storages(g, target.id())?;
    weights.extend(e4m3_row_gather_table_storages(g, target.id())?);
    let views = compute_views(g, target);
    let storage = storage_of_kinds(g, target, &views, &weights)?;
    let roots = buffer_roots(g, &plans);
    check_device_lanes(g, target.id(), &storage, &roots)?;
    check_param_elements(g, target.id(), &storage, &plans, &roots)?;
    Ok(storage)
}

/// Refuse every value of `g` whose dtype no device buffer holds ([`DeviceDType::of`]), naming the first.
/// [`crate::compile`] asks before it runs any pass: a pass asks the planner about candidate equations, and
/// no planner or storage rule is asked about such a value.
pub(crate) fn admit_value_dtypes(g: &Graph, target: TargetId) -> Result<(), PlanError> {
    g.values()
        .ids()
        .try_for_each(|id| device_dtype(g, id, target).map(drop))
}

/// The storage of the carried state `input` on `target`: its declared dtype, densely stored (a state holds no
/// weight bytes, so none of the packed lanes [`value_storage_kind`] chooses is one of its forms).
pub(crate) fn state_buffer_storage(
    g: &Graph,
    input: ValueId,
    target: TargetId,
) -> Result<poot_target::BufferStorage, PlanError> {
    let kind = StorageKind::Dense(device_dtype(g, input, target)?);
    Ok(ValueStorage::new(kind).buffer_storage())
}

/// The device dtype of value `id`, or the refusal naming it.
fn device_dtype(g: &Graph, id: ValueId, target: TargetId) -> Result<DeviceDType, PlanError> {
    let dtype = g.aval(id).dtype;
    DeviceDType::of(dtype).ok_or(PlanError::UnrepresentableValue {
        value: id,
        dtype,
        target,
        gap: StorageGap::StorageOnlyDtype,
    })
}

/// Each value's buffer: itself, or for a [`Plan::Alias`] or [`Plan::View`] output the value its chain
/// bottoms out at. Equations are topological, so a source's root is known before any alias of it.
fn buffer_roots(g: &Graph, plans: &[Option<&Plan>]) -> ValueTable<ValueId> {
    let mut roots: ValueTable<ValueId> = g.values().ids().collect();
    for (eqn, plan) in g.eqns().iter().zip(plans) {
        if let Some(source) = plan.and_then(Plan::aliased_source) {
            roots[eqn.out] = roots[source];
        }
    }
    roots
}

/// Every value that needs a buffer of its own has one a device can allocate
/// ([`poot_target::BufferStorage::device_elems`]): the engine and the buffer plan ask no further.
///
/// A dense I8 or E4M3FN value has no element lane. The one such buffer a program holds is a packed-weight
/// carrier: an I8 input that holds weight bytes (a constant, or a hosted or pooled weight slot), which the
/// executor uploads as the stored bytes' `u32` words and no caller observes or commits. An alias or view
/// has no buffer of its own; its root is the one checked.
fn check_device_lanes(
    g: &Graph,
    target: TargetId,
    storage: &GraphStorage,
    roots: &ValueTable<ValueId>,
) -> Result<(), PlanError> {
    let observed: HashSet<ValueId> = g.liveness_roots().map(|value| roots[value]).collect();
    let inputs: HashSet<ValueId> = g.inputs().iter().copied().collect();
    // The values a program materializes. A rewrite can leave a value in the table that is neither an input
    // nor defined by an equation (the stack a legalize split replaced): nothing binds it.
    let inputs_and_outputs = g
        .inputs()
        .iter()
        .copied()
        .chain(g.eqns().iter().map(|eqn| eqn.out));
    for id in inputs_and_outputs {
        let allocatable = storage
            .storage(id)
            .buffer_storage()
            .device_elems(&g.aval(id).shape)
            .is_some();
        let carrier = inputs.contains(&id)
            && g.meta(id).storage.holds_weight_bytes()
            && g.aval(id).dtype == DType::I8
            && !observed.contains(&id);
        // An observed alias is refused at its root.
        if !allocatable && !carrier && roots[id] == id {
            return Err(PlanError::UnrepresentableValue {
                value: id,
                dtype: g.aval(id).dtype,
                target,
                gap: StorageGap::NoDeviceLane,
            });
        }
    }
    Ok(())
}

/// POOT-1229: no contiguous KV cache of `g` stores a head stride that camps on `target`'s DRAM channels unless the
/// plan records why ([`KvExemption`]). Stored KV extent is the legalizer's decision from the device's channel
/// data; a graph that reaches the planner with a camping cache the legalizer could have padded is a planning
/// bug, refused here by name. A target with no channel data has nothing to camp on.
pub(crate) fn check_kv_head_strides(g: &Graph, target: &Target) -> Result<(), PlanError> {
    let Target::Gpu { caps, .. } = target else {
        return Ok(());
    };
    let Some(channels) = caps.dram_channels else {
        return Ok(());
    };
    for (state, extent) in kv_extents(g, channels) {
        if extent == KvExtent::Camps {
            let aval = g.aval(state);
            return Err(PlanError::KvHeadStrideCamps {
                state,
                stride_bytes: aval.shape[2] * aval.shape[3] * aval.dtype.byte_size(),
            });
        }
    }
    Ok(())
}

/// The consistency check between a program's kernels and its buffers: each dispatch param is a slice of an
/// element type its bound buffer's storage holds ([`param_reads_storage`]), for every data read, side
/// output and write, whether the buffer is a value's or a plan-local scratch's. A param of any other type
/// would reinterpret the stored bytes: I32 words read as `f32` (POOT-725, the class of POOT-643), a packed
/// BF16 const bound to a native reader (Card 1011: a const is never widened on upload), an `f32` body storing
/// into a two-byte buffer. The refusal names the equation, the buffer and the param.
///
/// The check reads buffers, not values: a [`Plan::Alias`] or [`Plan::View`] output shares its root's buffer,
/// so a read of it is a read of the root's bytes. Each dispatch is read through its own binding. Params are
/// `[reads.., meta?, side writes.., write]`; the metadata buffer holds no graph value.
fn check_param_elements(
    g: &Graph,
    target: TargetId,
    storage: &GraphStorage,
    plans: &[Option<&Plan>],
    roots: &ValueTable<ValueId>,
) -> Result<(), PlanError> {
    // The side outputs of each multi-output region, by the region's result and the output's index.
    let sides: HashMap<(ValueId, usize), ValueId> = g
        .eqns()
        .iter()
        .filter_map(|eqn| match (&eqn.op, eqn.inputs.as_slice()) {
            (OpKind::SideOutput { index, .. }, [Atom::Value(region)]) => {
                Some(((*region, *index), eqn.out))
            }
            _ => None,
        })
        .collect();
    for (eqn, plan) in g.eqns().iter().zip(plans) {
        let Some(Plan::Dispatches(dispatches)) = plan else {
            continue;
        };
        let operands = value_ids(eqn);
        // The buffer of a value: its root's planned storage.
        let of_value = |value: ValueId| {
            let root = roots[value];
            (Some(root), storage.storage(root).buffer_storage())
        };
        let of_scratch = |id: ScratchId| {
            dispatches
                .scratch()
                .get(id.index() as usize)
                .map(|decl| (None, decl.storage()))
        };
        for dispatch in dispatches.iter() {
            let body = dispatch.body();
            let params: Vec<_> = body.params().collect();
            let binding = dispatch.binding();
            // A read naming an operand the equation lacks has no buffer to compare: the engine refuses it.
            let reads = binding
                .reads()
                .iter()
                .enumerate()
                .filter_map(|(position, source)| {
                    let bound = match *source {
                        Source::Operand(operand) => operands.get(operand).copied().map(of_value),
                        Source::Scratch(id) => of_scratch(id),
                    };
                    Some((position, bound?))
                });
            let side_writes = binding.side_writes();
            let write_pos = params.len() - 1 - binding.tile_scratch();
            let first_side = write_pos - side_writes;
            let side_writes = (0..side_writes).filter_map(|index| {
                let value = sides.get(&(eqn.out, index)).copied()?;
                Some((first_side + index, of_value(value)))
            });
            let write = match binding.write() {
                Sink::Out => Some((Some(eqn.out), storage.storage(eqn.out).buffer_storage())),
                Sink::Scratch(id) => of_scratch(id),
            }
            .map(|bound| (write_pos, bound));
            for (position, (value, held)) in reads.chain(side_writes).chain(write) {
                let param = body.local_ty(params[position]);
                if !slice_elem(param).is_some_and(|elem| param_reads_storage(elem, held)) {
                    return Err(refusal_at(
                        GraphTables::from(g),
                        eqn,
                        target,
                        Capability::ParamElement {
                            value,
                            storage: held,
                            param: param.clone(),
                        },
                    ));
                }
            }
        }
    }
    Ok(())
}

/// Whether a kernel slice of `elem` reads a buffer of `storage` as the bytes it holds. A buffer of `i32`
/// elements is a buffer of 32-bit words (I32 values and every packed lane), which a body may read as signed
/// or unsigned; a dense I8 buffer is a packed-weight carrier, uploaded as `u32` words.
fn param_reads_storage(elem: &Ty, storage: poot_target::BufferStorage) -> bool {
    use poot_target::ElementKind;
    match storage.element() {
        ElementKind::F32 => *elem == Ty::F32,
        ElementKind::Bf16 => *elem == Ty::BF16,
        ElementKind::F16 => *elem == Ty::F16,
        ElementKind::I32 => matches!(elem, Ty::I32 | Ty::U32),
        ElementKind::RawBytes => *elem == Ty::U32,
    }
}

fn storage_of_kinds(
    g: &Graph,
    target: &Target,
    views: &Views,
    weights: &HashMap<ValueId, StorageKind>,
) -> Result<GraphStorage, PlanError> {
    let values = g
        .values()
        .ids()
        .map(|id| {
            let kind = match weights.get(&id) {
                Some(&kind) => kind,
                None => value_storage_kind(g, views, id, device_dtype(g, id, target.id())?, target),
            };
            Ok(ValueStorage::new(kind))
        })
        .collect::<Result<_, PlanError>>()?;
    Ok(GraphStorage::new(values))
}

/// The storage a `DenseContraction` weight of `dtype` is read in by the generated `[N, K]` bodies (Card 645,
/// Card 1007): F32 as stored, F16 packed two elements per `u32` word on every backend. The planner names this
/// storage in each request, and the value's planned storage is this same answer
/// ([`dense_contraction_weight_storages`]), so a body and its weight buffer cannot disagree. `None` for BF16,
/// whose imported packed-lane kernels take the BF16 const storage rule ([`value_storage_kind`]).
pub(crate) fn dense_contraction_weight_storage(dtype: DType) -> Option<StorageKind> {
    match dtype {
        DType::F32 => Some(StorageKind::Dense(DeviceDType::F32)),
        DType::F16 => Some(StorageKind::F16Packed),
        _ => None,
    }
}

/// Every `(value, operand_position, storage_kind)` an equation reads as a dense weight or embedding table whose
/// planned storage differs from its dtype's dense default (a packed F16 weight, Card 1007).
fn packed_weight_reads(eqn: &Eqn) -> Vec<(ValueId, usize, StorageKind)> {
    let candidates: Vec<(DType, usize)> = match &eqn.op {
        OpKind::DenseRowGather { source } => vec![(*source, 0)],
        OpKind::ContractionEpilogue {
            head: poot_graph_ir::ContractionHead::Dense { weight, .. },
            prologue,
            ..
        } => {
            let weight_pos = poot_graph_ir::ContractionHead::prologue_operands(prologue.as_deref());
            vec![(*weight, weight_pos)]
        }
        OpKind::SiblingContraction {
            kind: poot_graph_ir::SiblingKind::Dense { weight },
            prologue,
            output,
            ..
        } => {
            let weight_start =
                poot_graph_ir::ContractionHead::prologue_operands(prologue.as_deref());
            (0..output.siblings())
                .map(|s| (*weight, weight_start + s))
                .collect()
        }
        op => match op.dense_weight() {
            Some(dtype) => vec![(dtype, 1)],
            None => Vec::new(),
        },
    };
    candidates
        .into_iter()
        .filter_map(|(dtype, position)| {
            let Some(Atom::Value(value)) = eqn.inputs.get(position) else {
                return None;
            };
            dense_contraction_weight_storage(dtype)
                .filter(|&kind| DeviceDType::of(dtype).map(StorageKind::Dense) != Some(kind))
                .map(|kind| (*value, position, kind))
        })
        .collect()
}

/// Every dense-contraction weight and row-gather table whose planned storage differs from its dtype's dense
/// default (a packed F16 weight, Card 1007), with that storage. A buffer has one storage, so such a weight must be
/// a non-escaping const that dense contractions and row gathers are the only readers of, at their weight or table
/// operand, all in that same storage: anything else is [`PlanError::UnrepresentableValue`] with
/// [`StorageGap::F16PackedLanes`], naming the value. The fold (`fold_dense_contractions`) only
/// produces F16 readers that satisfy this, so a refusal here is a graph some other path built.
fn dense_contraction_weight_storages(
    g: &Graph,
    target: TargetId,
) -> Result<HashMap<ValueId, StorageKind>, PlanError> {
    let weights: HashMap<ValueId, StorageKind> = g
        .eqns()
        .iter()
        .flat_map(packed_weight_reads)
        .map(|(value, _, kind)| (value, kind))
        .collect();
    for (&value, &kind) in &weights {
        let sole_reader = g.eqns().iter().all(|eqn| {
            let reads = packed_weight_reads(eqn);
            eqn.inputs.iter().enumerate().all(|(position, operand)| {
                !matches!(operand, Atom::Value(read) if *read == value)
                    || reads.contains(&(value, position, kind))
            })
        });
        if g.meta(value).storage != Storage::Const
            || g.liveness_roots().any(|root| root == value)
            || !sole_reader
        {
            return Err(PlanError::UnrepresentableValue {
                value,
                dtype: g.aval(value).dtype,
                target,
                gap: StorageGap::F16PackedLanes,
            });
        }
    }
    Ok(weights)
}

/// Every E4M3FN table a `DenseRowGather` reads, with the packed lane that gather's body decodes
/// ([`StorageKind::E4m3Packed`], POOT-1060). A buffer has one storage, so such a table must be a non-escaping
/// const whose every reader is a `DenseRowGather` at its table operand: anything else is
/// [`PlanError::UnrepresentableValue`] with [`StorageGap::E4m3PackedLanes`], naming the table. An E4M3FN value
/// no row gather reads keeps its dense record, which has no element lane ([`check_device_lanes`]).
fn e4m3_row_gather_table_storages(
    g: &Graph,
    target: TargetId,
) -> Result<HashMap<ValueId, StorageKind>, PlanError> {
    let gathers = |eqn: &Eqn| match (&eqn.op, eqn.inputs.first()) {
        (
            OpKind::DenseRowGather {
                source: DType::E4M3FN,
            },
            Some(Atom::Value(table)),
        ) => Some(*table),
        _ => None,
    };
    let tables: HashSet<ValueId> = g.eqns().iter().filter_map(gathers).collect();
    for &table in &tables {
        let sole_reader = g.eqns().iter().all(|eqn| {
            eqn.inputs.iter().enumerate().all(|(position, operand)| {
                !matches!(operand, Atom::Value(read) if *read == table)
                    || (position == 0 && gathers(eqn) == Some(table))
            })
        });
        if g.meta(table).storage != Storage::Const
            || g.liveness_roots().any(|root| root == table)
            || !sole_reader
        {
            return Err(PlanError::UnrepresentableValue {
                value: table,
                dtype: DType::E4M3FN,
                target,
                gap: StorageGap::E4m3PackedLanes,
            });
        }
    }
    Ok(tables
        .into_iter()
        .map(|table| (table, StorageKind::E4m3Packed))
        .collect())
}

/// A kernel param's slice element type (`Slice<T>` or `&[mut] Slice<T>`).
fn slice_elem(ty: &Ty) -> Option<&Ty> {
    let inner = match ty {
        Ty::Ref { pointee, .. } => pointee.as_ref(),
        other => other,
    };
    match inner {
        Ty::Slice(elem) => Some(elem.as_ref()),
        _ => None,
    }
}

/// One value's storage kind. A value keeps its declared dtype, densely stored, except a BF16 const: it is never
/// widened (Card 1011), it is BF16 on every backend, and [`bf16_const_lane`] decides whether the buffer is packed
/// two-per-`u32` word or native two-byte bf16, the one answer the planners read too.
fn value_storage_kind(
    g: &Graph,
    views: &Views,
    id: ValueId,
    declared: DeviceDType,
    target: &Target,
) -> StorageKind {
    if !g.meta(id).storage.holds_weight_bytes() || declared != DeviceDType::Bf16 {
        return StorageKind::Dense(declared);
    }
    match bf16_const_lane(g, views, id, target) {
        Bf16ConstLane::Packed => StorageKind::Bf16Packed,
        Bf16ConstLane::Native => StorageKind::Dense(DeviceDType::Bf16),
    }
}

#[cfg(test)]
mod value_storage_tests {
    use crate::Target;

    use poot_graph_ir::{Builder, Graph, OpKind, Storage, TensorType};
    use poot_target::{AmdArch, Backend, DeviceCaps};
    use poot_tensor::DType;

    use super::{GraphStorage, Plan};
    use crate::planner::test_only::plan_eqn;
    use poot_target::ElementKind;

    /// Test-only helper: plans each equation and derives storage via [`super::value_storage_of_plans`]
    /// (the live `compile` path).
    fn fixture_value_storage(g: &Graph, backend: Backend, caps: &DeviceCaps) -> GraphStorage {
        fixture_value_storage_result(g, backend, caps)
            .expect("fixture graph has no I32 reader lane conflict")
    }

    /// [`fixture_value_storage`], keeping the refusal a graph with an unrepresentable value gets.
    fn fixture_value_storage_result(
        g: &Graph,
        backend: Backend,
        caps: &DeviceCaps,
    ) -> Result<GraphStorage, crate::PlanError> {
        let plans: Vec<Option<Plan>> = g
            .eqns()
            .iter()
            .map(|eqn| {
                plan_eqn(
                    g,
                    eqn,
                    backend,
                    caps,
                    &crate::test_support::roomy_body_limits(),
                )
                .ok()
            })
            .collect();
        super::value_storage_of_plans(
            g,
            &Target::Gpu {
                backend,
                caps: poot_test_util::device_caps::default_caps_for(backend),
            },
            plans.iter().map(Option::as_ref),
        )
    }

    /// `a x w^T -> f32` over two consts of the given dtypes, `m x 32` against a checkpoint-order `[32, 32]` weight;
    /// mirrors `dtype_widen::tests::checkpoint_matmul`.
    fn checkpoint_matmul(m: usize, a_dtype: DType, w_dtype: DType) -> Graph {
        let b = Builder::for_tests();
        let a = b
            .constant("a", TensorType::new(vec![m, 32], a_dtype))
            .unwrap();
        let w = b
            .constant("w", TensorType::new(vec![32, 32], w_dtype))
            .unwrap();
        let wt = b.transpose(w, vec![1, 0]).unwrap();
        let mm = b.matmul(a, wt).unwrap();
        b.finish(mm).unwrap()
    }

    /// Card 526, Card 1011: the compiled program's per-value storage dtype is the const's declared dtype for every
    /// const of every dense fixture graph, on every backend and AMD arch family: a BF16 const is planned BF16
    /// (packed or native), never F32. This is the general record every binder reads.
    ///
    /// Mutation: have `value_storage_kind` return `StorageKind::Dense(DType::F32)` for a BF16 const; the BF16
    /// rows go red naming the const.
    #[test]
    fn program_storage_dtype_is_the_declared_dtype() {
        let backends = [
            Backend::SpirvVulkan,
            Backend::Nvptx,
            Backend::AmdGcn(AmdArch::gfx1151()),
            Backend::AmdGcn(AmdArch::new("gfx90a", 64)),
            Backend::AmdGcn(AmdArch::new("gfx1030", 32)),
            Backend::AmdGcn(AmdArch::new("gfx1200", 32)),
        ];
        // (label, graph, whether every target must plan it)
        let graphs = [
            (
                "mixed bf16 prefill",
                checkpoint_matmul(32, DType::BF16, DType::BF16),
                false,
            ),
            (
                "mixed bf16 decode",
                checkpoint_matmul(1, DType::BF16, DType::BF16),
                false,
            ),
            (
                "bf16 checkpoint prefill",
                checkpoint_matmul(32, DType::F32, DType::BF16),
                true,
            ),
            (
                "bf16 checkpoint decode",
                checkpoint_matmul(1, DType::F32, DType::BF16),
                true,
            ),
        ];
        for backend in backends {
            for (label, g, must_plan) in &graphs {
                let target = crate::Target::Gpu {
                    backend,
                    caps: poot_test_util::device_caps::default_caps_for(backend),
                };
                let options = crate::CompileOptions::new(crate::CompileLimits::STANDARD)
                    .with_matmul_precision(poot_graph_ir::MatmulPrecision::Exact);
                let program = match crate::compile(g, &target, &options) {
                    Ok(program) => program,
                    Err(crate::CompileError::Plan(error))
                        if !must_plan && matches!(*error, crate::PlanError::Refused(_)) =>
                    {
                        continue;
                    }
                    Err(error) => panic!("{label} on {backend:?}: {error}"),
                };
                let prepared = program.graph();
                let storage = program.storage();
                for id in prepared
                    .values()
                    .ids()
                    .filter(|&id| prepared.meta(id).storage == Storage::Const)
                {
                    let want = g.aval(id).dtype;
                    let got = storage.storage(id).dtype();
                    assert_eq!(
                        got, want,
                        "{label} on {backend:?} {id}: the program's storage says {got:?}, the const is declared {want:?}"
                    );
                }
            }
        }
    }

    /// One graph holding three I32 consumer shapes: a computed `Gather` index
    /// (`Binary(GeU)`), a `Slot::WriteMap` index feeding `ScatterUpdate`'s `slots` operand, and a
    /// `Slot::Token` feeding a plain embedding `Gather` (the shape `poot-wgpu-device`'s
    /// `qwen2_decode_gpu_resident_matches_cpu` exercises). Returns `(graph, gather_index_value_id,
    /// slotmap_value_id, token_value_id)`.
    fn gather_index_slotmap_and_token_graph() -> (
        Graph,
        poot_graph_ir::ValueId,
        poot_graph_ir::ValueId,
        poot_graph_ir::ValueId,
    ) {
        use poot_graph_ir::ElementwiseBinOp;
        use poot_graph_ir::Slot;
        let b = Builder::for_tests();

        let (rows, cols) = (8usize, 3usize);
        let idx_a = b
            .constant("idx_a", TensorType::new(vec![2], DType::I32))
            .unwrap();
        let idx_b = b
            .constant("idx_b", TensorType::new(vec![2], DType::I32))
            .unwrap();
        let idx = b.binary(ElementwiseBinOp::GeU, idx_a, idx_b).unwrap();
        let gather_table = b
            .constant(
                "gather_table",
                TensorType::new(vec![rows, cols], DType::F32),
            )
            .unwrap();
        let _gathered = b.gather(gather_table, 0, idx).unwrap();

        const POOL: usize = 4;
        const REST: usize = 2;
        const NSRC: usize = 2;
        let base = b
            .constant("base", TensorType::new(vec![POOL, REST], DType::F32))
            .unwrap();
        let src = b
            .constant("src", TensorType::new(vec![NSRC, REST], DType::F32))
            .unwrap();
        let slot_map = b.write_map("write", NSRC, POOL).unwrap();
        let _scatter = b.scatter_update(base, src, slot_map).unwrap();

        const VOCAB: usize = 8;
        const HIDDEN: usize = 4;
        let embed = b
            .constant("embed", TensorType::new(vec![VOCAB, HIDDEN], DType::F32))
            .unwrap();
        let token = b
            .slot(Slot::Token, TensorType::new(vec![1], DType::I32))
            .unwrap();
        let out = b.gather_scalar(embed, 0, token).unwrap();

        let gather_index_id = idx.id();
        let slot_id = slot_map.id();
        let token_id = token.id();
        (b.finish(out).unwrap(), gather_index_id, slot_id, token_id)
    }

    /// POOT-725: every declared-I32 value is stored as dense I32 words, whatever reads it: a computed `Gather`
    /// index, a `Slot::WriteMap` feeding `ScatterUpdate`'s `slots`, and a `Slot::Token` feeding an embedding
    /// `Gather`, in the same graph, on every backend. There is no F32 mirror to choose.
    ///
    /// Mutation: make `value_storage_kind` return `StorageKind::Dense(DType::F32)` for every I32 value; each
    /// row goes red naming the value.
    #[test]
    fn fixture_value_storage_keeps_every_i32_value_dense_i32() {
        let (g, gather_index_id, slot_id, token_id) = gather_index_slotmap_and_token_graph();
        for backend in [
            Backend::SpirvVulkan,
            Backend::Nvptx,
            Backend::AmdGcn(AmdArch::gfx1151()),
        ] {
            let caps = poot_test_util::device_caps::default_caps_for(backend);
            let storage = fixture_value_storage(&g, backend, &caps);
            for (what, id) in [
                ("a computed Gather index", gather_index_id),
                ("a WriteMap feeding ScatterUpdate's slots", slot_id),
                ("a Token feeding an embedding Gather", token_id),
            ] {
                assert_eq!(
                    storage.storage(id).buffer_storage(),
                    poot_target::BufferStorage::i32(),
                    "{backend:?}: {what} ({id}) must be dense I32 words"
                );
            }
        }
    }

    /// The refusal of a param bound to a buffer of another element type: the refused equation, the buffer it
    /// names, and the element type the buffer holds.
    fn param_refusal(
        result: Result<GraphStorage, crate::PlanError>,
    ) -> (
        poot_graph_ir::ValueId,
        Option<poot_graph_ir::ValueId>,
        ElementKind,
    ) {
        let error = match result {
            Err(error) => error,
            Ok(_) => panic!("a param of another element type was planned"),
        };
        match error {
            crate::PlanError::Refused(refusal) => match refusal.missing {
                crate::Capability::ParamElement { value, storage, .. } => {
                    (refusal.eqn, value, storage.element())
                }
                other => panic!("expected ParamElement, got {other:?}"),
            },
            other => panic!("expected a typed refusal, got {other}"),
        }
    }

    /// POOT-725 SC-004 (the consistency check, POOT-643's class): a plan that binds an I32 value to a
    /// `Slice<f32>` param is a typed [`crate::Capability::ParamElement`] refusal naming the buffer and the
    /// reading equation, through the production storage entry `value_storage_of_plans` that `compile` calls.
    ///
    /// The plan is hand-built from the planner's own body for the F32 twin of the equation: `y = x + 1` over an
    /// F32 `x` plans a `Slice<f32>` body, which is then offered as the plan of `y = x + 1` over an I32 `x`.
    /// The honest I32 plan of the same equation (the planner's own) is accepted.
    ///
    /// Mutation: delete the `check_param_elements` call in `value_storage_of_plans`; the F32 body is accepted
    /// and this row goes red.
    #[test]
    fn an_i32_value_read_through_a_slice_f32_param_is_a_typed_plan_error() {
        use poot_graph_ir::ElementwiseBinOp;
        use poot_graph_ir::Scalar;

        let build = |dtype: DType| {
            let b = Builder::for_tests();
            let x = b.constant("x", TensorType::new(vec![4], dtype)).unwrap();
            let scalar = match dtype {
                DType::I32 => Scalar::I32(1),
                _ => Scalar::F32(1.0),
            };
            let y = b.binary_scalar(ElementwiseBinOp::Add, x, scalar).unwrap();
            (b.finish(y).unwrap(), x.id(), y.id())
        };
        let (f32_graph, ..) = build(DType::F32);
        let (i32_graph, x, y) = build(DType::I32);
        let backend = Backend::SpirvVulkan;
        let caps = poot_test_util::device_caps::default_caps_for(backend);
        let limits = crate::test_support::roomy_body_limits();
        let plan_of = |g: &Graph| plan_eqn(g, &g.eqns()[0], backend, &caps, &limits).unwrap();

        let honest = plan_of(&i32_graph);
        super::value_storage_of_plans(
            &i32_graph,
            &Target::Gpu { backend, caps },
            [Some(&honest)].into_iter(),
        )
        .expect("the planner's own I32 body reads Slice<i32>");

        let forged = plan_of(&f32_graph);
        let refused = super::value_storage_of_plans(
            &i32_graph,
            &Target::Gpu { backend, caps },
            [Some(&forged)].into_iter(),
        );
        assert_eq!(param_refusal(refused), (y, Some(x), ElementKind::I32));
    }

    /// POOT-1249: the check covers the write too. The planner's body for `y = x + 1` over an F32 `x`, offered
    /// as the plan of the same equation over BF16, reads and writes two-byte buffers as `f32`. With the read
    /// params honest (an F32 `x`) and only the output two-byte (`y = cast(x, bf16)`), the write alone is
    /// refused.
    ///
    /// Mutation: leave `write` out of the chain `check_param_elements` iterates; the `f32` store into a bf16
    /// buffer is accepted and this row goes red.
    #[test]
    fn an_f32_write_into_a_two_byte_buffer_is_refused() {
        use poot_graph_ir::ElementwiseBinOp;
        use poot_graph_ir::Scalar;

        let b = Builder::for_tests();
        let x = b.constant("x", TensorType::f32(vec![4])).unwrap();
        let y = b
            .binary_scalar(ElementwiseBinOp::Add, x, Scalar::F32(1.0))
            .unwrap();
        let (f32_graph, y) = (b.finish(y).unwrap(), y.id());
        let b = Builder::for_tests();
        let x = b.constant("x", TensorType::f32(vec![4])).unwrap();
        let narrow = b.cast(x, DType::BF16).unwrap();
        let narrow_graph = b.finish(narrow).unwrap();
        let backend = Backend::Nvptx;
        let caps = poot_test_util::device_caps::default_caps_for(backend);
        let forged = plan_eqn(
            &f32_graph,
            &f32_graph.eqns()[0],
            backend,
            &caps,
            &crate::test_support::roomy_body_limits(),
        )
        .unwrap();
        let refused = super::value_storage_of_plans(
            &narrow_graph,
            &Target::Gpu { backend, caps },
            [Some(&forged)].into_iter(),
        );
        assert_eq!(param_refusal(refused), (y, Some(y), ElementKind::Bf16));
    }

    /// POOT-1115 SC-002: the storage checks read a dispatch's params through its binding, not by position.
    /// The planner's own plan for `gather(table: f32, index: i32)` is rebuilt with its two reads swapped:
    /// the kernel's first param, a `Slice<f32>`, now reads the I32 index. The honest binding is accepted.
    ///
    /// Mutation: in `check_param_elements`, pair read param `p` with operand `p` instead of the operand
    /// `binding.reads()[p]` names; the swapped plan is accepted and this row goes red.
    #[test]
    fn storage_checks_read_params_through_the_binding() {
        use crate::Binding;

        let b = Builder::for_tests();
        let table = b
            .constant("table", TensorType::new(vec![8, 3], DType::F32))
            .unwrap();
        let index = b
            .constant("index", TensorType::new(vec![2], DType::I32))
            .unwrap();
        let gathered = b.gather(table, 0, index).unwrap();
        let (g, index, gathered) = (b.finish(gathered).unwrap(), index.id(), gathered.id());
        let backend = Backend::SpirvVulkan;
        let caps = poot_test_util::device_caps::default_caps_for(backend);
        let limits = crate::test_support::roomy_body_limits();
        let gather = g
            .eqns()
            .iter()
            .find(|eqn| matches!(eqn.op, OpKind::Gather { .. }))
            .expect("the gather");
        let honest = plan_eqn(&g, gather, backend, &caps, &limits).unwrap();
        super::value_storage_of_plans(
            &g,
            &Target::Gpu {
                backend,
                caps: poot_test_util::device_caps::default_caps_for(backend),
            },
            [Some(&honest)].into_iter(),
        )
        .expect("the planner's own binding reads the index through a Slice<i32>");

        let Plan::Dispatches(plan) = plan_eqn(&g, gather, backend, &caps, &limits).unwrap() else {
            panic!("a gather dispatches");
        };
        let swapped: Vec<_> = plan
            .into_dispatches()
            .into_iter()
            .map(|dispatch| {
                let mut reads = dispatch.binding().reads().to_vec();
                reads.swap(0, 1);
                let binding = Binding::new(reads, dispatch.binding().write());
                dispatch.with_binding(binding)
            })
            .collect();
        let swapped = Plan::Dispatches(crate::DispatchPlan::new(swapped, Vec::new()).unwrap());
        let refused = super::value_storage_of_plans(
            &g,
            &Target::Gpu {
                backend,
                caps: poot_test_util::device_caps::default_caps_for(backend),
            },
            [Some(&swapped)].into_iter(),
        );
        assert_eq!(
            param_refusal(refused),
            (gathered, Some(index), ElementKind::I32)
        );
    }

    /// Card 1011: a reader whose body has no packed lane for a BF16 const is refused by `compile` with the
    /// typed `ParamElement` refusal naming the equation, on every backend where the const is packed. A plain
    /// `Gather` of a BF16 table (the shape `fold_dense_bf16_row_gathers` does not match: no widening cast
    /// follows) binds the packed buffer to a BF16-element param.
    ///
    /// Mutation: delete the `check_param_elements` call in `value_storage_of_plans`; `compile` accepts the
    /// graph and this row goes red.
    #[test]
    fn bf16_const_reads_refuse_a_reader_without_the_lane() {
        use poot_graph_ir::Slot;

        use crate::{Capability, CompileOptions, PlanError, Target};

        let b = Builder::for_tests();
        let table = b
            .constant("table", TensorType::new(vec![16, 8], DType::BF16))
            .unwrap();
        let token = b
            .slot(Slot::Token, TensorType::new(vec![4], DType::I32))
            .unwrap();
        let rows = b.gather(table, 0, token).unwrap();
        let neg = b.unary(poot_graph_ir::ElementwiseUnOp::Neg, rows).unwrap();
        let g = b.finish(neg).unwrap();
        let gather = g
            .eqns()
            .iter()
            .find(|eqn| matches!(eqn.op, OpKind::Gather { .. }))
            .expect("the gather")
            .out;
        // Only wgpu always packs: AMD and PTX keep a native BF16 lane for a const with a non-packed reader,
        // where a BF16-element body is the matching lane.
        let backend = Backend::SpirvVulkan;
        let target = Target::Gpu {
            backend,
            caps: poot_test_util::device_caps::default_caps_for(backend),
        };
        let error = crate::test_support::compile_single(
            &g,
            target,
            &CompileOptions::new(crate::CompileLimits::STANDARD),
        )
        .expect_err("a gather over a packed BF16 table has no lane to read");
        let crate::staged::StagedCompileError::Compile(crate::CompileError::Plan(plan)) = error
        else {
            panic!("expected a planner refusal, got {error}");
        };
        match *plan {
            PlanError::Refused(refusal) => {
                assert_eq!(refusal.eqn, gather, "the refusal names the gather equation");
                assert!(
                    matches!(
                        refusal.missing,
                        Capability::ParamElement { storage, .. }
                            if storage == poot_target::BufferStorage::bf16_packed()
                    ),
                    "{:?}",
                    refusal.missing
                );
            }
            other => panic!("expected a Refused ParamElement, got {other}"),
        }
    }

    /// Card 564: on AmdGcn and Nvptx a BF16 const whose only readers read packed lanes - a checkpoint-
    /// orientation projection weight `compile` folds into a `DenseContraction`, and the embed table it
    /// folds into a `DenseRowGather` - is planned `Bf16Packed`, the lane those bodies read; native
    /// storage there bound a two-byte buffer to a kernel argument declared as `u32` words.
    ///
    /// Mutation: drop the `bf16_const_feeds_only_packed_readers` arm from `value_storage_kind`'s
    /// `AmdGcn` case (or set the `Nvptx` case back to `false`); both consts plan native
    /// `Dense(BF16)` on that backend and this row goes red.
    #[test]
    fn bf16_consts_read_only_by_packed_readers_plan_packed() {
        use poot_graph_ir::Slot;

        use crate::{CompileOptions, Target};

        let b = Builder::for_tests();
        let embed = b
            .constant("embed", TensorType::new(vec![16, 32], DType::BF16))
            .unwrap();
        let token = b
            .slot(Slot::Token, TensorType::new(vec![1, 4], DType::I32))
            .unwrap();
        let rows = b
            .cast(b.gather(embed, 0, token).unwrap(), DType::F32)
            .unwrap();
        let w = b
            .constant("w", TensorType::new(vec![8, 32], DType::BF16))
            .unwrap();
        let out = b.matmul(rows, b.transpose(w, vec![1, 0]).unwrap()).unwrap();
        let g = b.finish(out).unwrap();
        for backend in [Backend::AmdGcn(AmdArch::gfx1151()), Backend::Nvptx] {
            let target = Target::Gpu {
                backend,
                caps: poot_test_util::device_caps::default_caps_for(backend),
            };
            let staged = crate::test_support::compile_single(
                &g,
                target,
                &CompileOptions::new(crate::CompileLimits::STANDARD)
                    .with_matmul_precision(poot_graph_ir::MatmulPrecision::Exact),
            )
            .unwrap();
            let (_, _, program) = staged.stages().next().unwrap();
            let pg = program.graph();
            let readers: Vec<&str> = program
                .planned()
                .map(|(eqn, _)| eqn.op.kind_name())
                .filter(|kind| kind.starts_with("dense_"))
                .collect();
            assert_eq!(readers, ["dense_row_gather", "dense_contraction"]);
            for name in ["embed", "w"] {
                let id = pg
                    .consts()
                    .iter()
                    .copied()
                    .find(|&id| pg.meta(id).name().as_deref() == Some(name))
                    .unwrap();
                assert_eq!(
                    program.storage().storage(id).buffer_storage(),
                    poot_target::BufferStorage::bf16_packed(),
                    "{name}: a BF16 const read only by a packed reader on {backend:?}"
                );
            }
        }
    }

    /// A `Qwen4Exp` PLE shard: an E4M3FN `[rows, width]` const gathered by an I32 index and widened,
    /// which `fold_dense_bf16_row_gathers` makes one `DenseRowGather`.
    fn e4m3_shard_graph(
        rows: usize,
        width: usize,
        second_reader: bool,
    ) -> (Graph, poot_graph_ir::ValueId) {
        use poot_graph_ir::{ElementwiseBinOp, RedOp, Slot};

        let b = Builder::for_tests();
        let table = b
            .constant("shard", TensorType::new(vec![rows, width], DType::E4M3FN))
            .unwrap();
        let token = b
            .slot(Slot::Token, TensorType::new(vec![3], DType::I32))
            .unwrap();
        let gathered = b
            .cast(b.gather(table, 0, token).unwrap(), DType::F32)
            .unwrap();
        let out = if second_reader {
            // The table is also widened whole and summed: a reader that is not a row gather, so the
            // table cannot be the packed lane.
            let widened = b.cast(table, DType::F32).unwrap();
            let sum = |v| {
                b.reduce(
                    RedOp::Sum,
                    b.reduce(RedOp::Sum, v, 1, false).unwrap(),
                    0,
                    false,
                )
                .unwrap()
            };
            b.binary(ElementwiseBinOp::Add, sum(gathered), sum(widened))
                .unwrap()
        } else {
            gathered
        };
        (
            crate::passes::dtype_widen::fold_dense_bf16_row_gathers(&b.finish(out).unwrap())
                .unwrap(),
            table.id(),
        )
    }

    /// POOT-1060: an E4M3FN table only `DenseRowGather` reads is planned `e4m3_packed()` on every backend,
    /// at `rows * ceil(width / 4)` words.
    ///
    /// Mutation: drop the `e4m3_row_gather_table_storages` extension in `value_storage_of_plans`; the table
    /// plans as dense E4M3FN raw bytes on every backend and this row goes red.
    #[test]
    fn an_e4m3_table_read_only_by_row_gathers_plans_packed() {
        let (g, table) = e4m3_shard_graph(9, 6, false);
        for backend in [
            Backend::SpirvVulkan,
            Backend::Nvptx,
            Backend::AmdGcn(AmdArch::gfx1151()),
        ] {
            let caps = poot_test_util::device_caps::default_caps_for(backend);
            let storage = fixture_value_storage(&g, backend, &caps);
            let planned = storage.storage(table).buffer_storage();
            assert_eq!(
                planned,
                poot_target::BufferStorage::e4m3_packed(),
                "{backend:?}"
            );
            assert_eq!(planned.device_elems(&[9, 6]), Some(18), "{backend:?}");
        }
    }

    /// POOT-1060: a buffer has one storage, so an E4M3FN table a second, non-row-gather equation reads is a
    /// typed refusal naming the table, not a packed buffer another kernel would read as raw bytes.
    ///
    /// Mutation: skip the `sole_reader` test in `e4m3_row_gather_table_storages`; the shared table plans
    /// packed and this row goes red.
    #[test]
    fn an_e4m3_table_with_a_second_reader_is_a_typed_refusal() {
        let (g, table) = e4m3_shard_graph(9, 6, true);
        for backend in [
            Backend::SpirvVulkan,
            Backend::Nvptx,
            Backend::AmdGcn(AmdArch::gfx1151()),
        ] {
            let caps = poot_test_util::device_caps::default_caps_for(backend);
            match fixture_value_storage_result(&g, backend, &caps) {
                Err(crate::PlanError::UnrepresentableValue {
                    value,
                    dtype: DType::E4M3FN,
                    gap: crate::StorageGap::E4m3PackedLanes,
                    ..
                }) => assert_eq!(value, table, "{backend:?}"),
                Err(other) => panic!("{backend:?}: expected the packed-E4M3 refusal, got {other}"),
                Ok(_) => panic!("{backend:?}: a shared E4M3 table was planned"),
            }
        }
    }
}

/// POOT-1229: the planner-side check over the stored KV extent.
#[cfg(test)]
mod kv_stride_tests {
    use crate::refusal::Pins;
    use poot_graph_ir::ops::{
        AttentionKeys, MaskedAttention, attention_live, causal_mask_from_pos,
    };
    use poot_graph_ir::{
        Builder, ElementwiseBinOp, Graph, IndexRange, Outputs, RedOp, Scalar, Slot, StateRole,
        TensorType,
    };
    use poot_target::{AmdArch, Backend, DeviceCaps};
    use poot_tensor::DType;

    use crate::compile::{CompileError, CompileOptions, Target};
    use crate::planner::plan_graph;
    use crate::{CompileLimits, PlanError, compile};

    const HEADS: usize = 2;

    /// gfx1151 with the Strix Halo channel data, and a target without any.
    fn with_channels() -> Target {
        let arch = AmdArch::gfx1151();
        Target::Gpu {
            backend: Backend::AmdGcn(arch),
            caps: DeviceCaps {
                dram_channels: poot_target::dram_channels::DramChannels::of_device_name("gfx1151"),
                // gfx1151 runs wave32 (a live agent query says so; the preset leaves it unknown), which the
                // clustered attention's butterfly needs.
                subgroup: poot_target::Queried::Known(poot_target::SubgroupSupport::Present {
                    min_size: 32,
                    max_size: 32,
                }),
                ..DeviceCaps::rocm_default()
            },
        }
    }

    fn without_channels() -> Target {
        Target::Gpu {
            backend: Backend::Nvptx,
            caps: DeviceCaps::ptx_default(),
        }
    }

    /// How the K cache of the decode graph below is read.
    #[derive(Clone, Copy)]
    enum Reader {
        /// By an attention over dense keys: the legalizer can pad it.
        Attention,
        /// By a reduce over its positions: only the logical extent is meaningful.
        Reduce,
    }

    /// One decode step over a `[1, HEADS, cap, d]` K and V cache pair: the cache write at `Slot::Pos`, then `reader`.
    fn decode(cap: usize, d: usize, reader: Reader) -> Graph {
        let b = Builder::for_tests();
        let q = b
            .constant("q", TensorType::f32(vec![1, HEADS, 1, d]))
            .unwrap();
        let new_k = b
            .constant("k", TensorType::f32(vec![1, HEADS, 1, d]))
            .unwrap();
        let new_v = b
            .constant("v", TensorType::f32(vec![1, HEADS, 1, d]))
            .unwrap();
        let pos = b
            .slot_ranged(
                Slot::Pos,
                TensorType::new(vec![1, 1], DType::I32),
                IndexRange::below(cap).expect("a non-empty range"),
            )
            .unwrap();
        let at = b.reshape(pos, vec![]).unwrap();
        let state = |name: &str| {
            b.state_input(
                name,
                TensorType::f32(vec![1, HEADS, cap, d]),
                StateRole::Positional { axis: 2 },
            )
            .unwrap()
        };
        let (k_in, v_in) = (state("kv.k"), state("kv.v"));
        let k = b.dynamic_update_slice_dyn(k_in, new_k, at, 2).unwrap();
        let v = b.dynamic_update_slice_dyn(v_in, new_v, at, 2).unwrap();
        let out = match reader {
            Reader::Attention => {
                let mask = causal_mask_from_pos(&b, pos, cap, None).unwrap();
                let len = b
                    .binary_scalar(
                        ElementwiseBinOp::Add,
                        b.reshape(pos, vec![1]).unwrap(),
                        Scalar::I32(1),
                    )
                    .unwrap();
                attention_live(
                    &b,
                    MaskedAttention {
                        q,
                        keys: AttentionKeys::Single(k),
                        v,
                        mask,
                        n_rep: 1,
                        scale: 0.125,
                        attn_logit_softcap: None,
                        sinks: None,
                    },
                    len,
                )
                .unwrap()
                .out
            }
            Reader::Reduce => {
                let total = |x| b.reduce(RedOp::Sum, x, 2, true).unwrap();
                b.binary(ElementwiseBinOp::Add, total(k), total(v)).unwrap()
            }
        };
        b.finish(Outputs::new(out).with_state(&[(k_in, k), (v_in, v)]))
            .unwrap()
    }

    /// The graph `compile` hands the legalizer: canonical, deduplicated, its iotas folded and its attention
    /// chain the fused op.
    fn fused(g: &Graph) -> Graph {
        let (canonical, _) = crate::passes::canonicalize_with_declines(g).unwrap();
        let folded = crate::passes::fold_iota(&crate::passes::cse(&canonical).unwrap()).unwrap();
        let fused = crate::passes::flash_attention(&folded).unwrap().0;
        assert!(
            fused
                .eqns()
                .iter()
                .any(|eqn| matches!(eqn.op, poot_graph_ir::OpKind::Attention(_))),
            "the decode chain fuses to an attention"
        );
        crate::passes::dce(&fused).unwrap()
    }

    fn stored(program: &crate::Program) -> Vec<usize> {
        program
            .graph()
            .state_pairs()
            .map(|pair| program.graph().aval(pair.input).shape[2])
            .collect()
    }

    fn options() -> CompileOptions {
        CompileOptions::new(CompileLimits::STANDARD)
    }

    /// SC-004: a plan whose stored stride camps on a target with channel data is refused by name when the
    /// graph reaches the planner unpadded; the same graph through `compile` is padded by the legalizer and
    /// plans; a target without channel data plans the exact capacity. Mutation: make
    /// `check_kv_head_strides` return `Ok(())` at its first line; the unpadded graph plans and this goes red.
    #[test]
    fn a_camping_cache_the_legalizer_did_not_pad_is_refused() {
        // 512 positions of a 128-wide head: a 2048 B stride, whole channel periods.
        let g = decode(512, 128, Reader::Attention);
        let limits = CompileLimits::STANDARD.body();
        let Err(refused) = plan_graph(&fused(&g), &with_channels(), &limits, Pins::default(), None)
        else {
            panic!("a camping cache the legalizer could pad was planned");
        };
        assert!(
            matches!(
                refused,
                CompileError::Plan(ref error)
                    if matches!(**error, PlanError::KvHeadStrideCamps { stride_bytes: 262_144, .. })
            ),
            "{refused:?}"
        );
        assert_eq!(
            stored(&compile(&g, &with_channels(), &options()).expect("the legalizer pads it")),
            [513, 513]
        );
        assert!(
            plan_graph(
                &fused(&g),
                &without_channels(),
                &limits,
                Pins::default(),
                None
            )
            .is_ok()
        );
        assert_eq!(
            stored(&compile(&g, &without_channels(), &options()).unwrap()),
            [512, 512]
        );
    }

    /// The typed exemptions plan as declared: a head row that is itself whole periods cannot be padded off, a
    /// cache read by anything but an attention keeps its logical extent, and a paged pool's row stride is the
    /// pool's. Mutation: have `kv_caches` classify a whole-period row as `KvExtent::Camps`; the whole-period row goes red.
    #[test]
    fn a_camping_cache_with_a_typed_exemption_plans_as_declared() {
        let limits = CompileLimits::STANDARD.body();
        // 512 f32 per head row is 2048 B: no whole-position pad escapes the period.
        let whole_period = decode(4, 512, Reader::Attention);
        assert!(
            plan_graph(
                &fused(&whole_period),
                &with_channels(),
                &limits,
                Pins::default(),
                None
            )
            .is_ok()
        );
        assert_eq!(
            stored(&compile(&whole_period, &with_channels(), &options()).unwrap()),
            [4, 4]
        );
        // Read by a reduce: the legalizer cannot add a position the reader would sum.
        let logical = decode(512, 128, Reader::Reduce);
        assert_eq!(
            stored(&compile(&logical, &with_channels(), &options()).unwrap()),
            [512, 512]
        );
        // A pool: `[slots, kv_heads, head_dim]` rows of 8 x 128 f32 are 4096 B.
        let b = Builder::for_tests();
        let pool = b
            .state_input(
                "pool",
                TensorType::f32(vec![64, 8, 128]),
                StateRole::Positional { axis: 0 },
            )
            .unwrap();
        let row = b.constant("row", TensorType::f32(vec![1, 8, 128])).unwrap();
        let at = b.slot(Slot::Pos, TensorType::scalar(DType::I32)).unwrap();
        let next = b.dynamic_update_slice_dyn(pool, row, at, 0).unwrap();
        let g = b
            .finish(Outputs::new(next).with_state(&[(pool, next)]))
            .unwrap();
        assert!(plan_graph(&g, &with_channels(), &limits, Pins::default(), None).is_ok());
    }
}
