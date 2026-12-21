//! Placement rows (POOT-1103): one driver over several devices, on fake devices that execute.
//!
//! The fake device keeps real bytes in real buffers and runs every dispatch through the kernel-IR
//! reference interpreter, so a token comes out of arithmetic: the pipeline's and the tensor placement's
//! tokens equal the single-device driver's only when every boundary value and every collective carried
//! the right numbers. The model is a small stack of gated MLP blocks whose weights carry the roles the
//! Megatron rule cuts, with values on a grid that makes every sum exact, so the split sums equal the
//! whole ones bit for bit.
//!
//! The interpreter needs each dispatch's kernel body, which the executor does not hand a device. The
//! driver's own seam supplies it: [`DriverOptions::charge`] sees every program the driver compiles
//! before it is added, and a test's charge function records its bodies by kernel key.

use std::cell::RefCell;
use std::collections::{BTreeSet, HashMap};
use std::num::{NonZeroU64, NonZeroUsize};
use std::rc::Rc;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use poot_blocks::sampling::SampleSpec;
use poot_codegen::CompiledKernel;
use poot_executor::{
    Collectives, Coordinator, CoordinatorDevice, DetailedTiming, Device, DeviceDispatch,
    DeviceGroup, DeviceTime, DispatchDeviceTime, DmaBuf, Engine, Executor, GroupSupport,
    MeasuredDeviceTime, NativeCounters, RegionLoader, ShareError, SharedMemory, SupportBound,
    TimingOptions,
};
use poot_graph_ir::SampleRule;
use poot_graph_ir::{ElementwiseBinOp, Graph};
use poot_graph_plan::Capability;
use poot_graph_plan::test_support::gpu_caps_mut;
use poot_graph_plan::{
    CompileOptions, NpuTarget, Refusal, ShardRule, Target, multi_device::AccountingError,
    multi_device::DomainKey, multi_device::topology::DeviceId, staged::StagedCompileError,
    staged::StagedProgram, staged::TargetSet,
};
use poot_kernel_ir::Body;
use poot_kernel_ir::test_support::dispatch::{BoundBytes, run_over_bytes};
use poot_models::components::attention::{AttentionParams, AttentionWeights, attention};
use poot_models::components::linear::{Weight, linear};
use poot_models::components::standard::{Step, decoder_program};
use poot_models::io::{ModelSchema, ProgramId, ProgramSpec, StateSpec};
use poot_models::model::{
    ConfigReason, FamilyKey, LogitRows, Model, ModelConfig, ModelError, ModelOutput, ShapeReason,
    StepSpec, TraceError,
};
use poot_models::registry::{ConfigSource, FamilyEntry, ModelParts, RawConfig, Registry};
use poot_models::test_support::dense::{Dense, Family};
use poot_models::test_support::weight_map::Projections;
use poot_npu::VpuRegionLoader;
use poot_quant::StoredBytes;
use poot_quant::weights::{DenseWeight, WeightEntry, WeightKey, WeightStore};
use poot_runtime_common::{AllocGuard, BufferRole, MemoryCounterSnapshot, MemoryCounters};
use poot_target::{
    AieCaps, AieTargetId, Backend, BufferStorage, DeviceCaps, MemoryDomain, MemoryTopology,
    NarrowingContract, PciAddress, Queried, ShareMechanism, StepWidths, VendorCompilerId, VpuCaps,
    VpuTargetId,
};
use poot_tensor::DType;
use poot_text::{ChatFormat, HermesToolCodec};
use poot_weights::{AttnRole, FfnRole, WeightId, WeightMap, WeightRole, WeightView};

use super::capacity::{
    AllocationOwner, Budget, CandidatePlan, CandidatePlanError, CapacityRefusal, DeviceBudget,
    Footprint, Ledger, Observation, Planner, fit, verify_prepared,
};
use super::device_tests::{mixtral_handle, options as device_options};
use super::error::{DriverError, InvalidOptions, Unsupported};
use super::open::{BackendChoice, WidthSplit, assemble_split, group_of, open_group};
use super::placement::{Placed, Placement};
use super::tests::tiny_text;
use super::{
    AdapterRef, Admission, AdmittedKvLayout, Conversation, DraftPolicy, Driver, DriverOptions,
    EncodeShapes, EntrySuffix, Feature, GenerateRequest, Generation, GenerationId, Incompatible,
    ModelHandle, PoolShape, PreparedSetLimits, Release, Retention, RowWork, SeqId, SeqRequest,
    Serving, ServingShapes, State, StepRow, Warm,
};
use crate::GenerationControl;
use crate::core::sampler::Sampler;

const MLP: FamilyKey = FamilyKey::new("mlp2");
const VOCAB: usize = 12;
const HIDDEN: usize = 4;
const INTER: usize = 4;
const LAYERS: usize = 2;
const EOS: u32 = 11;

fn nz(n: usize) -> NonZeroUsize {
    NonZeroUsize::new(n).unwrap()
}

fn gate(layer: usize) -> WeightId {
    WeightId::layer(layer, WeightRole::Ffn(FfnRole::Gate))
}

fn up(layer: usize) -> WeightId {
    WeightId::layer(layer, WeightRole::Ffn(FfnRole::Up))
}

fn down(layer: usize) -> WeightId {
    WeightId::layer(layer, WeightRole::Ffn(FfnRole::Down))
}

fn head() -> WeightId {
    WeightId::model(WeightRole::Head)
}

/// `LAYERS` gated MLP blocks over a seed row built from the token and its position, then a head.
#[derive(Debug)]
struct Mlp {
    config: ModelConfig,
    schema: ModelSchema,
    weights: WeightMap,
    recurrent: bool,
}

impl Model for Mlp {
    fn config(&self) -> &ModelConfig {
        &self.config
    }

    fn schema(&self) -> &ModelSchema {
        &self.schema
    }

    fn weights(&self) -> &WeightMap {
        &self.weights
    }

    fn trace_into(&self, spec: &StepSpec, b: poot_graph_ir::Builder) -> Result<Graph, TraceError> {
        let shape = spec.shape;
        if shape.capacity.get() > self.config.max_positions {
            return Err(TraceError::ShapeUnsupported {
                family: MLP,
                shape,
                reason: ShapeReason::CapacityAboveMax {
                    max: self.config.max_positions,
                },
            });
        }
        let weight = |id, shape: &[usize]| {
            Weight::new(&self.weights, id, shape).expect("the fixture maps every weight it reads")
        };
        let step = Step::new(&b, shape)?;
        let (n, rows) = (shape.tokens.get(), shape.rows.get());
        let first = if shape.logits == LogitRows::All {
            0
        } else {
            n - 1
        };
        let out = n - first;
        let flat = rows * out;
        let mut x = if self.recurrent {
            let state = step.recurrent_state(&b, "mlp.state", DType::F32, &[HIDDEN])?;
            let tokens = b.cast(
                b.guard_index_bounds(step.tokens(), VOCAB)
                    .expect("the step's ids are a rank-2 I32 tensor")
                    .guarded,
                DType::F32,
            )?;
            let pos = b.cast(step.pos(), DType::F32)?;
            let seeds = b.binary(ElementwiseBinOp::Add, tokens, pos)?;
            let mut cur = state.current();
            let mut states = Vec::with_capacity(n);
            let mut kept = Vec::with_capacity(out);
            for t in 0..n {
                let col = b.slice(seeds, 1, t, t + 1)?;
                let spread = b.broadcast(b.reshape(col, vec![rows, 1])?, vec![rows, HIDDEN])?;
                cur = b.binary(ElementwiseBinOp::Add, cur, spread)?;
                states.push(cur);
                if t >= first {
                    kept.push(b.reshape(cur, vec![rows, 1, HIDDEN])?);
                }
            }
            step.carry_recurrent_positions(&b, state, &states)?;
            let joined = if kept.len() == 1 {
                kept[0]
            } else {
                b.concat(1, &kept)?
            };
            b.reshape(joined, vec![flat, HIDDEN])?
        } else {
            let token = b.cast(
                b.slice(
                    b.guard_index_bounds(step.tokens(), VOCAB)
                        .expect("the step's ids are a rank-2 I32 tensor")
                        .guarded,
                    1,
                    first,
                    n,
                )?,
                DType::F32,
            )?;
            let pos = b.cast(b.slice(step.pos(), 1, first, n)?, DType::F32)?;
            let seed = b.binary(ElementwiseBinOp::Add, token, pos)?;
            b.broadcast(b.reshape(seed, vec![flat, 1])?, vec![flat, HIDDEN])?
        };
        for layer in 0..LAYERS {
            let _scope = b.layer_scope(layer);
            let g = linear(&b, x, &weight(gate(layer), &[INTER, HIDDEN]), None)?;
            let u = linear(&b, x, &weight(up(layer), &[INTER, HIDDEN]), None)?;
            let h = b.binary(ElementwiseBinOp::Mul, g, u)?;
            let d = linear(&b, h, &weight(down(layer), &[HIDDEN, INTER]), None)?;
            x = b.binary(ElementwiseBinOp::Add, x, d)?;
        }
        let logits = linear(&b, x, &weight(head(), &[VOCAB, HIDDEN]), None)?;
        let logits = b.reshape(logits, vec![rows, out, VOCAB])?;
        Ok(step.finish(b, logits)?)
    }
}

fn build_mlp(raw: &RawConfig<'_>, store: &WeightStore) -> Result<ModelParts, ModelError> {
    mlp_parts(raw, store, false)
}

fn build_recurrent_mlp(raw: &RawConfig<'_>, store: &WeightStore) -> Result<ModelParts, ModelError> {
    mlp_parts(raw, store, true)
}

fn mlp_parts(
    raw: &RawConfig<'_>,
    store: &WeightStore,
    recurrent: bool,
) -> Result<ModelParts, ModelError> {
    let RawConfig::HfJson { config, .. } = raw else {
        unreachable!("the fixture family names only HF configs")
    };
    let max_positions =
        config
            .get("max_positions")
            .and_then(|v| v.as_u64())
            .ok_or(ModelError::Config {
                family: MLP,
                field: "max_positions",
                reason: ConfigReason::Missing,
            })? as usize;
    let mut map = WeightMap::builder(store);
    for layer in 0..LAYERS {
        for (id, key) in [
            (gate(layer), format!("gate{layer}")),
            (up(layer), format!("up{layer}")),
            (down(layer), format!("down{layer}")),
        ] {
            map.map(id, WeightView::Stored(WeightKey::from(key.as_str())))
                .unwrap();
        }
    }
    map.map(head(), WeightView::Stored(WeightKey::from("head")))
        .unwrap();
    let carried = if recurrent {
        StateSpec::recurrent("mlp.state")
    } else {
        StateSpec::hand_off()
    };
    let schema = ModelSchema::builder()
        .step(
            ProgramSpec::new(ProgramId::STEP, ModelOutput::Logits { vocab: VOCAB })
                .carrying(carried),
        )
        .build_for(MLP)?;
    Ok(ModelParts::new(Box::new(Mlp {
        recurrent,
        schema,
        config: ModelConfig {
            family: MLP,
            vocab: VOCAB,
            max_positions,
            eos: BTreeSet::from([EOS]),
            bos: None,
            prompt_bos: None,
            prefill_granule: NonZeroUsize::MIN,
            kv_dtype: None,
            chat: ChatFormat::ChatML,
            tool_codec: Some(Arc::new(HermesToolCodec)),
        },
        weights: map.build(),
    })))
}

/// Values on a quarter grid, so every product and sum of the fixture is exact in f32. `mul` and `salt`
/// pick the pattern; the ones below make the greedy decode wander over several tokens.
fn grid(rows: usize, cols: usize, mul: usize, salt: usize) -> WeightEntry {
    let values: Vec<u8> = (0..rows * cols)
        .flat_map(|i| {
            let quarter = ((i * mul + salt) % 7) as f32 - 3.0;
            (quarter * 0.25).to_le_bytes()
        })
        .collect();
    WeightEntry::Dense(
        DenseWeight::try_new(DType::F32, vec![rows, cols], StoredBytes::from(values)).unwrap(),
    )
}

fn store() -> WeightStore {
    // Per layer: gate, up and down patterns; then the head's.
    const GATE: [(usize, usize); LAYERS] = [(6, 6), (1, 4)];
    const UP: [(usize, usize); LAYERS] = [(4, 4), (4, 3)];
    const DOWN: [(usize, usize); LAYERS] = [(5, 0), (4, 2)];
    let mut store = WeightStore::builder();
    for layer in 0..LAYERS {
        let (mul, salt) = GATE[layer];
        store
            .insert(format!("gate{layer}"), grid(INTER, HIDDEN, mul, salt))
            .unwrap();
        let (mul, salt) = UP[layer];
        store
            .insert(format!("up{layer}"), grid(INTER, HIDDEN, mul, salt))
            .unwrap();
        let (mul, salt) = DOWN[layer];
        store
            .insert(format!("down{layer}"), grid(HIDDEN, INTER, mul, salt))
            .unwrap();
    }
    store.insert("head", grid(VOCAB, HIDDEN, 2, 3)).unwrap();
    store.build()
}

fn handle() -> Arc<ModelHandle> {
    let registry = Registry::of(&[FamilyEntry {
        family: MLP,
        keys: &[(ConfigSource::HfModelType, "mlp2")],
        build: build_mlp,
    }])
    .unwrap();
    let config = serde_json::json!({"model_type": "mlp2", "max_positions": 32});
    let raw = RawConfig::HfJson {
        config: &config,
        generation: None,
        preprocessor: None,
    };
    Arc::new(
        ModelHandle::from_checkpoint(&raw, store(), &registry, |_| Ok(tiny_text()))
            .expect("the fixture model loads"),
    )
}

fn recurrent_handle() -> Arc<ModelHandle> {
    let registry = Registry::of(&[FamilyEntry {
        family: MLP,
        keys: &[(ConfigSource::HfModelType, "mlp2_rec")],
        build: build_recurrent_mlp,
    }])
    .unwrap();
    let config = serde_json::json!({"model_type": "mlp2_rec", "max_positions": 64});
    let raw = RawConfig::HfJson {
        config: &config,
        generation: None,
        preprocessor: None,
    };
    Arc::new(
        ModelHandle::from_checkpoint(&raw, store(), &registry, |_| Ok(tiny_text()))
            .expect("the recurrent fixture model loads"),
    )
}

// ---------------------------------------------------------------------------------------------
// An attention model, for the paged KV rows (POOT-1104).
// ---------------------------------------------------------------------------------------------

const ATTN: FamilyKey = FamilyKey::new("attn1");
const HEADS: usize = 2;
const HEAD_DIM: usize = 2;
/// Pool blocks of the paged rows: `BLOCK_SIZE` slots each.
const POOL_BLOCKS: usize = 2;

fn attn_weight(role: AttnRole) -> WeightId {
    WeightId::layer(0, WeightRole::Attn(role))
}

/// One attention block (no rotary embedding: the step's mask carries position) over the same seed
/// row as [`Mlp`], then a head. `HEADS` KV heads of `HEAD_DIM`, so two ranks hold one head each.
#[derive(Debug)]
struct Attn {
    config: ModelConfig,
    schema: ModelSchema,
    weights: WeightMap,
    /// Whether the seed row carries the position: it does for the rows of the placements above, whose
    /// decode wanders; the split rows leave it out, so a long context does not average into one token and
    /// a row of the cache that is lost or stale changes the pick.
    positional: bool,
}

impl Model for Attn {
    fn config(&self) -> &ModelConfig {
        &self.config
    }

    fn schema(&self) -> &ModelSchema {
        &self.schema
    }

    fn weights(&self) -> &WeightMap {
        &self.weights
    }

    fn trace_into(&self, spec: &StepSpec, b: poot_graph_ir::Builder) -> Result<Graph, TraceError> {
        let shape = spec.shape;
        if shape.capacity.get() > self.config.max_positions {
            return Err(TraceError::ShapeUnsupported {
                family: ATTN,
                shape,
                reason: ShapeReason::CapacityAboveMax {
                    max: self.config.max_positions,
                },
            });
        }
        let step = Step::new(&b, shape)?;
        let (n, rows) = (shape.tokens.get(), shape.rows.get());
        let first = if shape.logits == LogitRows::All {
            0
        } else {
            n - 1
        };
        let out = n - first;
        let params = AttentionParams::nope(HEADS, HEADS, HEAD_DIM, false)
            .expect("the fixture's attention parameters are valid");
        let weights = AttentionWeights::new(&self.weights, 0, HIDDEN, &params)
            .expect("the fixture maps every attention weight");
        let token = b.cast(
            b.guard_index_bounds(step.tokens(), VOCAB)
                .expect("the step's ids are a rank-2 I32 tensor")
                .guarded,
            DType::F32,
        )?;
        let seed = if self.positional {
            let pos = b.cast(step.pos(), DType::F32)?;
            b.binary(ElementwiseBinOp::Add, token, pos)?
        } else {
            token
        };
        let seed = b.broadcast(b.reshape(seed, vec![rows, n, 1])?, vec![rows, n, HIDDEN])?;
        // A ramp over the hidden columns: with equal columns every projection is one direction scaled
        // by the seed, and the decode would be one token.
        let ramp = b.broadcast(b.iota(HIDDEN)?, vec![rows, n, HIDDEN])?;
        let x = b.binary(ElementwiseBinOp::Add, seed, ramp)?;
        let x = {
            let _scope = b.layer_scope(0);
            let attended = attention(&b, &step, 0, x, &weights, &params)?;
            b.binary(ElementwiseBinOp::Add, x, attended)?
        };
        let x = b.slice(x, 1, first, n)?;
        let head = Weight::new(&self.weights, head(), &[VOCAB, HIDDEN])
            .expect("the fixture maps the head");
        let logits = b.reshape(linear(&b, x, &head, None)?, vec![rows, out, VOCAB])?;
        Ok(step.finish(b, logits)?)
    }
}

fn build_attn(raw: &RawConfig<'_>, store: &WeightStore) -> Result<ModelParts, ModelError> {
    attn_parts(raw, store, true)
}

/// [`build_attn`] with a seed row of the token alone.
fn build_attn_by_token(raw: &RawConfig<'_>, store: &WeightStore) -> Result<ModelParts, ModelError> {
    attn_parts(raw, store, false)
}

fn attn_parts(
    raw: &RawConfig<'_>,
    store: &WeightStore,
    positional: bool,
) -> Result<ModelParts, ModelError> {
    let RawConfig::HfJson { config, .. } = raw else {
        unreachable!("the fixture family names only HF configs")
    };
    let max_positions =
        config
            .get("max_positions")
            .and_then(|v| v.as_u64())
            .ok_or(ModelError::Config {
                family: ATTN,
                field: "max_positions",
                reason: ConfigReason::Missing,
            })? as usize;
    let mut map = WeightMap::builder(store);
    for (id, key) in [
        (attn_weight(AttnRole::Q), "q"),
        (attn_weight(AttnRole::K), "k"),
        (attn_weight(AttnRole::V), "v"),
        (attn_weight(AttnRole::O), "o"),
        (head(), "head"),
    ] {
        map.map(id, WeightView::Stored(WeightKey::from(key)))
            .unwrap();
    }
    let schema = ModelSchema::builder()
        .step(decoder_program(VOCAB))
        .build_for(ATTN)?;
    Ok(ModelParts::new(Box::new(Attn {
        positional,
        schema,
        config: ModelConfig {
            family: ATTN,
            vocab: VOCAB,
            max_positions,
            eos: BTreeSet::from([EOS]),
            bos: None,
            prompt_bos: None,
            prefill_granule: NonZeroUsize::MIN,
            kv_dtype: None,
            chat: ChatFormat::ChatML,
            tool_codec: Some(Arc::new(HermesToolCodec)),
        },
        weights: map.build(),
    })))
}

/// The patterns were picked so the greedy decode wanders over several tokens.
fn attn_store() -> WeightStore {
    let mut store = WeightStore::builder();
    for (key, mul, salt) in [("q", 5, 3), ("k", 5, 4), ("v", 4, 4), ("o", 4, 6)] {
        store
            .insert(key.to_string(), grid(HIDDEN, HIDDEN, mul, salt))
            .unwrap();
    }
    store.insert("head", grid(VOCAB, HIDDEN, 6, 3)).unwrap();
    store.build()
}

fn attn_handle() -> Arc<ModelHandle> {
    attn_handle_of("attn1", &[(ConfigSource::HfModelType, "attn1")], build_attn)
}

/// The attention fixture whose seed row is the token alone ([`Attn::positional`]).
fn by_token_handle() -> Arc<ModelHandle> {
    attn_handle_of(
        "attn2",
        &[(ConfigSource::HfModelType, "attn2")],
        build_attn_by_token,
    )
}

type AttnBuild = fn(&RawConfig<'_>, &WeightStore) -> Result<ModelParts, ModelError>;

fn attn_handle_of(
    model_type: &'static str,
    keys: &'static [(ConfigSource, &'static str)],
    build: AttnBuild,
) -> Arc<ModelHandle> {
    let registry = Registry::of(&[FamilyEntry {
        family: ATTN,
        keys,
        build,
    }])
    .unwrap();
    let config = serde_json::json!({"model_type": model_type, "max_positions": 64});
    let raw = RawConfig::HfJson {
        config: &config,
        generation: None,
        preprocessor: None,
    };
    Arc::new(
        ModelHandle::from_checkpoint(&raw, attn_store(), &registry, |_| Ok(tiny_text()))
            .expect("the attention fixture loads"),
    )
}

// ---------------------------------------------------------------------------------------------
// The kernel bodies the fake device interprets.
// ---------------------------------------------------------------------------------------------

thread_local! {
    static BODIES: RefCell<HashMap<String, Body>> = RefCell::new(HashMap::new());
}

/// [`DriverOptions::charge`] for these rows: remember every dispatch's body by its kernel key, then
/// charge as the production measure does.
fn record_bodies(program: &StagedProgram) -> Retention {
    for (_, _, stage) in program.stages() {
        for (_, plan) in stage.planned() {
            if let poot_graph_plan::Plan::Dispatches(dispatches) = plan {
                for dispatch in dispatches.iter() {
                    BODIES.with(|bodies| {
                        bodies
                            .borrow_mut()
                            .entry(dispatch.key().to_string())
                            .or_insert_with(|| dispatch.body().clone());
                    });
                }
            }
        }
    }
    super::program_retention(program)
}

// ---------------------------------------------------------------------------------------------
// The device.
// ---------------------------------------------------------------------------------------------

/// What every device of one test shares, and the per-device tallies a row reads back.
#[derive(Default)]
struct World {
    /// Recordings replayed, by device index.
    replays: RefCell<Vec<u64>>,
    /// Dispatches executed, by device index.
    dispatches: RefCell<Vec<u64>>,
    /// Peer copies executed, by the sending device's index.
    peer_copies: RefCell<Vec<u64>>,
    /// The device index of every recording replayed, in order.
    order: RefCell<Vec<usize>>,
    /// Every carried-state allocation made, with its device's index, in creation order: a row compares the
    /// two devices' copies of a cache.
    states: RefCell<Vec<(usize, std::rc::Weak<Alloc>)>>,
}

impl World {
    fn bump(counter: &RefCell<Vec<u64>>, index: usize) {
        let mut counter = counter.borrow_mut();
        if counter.len() <= index {
            counter.resize(index + 1, 0);
        }
        counter[index] += 1;
    }

    fn tally(counter: &RefCell<Vec<u64>>, devices: usize) -> Vec<u64> {
        let mut counter = counter.borrow().clone();
        counter.resize(devices, 0);
        counter
    }
}

/// The bytes of one allocation, which two devices of a shared home both address: a device's own handle and an
/// importer's hold the same one.
struct Region {
    bytes: Mutex<Vec<u8>>,
    _guard: AllocGuard,
}

struct Alloc {
    /// The native element capacity the buffer was allocated with.
    elems: usize,
    /// The allocation: this device's own, or one another device exported and this one imported.
    memory: Arc<Region>,
}

impl Alloc {
    fn data(&self) -> std::sync::MutexGuard<'_, Vec<u8>> {
        self.memory.bytes.lock().unwrap()
    }
}

type Buf = Rc<Alloc>;

enum Recorded {
    Dispatch {
        body: Body,
        /// Each bound buffer, its byte offset, and its logical element count, in parameter order, output last.
        args: Vec<(Buf, usize, usize)>,
        workgroups: [u32; 3],
    },
    /// A copy of all of the destination from the source, from the byte offset.
    Copy(Buf, usize, Buf),
    PeerCopy {
        src: Buf,
        dst: Buf,
        bytes: usize,
    },
}

/// A fake device; `SIDE` makes two of them two device types, which no peer copy joins.
struct Interp<const SIDE: u8 = 0> {
    index: usize,
    /// Whether the device exports and imports dma-bufs, so it shares a home with a device that does.
    shares: bool,
    /// Whether the device has memory of its own, as a discrete GPU does, rather than allocating from the host's.
    local: bool,
    /// The physical PCI location reported in [`Device::memory_topology`]; `Unknown` unless a row sets it.
    pci_address: Queried<PciAddress>,
    /// The target the device declares in place of the interpreter's own, for a row that needs a device kind
    /// the planner treats differently.
    declared: Option<Target>,
    /// How many kernels the device loads before it refuses the next, for a row where one device fails an entry.
    loads_before_refusing: Option<usize>,
    /// Kernels loaded so far.
    loaded: usize,
    world: Rc<World>,
    memory: MemoryCounters,
    open: Option<Vec<Recorded>>,
    free_bytes: u64,
    /// Whether the device was opened to measure its own time ([`open_interp`]).
    timed: bool,
    /// Dispatches replayed since the step began: what a timed device measured.
    replayed: usize,
    /// The region loader of a device declaring a target whose artifacts are regions, for the rows that plan
    /// for it: they never execute.
    loader: Option<Rc<dyn RegionLoader>>,
}

fn interp(world: &Rc<World>, index: usize) -> Interp {
    Interp::new(world, index)
}

/// A device of the second type, which shares a home with the first when both `share`.
fn other_interp(world: &Rc<World>, index: usize, share: bool) -> Interp<1> {
    Interp {
        shares: share,
        ..Interp::new(world, index)
    }
}

impl<const SIDE: u8> Interp<SIDE> {
    fn new(world: &Rc<World>, index: usize) -> Self {
        Interp {
            index,
            shares: false,
            local: false,
            pci_address: Queried::Unknown,
            declared: None,
            loads_before_refusing: None,
            loaded: 0,
            world: Rc::clone(world),
            memory: MemoryCounters::new(),
            open: None,
            free_bytes: 1 << 30,
            timed: false,
            replayed: 0,
            loader: None,
        }
    }
}

/// What a timed interpreter device measures for each dispatch.
const DISPATCH_TIME: Duration = Duration::from_micros(7);

fn target() -> Target {
    Target::Gpu {
        backend: Backend::Nvptx,
        caps: DeviceCaps {
            memory_budget_bytes: Some(1 << 30),
            ..DeviceCaps::ptx_default()
        },
    }
}

#[derive(Debug, thiserror::Error)]
#[error("interpreter device: {0}")]
struct InterpFault(String);

fn fault(reason: impl std::fmt::Display) -> InterpFault {
    InterpFault(reason.to_string())
}

/// Run one dispatch over its buffers' bytes ([`run_over_bytes`]), honouring each argument's byte offset.
fn execute(
    body: &Body,
    args: &[(Buf, usize, usize)],
    workgroups: [u32; 3],
) -> Result<(), InterpFault> {
    let bound: Vec<BoundBytes> = args
        .iter()
        .map(|(buf, offset, elems)| BoundBytes {
            bytes: buf.data()[*offset..].to_vec(),
            elems: *elems,
        })
        .collect();
    let written = run_over_bytes(body, workgroups, &bound).map_err(fault)?;
    for ((param, (buf, offset, _)), bytes) in body.params().zip(args).zip(written) {
        if matches!(
            body.local_ty(param),
            poot_kernel_ir::Ty::Ref { mutable: true, .. }
        ) {
            buf.data()[*offset..*offset + bytes.len()].copy_from_slice(&bytes);
        }
    }
    Ok(())
}

thread_local! {
    /// The world every [`Interp`] a group opens shares: [`GroupSupport`] opens by ordinal alone.
    static GROUP_WORLD: Rc<World> = Rc::default();
}

/// Opens as `PtxDevice` does for a group: a device that measures only when the timing asks for detail.
fn open_interp<const SIDE: u8>(
    ordinal: usize,
    timing: &TimingOptions,
) -> Result<Interp<SIDE>, InterpFault> {
    Ok(GROUP_WORLD.with(|world| Interp {
        timed: matches!(timing, TimingOptions::Detailed(_)),
        ..Interp::new(world, ordinal)
    }))
}

impl<const SIDE: u8> Device for Interp<SIDE> {
    type Buffer = Buf;
    type Kernel = Body;
    type Recording = Rc<Vec<Recorded>>;
    type Error = InterpFault;

    fn group_support() -> Option<GroupSupport<Self>> {
        Some(GroupSupport::collectives(open_interp::<SIDE>))
    }

    /// A `Host` device, which states the size of the host's memory as a runtime does: far more than these
    /// models hold, so the rows' device budgets are what bind. One that shares exports and imports dma-bufs.
    fn memory_topology(&self) -> poot_target::MemoryTopology {
        const DMA_BUF: &[ShareMechanism] = &[ShareMechanism::DmaBuf];
        let domain = if self.local {
            MemoryDomain::Local
        } else {
            MemoryDomain::Host
        };
        let topology = poot_target::MemoryTopology::unmeasured(domain)
            .on_host_of(poot_target::Queried::Known(1 << 40))
            .at_pci(self.pci_address);
        match self.shares {
            true => poot_target::MemoryTopology {
                share: poot_target::ShareMechanisms {
                    export: DMA_BUF,
                    import: DMA_BUF,
                },
                ..topology
            },
            false => topology,
        }
    }

    fn export(
        &mut self,
        buffer: &Buf,
        mechanism: ShareMechanism,
    ) -> Result<SharedMemory, ShareError> {
        if !self.shares {
            return Err(ShareError::Unsupported(mechanism));
        }
        Ok(SharedMemory::DmaBuf(DmaBuf {
            fd: std::fs::File::open("/dev/null")
                .expect("the null device")
                .into(),
            offset: 0,
            bytes: buffer.data().len() as u64,
            exporter: Rc::new(Arc::clone(&buffer.memory)),
        }))
    }

    fn import(
        &mut self,
        memory: &SharedMemory,
        _storage: BufferStorage,
        elems: usize,
    ) -> Result<Buf, ShareError> {
        match memory {
            SharedMemory::DmaBuf(dma_buf) if self.shares => Ok(Rc::new(Alloc {
                elems,
                memory: Arc::clone(
                    dma_buf
                        .exporter
                        .downcast_ref::<Arc<Region>>()
                        .expect("the fakes share only their own allocations"),
                ),
            })),
            _ => Err(ShareError::Unsupported(memory.mechanism())),
        }
    }

    fn measures_device_time(&self) -> bool {
        self.timed
    }

    fn copy_mechanism(&mut self) -> poot_executor::CopyMechanism<'_, Self::Error> {
        poot_executor::CopyMechanism::Native
    }
    fn backend_name(&self) -> &'static str {
        "fake"
    }

    fn target(&self) -> Target {
        self.declared.unwrap_or_else(target)
    }

    fn region_loader(&self) -> Option<&Rc<dyn RegionLoader>> {
        self.loader.as_ref()
    }

    fn memory(&self) -> Vec<(BufferRole, MemoryCounterSnapshot)> {
        self.memory.snapshot_all()
    }

    fn free_memory_bytes(&self) -> Option<u64> {
        Some(self.free_bytes)
    }

    fn host_free_memory_bytes(&self) -> Option<u64> {
        Some(1 << 40)
    }

    fn allocate(
        &mut self,
        role: BufferRole,
        storage: BufferStorage,
        elems: usize,
    ) -> Result<Buf, InterpFault> {
        let bytes = elems * storage.element().byte_width();
        let buffer = Rc::new(Alloc {
            elems,
            memory: Arc::new(Region {
                bytes: Mutex::new(vec![0; bytes]),
                _guard: self.memory.record_alloc(role, bytes as u64),
            }),
        });
        if role == BufferRole::State {
            self.world
                .states
                .borrow_mut()
                .push((self.index, Rc::downgrade(&buffer)));
        }
        Ok(buffer)
    }

    fn view(&self, buffer: &Buf, _storage: BufferStorage) -> Result<Buf, Self::Error> {
        // A view shares the allocation; this fake states no per-storage bound.
        Ok(Rc::clone(buffer))
    }
    fn buffer_elems(&self, buffer: &Buf) -> usize {
        buffer.elems
    }

    fn load_kernel(&mut self, key: &str, _kernel: CompiledKernel) -> Result<Body, InterpFault> {
        if self.loads_before_refusing == Some(self.loaded) {
            return Err(fault(format!("the device refuses kernel {key}")));
        }
        self.loaded += 1;
        BODIES
            .with(|bodies| bodies.borrow().get(key).cloned())
            .ok_or_else(|| fault(format!("no recorded body for kernel {key}")))
    }

    fn begin(&mut self) -> Result<(), InterpFault> {
        self.open = Some(Vec::new());
        Ok(())
    }

    fn dispatch(&mut self, d: DeviceDispatch<'_, Self>) -> Result<(), InterpFault> {
        let args = d
            .inputs
            .iter()
            .chain([&d.output])
            .map(|arg| (Rc::clone(arg.buffer), arg.offset as usize, arg.elems))
            .collect();
        let poot_executor::LaunchKind::Grid { threads, workgroup } = d.launch else {
            panic!("the interpreter device runs thread grids only");
        };
        let workgroups = [0, 1, 2].map(|axis| threads[axis].div_ceil(workgroup[axis].max(1)));
        self.open
            .as_mut()
            .expect("a dispatch inside a recording")
            .push(Recorded::Dispatch {
                body: d.kernel.clone(),
                args,
                workgroups,
            });
        Ok(())
    }

    fn copy(&mut self, src: &Buf, src_offset: u64, dst: &Buf) -> Result<(), InterpFault> {
        self.open
            .as_mut()
            .expect("a copy inside a recording")
            .push(Recorded::Copy(
                Rc::clone(src),
                src_offset as usize,
                Rc::clone(dst),
            ));
        Ok(())
    }

    fn finish(&mut self) -> Result<Rc<Vec<Recorded>>, InterpFault> {
        Ok(Rc::new(
            self.open.take().expect("finish closes a recording"),
        ))
    }

    fn begin_step(&mut self) -> Result<(), InterpFault> {
        self.replayed = 0;
        Ok(())
    }

    fn replay(&mut self, recording: &Rc<Vec<Recorded>>) -> Result<(), InterpFault> {
        World::bump(&self.world.replays, self.index);
        self.world.order.borrow_mut().push(self.index);
        self.replayed += recording
            .iter()
            .filter(|op| matches!(op, Recorded::Dispatch { .. }))
            .count();
        for op in recording.iter() {
            match op {
                Recorded::Dispatch {
                    body,
                    args,
                    workgroups,
                } => {
                    execute(body, args, *workgroups)?;
                    World::bump(&self.world.dispatches, self.index);
                }
                Recorded::Copy(src, offset, dst) => {
                    let len = dst.data().len();
                    let bytes = src.data()[*offset..*offset + len].to_vec();
                    dst.data().copy_from_slice(&bytes);
                }
                Recorded::PeerCopy { src, dst, bytes } => {
                    let moved = src.data()[..*bytes].to_vec();
                    dst.data()[..*bytes].copy_from_slice(&moved);
                    World::bump(&self.world.peer_copies, self.index);
                }
            }
        }
        Ok(())
    }

    fn write_with(
        &mut self,
        dst: &Buf,
        offset: usize,
        len: usize,
        fill: &mut dyn FnMut(std::ops::Range<usize>, &mut [u8]),
    ) -> Result<(), InterpFault> {
        let mut data = dst.data();
        fill(offset..offset + len, &mut data[offset..offset + len]);
        Ok(())
    }

    fn read(&mut self, src: &Buf, out: &mut [u8]) -> Result<(), InterpFault> {
        out.copy_from_slice(&src.data()[..out.len()]);
        Ok(())
    }

    fn synchronize(&mut self) -> Result<(), InterpFault> {
        Ok(())
    }

    fn device_time(&self) -> DeviceTime {
        if !self.timed {
            return DeviceTime::Unknown;
        }
        let dispatches: Vec<DispatchDeviceTime> = (0..self.replayed)
            .map(|index| DispatchDeviceTime {
                index,
                duration: DISPATCH_TIME,
            })
            .collect();
        DeviceTime::Measured(MeasuredDeviceTime {
            sum_of_dispatch_durations: Some(dispatches.iter().map(|d| d.duration).sum()),
            device_span: None,
            dispatches,
        })
    }

    fn abort(&mut self) -> Result<(), InterpFault> {
        self.open = None;
        Ok(())
    }
}

impl<const SIDE: u8> Collectives for Interp<SIDE> {
    type Event = ();

    fn native_counters(&self) -> NativeCounters {
        NativeCounters::default()
    }

    fn support_bound(&self) -> SupportBound {
        SupportBound::default()
    }

    fn open_route(&mut self, _peer: &Self) -> Result<(), InterpFault> {
        Ok(())
    }

    fn create_event(&mut self) -> Result<(), InterpFault> {
        Ok(())
    }

    fn record_event(&mut self, _event: &()) -> Result<(), InterpFault> {
        Ok(())
    }

    fn wait_event(&mut self, _event: &()) -> Result<(), InterpFault> {
        Ok(())
    }

    fn peer_copy(&mut self, src: &Buf, dst: &Buf, bytes: usize) -> Result<(), InterpFault> {
        self.open
            .as_mut()
            .expect("a peer copy inside a recording")
            .push(Recorded::PeerCopy {
                src: Rc::clone(src),
                dst: Rc::clone(dst),
                bytes,
            });
        Ok(())
    }
}

// ---------------------------------------------------------------------------------------------
// Rigs.
// ---------------------------------------------------------------------------------------------

fn options() -> DriverOptions {
    let compile = CompileOptions::new(poot_graph_plan::CompileLimits::STANDARD);
    DriverOptions {
        kv_dtype: None,
        prefill: compile.clone(),
        decode: compile,
        capacity: nz(16),
        prefill_chunk: nz(4),
        trace: poot_graph_ir::TraceLimits::for_tests_with_tokens(nz(8)),
        prepared: PreparedSetLimits {
            max_entries: nz(64),
            max_retained_bytes: NonZeroU64::new(1 << 40).unwrap(),
        },
        charge: record_bodies,
        draft: DraftPolicy::Off,
        hidden_window: None,
        matmul_precision: Some(poot_graph_ir::MatmulPrecision::Exact),
    }
}

fn coordinator(world: &Rc<World>) -> Coordinator {
    Coordinator::new(vec![
        CoordinatorDevice::new(DeviceId(0), interp(world, 0)),
        CoordinatorDevice::new(DeviceId(1), interp(world, 1)),
    ])
    .unwrap()
}

fn single(handle: &Arc<ModelHandle>) -> (Driver, Rc<World>) {
    let world = Rc::new(World::default());
    let device = Engine::new(interp(&world, 0));
    let driver = Driver::new(Arc::clone(handle), Box::new(device), options())
        .expect("the single-device driver opens");
    (driver, world)
}

fn placed(
    handle: &Arc<ModelHandle>,
    placement: Placement,
) -> Result<(Driver, Rc<World>), DriverError> {
    let world = Rc::new(World::default());
    let driver = Driver::placed(
        Arc::clone(handle),
        Box::new(coordinator(&world)),
        options(),
        placement,
    )?;
    Ok((driver, world))
}

fn pipeline() -> Placement {
    Placement::Pipeline {
        after_layers: vec![0],
    }
}

fn tensor() -> Placement {
    Placement::Tensor {
        rule: ShardRule::Megatron,
    }
}

fn generate(driver: &mut Driver<Serving>) -> Generation {
    driver
        .generate(
            GenerateRequest {
                prompt: vec![1, 2, 3],
                max_new: 8,
                sampler: Sampler::greedy(),
                stops: Vec::new(),
                ignore_eos: true,
            },
            &mut |_: u32, _: &str| GenerationControl::Continue(()),
        )
        .expect("the request generates")
}

fn weight_bytes<S: State>(driver: &Driver<S>) -> u64 {
    driver
        .live_role_bytes()
        .into_iter()
        .find(|&(role, _)| role == BufferRole::Weight)
        .map_or(0, |(_, bytes)| bytes)
}

// ---------------------------------------------------------------------------------------------
// Rows.
// ---------------------------------------------------------------------------------------------

/// The fixture decodes something worth comparing: several distinct tokens, not one repeated.
#[test]
fn the_single_device_reference_decodes_a_varied_sequence() {
    let (driver, _) = single(&handle());
    let mut driver = driver.serve(AdmittedKvLayout::Contiguous);
    let tokens = generate(&mut driver).tokens;
    // The same model evaluated by hand in f64: a constant sequence would let a dropped boundary or a
    // missing reduction go unseen.
    assert_eq!(tokens, [1, 1, 1, 1, 3, 5, 0, 6]);
}

/// A two-stage pipeline over two devices decodes the single-device tokens, with both devices running
/// their stage and the boundary crossing by peer copies.
///
/// Mutation: build the partition as `Single(devices[0])` whatever the placement (`Placed::partition`):
/// device 1 never replays and the row goes red on the replay tally.
#[test]
fn a_two_device_pipeline_decodes_the_single_device_tokens() {
    let handle = handle();
    let (reference, _) = single(&handle);
    let mut reference = reference.serve(AdmittedKvLayout::Contiguous);
    let want = generate(&mut reference).tokens;

    let (driver, world) = placed(&handle, pipeline()).expect("the pipeline opens");
    let mut driver = driver.serve(AdmittedKvLayout::Contiguous);
    let got = generate(&mut driver).tokens;
    assert_eq!(got, want, "pipeline tokens against the single device's");
    assert_eq!(driver.placement(), &pipeline());

    let replays = World::tally(&world.replays, 2);
    assert!(
        replays.iter().all(|&n| n > 0),
        "every device replayed its stage: {replays:?}"
    );
    let copies = World::tally(&world.peer_copies, 2);
    assert!(
        copies[0] > 0 && copies[1] == 0,
        "the boundary flows from stage 0 to stage 1: {copies:?}"
    );
}

/// A tensor placement over two devices decodes the single-device tokens: each rank runs every layer
/// over its share of the weights, and the all-reduce after each row-parallel projection joins them.
///
/// Mutation: load the whole weight map on every rank (`load_weights` instead of `load_tensor_weights`):
/// the sharded programs bind weights of the wrong shape and the driver refuses to open its entries, so
/// the row goes red.
#[test]
fn a_tensor_placement_decodes_the_single_device_tokens() {
    let handle = handle();
    let (reference, _) = single(&handle);
    let mut reference = reference.serve(AdmittedKvLayout::Contiguous);
    let want = generate(&mut reference).tokens;
    let whole = weight_bytes(&reference);

    let (driver, world) = placed(&handle, tensor()).expect("the tensor placement opens");
    let mut driver = driver.serve(AdmittedKvLayout::Contiguous);
    let got = generate(&mut driver).tokens;
    assert_eq!(
        got, want,
        "tensor-parallel tokens against the single device's"
    );

    let replays = World::tally(&world.replays, 2);
    assert!(
        replays.iter().all(|&n| n > 0),
        "every rank replayed: {replays:?}"
    );
    let copies = World::tally(&world.peer_copies, 2);
    assert!(
        copies.iter().all(|&n| n > 0),
        "both ranks exchange partials: {copies:?}"
    );
    // Each rank reads its own share: the cut weights are held once between the ranks.
    assert_eq!(
        weight_bytes(&driver),
        whole,
        "the two ranks together hold the model once"
    );
}

/// SC-001: a group is admitted by what its kind of device reports, never by a backend's name. Two fake
/// devices that report collectives form one group under the label `wgpu`, and a driver over that group
/// decodes the single-device tokens. A kind that reports none is refused with the missing peer-copy
/// capability under the label `ptx`. The real wgpu, ROCm and Vulkan kinds report none, so each is
/// refused with no GPU opened.
///
/// Mutation: admit by name in `group_of` (refuse every `backend` other than `"ptx"`, in place of
/// asking `D::group_support`); the fake group under `wgpu` is refused and this goes red.
#[test]
fn a_group_is_admitted_by_its_devices_capability_not_its_backends_name() {
    let handle = handle();
    let (reference, _) = single(&handle);
    let want = generate(&mut reference.serve(AdmittedKvLayout::Contiguous)).tokens;

    let group = group_of::<Interp>("wgpu", &[0, 1], TimingOptions::CountersOnly)
        .unwrap_or_else(|error| panic!("devices with collectives form a group: {error}"));
    assert_eq!(group.target_set().devices().len(), 2);
    assert!(group.target_set().peers(DeviceId(0), DeviceId(1)));
    let driver = Driver::placed(Arc::clone(&handle), group, options(), pipeline())
        .expect("a driver over the group opens");
    assert_eq!(
        generate(&mut driver.serve(AdmittedKvLayout::Contiguous)).tokens,
        want
    );

    let missing = |result: Result<Box<dyn DeviceGroup>, DriverError>, label: &str| match result {
        Err(DriverError::Unsupported(Unsupported::MultiDevice { backend, missing })) => {
            assert_eq!(backend, label);
            assert_eq!(missing, Capability::PeerCopy, "{label}");
        }
        Err(other) => panic!("{label}: expected the missing capability, got {other}"),
        Ok(_) => panic!("{label}: a group formed over devices without collectives"),
    };
    missing(
        group_of::<super::tests::FakeDevice>("ptx", &[0, 1], TimingOptions::CountersOnly),
        "ptx",
    );
    for choice in [
        BackendChoice::Wgpu,
        BackendChoice::Rocm,
        BackendChoice::Vulkan,
    ] {
        missing(open_group(choice, &[0, 1]), choice.name());
    }
}

/// A group asked for detailed timing through the one production path (`group_of`, which
/// `open_timed_group` calls) opens each device to measure and keeps the detail: every entry that
/// stepped publishes each stage's own device time, on the stage's own device.
///
/// Mutations: form the group with `Coordinator::new(devices)` in `GroupSupport::collectives`, which
/// drops the timing, so no stage is published; or open the devices with
/// `TimingOptions::CountersOnly` in `group_of`, so no stage has a device time. Each goes red.
#[test]
fn a_timed_group_publishes_each_stages_device_time() {
    let handle = handle();
    let group = group_of::<Interp>(
        "wgpu",
        &[0, 1],
        TimingOptions::Detailed(DetailedTiming::default_diagnostic()),
    )
    .unwrap_or_else(|error| panic!("devices with collectives form a group: {error}"));
    let driver = Driver::placed(Arc::clone(&handle), group, options(), pipeline())
        .expect("a driver over the group opens");
    let mut driver = driver.serve(AdmittedKvLayout::Contiguous);
    generate(&mut driver);

    let timing = driver.executor_stats().timing;
    let since = poot_profile::Mark::default();
    let entries = timing.entries_with_activity_since(&since);
    assert!(!entries.is_empty(), "the generation stepped an entry");
    for entry in entries {
        let report = poot_profile::Report::window(&timing, &since, &[entry]);
        let stages: Vec<(u32, u32)> = report
            .stages
            .keys()
            .map(|&(_, stage, device)| (stage, device))
            .collect();
        assert_eq!(
            stages,
            [(0, 0), (1, 1)],
            "entry {entry} publishes stage i of the pipeline on device i"
        );
        for (stage, bucket) in &report.stages {
            assert_eq!(bucket.steps, report.steps, "{stage:?}");
            assert!(
                bucket.device.is_some_and(|time| time >= DISPATCH_TIME),
                "{stage:?}: the stage's device measured it: {bucket:?}"
            );
        }
    }
}

/// A placement the executor's devices cannot honor is refused before any weight loads.
#[test]
fn a_placement_that_disagrees_with_the_devices_is_a_typed_refusal() {
    let handle = handle();
    let refused = |placement| match placed(&handle, placement) {
        Ok(_) => panic!("the placement opened"),
        Err(error) => error,
    };
    assert!(matches!(
        refused(Placement::Single),
        DriverError::InvalidOptions(InvalidOptions::Devices { devices: 2 })
    ));
    assert!(matches!(
        refused(Placement::Pipeline {
            after_layers: vec![0, 1]
        }),
        DriverError::InvalidOptions(InvalidOptions::PipelineStages {
            stages: 3,
            devices: 2
        })
    ));
}

/// A driver opened over `placement` with `draft`: the refusal `Driver::placed` returns for a draft
/// policy the placement has no form of.
pub(in crate::driver) fn witness_draft_placement(
    draft: DraftPolicy,
    placement: Placement,
) -> DriverError {
    let world = Rc::new(World::default());
    let mut opts = options();
    opts.draft = draft;
    let group = Box::new(coordinator(&world));
    let Err(error) = Driver::placed(Arc::clone(&handle()), group, opts, placement) else {
        panic!("a draft policy opened over a placement");
    };
    error
}

/// A draft model's layers are not the target's, so a placement that cuts or divides layers refuses it.
pub(in crate::driver) fn witness_draft_model_placement(placed_as: Feature) -> DriverError {
    let handle = handle();
    witness_draft_placement(
        DraftPolicy::DraftModel {
            handle: Arc::clone(&handle),
            k: nz(2),
        },
        placement_of(placed_as),
    )
}

/// The MTP layer's carry and cache sit on one device past the target's stages.
pub(in crate::driver) fn witness_mtp_placement(placed_as: Feature) -> DriverError {
    witness_draft_placement(DraftPolicy::Mtp { k: nz(2) }, placement_of(placed_as))
}

/// The placement a placement feature names.
fn placement_of(feature: Feature) -> Placement {
    match feature {
        Feature::PipelinePlacement => pipeline(),
        Feature::TensorPlacement => tensor(),
        Feature::StepWidthPlacement => split(),
        other => panic!("{other} is not a placement"),
    }
}

/// A tensor placement loads one executable whose weights are cut per rank, so `prepare` of a request
/// under an adapter generation is refused before the registry is asked whether the generation exists.
pub(in crate::driver) fn witness_tensor_adapters() -> DriverError {
    let (driver, _) = placed(&handle(), tensor()).expect("the tensor placement opens");
    driver
        .prepare(&ServingShapes {
            adapters: &[GenerationId::unissued(1)],
            ..serving()
        })
        .expect_err("an adapter generation under a tensor placement is refused")
        .error
}

/// A tensor placement loads one executable, so an encode step beside it is refused.
pub(in crate::driver) fn witness_tensor_encode() -> DriverError {
    let (mut driver, _) = placed(&handle(), tensor()).expect("the tensor placement opens");
    driver
        .prepare_encode(&EncodeShapes {
            rows: nz(1),
            max_len: nz(2),
        })
        .expect_err("an encode step under a tensor placement is refused")
}

/// Chained decode runs on a single device, so any multi-device placement refuses it at `prepare`.
pub(in crate::driver) fn witness_chain_placement(placed_as: Feature) -> DriverError {
    let (driver, _) = placed(&handle(), placement_of(placed_as)).expect("the placement opens");
    driver
        .prepare(&ServingShapes {
            chain: Some(nz(2)),
            ..serving()
        })
        .expect_err("a decode chain under a multi-device placement is refused")
        .error
}

/// A draft model's layers are not the target's, so a placement that cuts or divides layers refuses it.
#[test]
fn a_draft_model_has_no_placed_form() {
    for placed_as in [Feature::PipelinePlacement, Feature::TensorPlacement] {
        let error = witness_draft_model_placement(placed_as);
        assert!(
            matches!(
                error,
                DriverError::Unsupported(Unsupported::Incompatible(Incompatible {
                    first: Feature::DraftModel,
                    second,
                    ..
                })) if second == placed_as
            ),
            "got {error}"
        );
    }
}

/// The MTP layer has no placed form either, and a tensor placement serves no adapter and no encode
/// step beside its one executable. Mutation: drop the placement arms of `config_features`; each opens.
#[test]
fn an_mtp_layer_an_adapter_and_an_encode_step_have_no_tensor_or_pipeline_form() {
    for placed_as in [Feature::PipelinePlacement, Feature::TensorPlacement] {
        let error = witness_mtp_placement(placed_as);
        assert!(
            matches!(
                error,
                DriverError::Unsupported(Unsupported::Incompatible(Incompatible {
                    first: Feature::Mtp,
                    second,
                    ..
                })) if second == placed_as
            ),
            "got {error}"
        );
    }
    let error = witness_tensor_adapters();
    assert!(
        matches!(
            error,
            DriverError::Unsupported(Unsupported::Incompatible(Incompatible {
                first: Feature::Adapters,
                second: Feature::TensorPlacement,
                ..
            }))
        ),
        "got {error}"
    );
    let error = witness_tensor_encode();
    assert!(
        matches!(
            error,
            DriverError::Unsupported(Unsupported::Incompatible(Incompatible {
                first: Feature::Encode,
                second: Feature::TensorPlacement,
                ..
            }))
        ),
        "got {error}"
    );
}

fn serving() -> ServingShapes<'static> {
    static ROWS: [NonZeroUsize; 1] = [NonZeroUsize::MIN];
    ServingShapes {
        layout: AdmittedKvLayout::Contiguous,
        rows: &ROWS,
        heads: &[EntrySuffix::GREEDY],
        warm: Warm::Admitted,
        windows: &[],
        adapters: &[],
        chain: None,
    }
}

fn per_device(footprint: &Footprint, role: BufferRole) -> [u64; 2] {
    [DeviceId(0), DeviceId(1)].map(|device| {
        footprint
            .role_bytes(device)
            .unwrap()
            .into_iter()
            .find(|&(r, _)| r == role)
            .map_or(0, |(_, bytes)| bytes)
    })
}

/// The planner keeps one footprint per device: a pipeline's weights split by stage, a tensor
/// placement's by share, each device owning only the allocations its own stages make.
///
/// Mutation: record every allocation on the first device (`PlanningDevice::id`): device 1 owns no
/// weight bytes and the row goes red.
#[test]
fn the_planner_keeps_a_footprint_per_device() {
    let handle = handle();
    let targets = TargetSet::new(vec![
        (
            DeviceId(0),
            target(),
            poot_target::MemoryTopology::unmeasured(poot_target::MemoryDomain::Local),
        ),
        (
            DeviceId(1),
            target(),
            poot_target::MemoryTopology::unmeasured(poot_target::MemoryDomain::Local),
        ),
    ])
    .unwrap()
    .with_peer_group(&[DeviceId(0), DeviceId(1)]);
    let shapes = serving();
    let reference = {
        let one = TargetSet::single(DeviceId(0), target());
        Planner::new(
            Arc::clone(&handle),
            &one,
            Placement::Single,
            poot_graph_plan::DeviceOptions::none_for(&one),
        )
        .unwrap()
        .plan(options(), &shapes, &[])
        .unwrap()
    };
    let whole = per_device(&reference.footprint, BufferRole::Weight)[0];
    let head_bytes = (VOCAB * HIDDEN * 4) as u64;
    assert!(whole > head_bytes);

    for (placement, expected) in [
        // Layer 0 on device 0, layer 1 and the head on device 1.
        (pipeline(), None),
        // Half of every cut weight on each rank; the head, which the final stage reads, on one.
        (tensor(), Some(head_bytes)),
    ] {
        let planned = Planner::new(
            Arc::clone(&handle),
            &targets,
            placement.clone(),
            poot_graph_plan::DeviceOptions::none_for(&targets),
        )
        .unwrap()
        .plan(options(), &shapes, &[])
        .unwrap();
        let weights = per_device(&planned.footprint, BufferRole::Weight);
        assert!(
            weights.iter().all(|&bytes| bytes > 0),
            "{placement:?}: every device owns weights: {weights:?}"
        );
        assert_eq!(
            weights.iter().sum::<u64>(),
            whole,
            "{placement:?}: the devices hold the model once: {weights:?}"
        );
        if let Some(head) = expected {
            assert_eq!(
                weights[0].abs_diff(weights[1]),
                head,
                "{placement:?}: the ranks hold equal shares, and the head sits on one: {weights:?}"
            );
        }
    }
}

/// The planner compiles for the set its caller states, never for what its recording devices can do:
/// over two devices that state no peer copies, a pipeline and a tensor placement are refused with the
/// typed capability, naming the equation whose value would cross. The same set with peer copies plans.
///
/// Mutation: form the planning driver with `Driver::placed` in `Planner::plan_with`, which takes the
/// recording group's own target set; both placements plan.
#[test]
fn the_planner_refuses_a_stage_cut_over_devices_that_state_no_peer_copies() {
    let handle = handle();
    let unconnected = TargetSet::new(vec![
        (
            DeviceId(0),
            target(),
            poot_target::MemoryTopology::unmeasured(poot_target::MemoryDomain::Local),
        ),
        (
            DeviceId(1),
            target(),
            poot_target::MemoryTopology::unmeasured(poot_target::MemoryDomain::Local),
        ),
    ])
    .unwrap();
    let plan = |targets: &TargetSet, placement: &Placement| {
        Planner::new(
            Arc::clone(&handle),
            targets,
            placement.clone(),
            poot_graph_plan::DeviceOptions::none_for(targets),
        )
        .unwrap()
        .plan(options(), &serving(), &[])
    };
    for placement in [pipeline(), tensor()] {
        match plan(&unconnected, &placement) {
            Err(CandidatePlanError::Driver(DriverError::Unsupported(Unsupported::Compile(
                StagedCompileError::Refused(refusal),
            )))) => assert_eq!(refusal.missing, Capability::PeerCopy, "{placement:?}"),
            Err(other) => panic!("{placement:?}: expected the missing peer copy, got {other}"),
            Ok(_) => panic!("{placement:?}: planned over devices that copy nothing to one another"),
        }
        let connected = unconnected
            .clone()
            .with_peer_group(&[DeviceId(0), DeviceId(1)]);
        plan(&connected, &placement)
            .unwrap_or_else(|error| panic!("{placement:?}: the connected set plans: {error}"));
    }
}

/// Each device's planned role bytes equal that device's own live counters once the same placed driver
/// prepares the same shapes: the plan is the production preparation, rank by rank.
///
/// Mutation: report the executor's total under every device (`Coordinator::device_memory` without the
/// per-engine counters): both devices read the sum and this row goes red.
#[test]
fn each_devices_planned_role_bytes_equal_its_own_prepared_counters() {
    let handle = handle();
    let targets = TargetSet::new(vec![
        (
            DeviceId(0),
            target(),
            poot_target::MemoryTopology::unmeasured(poot_target::MemoryDomain::Local),
        ),
        (
            DeviceId(1),
            target(),
            poot_target::MemoryTopology::unmeasured(poot_target::MemoryDomain::Local),
        ),
    ])
    .unwrap()
    .with_peer_group(&[DeviceId(0), DeviceId(1)]);
    let shapes = serving();
    for placement in [pipeline(), tensor()] {
        let planned = Planner::new(
            Arc::clone(&handle),
            &targets,
            placement.clone(),
            poot_graph_plan::DeviceOptions::none_for(&targets),
        )
        .unwrap()
        .plan(options(), &shapes, &[])
        .unwrap();
        let (driver, _) = placed(&handle, placement.clone()).unwrap();
        let driver = driver.prepare(&shapes).expect("the shapes prepare");
        let live = driver.live_device_bytes();
        assert_eq!(live.len(), 2, "{placement:?}: one entry per device");
        for role in [BufferRole::Weight, BufferRole::State] {
            let planned = per_device(&planned.footprint, role);
            for (index, (device, roles)) in live.iter().enumerate() {
                let live = roles
                    .iter()
                    .find(|&&(r, _)| r == role)
                    .map_or(0, |&(_, bytes)| bytes);
                assert_eq!(planned[index], live, "{placement:?} {role:?} on {device:?}");
            }
        }
    }
}

/// A footprint the planner composes names its device on every owner: no allocation is anonymous.
#[test]
fn every_planned_owner_names_a_device_of_the_placement() {
    let handle = handle();
    let targets = TargetSet::new(vec![
        (
            DeviceId(0),
            target(),
            poot_target::MemoryTopology::unmeasured(poot_target::MemoryDomain::Local),
        ),
        (
            DeviceId(1),
            target(),
            poot_target::MemoryTopology::unmeasured(poot_target::MemoryDomain::Local),
        ),
    ])
    .unwrap()
    .with_peer_group(&[DeviceId(0), DeviceId(1)]);
    let planned = Planner::new(
        Arc::clone(&handle),
        &targets,
        tensor(),
        poot_graph_plan::DeviceOptions::none_for(&targets),
    )
    .unwrap()
    .plan(options(), &serving(), &[])
    .unwrap();
    let owners: Vec<&AllocationOwner> = planned.footprint.owners().collect();
    assert!(!owners.is_empty());
    assert!(
        owners
            .iter()
            .all(|owner| owner.device == DeviceId(0) || owner.device == DeviceId(1))
    );
    assert_eq!(
        planned.footprint.devices(),
        vec![DeviceId(0), DeviceId(1)],
        "both ranks own allocations"
    );
}

/// The memory fit over a placement admits each device against its own budget: with rank 0 roomy and rank 1
/// a byte short of its share, every candidate is refused naming rank 1 for a tensor placement as for a
/// pipeline; with both ranks sized to their own plans the first candidate is chosen, so the refusal was
/// the one rank's.
///
/// Mutation: admit a footprint against the summed budgets (`Budget::admit`): the short rank is hidden by
/// the roomy one and the refusal row goes red.
#[test]
fn the_fit_refuses_a_short_rank_of_either_placement_naming_it() {
    use super::capacity::FitError;

    let handle = handle();
    let targets = TargetSet::new(vec![
        (
            DeviceId(0),
            target(),
            poot_target::MemoryTopology::unmeasured(poot_target::MemoryDomain::Local),
        ),
        (
            DeviceId(1),
            target(),
            poot_target::MemoryTopology::unmeasured(poot_target::MemoryDomain::Local),
        ),
    ])
    .unwrap()
    .with_peer_group(&[DeviceId(0), DeviceId(1)]);
    let shapes = serving();
    for placement in [pipeline(), tensor()] {
        let planner = Planner::new(
            Arc::clone(&handle),
            &targets,
            placement.clone(),
            poot_graph_plan::DeviceOptions::none_for(&targets),
        )
        .unwrap();
        let plan = |_: &u8| planner.plan(options(), &shapes, &[]);
        let reference = plan(&0).unwrap();
        let need = |device| reference.footprint.device_bytes(device).unwrap();
        let known = |bytes| DeviceBudget::Known { bytes, reserve: 0 };
        let budget = |first: u64, second: u64| {
            Budget::new()
                .with(DeviceId(0), known(first))
                .with(DeviceId(1), known(second))
        };

        let short = budget(u64::MAX / 2, need(DeviceId(1)) - 1);
        let refused = fit(&[0u8], plan, || short.clone());
        let Err(FitError::NoCandidateFits { rejected }) = refused else {
            panic!("{placement:?}: the short rank was admitted");
        };
        match &rejected[0].why {
            CapacityRefusal::OverBudget { device, .. } => {
                assert_eq!(*device, DeviceId(1), "{placement:?}");
            }
            other => panic!("{placement:?}: got {other:?}"),
        }

        let exact = budget(need(DeviceId(0)), need(DeviceId(1)));
        let chosen = fit(&[0u8], plan, || exact.clone()).expect("each rank fits its own plan");
        assert_eq!(chosen.chosen, 0, "{placement:?}");
    }
}

// ---------------------------------------------------------------------------------------------
// Paged KV rows (POOT-1104).
// ---------------------------------------------------------------------------------------------

fn paged_serving() -> ServingShapes<'static> {
    static ROWS: [NonZeroUsize; 1] = [NonZeroUsize::MIN];
    ServingShapes {
        layout: AdmittedKvLayout::Paged(PoolShape {
            blocks: NonZeroUsize::new(POOL_BLOCKS).unwrap(),
            max_seqs: NonZeroUsize::MIN,
        }),
        rows: &ROWS,
        heads: &[EntrySuffix::GREEDY],
        warm: Warm::Admitted,
        windows: &[],
        adapters: &[],
        chain: None,
    }
}

/// Greedy decode of `max_new` tokens from a three-token prompt through the paged serving surface: one
/// sequence on the shared pool, a block table, the slot maps bound each step.
fn paged_tokens(driver: Driver, max_new: usize) -> Vec<u32> {
    let mut driver = driver
        .prepare(&paged_serving())
        .expect("the paged shapes prepare");
    let prompt = [1u32, 2, 3];
    let Admission::Opened { seq, .. } = driver
        .open(SeqRequest::new(&prompt, max_new, AdapterRef::Base))
        .expect("the sequence opens")
    else {
        panic!("the pool has room for one sequence")
    };
    let mut sampler = Sampler::greedy();
    let mut work = RowWork::Prefill { upto: prompt.len() };
    let mut tokens = Vec::new();
    while tokens.len() < max_new {
        let mut rows = [StepRow {
            seq,
            work,
            sampler: &mut sampler,
        }];
        let result = driver.step(&mut rows).expect("the step runs").remove(0);
        let Some(&token) = result.tokens.first() else {
            continue;
        };
        driver
            .commit(seq, 1, &mut sampler)
            .expect("the pick commits");
        tokens.push(token);
        work = RowWork::Decode { ahead: &[] };
    }
    tokens
}

/// Bytes of the paged KV state one rank holds: K and V of one layer, `pool_slots` rows of `kv_heads` heads of
/// `HEAD_DIM` values in the default driver's KV dtype, the heads divided over `world` ranks, and the block table
/// every rank holds whole (one I32 entry: one sequence, one block of capacity).
fn pool_bytes(world: usize) -> u64 {
    let slots = POOL_BLOCKS * super::block_table::BLOCK_SIZE;
    let element = poot_models::model::KvDtype::DEFAULT.dtype().byte_size();
    let table = std::mem::size_of::<i32>();
    (2 * slots * (HEADS / world) * HEAD_DIM * element + table) as u64
}

/// A paged tensor-parallel decode over two executing devices equals the single-device driver's tokens:
/// each rank scatters its own KV heads into its own pool and gathers them back by the same slot maps,
/// and the attention output joins in the row-parallel O projection.
///
/// Mutation: rank 1 scatters rank 0's K rows (`expand_ranks` wiring rank 1's `ScatterUpdate` source
/// to rank 0's copy): the program is not a valid rank program and the driver refuses to prepare it
/// (`EquationOperandNotDefined`), so the row goes red.
#[test]
fn a_paged_tensor_placement_decodes_the_single_device_tokens() {
    let handle = attn_handle();
    let (reference, _) = single(&handle);
    let want = paged_tokens(reference, 8);
    // Several distinct tokens, not one repeated: a wrong head in a pool or a lost scatter would
    // otherwise decode the same constant.
    assert_eq!(want, [4, 6, 1, 4, 1, 6, 1, 1]);

    let (driver, world) = placed(&handle, tensor()).expect("the tensor placement opens");
    let got = paged_tokens(driver, 8);
    assert_eq!(
        got, want,
        "paged tensor-parallel tokens against the single device's"
    );
    let copies = World::tally(&world.peer_copies, 2);
    assert!(
        copies[1] > 0,
        "rank 1 sends its partial of the one reduction to the rank that finishes: {copies:?}"
    );
    let replays = World::tally(&world.replays, 2);
    assert!(
        replays.iter().all(|&n| n > 0),
        "every rank replayed: {replays:?}"
    );
}

/// The KV pool is divided by heads: the plan's per-rank State bytes are the rank's heads of the pool,
/// the two ranks together hold the single device's pool once, and each rank's prepared counters equal
/// its planned bytes.
///
/// Mutation: charge State allocations twice in `PlanningDevice::allocate`: the single device plans
/// 2048 bytes where the pool is 1024 and the row goes red. (Leaving the carried pool undivided in
/// `Sharder::bind_input` is refused earlier, as a `StateTypeMismatch` of the rank program.)
#[test]
fn each_ranks_paged_kv_footprint_is_its_heads_of_the_pool_and_equals_the_prepared_bytes() {
    let handle = attn_handle();
    let targets = TargetSet::new(vec![
        (
            DeviceId(0),
            target(),
            poot_target::MemoryTopology::unmeasured(poot_target::MemoryDomain::Local),
        ),
        (
            DeviceId(1),
            target(),
            poot_target::MemoryTopology::unmeasured(poot_target::MemoryDomain::Local),
        ),
    ])
    .unwrap()
    .with_peer_group(&[DeviceId(0), DeviceId(1)]);
    let shapes = paged_serving();

    let one = TargetSet::single(DeviceId(0), target());
    let reference = Planner::new(
        Arc::clone(&handle),
        &one,
        Placement::Single,
        poot_graph_plan::DeviceOptions::none_for(&one),
    )
    .unwrap()
    .plan(options(), &shapes, &[])
    .unwrap();
    let whole = per_device(&reference.footprint, BufferRole::State)[0];
    assert_eq!(
        whole,
        pool_bytes(1),
        "the single device holds the whole pool"
    );

    let planned = Planner::new(
        Arc::clone(&handle),
        &targets,
        tensor(),
        poot_graph_plan::DeviceOptions::none_for(&targets),
    )
    .unwrap()
    .plan(options(), &shapes, &[])
    .unwrap();
    let state = per_device(&planned.footprint, BufferRole::State);
    assert_eq!(
        state,
        [pool_bytes(2), pool_bytes(2)],
        "each rank plans its own heads of the pool"
    );
    // The pool is divided over the ranks; the block table (one I32 entry) is whole on each.
    let table = std::mem::size_of::<i32>() as u64;
    assert_eq!(
        state.iter().sum::<u64>(),
        whole + table,
        "the ranks hold the pool once and the table on each"
    );

    let (driver, _) = placed(&handle, tensor()).unwrap();
    let driver = driver.prepare(&shapes).expect("the paged shapes prepare");
    for (index, (device, roles)) in driver.live_device_bytes().iter().enumerate() {
        let live = roles
            .iter()
            .find(|&&(role, _)| role == BufferRole::State)
            .map_or(0, |&(_, bytes)| bytes);
        assert_eq!(state[index], live, "State on {device:?}");
    }
}

/// The CUDA driver of an RTX PRO 6000 (POOT-1505): the compiler the rows below give a device.
const CUDA: poot_target::KernelCompiler = poot_target::KernelCompiler {
    release: 13_020,
    compute_capability: (12, 0),
};

/// The facts of a PTX device whose compiler holds every probe's registers.
fn cuda_facts() -> poot_graph_plan::DeviceFacts {
    poot_graph_plan::DeviceFacts {
        npu: None,
        register_feedback: Some(poot_graph_plan::RegisterFeedback::new(
            poot_graph_plan::FakeCompiledRegisters {
                compiler: CUDA,
                verdict: Box::new(|_| {
                    Ok(poot_graph_plan::RegisterVerdict {
                        registers: 32,
                        local_bytes: 0,
                    })
                }),
                compiles: std::sync::atomic::AtomicUsize::new(0),
            },
        )),
    }
}

/// POOT-1505: every program the production preparation compiles plans with its device's compiler, whichever
/// program it is (prefill and decode here), when the planner is given the device's facts; a GPU-free plan given none
/// records none. The planner runs the driver's own `Driver::compile`, so this holds both: the driver attaches the
/// executor's facts at its one compile point, and the capacity planner's engine reports the real device's.
///
/// Mutations: drop `.with_device(..)` in `Driver::compile`, or `.planning_for(..)` in `Planner::plan_with`; every
/// stage reads `None`.
#[test]
fn every_planned_program_asks_its_device_compiler() {
    let handle = handle();
    let targets = TargetSet::single(DeviceId(0), target());
    let plan = |devices| {
        Planner::new(Arc::clone(&handle), &targets, Placement::Single, devices)
            .unwrap()
            .plan(options(), &serving(), &[])
            .unwrap()
            .planned_with
    };
    let with = plan(poot_graph_plan::DeviceOptions::single(
        DeviceId(0),
        cuda_facts(),
    ));
    assert!(with.len() >= 2, "a prefill and a decode program: {with:?}");
    assert!(
        with.iter().all(|&(_, compiler)| compiler == Some(CUDA)),
        "{with:?}"
    );
    let without = plan(poot_graph_plan::DeviceOptions::none_for(&targets));
    assert!(
        without.iter().all(|&(_, compiler)| compiler.is_none()),
        "{without:?}"
    );
}

/// POOT-1505: a stage plans with its own device's compiler. In a pipeline over two devices where only device 1's
/// compiler can be asked, every stage on device 0 records none and every stage on device 1 the compiler.
///
/// Mutation: make `CompileOptions::for_device` return the options as they are (one set of facts for every stage);
/// device 1's stages read `None`.
#[test]
fn each_stage_plans_with_its_own_devices_compiler() {
    let handle = handle();
    let targets = TargetSet::new(vec![
        (
            DeviceId(0),
            target(),
            poot_target::MemoryTopology::unmeasured(poot_target::MemoryDomain::Local),
        ),
        (
            DeviceId(1),
            target(),
            poot_target::MemoryTopology::unmeasured(poot_target::MemoryDomain::Local),
        ),
    ])
    .unwrap()
    .with_peer_group(&[DeviceId(0), DeviceId(1)]);
    let devices = poot_graph_plan::DeviceOptions::none([DeviceId(0)]).union(
        poot_graph_plan::DeviceOptions::single(DeviceId(1), cuda_facts()),
    );
    let planned = Planner::new(Arc::clone(&handle), &targets, pipeline(), devices)
        .unwrap()
        .plan(options(), &serving(), &[])
        .unwrap()
        .planned_with;
    for device in [DeviceId(0), DeviceId(1)] {
        assert!(
            planned.iter().any(|&(on, _)| on == device),
            "a stage on {device:?}: {planned:?}"
        );
    }
    for &(device, compiler) in &planned {
        let expected = (device == DeviceId(1)).then_some(CUDA);
        assert_eq!(compiler, expected, "a stage on {device:?}: {planned:?}");
    }
}

// ---------------------------------------------------------------------------------------------
// Width split rows (POOT-1277).
// ---------------------------------------------------------------------------------------------

/// Steps of at least two tokens per row on device 0, narrower steps on device 1.
fn split() -> Placement {
    Placement::ByStepWidth {
        wide_from: nz(2),
        wide: 0,
        narrow: 1,
    }
}

/// The options of the split rows: room for a 40-token prompt and the tokens after it.
fn split_options() -> DriverOptions {
    DriverOptions {
        capacity: nz(64),
        ..options()
    }
}

/// A prompt of `len` tokens whose ids repeat no short cycle, so a lost row of KV changes the pick.
fn long_prompt(len: usize) -> Vec<u32> {
    (0..len as u32).map(|i| (i * 7 + 1) % 11).collect()
}

fn request(prompt: Vec<u32>, max_new: usize) -> GenerateRequest {
    GenerateRequest {
        prompt,
        max_new,
        sampler: Sampler::greedy(),
        stops: Vec::new(),
        ignore_eos: true,
    }
}

fn run(driver: &mut Driver<Serving>, prompt: Vec<u32>, max_new: usize) -> Generation {
    driver
        .generate(request(prompt, max_new), &mut |_: u32, _: &str| {
            GenerationControl::Continue(())
        })
        .expect("the request generates")
}

/// The one-device driver a split's tokens are held to, over the same model and options.
fn whole(handle: &Arc<ModelHandle>) -> Driver {
    whole_in(handle).0
}

/// The one-device driver fed the pieces `split` plans, for the step-by-step rows that compare each `step`
/// call's consumed count and output against a single device stepping the same piece sizes.
fn whole_in_pieces_of(handle: &Arc<ModelHandle>, split: &Driver) -> (Driver, Rc<World>) {
    let (mut driver, world) = whole_in(handle);
    driver.settings.chunks = split.settings.chunks.clone();
    (driver, world)
}

/// [`whole`] with the world its device shares, for a row that reads the device's cache.
fn whole_in(handle: &Arc<ModelHandle>) -> (Driver, Rc<World>) {
    let world = Rc::new(World::default());
    let driver = Driver::new(
        Arc::clone(handle),
        Box::new(Engine::new(interp(&world, 0))),
        split_options(),
    )
    .expect("the one-device driver opens");
    (driver, world)
}

/// Two devices of two types: device 0 runs the wide steps, device 1 the narrow ones. With `share`, both
/// export and import dma-bufs of one memory, so the planner gives each state one home.
fn coordinator_of_two_types(world: &Rc<World>, share: bool) -> Coordinator {
    let wide = Interp {
        shares: share,
        ..interp(world, 0)
    };
    Coordinator::new(vec![
        CoordinatorDevice::new(DeviceId(0), wide),
        CoordinatorDevice::new(DeviceId(1), other_interp(world, 1, share)),
    ])
    .expect("two devices of two types form a coordinator")
}

fn split_driver(
    handle: &Arc<ModelHandle>,
    share: bool,
) -> Result<(Driver, Rc<World>), DriverError> {
    let world = Rc::new(World::default());
    let driver = Driver::placed(
        Arc::clone(handle),
        Box::new(coordinator_of_two_types(&world, share)),
        split_options(),
        split(),
    )?;
    Ok((driver, world))
}

/// SC-001 and POOT-1711: over a coordinator of two device types, a width split runs the prompt's earlier
/// pieces on the wide device and the step that ends the prompt, with every decode step, on the narrow one: the
/// wide device never picks. The 40-token prompt over the options' chunk of four is nine pieces of four and one
/// of two on the wide device, then two one-token pieces on the narrow one, the second picking the first token,
/// and seven decode steps; each device also replays the one handoff that brought the prompt's row across. The
/// tokens equal the one device's.
///
/// Mutations, each red: make `Placed::partition` ignore the shape (always the narrow device); offer the wide
/// device the whole prompt (`ChunkPolicy::plan` ignores `ends_prompt`): it runs ten pieces of four and picks
/// the first token.
#[test]
fn a_width_split_runs_the_prompts_end_and_every_decode_step_on_the_narrow_device() {
    let handle = by_token_handle();
    let prompt = long_prompt(40);
    let (driver, world) = split_driver(&handle, false).expect("the split opens");
    let (reference, reference_world) = whole_in(&handle);
    let mut reference = reference.serve(AdmittedKvLayout::Contiguous);
    let want = run(&mut reference, prompt.clone(), 8).tokens;
    assert_eq!(want.len(), 8);

    let mut driver = driver.serve(AdmittedKvLayout::Contiguous);
    let got = run(&mut driver, prompt, 8).tokens;
    assert_eq!(got, want, "split tokens against the one device's");
    assert_eq!(driver.placement(), &split());

    let replays = World::tally(&world.replays, 2);
    assert!(
        replays[0] > 0,
        "device 0 runs the prompt steps: {replays:?}"
    );
    let handoffs = driver.handoff_stats().runs;
    assert_eq!(handoffs, 1, "the prompt's row crosses once");
    assert_eq!(
        replays,
        [10 + handoffs, 9 + handoffs],
        "device 0 runs the ten earlier pieces, device 1 the prompt's last two and the seven decode steps, each \
         one stage of the handoff"
    );
    kv_alike(&world, &Kept::Positions(38))
        .expect("the devices hold the earlier pieces' cache alike");
    kv_equal((&reference_world, 0), (&world, 1), &Kept::Positions(40))
        .expect("the narrow device holds the whole prompt as one device does");
}

/// SC-002: with a staged exchange, the handoff entry runs once after the prompt, when the row's contents
/// are stale on the narrow device, and the tokens equal the one device's. Mutation: skip the handoff
/// (`hand_off_to` returns at once); the narrow device decodes from an empty cache, the tokens differ and the
/// row goes red.
#[test]
fn a_staged_split_hands_the_prompts_row_to_the_narrow_device_once() {
    let handle = by_token_handle();
    let prompt = long_prompt(40);
    let (driver, world) = split_driver(&handle, false).expect("the split opens");
    let mut reference = whole(&handle).serve(AdmittedKvLayout::Contiguous);
    let want = run(&mut reference, prompt.clone(), 8).tokens;

    let mut driver = driver.serve(AdmittedKvLayout::Contiguous);
    let got = run(&mut driver, prompt, 8).tokens;
    assert_eq!(
        got, want,
        "tokens after one handoff against the one device's"
    );
    kv_alike(&world, &Kept::Positions(38))
        .expect("the wide device's cache reached the narrow device");
    let stats = driver.handoff_stats();
    assert_eq!((stats.runs, stats.rows, stats.blocks), (1, 1, 0));
    assert!(stats.bytes > 0, "a handoff carries bytes: {stats:?}");
}

/// SC-002: a sequence that decodes on the narrow device and then appends a multi-token turn runs a handoff
/// back to the wide device first. Mutation: never hand back (`hand_off_to` returns for the wide side); the
/// wide device prefills the turn over a stale cache, the tokens differ and the row goes red.
#[test]
fn a_turn_after_decoding_on_the_narrow_device_hands_the_row_back_first() {
    let handle = by_token_handle();
    let first = long_prompt(20);
    let turns = |driver: &mut Driver<Serving>| -> (Vec<u32>, Vec<u32>) {
        let mut conversation = Conversation::default();
        let mut sink = |_: u32, _: &str| GenerationControl::Continue(());
        let one = driver
            .generate_turn(&mut conversation, request(first.clone(), 4), &mut sink)
            .expect("the first turn generates")
            .tokens;
        // The next turn's prompt is the whole context so far, then six new tokens.
        let mut context = first.clone();
        context.extend(&one);
        context.extend([3, 1, 4, 1, 5, 9]);
        let two = driver
            .generate_turn(&mut conversation, request(context, 4), &mut sink)
            .expect("the second turn generates")
            .tokens;
        driver
            .end_conversation(conversation)
            .expect("the conversation ends");
        (one, two)
    };
    let mut reference = whole(&handle).serve(AdmittedKvLayout::Contiguous);
    let want = turns(&mut reference);

    let (driver, world) = split_driver(&handle, false).expect("the split opens");
    let mut driver = driver.serve(AdmittedKvLayout::Contiguous);
    let got = turns(&mut driver);
    assert_eq!(got, want, "both turns' tokens against the one device's");
    // The second turn's earlier pieces read the first turn's picks, which the narrow device wrote, on the
    // wide device; its last prompt token is the narrow device's, so the wide one never holds it.
    kv_alike(&world, &Kept::Positions(29)).expect("both devices hold the context alike");
    // 0 to 1 after the first prompt; 1 to 0 before the second turn's pieces; 0 to 1 after them.
    assert_eq!(driver.handoff_stats().runs, 3);
}

/// POOT-1687: `open` followed by `resume` before any prefill prefills every position of the prompt and
/// produces the same K/V state and decoded tokens as a fresh `open` + prefill on the attention model.
/// Mutation: `let resident = state.done.max(state.tokens.len() - 1)` in `Driver::resume`; `resume`
/// treats `len - 1` positions as resident, skips positions `0..4`, and leaves their K/V zeroed.
#[test]
fn resuming_before_any_prefill_prefills_every_position_and_matches_a_fresh_run() {
    let handle = by_token_handle();
    let prompt = [3u32, 1, 4, 1, 5];
    let run_seq = |resumed_before_prefill: bool| -> (usize, usize, Vec<u32>, Vec<Vec<u8>>) {
        let (driver, world) = single(&handle);
        let mut driver = driver
            .prepare(&ServingShapes::turn(
                AdmittedKvLayout::Contiguous,
                &[EntrySuffix::GREEDY],
            ))
            .expect("the turn shapes prepare");
        let Admission::Opened { seq, reused } = driver
            .open(SeqRequest::new(&prompt, 4, AdapterRef::Base))
            .expect("the contiguous slot opens")
        else {
            panic!("the contiguous slot is free");
        };
        assert_eq!(reused, 0);
        let kept = if resumed_before_prefill {
            driver.resume(seq, &prompt, 4).expect("resume succeeds")
        } else {
            0
        };
        let mut sampler = Sampler::greedy();
        let mut consumed = 0;
        let first = loop {
            let mut rows = [StepRow {
                seq,
                work: RowWork::Prefill { upto: prompt.len() },
                sampler: &mut sampler,
            }];
            let out = driver.step(&mut rows).expect("prefill step").remove(0);
            consumed += out.consumed;
            if !out.tokens.is_empty() {
                break out.tokens[0];
            }
        };
        driver.commit(seq, 1, &mut sampler).expect("commit first");
        let mut generated = vec![first];
        for _ in 0..3 {
            let mut rows = [StepRow {
                seq,
                work: RowWork::Decode { ahead: &[] },
                sampler: &mut sampler,
            }];
            let out = driver.step(&mut rows).expect("decode step").remove(0);
            driver.commit(seq, 1, &mut sampler).expect("commit decode");
            generated.push(out.tokens[0]);
        }
        let kv_bytes: Vec<Vec<u8>> = world
            .states
            .borrow()
            .iter()
            .filter_map(|(_, weak)| {
                weak.upgrade()
                    .map(|alloc| alloc.memory.bytes.lock().unwrap().clone())
            })
            .collect();
        (kept, consumed, generated, kv_bytes)
    };

    let (fresh_kept, fresh_consumed, fresh_tokens, fresh_kv) = run_seq(false);
    let (resumed_kept, resumed_consumed, resumed_tokens, resumed_kv) = run_seq(true);
    assert_eq!(fresh_kept, 0);
    assert_eq!(fresh_consumed, prompt.len());
    assert_eq!(resumed_kept, 0, "resume before prefill keeps 0 positions");
    assert_eq!(
        resumed_consumed,
        prompt.len(),
        "every prompt position is prefilled"
    );
    assert_eq!(
        resumed_tokens, fresh_tokens,
        "decoded tokens match a fresh prefill"
    );
    assert_eq!(resumed_kv, fresh_kv, "resident K/V matches a fresh prefill");
}

/// SC-003: with a shared exchange there is one home per state, so no handoff entry is prepared or run, and the
/// tokens equal the one device's. Mutation: treat a shared home as two homes (`Homes::tracks` answers true);
/// the handoff of a home no device has twice refuses to compile and the row goes red.
#[test]
fn a_shared_split_prepares_and_runs_no_handoff() {
    let handle = by_token_handle();
    let prompt = long_prompt(40);
    let (driver, world) = split_driver(&handle, true).expect("the split opens");
    let mut reference = whole(&handle).serve(AdmittedKvLayout::Contiguous);
    let want = run(&mut reference, prompt.clone(), 8).tokens;

    let mut driver = driver.serve(AdmittedKvLayout::Contiguous);
    let got = run(&mut driver, prompt, 8).tokens;
    assert_eq!(
        got, want,
        "tokens over shared homes against the one device's"
    );
    assert_eq!(driver.handoff_stats(), super::HandoffStats::default());
    let report = driver.residency_report().expect("the homes are planned");
    assert!(report.handoffs.is_empty(), "{report:?}");
    assert!(
        report.states.iter().all(|state| state.homes == 1),
        "{report:?}"
    );
    let exchanges: Vec<_> = report
        .shared
        .iter()
        .map(|exchange| (exchange.from, exchange.to, exchange.seconds_per_exchange))
        .collect();
    assert_eq!(
        exchanges,
        [
            (DeviceId(0), DeviceId(1), None),
            (DeviceId(1), DeviceId(0), None)
        ],
        "each direction of the shared homes, uncosted where nothing was measured"
    );
    assert_eq!(
        World::tally(&world.replays, 2),
        [10, 9],
        "each device runs its own steps and nothing else"
    );
}

/// POOT-1279: the capacity planner plans a width split whose devices share one memory. Its recording devices
/// declare what the planned devices share, so the planned homes are the real ones: each allocated once, on its
/// exporter, with nothing on the importer and no host staging, as the prepared split holds them.
///
/// Mutations, each red: state `ShareMechanisms::NONE` in the planning device's topology (the planned homes are
/// refused as `HomeError::Mechanism`); record an allocation in `PlanningDevice::import` (the importer's planned
/// state bytes differ from the prepared split's).
#[test]
fn the_planner_plans_a_shared_width_split_with_each_home_once() {
    let handle = by_token_handle();
    let world = Rc::new(World::default());
    let coordinator = coordinator_of_two_types(&world, true);
    let planned = split_planner(&handle, &coordinator)
        .plan(split_options(), &serving(), &[])
        .expect("the shared split plans");
    let real = Driver::placed(
        Arc::clone(&handle),
        Box::new(coordinator),
        split_options(),
        split(),
    )
    .expect("the split opens")
    .prepare(&serving())
    .expect("the split prepares");
    assert_eq!(real.live_host_staging(), 0, "nothing stages");
    assert_eq!(planned.footprint.host_staging(), 0);
    let state = |bytes: Vec<(BufferRole, u64)>| {
        bytes
            .into_iter()
            .filter(|&(role, _)| role == BufferRole::State)
            .map(|(_, bytes)| bytes)
            .sum::<u64>()
    };
    for (device, live) in real.live_device_bytes() {
        let planned = planned.footprint.role_bytes(device).expect("bytes");
        assert_eq!(
            state(planned),
            state(live),
            "{device:?}: planned state bytes against prepared"
        );
    }
    let held: Vec<u64> = real
        .live_device_bytes()
        .into_iter()
        .map(|(_, live)| state(live))
        .collect();
    assert!(held[0] > 0, "the exporter holds the homes: {held:?}");
    assert_eq!(held[1], 0, "the importer allocates none: {held:?}");
}

/// The two-row paged layout of the rows below: sequences on the shared pool, each in its own slot.
fn paged_two() -> AdmittedKvLayout {
    AdmittedKvLayout::Paged(PoolShape {
        blocks: nz(6),
        max_seqs: nz(2),
    })
}

/// The shapes of the paged rows over `layout`, for one row and for two.
fn shapes_of(layout: AdmittedKvLayout) -> ServingShapes<'static> {
    static ROWS: [NonZeroUsize; 2] = [NonZeroUsize::MIN, NonZeroUsize::MIN.saturating_add(1)];
    ServingShapes {
        layout,
        rows: &ROWS,
        ..paged_serving()
    }
}

fn open_seq(driver: &mut Driver<Serving>, prompt: &[u32], max_new: usize) -> (SeqId, usize) {
    match driver
        .open(SeqRequest::new(prompt, max_new, AdapterRef::Base))
        .expect("the sequence opens")
    {
        Admission::Opened { seq, reused } => (seq, reused),
        Admission::NoRoom { .. } => panic!("the pool has room"),
    }
}

/// One step of `work` over `seq` alone, then the commit of its one token.
fn step_alone(
    driver: &mut Driver<Serving>,
    seq: SeqId,
    work: RowWork<'_>,
    sampler: &mut Sampler,
) -> super::RowResult {
    let mut rows = [StepRow { seq, work, sampler }];
    driver.step(&mut rows).expect("the step runs").remove(0)
}

/// SC-004: one `step` call with a one-token row and a prompt row runs two entries, the narrow one first, and
/// each row's result equals the rows stepped alone on one device. Mutation: run the mixed step as one group
/// (group the rows whatever `row_runs_wide` answers); the one-token row rides the wide entry, device 1 never
/// runs and the row goes red.
#[test]
fn a_mixed_step_runs_the_narrow_entry_first_and_each_row_as_if_alone() {
    let handle = by_token_handle();
    let (prompt_a, prompt_b) = (long_prompt(12), long_prompt(8));
    let layout = paged_two();
    // A finishes its prompt and holds its first token; then A decodes one token while B feeds its prompt:
    // together in one step, or one step each. Returns A's first token and the two rows' results.
    let drive = |driver: &mut Driver<Serving>, together: bool| {
        let (a, _) = open_seq(driver, &prompt_a, 4);
        let (b, _) = open_seq(driver, &prompt_b, 4);
        let (mut sampler_a, mut sampler_b) = (Sampler::greedy(), Sampler::greedy());
        let mut first = Vec::new();
        while first.is_empty() {
            let upto = prompt_a.len();
            first = step_alone(driver, a, RowWork::Prefill { upto }, &mut sampler_a).tokens;
        }
        driver.commit(a, 1, &mut sampler_a).expect("commit");
        let decode = RowWork::Decode { ahead: &[] };
        let piece = RowWork::Prefill {
            upto: prompt_b.len(),
        };
        let results = if together {
            let mut rows = [
                StepRow {
                    seq: a,
                    work: decode,
                    sampler: &mut sampler_a,
                },
                StepRow {
                    seq: b,
                    work: piece,
                    sampler: &mut sampler_b,
                },
            ];
            driver.step(&mut rows).expect("the mixed step runs")
        } else {
            vec![
                step_alone(driver, a, decode, &mut sampler_a),
                step_alone(driver, b, piece, &mut sampler_b),
            ]
        };
        let rows: Vec<(usize, Vec<u32>)> = results
            .into_iter()
            .map(|result| (result.consumed, result.tokens))
            .collect();
        (first, rows)
    };
    let mut reference = whole(&handle).prepare(&shapes_of(layout)).unwrap();
    let want = drive(&mut reference, false);

    let (driver, world) = split_driver(&handle, false).expect("the split opens");
    let mut driver = driver
        .prepare(&shapes_of(layout))
        .expect("the paged split prepares");
    let got = drive(&mut driver, true);
    assert_eq!(
        got, want,
        "each row's result against the rows stepped alone"
    );
    // The mixed step ran last, as two entries: the narrow device's (A's decode), then the wide one's (B's
    // prompt piece), each after the handoff its sequence needed.
    let order = world.order.borrow();
    let tail = &order[order.len() - 2..];
    assert_eq!(tail, [1, 0], "the narrow device runs first: {order:?}");
}

/// SC-005: a prefix-cache hit on blocks written on the wide device, by a sequence that then decodes on the
/// narrow device, hands off exactly those blocks (the two reused and the one the sequence wrote itself), and
/// the tokens equal the one device's. Mutation: key validity per sequence (a block counts as written only for
/// the sequence that wrote it); the reusing sequence reads its two reused blocks empty, the tokens differ and
/// the row goes red.
#[test]
fn a_prefix_hit_on_blocks_the_wide_device_wrote_hands_off_those_blocks() {
    let handle = by_token_handle();
    let prompt = long_prompt(40);
    let layout = AdmittedKvLayout::Paged(PoolShape {
        blocks: nz(8),
        max_seqs: nz(2),
    });
    let drive = |driver: &mut Driver<Serving>| -> (Vec<u32>, Vec<u32>) {
        // The first sequence prefills its prompt short of the end, on the wide device alone, and ends: its filled
        // blocks enter the prefix cache.
        let mut sampler = Sampler::greedy();
        let (first, reused) = open_seq(driver, &prompt, 4);
        assert_eq!(reused, 0);
        let mut fed = 0;
        while fed < 36 {
            let work = RowWork::Prefill { upto: 36 };
            fed += step_alone(driver, first, work, &mut sampler).consumed;
        }
        driver.release(first, Release::Finished).expect("release");
        // The second runs the same prompt: two blocks come from the cache.
        let mut sampler = Sampler::greedy();
        let (second, reused) = open_seq(driver, &prompt, 4);
        assert_eq!(reused, 32, "two full blocks of the prompt are cached");
        let mut tokens = Vec::new();
        let mut work = RowWork::Prefill { upto: prompt.len() };
        while tokens.len() < 3 {
            let result = step_alone(driver, second, work, &mut sampler);
            if let Some(&token) = result.tokens.first() {
                driver.commit(second, 1, &mut sampler).expect("commit");
                tokens.push(token);
                work = RowWork::Decode { ahead: &[] };
            }
        }
        let slot = driver.state.seqs[&second].slot;
        let super::sequences::KvStore::Paged { cache, .. } = &driver.state.kv else {
            panic!("the layout is paged")
        };
        (tokens, cache.blocks(slot)[..3].to_vec())
    };
    let (driver, world) = split_driver(&handle, false).expect("the split opens");
    let (reference, reference_world) = whole_in_pieces_of(&handle, &driver);
    let mut reference = reference.prepare(&shapes_of(layout)).unwrap();
    let (want, _) = drive(&mut reference);

    let mut driver = driver
        .prepare(&shapes_of(layout))
        .expect("the paged split prepares");
    let (got, blocks) = drive(&mut driver);
    assert_eq!(
        got, want,
        "the reusing sequence's tokens against the one device's"
    );
    // The two reused blocks whole, and the eight positions of the third the prompt filled: the narrow device,
    // which ran the prompt's end (POOT-1711), holds them as one device does.
    let block = super::block_table::BLOCK_SIZE;
    let slots = (0..2 * block + 8)
        .map(|at| blocks[at / block] as usize * block + at % block)
        .collect();
    kv_equal((&reference_world, 0), (&world, 1), &Kept::Slots(slots))
        .expect("the narrow device holds the prompt's blocks");
    // The first sequence ran nothing on the narrow device. The second's last two prompt tokens, the narrow
    // device's, read its two reused blocks and the one it wrote.
    let stats = driver.handoff_stats();
    assert_eq!((stats.runs, stats.blocks), (1, 3), "{stats:?}");
}

/// What of a KV cache two devices must hold alike.
enum Kept {
    /// The first `n` positions of the contiguous cache `[1, heads, stored capacity, head dim]`.
    Positions(usize),
    /// These slots of the paged pool `[pool slots, heads, head dim]`.
    Slots(Vec<usize>),
}

/// Whether the second device's K and V caches hold what the first's do, over `kept`: the bytes themselves,
/// where a token reads a pick through attention that a long context averages away.
fn kv_alike(world: &World, kept: &Kept) -> Result<(), String> {
    kv_equal((world, 0), (world, 1), kept)
}

/// The K and V caches (the largest carried states) `device` of `world` holds, in creation order.
fn caches_of((world, device): (&World, usize)) -> Vec<Buf> {
    let states = world.states.borrow();
    let all: Vec<(usize, Buf)> = states
        .iter()
        .filter_map(|(d, state)| Some((*d, state.upgrade()?)))
        .collect();
    let largest = all.iter().map(|(_, buffer)| buffer.data().len()).max();
    all.into_iter()
        .filter(|(d, buffer)| *d == device && Some(buffer.data().len()) == largest)
        .map(|(_, buffer)| buffer)
        .collect()
}

/// Whether the K and V caches of device `b` hold the bytes device `a` holds over `kept`, and are not empty
/// there.
fn kv_equal(a: (&World, usize), b: (&World, usize), kept: &Kept) -> Result<(), String> {
    let (first, second) = (caches_of(a), caches_of(b));
    if first.is_empty() || first.len() != second.len() {
        return Err(format!(
            "the devices hold {} and {} caches",
            first.len(),
            second.len()
        ));
    }
    let largest = first[0].data().len();
    let element = poot_models::model::KvDtype::DEFAULT.dtype().byte_size();
    let row = HEAD_DIM * element;
    for (cache, (a, b)) in first.iter().zip(&second).enumerate() {
        let (a, b) = (a.data(), b.data());
        if a.len() != b.len() {
            return Err(format!(
                "cache {cache} has {} and {} bytes",
                a.len(),
                b.len()
            ));
        }
        let spans: Vec<std::ops::Range<usize>> = match kept {
            Kept::Positions(n) => {
                let stored = largest / (HEADS * row);
                (0..HEADS)
                    .map(|head| (head * stored * row)..(head * stored * row + n * row))
                    .collect()
            }
            Kept::Slots(slots) => slots
                .iter()
                .map(|slot| (slot * HEADS * row)..((slot + 1) * HEADS * row))
                .collect(),
        };
        for span in spans {
            if a[span.clone()] != b[span.clone()] {
                return Err(format!("cache {cache} differs over bytes {span:?}"));
            }
            if a[span.clone()].iter().all(|&byte| byte == 0) {
                return Err(format!("cache {cache} is empty over bytes {span:?}"));
            }
        }
    }
    Ok(())
}

/// An XDNA2 part that compiles steps of `widths` only; its planner lowers no contraction, so no model
/// with a matmul compiles for it.
fn xdna_declaring(widths: &[usize]) -> Target {
    Target::Npu(NpuTarget::Aie {
        target: AieTargetId::Xdna2,
        caps: AieCaps {
            target: AieTargetId::Xdna2,
            tile_local_bytes: Queried::Known(64512),
            host_bindings: Queried::Known(16),
            instruction_bytes: Queried::Known(1 << 20),
            memory_budget_bytes: Queried::Known(1 << 30),
            region: poot_target::RegionLimits {
                compute_tiles: Queried::Known(32),
                tile_input_channels: Queried::Known(2),
                tile_output_channels: Queried::Known(2),
                host_input_streams: Queried::Known(16),
                host_output_streams: Queried::Known(16),
                shim_transfer_loops: Queried::Known(4),
                shim_four_loop_repeats: Queried::Known(64),
                shim_loop_elements: Queried::Known(1023),
                shim_stride_elements: Queried::Known(1 << 20),
                core_work_per_run: Queried::Known(12_000_000),
            },
            step_widths: StepWidths::new(widths.iter().copied()).unwrap(),
            matrix_units: AieTargetId::Xdna2.matrix_units(),
        },
    })
}

/// A coordinator whose wide device declares the target `wide`, over a narrow device of the interpreter's own.
fn coordinator_with_wide(world: &Rc<World>, wide: Target) -> Coordinator {
    let declared = Interp {
        declared: Some(wide),
        ..interp(world, 0)
    };
    Coordinator::new(vec![
        CoordinatorDevice::new(DeviceId(0), declared),
        CoordinatorDevice::new(DeviceId(1), other_interp(world, 1, false)),
    ])
    .expect("the two devices form a coordinator")
}

/// SC-006: the chunk planner feeds the wide device only the step widths its target declares. A device that
/// declares {1, 4, 8}, under a chunk of 4 and a split at 2, is fed width 4: a 7-token prompt is a piece of
/// four and a tail of three padded to four, where the driver's own pieces are 4, 2 and 1.
///
/// Mutation: plan from the driver's own piece sizes (ignore `wide` in `ChunkPolicy::plan`): the pieces are
/// 4, 2, 1, the wide entry of width 2 would be requested and the row goes red.
#[test]
fn a_wide_device_is_fed_the_widths_its_target_declares() {
    let handle = by_token_handle();
    let targets = TargetSet::new(vec![
        (
            DeviceId(0),
            xdna_declaring(&[1, 4, 8]),
            poot_target::MemoryTopology::unmeasured(poot_target::MemoryDomain::Host),
        ),
        (
            DeviceId(1),
            target(),
            poot_target::MemoryTopology::unmeasured(poot_target::MemoryDomain::Host),
        ),
    ])
    .unwrap();
    let placed = Placed::resolve(targets, split()).expect("the split resolves");
    let own = Driver::check_options(&handle, &split_options()).expect("the options are honored");
    assert_eq!(
        own.plan(7, true)
            .iter()
            .map(|piece| format!("{piece:?}"))
            .collect::<Vec<_>>(),
        ["Prefill(4)", "Prefill(2)", "Prefill(1)"],
        "the driver's own pieces"
    );
    let fed = Driver::split_chunks(&handle, &split_options(), &placed, own)
        .expect("the wide device declares a width the driver can feed");
    let planned: Vec<usize> = fed
        .plan(7, true)
        .iter()
        .map(|piece| match piece {
            super::chunks::Piece::Prefill(fed) => fed.get(),
            super::chunks::Piece::Decode => 1,
        })
        .collect();
    assert_eq!(
        planned,
        [4, 2, 1],
        "a piece of four, the tail of two and the narrow device's last token"
    );
    assert_eq!(
        fed.entry_width(2),
        4,
        "the tail runs padded to the declared width"
    );
    assert_eq!(
        fed.entry_width(1),
        1,
        "a step below the split keeps its own width"
    );
}

/// SC-007: a wide entry the wide device refuses is the typed refusal at prepare, and nothing runs on the
/// narrow device in its place. The wide device here has a grid of one workgroup, which the model's matmul at
/// the wide width does not fit.
///
/// Mutation: fall back to the narrow device (`Placed::partition` picks the narrow device whatever the width):
/// the wide entry compiles for the narrow device, `prepare` succeeds and the row goes red.
#[test]
fn a_wide_entry_the_wide_device_refuses_is_refused_and_not_run_on_the_narrow_one() {
    let handle = by_token_handle();
    let world = Rc::new(World::default());
    let wide = Target::Gpu {
        backend: Backend::Nvptx,
        caps: DeviceCaps {
            memory_budget_bytes: Some(1 << 30),
            max_grid: [1, 1, 1],
            ..DeviceCaps::ptx_default()
        },
    };
    let driver = Driver::placed(
        Arc::clone(&handle),
        Box::new(coordinator_with_wide(&world, wide)),
        split_options(),
        split(),
    )
    .expect("the split opens");
    let refused = driver
        .prepare(&serving())
        .expect_err("the wide entry is refused at prepare");
    assert!(
        matches!(
            &refused.error,
            DriverError::Unsupported(Unsupported::Plan(refusal))
                if matches!(refusal.missing, Capability::DispatchGridLimit { .. })
        ),
        "a typed refusal of the wide device's planner, got {}",
        refused.error
    );
    assert_eq!(
        refused.driver.prepared_entries(),
        0,
        "no entry of the narrow device was prepared in its place"
    );
    assert_eq!(World::tally(&world.replays, 2), [0, 0], "nothing ran");
}

/// A width split composes with a prompt-lookup draft and refuses what loads a second executable or has no
/// layer of its own on the two devices: a draft model, the MTP layer, an adapter and an encode step.
#[test]
fn a_width_split_refuses_the_features_that_need_a_second_executable() {
    let handle = by_token_handle();
    let refused = |draft: DraftPolicy| {
        let world = Rc::new(World::default());
        let mut opts = split_options();
        opts.draft = draft;
        Driver::placed(
            Arc::clone(&handle),
            Box::new(coordinator_of_two_types(&world, false)),
            opts,
            split(),
        )
        .expect_err("the draft policy is refused")
    };
    for (draft, first) in [
        (
            DraftPolicy::DraftModel {
                handle: Arc::clone(&handle),
                k: nz(2),
            },
            Feature::DraftModel,
        ),
        (DraftPolicy::Mtp { k: nz(2) }, Feature::Mtp),
    ] {
        assert!(
            matches!(
                refused(draft),
                DriverError::Unsupported(Unsupported::Incompatible(Incompatible {
                    first: got,
                    second: Feature::StepWidthPlacement,
                    ..
                })) if got == first
            ),
            "{first}"
        );
    }
    let adapters = witness_split_adapters();
    assert!(
        matches!(
            adapters,
            DriverError::Unsupported(Unsupported::Incompatible(Incompatible {
                first: Feature::Adapters,
                second: Feature::StepWidthPlacement,
                ..
            }))
        ),
        "{adapters}"
    );
    let encode = witness_split_encode();
    assert!(
        matches!(
            encode,
            DriverError::Unsupported(Unsupported::Incompatible(Incompatible {
                first: Feature::Encode,
                second: Feature::StepWidthPlacement,
                ..
            }))
        ),
        "{encode}"
    );
}

/// A width split loads one executable whose homes are planned once, so a request under an adapter generation
/// is refused at `prepare`.
pub(in crate::driver) fn witness_split_adapters() -> DriverError {
    let (driver, _) = split_driver(&by_token_handle(), false).expect("the split opens");
    driver
        .prepare(&ServingShapes {
            adapters: &[GenerationId::unissued(1)],
            ..serving()
        })
        .expect_err("an adapter generation under a split is refused")
        .error
}

/// A width split serves no encode step beside its one executable.
pub(in crate::driver) fn witness_split_encode() -> DriverError {
    let (mut driver, _) = split_driver(&by_token_handle(), false).expect("the split opens");
    driver
        .prepare_encode(&EncodeShapes {
            rows: nz(1),
            max_len: nz(2),
        })
        .expect_err("an encode step under a split is refused")
}

/// A split names two distinct ranks of the executor's devices; a rank the executor lacks, or one named twice,
/// is a typed refusal before any weight loads.
#[test]
fn a_split_over_ranks_the_executor_lacks_is_a_typed_refusal() {
    let handle = by_token_handle();
    for (wide, narrow) in [(0, 0), (0, 2), (2, 1)] {
        let world = Rc::new(World::default());
        let error = Driver::placed(
            Arc::clone(&handle),
            Box::new(coordinator_of_two_types(&world, false)),
            split_options(),
            Placement::ByStepWidth {
                wide_from: nz(2),
                wide,
                narrow,
            },
        )
        .expect_err("the ranks are refused");
        assert!(
            matches!(
                error,
                DriverError::InvalidOptions(InvalidOptions::StepWidthRanks { devices: 2, .. })
            ),
            "({wide}, {narrow}): {error}"
        );
    }
}

/// `driver` as a wide device declaring `widths` makes it: the policy `Driver::placed` builds from such a
/// target ([`ChunkPolicy::split`]), which the fixture's GPU targets, declaring none, cannot give it. Every
/// step after it, the padding, the entries and the cache, is the production path.
fn declaring_widths(mut driver: Driver, from: usize, widths: &[usize]) -> Driver {
    let max_tokens = driver.settings.options.trace.max_tokens;
    driver.settings.chunks = driver
        .settings
        .chunks
        .clone()
        .split(
            nz(from),
            Some(StepWidths::new(widths.iter().copied()).unwrap()),
            true,
            max_tokens,
        )
        .expect("the widths are feedable");
    driver
}

/// F1 of the POOT-1277 review: a tail padded up to a declared width leaves the cache a one-device run leaves,
/// on each layout. A paged step writes no slot for a pad token, so the wide device takes the tail before the
/// prompt's last token padded; a contiguous cache writes a step's window from the row's first position, so
/// that tail runs there as the narrow device's own pieces, the pieces the chunk planner already emits for a
/// model whose state cannot pad. The prompt ends on the narrow device either way (POOT-1711), which then holds
/// every position, and the wide device holds those it wrote; both are compared byte for byte so a misplaced
/// cache write is caught directly whether or not it flips the greedy pick, along with the generated tokens.
/// Every prompt length is run on both layouts before the row judges, so a failure names each case that differs.
///
/// Mutation: let a contiguous layout pad (`ChunkPolicy::for_layout` keeps `layout_pads`); the tail's real
/// K and V land late and the contiguous cases with a tail go red, while the paged cases stay green.
#[test]
fn a_tail_leaves_the_cache_a_one_device_run_leaves_on_each_layout() {
    let handle = by_token_handle();
    let mut wrong = Vec::new();
    // The prompt's length, and the positions the wide device writes over a contiguous cache and over a paged one.
    for (len, contiguous, paged) in [(6usize, 4, 4), (7, 4, 6), (10, 8, 8), (11, 8, 10)] {
        for (name, layout, wide) in [
            ("contiguous", AdmittedKvLayout::Contiguous, contiguous),
            ("paged", paged_two(), paged),
        ] {
            let prompt = long_prompt(len);
            let (reference, reference_world) = whole_in(&handle);
            let mut reference = reference.serve(layout);
            let want_tokens = run(&mut reference, prompt.clone(), 1).tokens;

            let (driver, world) = split_driver(&handle, false).expect("the split opens");
            let mut driver = declaring_widths(driver, 2, &[4]).serve(layout);
            let got_tokens = run(&mut driver, prompt, 1).tokens;
            if got_tokens != want_tokens {
                wrong.push(format!(
                    "{name}, {len} tokens: picked {got_tokens:?}, want {want_tokens:?}"
                ));
            }
            let last = *world.order.borrow().last().expect("the split ran");
            if last != 1 {
                wrong.push(format!(
                    "{name}, {len} tokens: the prompt ended on device {last}"
                ));
            }
            for (device, positions) in [(0, wide), (1, len)] {
                let kept = match layout {
                    AdmittedKvLayout::Contiguous => Kept::Positions(positions),
                    // The first sequence's blocks are the pool's first, in order.
                    AdmittedKvLayout::Paged(_) => Kept::Slots((0..positions).collect()),
                };
                if let Err(why) = kv_equal((&reference_world, 0), (&world, device), &kept) {
                    wrong.push(format!("{name}, {len} tokens, device {device}: {why}"));
                }
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// POOT-1711: a split from one token would send every step to the wide device, which never picks: the driver
/// and the capacity planner refuse it by name before anything is loaded or planned.
///
/// Mutation: drop the `wide_from` arm of `Placed::resolve`; both open.
#[test]
fn a_split_from_one_token_is_refused_by_name() {
    let handle = by_token_handle();
    let world = Rc::new(World::default());
    let from_one = Placement::ByStepWidth {
        wide_from: nz(1),
        wide: 0,
        narrow: 1,
    };
    let coordinator = coordinator_of_two_types(&world, false);
    let planned = Planner::new(
        Arc::clone(&handle),
        &coordinator.target_set(),
        from_one.clone(),
        coordinator.device_options(poot_graph_plan::CompileLimits::STANDARD),
    );
    assert!(
        matches!(
            planned.err(),
            Some(DriverError::InvalidOptions(InvalidOptions::WideFromOne))
        ),
        "the planner refuses a split from one token"
    );
    let refused = Driver::placed(
        Arc::clone(&handle),
        Box::new(coordinator),
        split_options(),
        from_one,
    )
    .expect_err("the driver refuses a split from one token");
    assert!(
        matches!(
            refused,
            DriverError::InvalidOptions(InvalidOptions::WideFromOne)
        ),
        "{refused}"
    );
    assert_eq!(
        refused.to_string(),
        "a width split from one token would send every step to the wide device, which never picks a token: the \
         narrow device runs a prompt's last token and every decode step, so the split starts at two tokens or more"
    );
}

/// POOT-1281: a wide device that declares widths counts rows times tokens, so a row bucket takes a width on it
/// only where their product is declared, and one row always, named or not; a step's prompt rows run on it in
/// the buckets that were prepared, and each row's result equals the rows stepped alone on one device over the
/// same pieces. The shapes name two rows only. Two sequences feed their 8-token prompts together: a piece of
/// four and one of three padded to four on the wide device, over widths {4} two one-row entries each, over
/// {4, 8} one two-row entry each; then the last token of both as one two-row step on the narrow device
/// (POOT-1711).
///
/// Mutations, each red: prepare every named bucket on the wide device (`ChunkPolicy::prepares` ignores the
/// declared widths): over {4} the two-row entry runs and the replay counts differ. Do not split a wide group
/// (`fit_row_buckets` returns it whole): over {4} the step asks for the unprepared two-row entry and is refused.
/// Walk only the named buckets (`ChunkPolicy::row_counts` adds no one-row bucket): over {4} no wide entry is
/// prepared at all and the step is refused.
#[test]
fn a_wide_device_declaring_widths_runs_its_rows_in_the_buckets_its_widths_take() {
    let handle = by_token_handle();
    let layout = paged_two();
    let prompts = [long_prompt(8), long_prompt(9)[1..].to_vec()];
    // Both sequences step their prompts together, or one at a time: the rows each step returned, and the
    // devices its entries replayed on, in order.
    let drive = |driver: &mut Driver<Serving>, together: bool, world: &World| {
        let seqs = prompts
            .each_ref()
            .map(|prompt| open_seq(driver, prompt, 4).0);
        let mut samplers = [Sampler::greedy(), Sampler::greedy()];
        let mut results = Vec::new();
        let mut orders = Vec::new();
        for upto in [4, 8, 8] {
            let before = world.order.borrow().len();
            let [first, second] = &mut samplers;
            let work = RowWork::Prefill { upto };
            let ran = if together {
                let mut rows = [
                    StepRow {
                        seq: seqs[0],
                        work,
                        sampler: first,
                    },
                    StepRow {
                        seq: seqs[1],
                        work,
                        sampler: second,
                    },
                ];
                driver.step(&mut rows).expect("the joint step runs")
            } else {
                vec![
                    step_alone(driver, seqs[0], work, first),
                    step_alone(driver, seqs[1], work, second),
                ]
            };
            results.extend(
                ran.into_iter()
                    .map(|result| (result.consumed, result.tokens)),
            );
            orders.push(world.order.borrow()[before..].to_vec());
        }
        (results, orders)
    };
    static TWO: [NonZeroUsize; 1] = [NonZeroUsize::MIN.saturating_add(1)];
    let two_rows = || ServingShapes {
        rows: &TWO,
        ..shapes_of(layout)
    };
    for (widths, wide_entries) in [(&[4][..], 2), (&[4, 8], 1)] {
        // Shared homes, so a step's replays are its entries alone.
        let (driver, world) = split_driver(&handle, true).expect("the split opens");
        let driver = declaring_widths(driver, 2, widths);
        let (reference, reference_world) = whole_in_pieces_of(&handle, &driver);
        let mut reference = reference.prepare(&two_rows()).unwrap();
        let (want, _) = drive(&mut reference, false, &reference_world);
        let mut driver = driver
            .prepare(&two_rows())
            .expect("the split over declared widths prepares");
        let (got, orders) = drive(&mut driver, true, &world);
        assert_eq!(got, want, "{widths:?}: each row as stepped alone");
        assert_eq!(
            got.iter()
                .map(|(consumed, _)| *consumed)
                .collect::<Vec<_>>(),
            [4, 4, 3, 3, 1, 1],
            "{widths:?}: the pieces"
        );
        assert_eq!(
            orders,
            [vec![0; wide_entries], vec![0; wide_entries], vec![1]],
            "{widths:?}: each step's entries by device"
        );
    }
}

/// The verify windows `driver` admits, as (rows, width), in order.
fn windows_of(driver: &Driver<Serving>) -> Vec<(usize, usize)> {
    let mut windows: Vec<(usize, usize)> = driver
        .caps()
        .expect("the driver published its capabilities")
        .windows
        .iter()
        .map(|window| (window.rows.get(), window.width.get()))
        .collect();
    windows.sort_unstable();
    windows
}

/// POOT-1711: a verify window picks at every position, so a width split runs it on the narrow device whatever
/// its width, and prepares it for the named rows alone, which the wide device's declared widths do not bound:
/// both the windows a caller names and the window a prompt-lookup policy verifies in. The shapes name two rows
/// and a window of four positions, a width the wide device declares; a window step of one row replays on the
/// narrow device alone and picks the one device's tokens.
///
/// Mutation: let `runs_wide` ignore the logits; the windows are bound by the wide device's widths (over {4} the
/// one-row window replaces the two-row one) and the window step replays on device 0.
#[test]
fn a_splits_verify_windows_are_the_narrow_devices_whatever_their_width() {
    static TWO: [NonZeroUsize; 1] = [NonZeroUsize::MIN.saturating_add(1)];
    static FOUR: [NonZeroUsize; 1] = [NonZeroUsize::MIN.saturating_add(3)];
    let handle = by_token_handle();
    let shapes = |windows: &'static [NonZeroUsize]| ServingShapes {
        rows: &TWO,
        windows,
        ..shapes_of(paged_two())
    };
    // Shared homes, so a step's replays are its entries alone.
    let split_over = |draft: DraftPolicy, widths: &[usize]| {
        let world = Rc::new(World::default());
        let driver = Driver::placed(
            Arc::clone(&handle),
            Box::new(coordinator_of_two_types(&world, true)),
            DriverOptions {
                draft,
                ..split_options()
            },
            split(),
        )
        .expect("the split opens");
        (declaring_widths(driver, 2, widths), world)
    };
    let prepared = |draft: DraftPolicy, windows: &'static [NonZeroUsize], widths: &[usize]| {
        let driver = split_over(draft, widths)
            .0
            .prepare(&shapes(windows))
            .expect("the split over declared widths prepares");
        windows_of(&driver)
    };
    for widths in [&[4][..], &[4, 8]] {
        assert_eq!(
            prepared(DraftPolicy::Off, &FOUR, widths),
            [(2, 4)],
            "the named windows over {widths:?}"
        );
        let lookup = DraftPolicy::PromptLookup {
            ngram: nz(2),
            k: nz(3),
        };
        assert_eq!(
            prepared(lookup, &[], widths),
            [(2, 4)],
            "the policy's window over {widths:?}"
        );
    }

    // A window step after the prompt: its picks, and the devices its entry replayed on.
    let window_step = |driver: &mut Driver<Serving>, world: &World| {
        let (seq, _) = open_seq(driver, &long_prompt(8), 8);
        let mut sampler = Sampler::greedy();
        let mut picked = Vec::new();
        while picked.is_empty() {
            picked = step_alone(driver, seq, RowWork::Prefill { upto: 8 }, &mut sampler).tokens;
        }
        driver.commit(seq, 1, &mut sampler).expect("commit");
        let before = world.order.borrow().len();
        let ahead = [1u32, 2, 3];
        let work = RowWork::Decode { ahead: &ahead };
        let picks = step_alone(driver, seq, work, &mut sampler).tokens;
        (picks, world.order.borrow()[before..].to_vec())
    };
    let (driver, world) = split_over(DraftPolicy::Off, &[4]);
    let (reference, reference_world) = whole_in_pieces_of(&handle, &driver);
    let (want, _) = window_step(
        &mut reference.prepare(&shapes(&FOUR)).unwrap(),
        &reference_world,
    );
    assert_eq!(want.len(), 4, "a pick at every position of the window");
    let (got, order) = window_step(&mut driver.prepare(&shapes(&FOUR)).unwrap(), &world);
    assert_eq!(
        (got, order),
        (want, vec![1]),
        "the window's picks, on the narrow device"
    );
}

/// POOT-1711: the heads a split's steps pick through are the narrow device's alone. Prepared with one drawing
/// head, it lists that head alone, not the greedy one its wide entries carry. One step of a decode row that
/// draws and a row feeding the earlier piece of its prompt runs the piece on the wide device under that greedy
/// head, whatever the step's picking rows ask for; and a greedy row picks through the drawing head on the
/// narrow device. Each row's picks equal the one device's over the same pieces.
///
/// Mutations, each red: collect the wide entries' heads in `refresh_caps` (the caps list the greedy head, which
/// the greedy row then asks for on the narrow device, where none is prepared); run every group of a step under
/// the step's one head (`run_rows`), and the wide group asks for the drawing head, prepared on no wide shape.
#[test]
fn a_splits_picks_go_through_the_narrow_devices_heads_alone() {
    let handle = by_token_handle();
    let drawn = || Sampler::new(1.0, 0, 1.0, 5);
    let heads = [EntrySuffix::serving(&drawn())];
    let shapes = || ServingShapes {
        heads: &heads,
        ..shapes_of(paged_two())
    };
    // The first sequence decodes while the second prefills; then the second picks greedily.
    let drive = |driver: &mut Driver<Serving>, together: bool, world: &World| {
        let (a, _) = open_seq(driver, &long_prompt(8), 4);
        let (b, _) = open_seq(driver, &long_prompt(9)[1..], 4);
        let (mut sampler_a, mut sampler_b) = (drawn(), Sampler::greedy());
        let mut first = Vec::new();
        while first.is_empty() {
            let work = RowWork::Prefill { upto: 8 };
            first = step_alone(driver, a, work, &mut sampler_a).tokens;
        }
        driver.commit(a, 1, &mut sampler_a).expect("commit");
        let before = world.order.borrow().len();
        let decode = RowWork::Decode { ahead: &[] };
        let piece = RowWork::Prefill { upto: 8 };
        let mut picked = if together {
            let mut rows = [
                StepRow {
                    seq: a,
                    work: decode,
                    sampler: &mut sampler_a,
                },
                StepRow {
                    seq: b,
                    work: piece,
                    sampler: &mut sampler_b,
                },
            ];
            let mut ran = driver.step(&mut rows).expect("the mixed step runs");
            ran.drain(..)
                .map(|result| result.tokens)
                .collect::<Vec<_>>()
        } else {
            vec![
                step_alone(driver, a, decode, &mut sampler_a).tokens,
                step_alone(driver, b, piece, &mut sampler_b).tokens,
            ]
        };
        let order = world.order.borrow()[before..].to_vec();
        let mut greedy = Vec::new();
        while greedy.is_empty() {
            greedy = step_alone(driver, b, piece, &mut sampler_b).tokens;
        }
        picked.push(greedy);
        (picked, order)
    };

    // Shared homes, so a step's replays are its entries alone.
    let (driver, world) = split_driver(&handle, true).expect("the split opens");
    let (reference, reference_world) = whole_in_pieces_of(&handle, &driver);
    let mut reference = reference.prepare(&shapes()).expect("one device prepares");
    let (want, _) = drive(&mut reference, false, &reference_world);
    assert_eq!(
        want.iter().map(Vec::len).collect::<Vec<_>>(),
        [1, 0, 1],
        "the decode picks, the earlier piece does not, the prompt's end does"
    );

    let mut driver = driver.prepare(&shapes()).expect("the split prepares");
    let EntrySuffix::Sample(draw) = heads[0] else {
        unreachable!("a sampled row's head")
    };
    let caps = driver
        .caps()
        .expect("the driver published its capabilities");
    assert_eq!(caps.heads.suffix, [draw]);
    let (got, order) = drive(&mut driver, true, &world);
    assert_eq!(got, want, "each row as stepped alone on one device");
    assert_eq!(
        order,
        [1, 0],
        "the decode row on the narrow device first, then the earlier piece on the wide one"
    );
}

/// F4: when the second direction's handoff entry fails to load, the first direction's retention is dropped
/// with the executable: a retry would otherwise count it twice. Here the wide device loads the two kernels of
/// the first direction's stage and refuses the second direction's.
/// Mutation: keep the holds (`prepare_handoffs` does not drop them); the driver retains bytes and the row
/// goes red.
#[test]
fn a_handoff_entry_that_fails_to_load_leaves_nothing_retained() {
    let handle = by_token_handle();
    let world = Rc::new(World::default());
    let wide = Interp {
        loads_before_refusing: Some(2),
        ..interp(&world, 0)
    };
    let coordinator = Coordinator::new(vec![
        CoordinatorDevice::new(DeviceId(0), wide),
        CoordinatorDevice::new(DeviceId(1), other_interp(&world, 1, false)),
    ])
    .unwrap();
    let driver = Driver::placed(
        Arc::clone(&handle),
        Box::new(coordinator),
        split_options(),
        split(),
    )
    .expect("the split opens");
    let refused = driver
        .prepare(&serving())
        .expect_err("the wide device refuses the second handoff entry");
    assert!(
        matches!(refused.error, DriverError::Device(_)),
        "{}",
        refused.error
    );
    assert_eq!(refused.driver.retained_bytes(), 0, "no retention is left");
    assert_eq!(refused.driver.prepared_entries(), 0);
}

/// F5: the homes of a split are planned for one KV layout. A `prepare` that was refused leaves them loaded,
/// and a second over another layout is refused with the layout error every driver gives, not run over homes
/// of the wrong shape. Mutation: drop the layout comparison in `base_exe`; the second `prepare` goes on over
/// the old homes and the row goes red.
#[test]
fn a_second_prepare_over_another_layout_is_refused_after_a_refused_one() {
    let handle = by_token_handle();
    let world = Rc::new(World::default());
    let wide = Target::Gpu {
        backend: Backend::Nvptx,
        caps: DeviceCaps {
            memory_budget_bytes: Some(1 << 30),
            max_grid: [1, 1, 1],
            ..DeviceCaps::ptx_default()
        },
    };
    let driver = Driver::placed(
        Arc::clone(&handle),
        Box::new(coordinator_with_wide(&world, wide)),
        split_options(),
        split(),
    )
    .expect("the split opens");
    let first = driver
        .prepare(&serving())
        .expect_err("the wide entry is refused");
    let second = first
        .driver
        .prepare(&paged_serving())
        .expect_err("the homes were planned for the contiguous layout");
    assert!(
        matches!(
            second.error,
            DriverError::InvalidOptions(InvalidOptions::LayoutChanged)
        ),
        "{}",
        second.error
    );
}

/// F6: a sequence opened in a slot a finished sequence used finds its row current on both devices, so the
/// wide step that starts it runs no handoff, though the earlier sequence's last step wrote the row on the
/// narrow device. Mutation: admit without `reset_row` (`admitted_to_homes`); the row is stale on the wide
/// device, a handoff runs and the row goes red.
#[test]
fn a_sequence_opened_in_a_used_slot_runs_no_handoff_for_the_old_rows() {
    let handle = by_token_handle();
    let layout = paged_two();
    let (driver, _) = split_driver(&handle, false).expect("the split opens");
    let mut driver = driver
        .prepare(&shapes_of(layout))
        .expect("the paged split prepares");
    let prompt = long_prompt(12);
    let mut sampler = Sampler::greedy();
    let (first, _) = open_seq(&mut driver, &prompt, 4);
    let mut work = RowWork::Prefill { upto: prompt.len() };
    for _ in 0..2 {
        // A prompt that ends, then one decode step, on the narrow device.
        let mut result = step_alone(&mut driver, first, work, &mut sampler);
        while result.tokens.is_empty() {
            result = step_alone(&mut driver, first, work, &mut sampler);
        }
        driver.commit(first, 1, &mut sampler).expect("commit");
        work = RowWork::Decode { ahead: &[] };
    }
    let used = driver.state.seqs[&first].slot;
    driver.release(first, Release::Finished).expect("release");
    assert!(
        driver.handoff_stats().runs > 0,
        "the narrow step handed off"
    );

    let (second, _) = open_seq(&mut driver, &prompt, 4);
    assert_eq!(driver.state.seqs[&second].slot, used, "the slot is reused");
    let before = driver.handoff_stats().runs;
    let mut sampler = Sampler::greedy();
    step_alone(
        &mut driver,
        second,
        RowWork::Prefill { upto: prompt.len() },
        &mut sampler,
    );
    assert_eq!(
        driver.handoff_stats().runs,
        before,
        "the wide device starts a fresh sequence from rows both devices hold"
    );
}

/// POOT-1281: a prompt piece padded to a declared width is prepared at that width for a request that carries
/// inputs too, since that is the width its step asks for. A three-token prompt over widths {4} is its first two
/// tokens padded to four and its last on the narrow device.
///
/// Mutation: key the carried entries by the piece's own tokens (`prepare_carried` without `piece_key`); the
/// carried entry is prepared at width 2, which no step asks for.
#[test]
fn a_padded_piece_with_carried_inputs_is_prepared_at_the_width_its_step_runs() {
    let handle = qwen2_handle();
    let carried = handle.carriable_inputs();
    assert!(!carried.is_empty(), "the fixture reads carriable inputs");
    let (driver, _) = split_driver(&handle, false).expect("the split opens");
    let shapes = ServingShapes {
        warm: Warm::Prompts(&[3]),
        ..paged_serving()
    };
    let mut driver = declaring_widths(driver, 2, &[4])
        .prepare(&shapes)
        .expect("the split prepares");
    driver
        .prepare_carried(&shapes, &carried)
        .expect("the carried entries prepare");
    let widths: BTreeSet<usize> = driver
        .ledger
        .entries
        .keys()
        .filter(|key| !key.carried.is_empty())
        .map(|key| key.shape.tokens.get())
        .collect();
    assert_eq!(widths, BTreeSet::from([1, 4]));
}

/// POOT-1281: a routed-expert pool that shrinks the prefill chunk keeps the wide device's declared widths: a
/// Mixtral whose pool serves one token a step cannot feed a wide device that declares width 4 alone, and says
/// so.
///
/// Mutation: rebuild the chunk policy without the split (`with_expert_pool` keeps `ChunkPolicy::new`'s); the pool
/// is accepted and the wide device would be fed a width it does not compile.
#[test]
fn an_expert_pool_under_a_split_keeps_the_wide_devices_declared_widths() {
    let handle = mixtral_handle();
    let world = Rc::new(World::default());
    let driver = Driver::placed(
        handle,
        Box::new(coordinator_with_wide(&world, vpu_declaring(&[4]))),
        device_options(8, 32),
        split(),
    )
    .expect("the split opens");
    let Err(refused) = driver.with_expert_pool(nz(3)) else {
        panic!("no declared width fits a one-token chunk");
    };
    assert!(
        matches!(
            refused,
            DriverError::InvalidOptions(InvalidOptions::NoStepWidth { wide_from: 2, .. })
        ),
        "{refused}"
    );
}

/// A planner for the split rows' placement over `coordinator`'s own devices.
fn split_planner(handle: &Arc<ModelHandle>, coordinator: &Coordinator) -> Planner {
    Planner::for_executor(
        Arc::clone(handle),
        coordinator,
        split(),
        poot_graph_plan::CompileLimits::STANDARD,
    )
    .expect("a split planner")
}

/// POOT-1281: the capacity planner plans a width split. Its footprint holds on each device what the prepared
/// split holds there, and the host staging of the handoffs between the two devices, which the recording devices
/// state the host's capacity for; the fit holds the host's memory to what the devices allocate there and the
/// staging together.
///
/// Mutations, each red: admit no recording device in `Coordinator::admit_memory` (the planned handoff's staging
/// has no host capacity and planning is refused); give the planning device no host size in its topology (the
/// same); leave the staging out of the planned footprint.
#[test]
fn the_planner_plans_a_width_split_with_its_host_staging() {
    let handle = by_token_handle();
    let world = Rc::new(World::default());
    let coordinator = coordinator_of_two_types(&world, false);
    let planned = split_planner(&handle, &coordinator)
        .plan(split_options(), &serving(), &[])
        .expect("the split plans");
    let real = Driver::placed(
        Arc::clone(&handle),
        Box::new(coordinator),
        split_options(),
        split(),
    )
    .expect("the split opens")
    .prepare(&serving())
    .expect("the split prepares");
    let staging = real.live_host_staging();
    assert!(staging > 0, "the handoffs stage through the host");
    assert_eq!(planned.footprint.host_staging(), staging);
    let owned = |role: &(BufferRole, u64)| role.0 != BufferRole::Staging && role.1 > 0;
    for (device, live) in real.live_device_bytes() {
        let mut live: Vec<_> = live.into_iter().filter(owned).collect();
        let mut plan: Vec<_> = planned
            .footprint
            .role_bytes(device)
            .expect("bytes")
            .into_iter()
            .filter(owned)
            .collect();
        live.sort_by_key(|&(role, _)| format!("{role:?}"));
        plan.sort_by_key(|&(role, _)| format!("{role:?}"));
        assert_eq!(plan, live, "{device:?}: planned against prepared");
    }
    let ledger = Ledger::default();
    assert_eq!(
        verify_prepared(
            &planned.footprint,
            &real.live_device_bytes(),
            staging,
            &Budget::observed(&real.observation(), 0),
            &ledger
        ),
        Ok(())
    );
    // Both devices are in the host's memory, which must hold their bytes and the staging.
    let devices = [DeviceId(0), DeviceId(1)];
    let need = devices.iter().fold(staging, |sum, &device| {
        sum + planned.footprint.device_bytes(device).expect("bytes")
    });
    let roomy = DeviceBudget::Known {
        bytes: u64::MAX,
        reserve: 0,
    };
    let budget = |host| {
        Budget::new()
            .with(devices[0], roomy)
            .with(devices[1], roomy)
            .with_host(&devices, Some(host))
    };
    assert_eq!(budget(need).admit(&planned.footprint, &ledger), Ok(()));
    assert_eq!(
        budget(need - 1).admit(&planned.footprint, &ledger),
        Err(CapacityRefusal::OverHost {
            required: need,
            charged: 0,
            available: need - 1,
        })
    );
}

/// Two devices of `domain` on a host of `host` bytes, rank `r` stating a budget of `budgets[r]` bytes.
fn two_budgeted(domain: MemoryDomain, host: u64, budgets: [u64; 2]) -> TargetSet {
    let device = |rank: u32| {
        let mut device = target();
        gpu_caps_mut(&mut device).memory_budget_bytes = Some(budgets[rank as usize]);
        let topology = MemoryTopology::unmeasured(domain).on_host_of(Queried::Known(host));
        (DeviceId(rank), device, topology)
    };
    TargetSet::new(vec![device(0), device(1)]).expect("two devices")
}

/// Fit the candidates `domain`, each the options `options` makes of it, over a planner of `placement` on
/// `targets`, with a budget that admits any footprint: only planning refuses. Returns the candidate chosen and why
/// each before it was passed over.
fn fitted_past_planning(
    handle: &Arc<ModelHandle>,
    targets: &TargetSet,
    placement: Placement,
    domain: &[usize],
    options: impl Fn(usize) -> DriverOptions,
) -> (usize, Vec<CapacityRefusal>) {
    let planner = Planner::new(
        Arc::clone(handle),
        targets,
        placement,
        poot_graph_plan::DeviceOptions::none_for(targets),
    )
    .expect("a planner");
    let roomy = DeviceBudget::Known {
        bytes: u64::MAX,
        reserve: 0,
    };
    let fitted = fit(
        domain,
        |&candidate| planner.plan(options(candidate), &serving(), &[]),
        || {
            Budget::new()
                .with(DeviceId(0), roomy)
                .with(DeviceId(1), roomy)
                .with_host(&[], Some(u64::MAX))
        },
    )
    .unwrap_or_else(|error| panic!("a smaller candidate fits: {error:?}"));
    (
        fitted.chosen,
        fitted
            .rejected
            .into_iter()
            .map(|rejected| rejected.why)
            .collect(),
    )
}

/// The split options at `capacity` positions.
fn at_capacity(capacity: usize) -> DriverOptions {
    DriverOptions {
        capacity: nz(capacity),
        ..split_options()
    }
}

/// POOT-1281: a candidate of a width split that planning cannot hold, in the host's memory or within one device's
/// budget, is passed over and a smaller one fits. At 64 positions the split's state homes alone pass a 2000-byte
/// host; at 32 the homes pass nothing and a compiled entry does.
///
/// Mutations, each red: end the search at the homes' refusal; end it at a compiled entry's.
#[test]
fn a_split_candidate_planning_cannot_hold_is_passed_over() {
    let handle = by_token_handle();
    let small_host = two_budgeted(MemoryDomain::Host, 2000, [1 << 30, 1 << 30]);
    let (chosen, refused) =
        fitted_past_planning(&handle, &small_host, split(), &[64, 32, 8], at_capacity);
    assert_eq!(chosen, 8, "{refused:?}");
    assert!(
        matches!(
            refused[..],
            [
                CapacityRefusal::Planning(AccountingError::CapacityExceeded {
                    domain: DomainKey::Host,
                    capacity: 2000,
                    ..
                }),
                CapacityRefusal::Planning(AccountingError::CapacityExceeded {
                    domain: DomainKey::Host,
                    capacity: 2000,
                    ..
                }),
            ]
        ),
        "{refused:?}"
    );

    let small_narrow = two_budgeted(MemoryDomain::Host, 1 << 40, [1 << 30, 2000]);
    let (chosen, refused) =
        fitted_past_planning(&handle, &small_narrow, split(), &[64, 32], at_capacity);
    assert_eq!(chosen, 32, "{refused:?}");
    assert!(
        matches!(
            refused[..],
            [CapacityRefusal::Planning(
                AccountingError::DeviceCapacityExceeded {
                    device: DeviceId(1),
                    usable: 2000,
                    ..
                }
            )]
        ),
        "{refused:?}"
    );
}

/// POOT-1281: a pipeline candidate whose stage passes its device's budget at planning is passed over: a prefill
/// chunk of eight tokens does not fit the first device, one of one token does.
///
/// Mutation: end the search at a compiled entry's refusal.
#[test]
fn a_pipeline_candidate_planning_cannot_hold_is_passed_over() {
    let targets = two_budgeted(MemoryDomain::Local, 1 << 40, [320, 1 << 30])
        .with_peer_group(&[DeviceId(0), DeviceId(1)]);
    let (chosen, refused) =
        fitted_past_planning(&handle(), &targets, pipeline(), &[8, 1], |chunk| {
            DriverOptions {
                prefill_chunk: nz(chunk),
                ..options()
            }
        });
    assert_eq!(chosen, 1, "{refused:?}");
    assert!(
        matches!(
            refused[..],
            [CapacityRefusal::Planning(
                AccountingError::CapacityExceeded {
                    domain: DomainKey::Device(DeviceId(0)),
                    capacity: 320,
                    ..
                }
            )]
        ),
        "{refused:?}"
    );
}

/// POOT-1281: a tensor-parallel candidate whose rank passes its device's budget at planning is passed over.
///
/// Mutation: end the search at a compiled entry's refusal.
#[test]
fn a_tensor_candidate_planning_cannot_hold_is_passed_over() {
    let targets = two_budgeted(MemoryDomain::Local, 1 << 40, [1 << 30, 1200])
        .with_peer_group(&[DeviceId(0), DeviceId(1)]);
    let (chosen, refused) = fitted_past_planning(
        &by_token_handle(),
        &targets,
        tensor(),
        &[64, 8],
        at_capacity,
    );
    assert_eq!(chosen, 8, "{refused:?}");
    assert!(
        matches!(
            refused[..],
            [CapacityRefusal::Planning(
                AccountingError::CapacityExceeded {
                    domain: DomainKey::Device(DeviceId(1)),
                    capacity: 1200,
                    ..
                }
            )]
        ),
        "{refused:?}"
    );
}

/// POOT-1281: over a split with a discrete GPU, the host's memory is held to what the devices in it put there and
/// the staging (above its 8 GiB reserve), never to what the discrete one holds in memory of its own: a host that
/// can give exactly that much admits the planned split.
///
/// Mutation: observe every device as in the host's memory (`Observation::of` drops the domain filter); the discrete
/// device's bytes are held to the host and the split is refused.
#[test]
fn a_discrete_devices_own_bytes_are_not_held_to_the_hosts_memory() {
    let handle = by_token_handle();
    let world = Rc::new(World::default());
    let discrete = Interp {
        local: true,
        ..other_interp(&world, 1, false)
    };
    let coordinator = Coordinator::new(vec![
        CoordinatorDevice::new(DeviceId(0), interp(&world, 0)),
        CoordinatorDevice::new(DeviceId(1), discrete),
    ])
    .expect("the two devices form a coordinator");
    let planned = split_planner(&handle, &coordinator)
        .plan(split_options(), &serving(), &[])
        .expect("the split plans");
    let bytes = |device| planned.footprint.device_bytes(device).expect("bytes");
    assert!(bytes(DeviceId(1)) > 0, "the discrete device holds bytes");
    let mut observed = Observation::of(&coordinator);
    let host = observed.host.as_mut().expect("a coordinator");
    host.free_bytes = Some((8 << 30) + bytes(DeviceId(0)) + planned.footprint.host_staging());
    assert_eq!(
        Budget::observed(&observed, 0).admit(&planned.footprint, &Ledger::default()),
        Ok(())
    );
}

/// POOT-1281 / POOT-1713: the opener refuses a split whose two devices each have memory of their own when at
/// least one reports no physical PCI address (both unknown, wide known / narrow unknown, or wide unknown /
/// narrow known), naming both; with one of them in the host's memory the split is assembled even without PCI.
///
/// Mutation: assemble two `Local` devices without requiring known `pci_address` on both; the unknown-identity
/// splits open and this row goes red.
#[test]
fn a_split_over_two_devices_with_memory_of_their_own_is_refused_by_name() {
    let gpu = PciAddress {
        domain: 0,
        bus: 0x01,
        device: 0,
        function: 0,
    };
    let assembled =
        |wide_local: bool, wide_pci: Queried<PciAddress>, narrow_pci: Queried<PciAddress>| {
            let world = Rc::new(World::default());
            let wide = Interp {
                local: wide_local,
                pci_address: wide_pci,
                ..interp(&world, 0)
            };
            let narrow = Interp {
                local: true,
                pci_address: narrow_pci,
                ..other_interp(&world, 1, false)
            };
            assemble_split(
                &WidthSplit {
                    wide: BackendChoice::Ptx,
                    wide_step_widths: StepWidths::NONE,
                    wide_blob_cache: None,
                    narrow: BackendChoice::Vulkan,
                    wide_from: nz(2),
                },
                [
                    CoordinatorDevice::new(DeviceId(0), wide),
                    CoordinatorDevice::new(DeviceId(1), narrow),
                ],
                TimingOptions::CountersOnly,
            )
            .map(|(_, placement)| placement)
        };
    for (wide_pci, narrow_pci) in [
        (Queried::Unknown, Queried::Unknown),
        (Queried::Known(gpu), Queried::Unknown),
        (Queried::Unknown, Queried::Known(gpu)),
    ] {
        match assembled(true, wide_pci, narrow_pci) {
            Err(DriverError::InvalidOptions(refused)) => assert_eq!(
                refused,
                InvalidOptions::SplitOverTwoOwnMemories {
                    wide: "ptx",
                    narrow: "vulkan",
                }
            ),
            other => panic!(
                "expected the split refused for ({wide_pci:?}, {narrow_pci:?}), got {other:?}"
            ),
        }
    }
    assert_eq!(
        assembled(false, Queried::Unknown, Queried::Unknown)
            .expect("one device in the host's memory"),
        split()
    );
}

/// POOT-1713: a width split over two discrete GPUs (`MemoryDomain::Local`) whose reported `PciAddress`es
/// differ is admitted by `assemble_split`, budgeted independently against each GPU's own VRAM pool (never
/// capped to one GPU or charged to host RAM), and runs prompt prefill on the wide GPU with one handoff to
/// decode on the narrow GPU.
///
/// Mutation: refuse every two-`Local` split regardless of `pci_address` (pre-POOT-1713 behavior); `assemble_split`
/// returns `SplitOverTwoOwnMemories` and this row goes red.
#[test]
fn a_split_over_two_distinct_discrete_gpus_is_admitted_and_budgeted_independently() {
    let gpu_a = PciAddress {
        domain: 0,
        bus: 0x01,
        device: 0,
        function: 0,
    };
    let gpu_b = PciAddress {
        domain: 0,
        bus: 0x41,
        device: 0,
        function: 0,
    };
    let handle = by_token_handle();
    let world = Rc::new(World::default());
    let wide = Interp {
        local: true,
        pci_address: Queried::Known(gpu_a),
        ..interp(&world, 0)
    };
    let narrow = Interp {
        local: true,
        pci_address: Queried::Known(gpu_b),
        ..other_interp(&world, 1, false)
    };
    let (group, placement) = assemble_split(
        &WidthSplit {
            wide: BackendChoice::Ptx,
            wide_step_widths: StepWidths::NONE,
            wide_blob_cache: None,
            narrow: BackendChoice::Vulkan,
            wide_from: nz(2),
        },
        [
            CoordinatorDevice::new(DeviceId(0), wide),
            CoordinatorDevice::new(DeviceId(1), narrow),
        ],
        TimingOptions::CountersOnly,
    )
    .expect("two discrete GPUs with distinct PCI addresses must be admitted");
    assert_eq!(placement, split());

    let planned = Planner::for_executor(
        Arc::clone(&handle),
        &*group,
        placement.clone(),
        poot_graph_plan::CompileLimits::STANDARD,
    )
    .expect("a split planner")
    .plan(split_options(), &serving(), &[])
    .expect("the two-discrete split plans");
    let d0_bytes = planned
        .footprint
        .device_bytes(DeviceId(0))
        .expect("d0 bytes");
    let d1_bytes = planned
        .footprint
        .device_bytes(DeviceId(1))
        .expect("d1 bytes");
    assert!(
        d0_bytes > 0 && d1_bytes > 0,
        "both discrete GPUs hold bytes"
    );

    // Each discrete GPU gets its own independent VRAM budget: sizing each GPU's free VRAM to `max(d0, d1)`
    // leaves `combined = d0 + d1 > max(d0, d1)`, which admits only because the two PCI addresses differ.
    // Host free memory covers only host staging plus its 8 GiB reserve, never either discrete GPU's VRAM.
    let per_gpu = d0_bytes.max(d1_bytes);
    let mut observed = Observation::of(&*group);
    for dev in &mut observed.devices {
        dev.free_bytes = Some(per_gpu);
    }
    observed.host.as_mut().expect("a coordinator").free_bytes =
        Some((8 << 30) + planned.footprint.host_staging());
    let budget = Budget::observed(&observed, 0);
    assert_eq!(
        budget.together(&[DeviceId(0), DeviceId(1)]),
        Some(2 * per_gpu),
        "distinct PCI discrete GPUs must sum their independent VRAM budgets"
    );
    assert_eq!(budget.admit(&planned.footprint, &Ledger::default()), Ok(()));

    let mut driver = Driver::placed(handle, group, split_options(), placement)
        .expect("placed driver over two distinct discrete GPUs")
        .serve(AdmittedKvLayout::Contiguous);
    let _ = run(&mut driver, vec![1, 2, 3, 4], 3);
    assert_eq!(
        driver.handoff_stats().runs,
        1,
        "prefill ran on the wide GPU and handed off once to the narrow GPU"
    );
}

/// POOT-1713: a width split naming the same physical discrete GPU twice (`MemoryDomain::Local`, identical
/// `PciAddress`) is admitted by `assemble_split` and budgeted once against that single physical GPU's VRAM
/// pool: `Budget::together` caps to one pool rather than doubling it, and `Budget::admit` refuses when the
/// combined footprint across both handles exceeds that single pool by even one byte (`OverSharedDevice`) while
/// each handle individually fits.
///
/// Mutation: omit `shared_devices` from `Budget::observed` (or leave `pci_address` unknown); either the split
/// is refused before budgeting, or `together` doubles the pool and `admit` passes at `combined - 1`.
#[test]
fn a_split_naming_one_discrete_gpu_twice_is_budgeted_once_against_its_vram_pool() {
    let gpu = PciAddress {
        domain: 0,
        bus: 0x01,
        device: 0,
        function: 0,
    };
    let handle = by_token_handle();
    let world = Rc::new(World::default());
    let wide = Interp {
        local: true,
        pci_address: Queried::Known(gpu),
        ..interp(&world, 0)
    };
    let narrow = Interp {
        local: true,
        pci_address: Queried::Known(gpu),
        ..other_interp(&world, 1, false)
    };
    let (group, placement) = assemble_split(
        &WidthSplit {
            wide: BackendChoice::Vulkan,
            wide_step_widths: StepWidths::NONE,
            wide_blob_cache: None,
            narrow: BackendChoice::Wgpu,
            wide_from: nz(2),
        },
        [
            CoordinatorDevice::new(DeviceId(0), wide),
            CoordinatorDevice::new(DeviceId(1), narrow),
        ],
        TimingOptions::CountersOnly,
    )
    .expect("two handles on one discrete GPU with known PCI identity are admitted and pooled");
    assert_eq!(placement, split());

    let planned = Planner::for_executor(
        Arc::clone(&handle),
        &*group,
        placement,
        poot_graph_plan::CompileLimits::STANDARD,
    )
    .expect("a split planner")
    .plan(split_options(), &serving(), &[])
    .expect("the same-GPU split plans");
    let d0_bytes = planned
        .footprint
        .device_bytes(DeviceId(0))
        .expect("d0 bytes");
    let d1_bytes = planned
        .footprint
        .device_bytes(DeviceId(1))
        .expect("d1 bytes");
    let combined = d0_bytes + d1_bytes;
    assert!(d0_bytes > 0 && d1_bytes > 0);
    assert!(combined > d0_bytes && combined > d1_bytes);

    let budget_at = |free_vram: u64| {
        let mut observed = Observation::of(&*group);
        for dev in &mut observed.devices {
            dev.free_bytes = Some(free_vram);
        }
        observed.host.as_mut().expect("a coordinator").free_bytes =
            Some((8 << 30) + planned.footprint.host_staging());
        Budget::observed(&observed, 0)
    };

    let exact = budget_at(combined);
    assert_eq!(
        exact.together(&[DeviceId(0), DeviceId(1)]),
        Some(combined),
        "two handles on one discrete GPU must not double its VRAM budget"
    );
    assert_eq!(exact.admit(&planned.footprint, &Ledger::default()), Ok(()));

    let short = budget_at(combined - 1);
    assert_eq!(
        short.together(&[DeviceId(0), DeviceId(1)]),
        Some(combined - 1)
    );
    assert_eq!(
        short.admit(&planned.footprint, &Ledger::default()),
        Err(CapacityRefusal::OverSharedDevice {
            pci: gpu,
            required: combined,
            charged: 0,
            available: combined - 1,
        })
    );
}

/// An Intel NPU (NPU4) configured for steps of `widths`, under a narrowing contract. SYNTHETIC: a made-up
/// compiler version and budget, not a device measurement.
fn vpu_declaring(widths: &[usize]) -> Target {
    let caps = VpuCaps {
        target: VpuTargetId::Npu4,
        compiler: Queried::Known(VendorCompilerId { major: 8, minor: 3 }),
        memory_budget_bytes: Queried::Known(1 << 30),
        narrowing: Some(NarrowingContract::new(10_000, 65_504)),
        step_widths: StepWidths::new(widths.iter().copied()).expect("powers of two"),
    };
    Target::Npu(NpuTarget::Vpu {
        target: caps.target,
        caps,
    })
}

/// A one-layer Qwen2 of the shipped tracer over F32 weights: a model whose step the Intel NPU lowers under a
/// narrowing contract, with a vocabulary the fake family's text services cover.
fn qwen2_handle() -> Arc<ModelHandle> {
    let dense = Dense::new(Family::Qwen2)
        .vocab(VOCAB)
        .dims(64, 128, 1)
        .heads(4, 2)
        .max_positions(64);
    let store = dense.store(
        Projections::Bf16,
        DType::F32,
        Some(&|_, shape| vec![0.01; shape.iter().product()]),
    );
    let config = dense.config();
    let raw = RawConfig::HfJson {
        config: &config,
        generation: None,
        preprocessor: None,
    };
    let registry = Registry::builtin().expect("the built-in families");
    Arc::new(
        ModelHandle::from_checkpoint(&raw, store, &registry, |_| Ok(tiny_text()))
            .expect("the Qwen2 fixture loads"),
    )
}

/// `shapes` of a width split over the Intel NPU `target` as the wide device, planned: the NPU's programs its
/// own lowering and region loader compile; without `loaders` the planner is given none.
fn planned_over_npu(
    target: Target,
    shapes: &ServingShapes<'_>,
    loaders: bool,
) -> Result<CandidatePlan, CandidatePlanError> {
    let handle = qwen2_handle();
    let world = Rc::new(World::default());
    let npu = Interp {
        declared: Some(target),
        loader: Some(Rc::new(VpuRegionLoader::new(VpuTargetId::Npu4))),
        ..interp(&world, 0)
    };
    let coordinator = Coordinator::new(vec![
        CoordinatorDevice::new(DeviceId(0), npu),
        CoordinatorDevice::new(DeviceId(1), other_interp(&world, 1, false)),
    ])
    .expect("the two devices form a coordinator");
    let planner = if loaders {
        split_planner(&handle, &coordinator)
    } else {
        // The set and compile facts alone, as a caller with no executor to take loaders from states them.
        Planner::new(
            Arc::clone(&handle),
            &coordinator.target_set(),
            split(),
            coordinator.device_options(poot_graph_plan::CompileLimits::STANDARD),
        )
        .expect("a split planner")
    };
    planner.plan(split_options(), shapes, &[])
}

/// The split rows' contiguous shapes with the full logits head.
fn npu_shapes() -> ServingShapes<'static> {
    ServingShapes {
        heads: &[EntrySuffix::Logits],
        ..serving()
    }
}

/// The planner's refusal of an equation `refused` carries, as the driver states it.
fn plan_refusal(refused: &CandidatePlanError) -> &Refusal {
    let CandidatePlanError::Driver(DriverError::Unsupported(Unsupported::Plan(refusal))) = refused
    else {
        panic!("{refused:?}")
    };
    refusal
}

/// POOT-1281: over a real Intel NPU target, which compiles only the step widths it is configured for and
/// refuses any other with `StepWidth`, a split feeds it those widths alone and plans: its prompt pieces at 4, its
/// narrower ones on the other device, and the handoffs between them staged through the host. The NPU's programs
/// are compiled by its own lowering and region loader.
///
/// Mutations, each red: feed the wide device the driver's own pieces (`ChunkPolicy::admitted_pieces` ignores
/// `wide`), and a width of 2 reaches the NPU, which refuses it with `StepWidth`; plan an executor's devices without
/// their region loaders (`Planner::for_executor` records none), and the NPU's regions are refused for want of one.
#[test]
fn a_split_over_the_intel_npu_feeds_it_only_the_widths_it_compiles() {
    let planned =
        planned_over_npu(vpu_declaring(&[4]), &npu_shapes(), true).expect("the NPU split plans");
    assert!(planned.footprint.host_staging() > 0);
    assert!(planned.footprint.device_bytes(DeviceId(0)).expect("bytes") > 0);
}

/// The heads a server prepares (`poot-serve`'s `SERVING_HEADS`), the logprobs ones as the fixture's
/// vocabulary takes them.
const SERVING_HEADS: [EntrySuffix; 5] = [
    EntrySuffix::GREEDY,
    EntrySuffix::Sample(SampleSpec::draw(SampleRule::GumbelTopKTopP)),
    EntrySuffix::Sample(SampleSpec::draw(SampleRule::GumbelTopKTopP).adjusted()),
    EntrySuffix::Sample(SampleSpec::draw(SampleRule::GumbelTopKTopP).guided()),
    EntrySuffix::Sample(
        SampleSpec::draw(SampleRule::GumbelTopKTopP)
            .guided()
            .with_logprobs(2),
    ),
];

/// POOT-1711: the Intel NPU never picks, so a split plans every serving head over it: the NPU's entries carry
/// the greedy pick, which it lowers, and the heads that pick are the narrow device's. Over the contiguous layout,
/// and over the paged one a server prepares, whose block addresses are `I32` sums and products the NPU computes.
///
/// Mutations, each red: prepare the asked head on the wide device (`Driver::entry_head` returns `head`); the
/// draw is refused at `RandomUniform`. Delete the greedy `SampleToken` arm of `opset_op`; the plan is refused at
/// `SampleToken`. Delete the word arm of `lower_eqn` (`OpClass::Arithmetic` with an `I32` output); the paged split
/// is refused at `Binary(Mul)` with `DtypeLowering`.
#[test]
fn a_split_over_the_intel_npu_prepares_every_serving_head() {
    let contiguous = ServingShapes {
        heads: &SERVING_HEADS,
        ..npu_shapes()
    };
    let paged = ServingShapes {
        heads: &SERVING_HEADS,
        ..paged_serving()
    };
    for shapes in [contiguous, paged] {
        let planned = planned_over_npu(vpu_declaring(&[4]), &shapes, true)
            .expect("every serving head plans over the NPU split");
        assert!(planned.footprint.host_staging() > 0);
        assert!(planned.footprint.device_bytes(DeviceId(0)).expect("bytes") > 0);
    }
}

/// POOT-1281: a model the Intel NPU refuses is the planner's typed refusal, naming the equation and what the
/// NPU lacks; nothing runs the wide step elsewhere. Without a narrowing contract the NPU computes none of the
/// model's F32 arithmetic. A stand-in with no region loader for the NPU is refused as the engine refuses one.
///
/// Mutation: in `computes` (poot-npu `vpu_lowering`) admit F32 as native; the first split plans.
#[test]
fn a_split_whose_wide_npu_refuses_the_model_is_the_planners_typed_refusal() {
    let Target::Npu(NpuTarget::Vpu { target, mut caps }) = vpu_declaring(&[4]) else {
        unreachable!("an Intel NPU")
    };
    caps.narrowing = None;
    let uncontracted = Target::Npu(NpuTarget::Vpu { target, caps });
    let refused = planned_over_npu(uncontracted, &npu_shapes(), true)
        .expect_err("the NPU computes no F32 without a contract");
    let refusal = plan_refusal(&refused);
    assert!(
        refusal.missing == Capability::NarrowingContract { dtype: DType::F32 },
        "{refused:?}"
    );
    let unloadable = planned_over_npu(vpu_declaring(&[4]), &npu_shapes(), false)
        .expect_err("no loader compiles the NPU's regions");
    assert!(
        format!("{unloadable:?}").contains("NoRegionLoader"),
        "{unloadable:?}"
    );
}

/// POOT-1711: a mixed step combining a sampled verify window on the narrow device (`EntrySuffix::Logits`) with an
/// earlier prompt piece on the wide device (`picks == 0`, unread) merges the narrow logits readback with the
/// unread wide group, whichever row of the step carries the window, and yields the tokens each sequence produces
/// when stepped alone on one device.
///
/// Mutation: return `Readback::Tokens(vec![Vec::new(); lanes.len()])` from `run_plans` when `picks == 0`; the
/// narrow `Logits` group followed by the wide unread group panics in `Readback::merge`.
#[test]
fn a_sampled_verify_window_steps_beside_a_wide_prompt_piece() {
    let handle = by_token_handle();
    let drawn = || Sampler::new(1.0, 0, 1.0, 5);
    let heads = [EntrySuffix::GREEDY, EntrySuffix::serving(&drawn())];
    let shapes = || ServingShapes {
        heads: &heads,
        ..shapes_of(paged_two())
    };
    let lookup_options = || DriverOptions {
        draft: DraftPolicy::PromptLookup {
            ngram: nz(1),
            k: nz(2),
        },
        ..split_options()
    };
    // Every vocabulary id appears in the prompt, so the first generated token always has an earlier match for
    // prompt lookup to propose drafts from.
    let repeating: Vec<u32> = (0..VOCAB as u32).collect();
    let drive = |driver: &mut Driver<Serving>,
                 together: Option<bool>,
                 world: &World|
     -> (Vec<(usize, Vec<u32>)>, Vec<usize>) {
        let (a, _) = open_seq(driver, &repeating, 8);
        let (b, _) = open_seq(driver, &long_prompt(8), 4);
        let (mut sampler_a, mut sampler_b) = (drawn(), Sampler::greedy());
        let mut first = Vec::new();
        while first.is_empty() {
            let work = RowWork::Prefill {
                upto: repeating.len(),
            };
            first = step_alone(driver, a, work, &mut sampler_a).tokens;
        }
        driver.commit(a, 1, &mut sampler_a).expect("commit");
        let before = world.order.borrow().len();
        let decode = RowWork::Decode { ahead: &[] };
        let piece = RowWork::Prefill { upto: 8 };
        let (res_a, res_b) = match together {
            Some(false) => {
                let mut rows = [
                    StepRow {
                        seq: a,
                        work: decode,
                        sampler: &mut sampler_a,
                    },
                    StepRow {
                        seq: b,
                        work: piece,
                        sampler: &mut sampler_b,
                    },
                ];
                let mut ran = driver.step(&mut rows).expect("the mixed step runs");
                let res_b = ran.pop().unwrap();
                let res_a = ran.pop().unwrap();
                (res_a, res_b)
            }
            Some(true) => {
                let mut rows = [
                    StepRow {
                        seq: b,
                        work: piece,
                        sampler: &mut sampler_b,
                    },
                    StepRow {
                        seq: a,
                        work: decode,
                        sampler: &mut sampler_a,
                    },
                ];
                let mut ran = driver
                    .step(&mut rows)
                    .expect("the reversed mixed step runs");
                let res_a = ran.pop().unwrap();
                let res_b = ran.pop().unwrap();
                (res_a, res_b)
            }
            None => (
                step_alone(driver, a, decode, &mut sampler_a),
                step_alone(driver, b, piece, &mut sampler_b),
            ),
        };
        assert!(
            matches!(
                res_a.speculation,
                super::RowSpeculation::Verified { proposed, .. } if proposed >= 1
            ),
            "the decode row verified a sampled window: {:?}",
            res_a.speculation
        );
        assert!(res_b.tokens.is_empty(), "the wide piece picks nothing");
        let order = world.order.borrow()[before..].to_vec();
        driver
            .commit(a, res_a.tokens.len(), &mut sampler_a)
            .expect("commit verified tokens");
        let mut tail_b = Vec::new();
        while tail_b.is_empty() {
            tail_b = step_alone(driver, b, piece, &mut sampler_b).tokens;
        }
        (
            vec![
                (res_a.consumed, res_a.tokens),
                (res_b.consumed, res_b.tokens),
                (0, tail_b),
            ],
            order,
        )
    };

    let split_with_lookup = || {
        let world = Rc::new(World::default());
        let driver = Driver::placed(
            Arc::clone(&handle),
            Box::new(coordinator_of_two_types(&world, true)),
            lookup_options(),
            split(),
        )
        .expect("the split opens");
        (driver, world)
    };
    let (probe, _) = split_with_lookup();
    let reference_world = Rc::new(World::default());
    let mut reference = Driver::new(
        Arc::clone(&handle),
        Box::new(Engine::new(interp(&reference_world, 0))),
        lookup_options(),
    )
    .expect("one device opens");
    reference.settings.chunks = probe.settings.chunks.clone();
    let mut reference = reference.prepare(&shapes()).expect("one device prepares");
    let (want, _) = drive(&mut reference, None, &reference_world);

    for reversed in [false, true] {
        let (driver, world) = split_with_lookup();
        let mut driver = driver.prepare(&shapes()).expect("the split prepares");
        let (got, order) = drive(&mut driver, Some(reversed), &world);
        assert_eq!(got, want, "reversed={reversed}: matches rows stepped alone");
        assert_eq!(
            order,
            [1, 0],
            "reversed={reversed}: narrow verify window first, then wide prompt piece"
        );
    }
}

/// POOT-1711: when an unread prefill group (`picks == 0`) precedes a sampled verify window (`EntrySuffix::Logits`)
/// in `Readback::merge` - as on a single-device recurrent model, which groups rows by feed width in row order -
/// the unread group merges into the `Logits` readback and the window verifies its row's slice cleanly.
///
/// Mutation: return `Readback::Tokens(vec![Vec::new(); lanes.len()])` from `run_plans` when `picks == 0`; the
/// unread group first enters the `Tokens` merge branch and panics when the `Logits` group follows.
#[test]
fn an_unread_prefill_group_precedes_a_sampled_verify_window() {
    let handle = recurrent_handle();
    let drawn = || Sampler::new(1.0, 0, 1.0, 7);
    let heads = [EntrySuffix::GREEDY, EntrySuffix::serving(&drawn())];
    let shapes = ServingShapes {
        heads: &heads,
        ..shapes_of(paged_two())
    };
    let lookup_options = || DriverOptions {
        draft: DraftPolicy::PromptLookup {
            ngram: nz(1),
            k: nz(2),
        },
        ..split_options()
    };
    let repeating: Vec<u32> = (0..VOCAB as u32).collect();
    let open_driver = || {
        let world = Rc::new(World::default());
        Driver::new(
            Arc::clone(&handle),
            Box::new(Engine::new(interp(&world, 0))),
            lookup_options(),
        )
        .expect("the recurrent driver opens")
        .prepare(&shapes)
        .expect("the recurrent driver prepares")
    };
    let drive = |driver: &mut Driver<Serving>, together: bool| -> Vec<(usize, Vec<u32>)> {
        let (a, _) = open_seq(driver, &repeating, 8);
        let (b, _) = open_seq(driver, &long_prompt(8), 4);
        let (mut sampler_a, mut sampler_b) = (drawn(), Sampler::greedy());
        let mut first = Vec::new();
        while first.is_empty() {
            let work = RowWork::Prefill {
                upto: repeating.len(),
            };
            first = step_alone(driver, a, work, &mut sampler_a).tokens;
        }
        driver.commit(a, 1, &mut sampler_a).expect("commit");
        let piece = RowWork::Prefill { upto: 8 };
        let decode = RowWork::Decode { ahead: &[] };
        // Row 0 feeds 4 prompt tokens (`picks == 0`); row 1 verifies 1..=2 drafts (`feed.len()` is 2 or 3), so
        // width grouping runs row 0's unread group before row 1's `Logits` group.
        let (res_b, res_a) = if together {
            let mut rows = [
                StepRow {
                    seq: b,
                    work: piece,
                    sampler: &mut sampler_b,
                },
                StepRow {
                    seq: a,
                    work: decode,
                    sampler: &mut sampler_a,
                },
            ];
            let mut ran = driver.step(&mut rows).expect("the mixed step runs");
            let res_a = ran.pop().unwrap();
            let res_b = ran.pop().unwrap();
            (res_b, res_a)
        } else {
            (
                step_alone(driver, b, piece, &mut sampler_b),
                step_alone(driver, a, decode, &mut sampler_a),
            )
        };
        assert_eq!(res_b.consumed, 4, "row 0 fed the four-token prefill piece");
        assert!(res_b.tokens.is_empty(), "row 0 picked nothing");
        assert!(
            matches!(
                res_a.speculation,
                super::RowSpeculation::Verified { proposed, .. } if proposed >= 1
            ),
            "row 1 verified a sampled window: {:?}",
            res_a.speculation
        );
        driver
            .commit(a, res_a.tokens.len(), &mut sampler_a)
            .expect("commit verified tokens");
        let tail_b = step_alone(driver, b, piece, &mut sampler_b);
        driver.commit(b, 1, &mut sampler_b).expect("commit b");
        let next_a = step_alone(driver, a, decode, &mut sampler_a);
        let next_b = step_alone(driver, b, decode, &mut sampler_b);
        vec![
            (res_b.consumed, res_b.tokens),
            (res_a.consumed, res_a.tokens),
            (tail_b.consumed, tail_b.tokens),
            (next_a.consumed, next_a.tokens),
            (next_b.consumed, next_b.tokens),
        ]
    };

    let mut reference = open_driver();
    let want = drive(&mut reference, false);
    let mut driver = open_driver();
    let got = drive(&mut driver, true);
    assert_eq!(got, want, "joint recurrent step matches rows stepped alone");
}

/// POOT-1709: `Interp` honours [`Arg::offset`](poot_executor::Arg::offset) on every read and write. A
/// dispatch over non-zero input and output offsets reads from the input slice's offset and writes only into
/// the output slice's offset, and a one-row prefill step of two or more tokens slices its last position's
/// hidden state as a zero-copy view at a non-zero byte offset, so prefill chunks of 1, 2 and 4 tokens decode
/// the exact same sequence on both KV layouts.
///
/// Mutations, each red: ignore `arg.offset` in `Interp::dispatch` (record `0`), or read/write from byte `0`
/// instead of `*offset` in `execute`.
#[test]
fn a_chunked_prefill_step_reads_its_last_position_at_its_view_offset() {
    let world = Rc::new(World::default());
    let mut dev = interp(&world, 0);
    let src = dev
        .allocate(BufferRole::Input, BufferStorage::i32(), 4)
        .expect("allocate src");
    let dst = dev
        .allocate(BufferRole::Output, BufferStorage::i32(), 4)
        .expect("allocate dst");
    let src_words: Vec<u8> = [10u32, 20, 30, 40]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect();
    let dst_words: Vec<u8> = [1u32, 2, 3, 4]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect();
    dev.write_with(&src, 0, 16, &mut |_, out| out.copy_from_slice(&src_words))
        .expect("seed src");
    dev.write_with(&dst, 0, 16, &mut |_, out| out.copy_from_slice(&dst_words))
        .expect("seed dst");
    dev.begin().expect("begin");
    let copy_body = poot_executor::CopyKernel::body().clone();
    let inputs = [poot_executor::Arg::<Interp> {
        buffer: &src,
        offset: 8,
        elems: 2,
    }];
    dev.dispatch(DeviceDispatch {
        kernel: &copy_body,
        inputs: &inputs,
        output: poot_executor::Arg {
            buffer: &dst,
            offset: 4,
            elems: 2,
        },
        launch: poot_executor::LaunchKind::Grid {
            threads: [2, 1, 1],
            workgroup: copy_body.workgroup_size,
        },
        work: 1,
    })
    .expect("dispatch");
    let rec = dev.finish().expect("finish");
    dev.replay(&rec).expect("replay");
    let mut got_bytes = [0u8; 16];
    dev.read(&dst, &mut got_bytes).expect("read dst");
    let got_words: Vec<u32> = got_bytes
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(u32::from_le_bytes)
        .collect();
    assert_eq!(
        got_words,
        [1, 30, 40, 4],
        "dispatch reads src at byte offset 8 and writes dst at byte offset 4"
    );

    let handle = by_token_handle();
    let at_chunk = |chunk: usize, layout: AdmittedKvLayout, prompt: &[u32]| {
        let world = Rc::new(World::default());
        let driver = Driver::new(
            Arc::clone(&handle),
            Box::new(Engine::new(interp(&world, 0))),
            DriverOptions {
                prefill_chunk: nz(chunk),
                ..split_options()
            },
        )
        .expect("the one-device driver opens");
        let mut driver = driver.serve(layout);
        run(&mut driver, prompt.to_vec(), 4).tokens
    };
    let mut wrong = Vec::new();
    for (name, layout) in [
        ("contiguous", AdmittedKvLayout::Contiguous),
        ("paged", paged_two()),
    ] {
        for prompt in [&[1u32, 8, 4, 0][..], &long_prompt(8)] {
            let want = at_chunk(1, layout, prompt);
            for chunk in [2, 4] {
                let got = at_chunk(chunk, layout, prompt);
                if got != want {
                    wrong.push(format!(
                        "{name}, prompt {prompt:?}, chunk {chunk}: got {got:?}, want {want:?}"
                    ));
                }
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// POOT-1709: a recurrent state folds every step column into its carried state, so `Driver::split_chunks`
/// marks it unpaddable even on a paged layout whose KV cache could take padding. Under a split whose wide
/// device declares width 4 alone, a 4-token prompt offers 3 tokens before its final pick; because the
/// recurrent state cannot pad, those 3 tokens are not padded up to width 4 on the wide device and instead
/// step unpadded on the narrow device, decoding the single-device tokens.
///
/// Mutation: force `state_pads` to `true` in `Driver::split_chunks`; the 3-token prefix is padded to width 4
/// on the wide device and planning and `prepare` fail trying to compile a width-4 entry on it.
#[test]
fn a_recurrent_model_under_a_split_does_not_pad_its_tail() {
    let handle = recurrent_handle();
    let prompt = [1u32, 8, 4, 0];
    let shapes = ServingShapes {
        warm: Warm::Prompts(&[prompt.len()]),
        ..paged_serving()
    };
    let drive = |driver: &mut Driver<Serving>| {
        let (seq, _) = open_seq(driver, &prompt, 4);
        let mut sampler = Sampler::greedy();
        let mut work = RowWork::Prefill { upto: prompt.len() };
        let mut tokens = Vec::new();
        while tokens.len() < 4 {
            let result = step_alone(driver, seq, work, &mut sampler);
            if let Some(&token) = result.tokens.first() {
                driver.commit(seq, 1, &mut sampler).expect("commit");
                tokens.push(token);
                work = RowWork::Decode { ahead: &[] };
            }
        }
        tokens
    };

    let mut reference = whole(&handle)
        .prepare(&shapes)
        .expect("one device prepares");
    let want = drive(&mut reference);

    let world = Rc::new(World::default());
    let wide = Interp {
        declared: Some(vpu_declaring(&[4])),
        loader: Some(Rc::new(VpuRegionLoader::new(VpuTargetId::Npu4))),
        shares: true,
        ..interp(&world, 0)
    };
    let coordinator = Coordinator::new(vec![
        CoordinatorDevice::new(DeviceId(0), wide),
        CoordinatorDevice::new(DeviceId(1), other_interp(&world, 1, true)),
    ])
    .expect("the two devices form a coordinator");
    let planned = split_planner(&handle, &coordinator)
        .plan(split_options(), &shapes, &[])
        .expect("the recurrent split plans");
    assert!(
        planned
            .planned_with
            .iter()
            .all(|&(device, _)| device == DeviceId(1)),
        "no wide entry is planned for a 3-token recurrent prefix: {:?}",
        planned.planned_with
    );
    let mut driver = Driver::placed(
        Arc::clone(&handle),
        Box::new(coordinator),
        split_options(),
        split(),
    )
    .expect("the recurrent split opens")
    .prepare(&shapes)
    .expect("the recurrent split prepares without padding to the wide device");
    let got = drive(&mut driver);
    assert_eq!(got, want, "recurrent split tokens against one device");
    assert_eq!(
        World::tally(&world.replays, 2),
        [0, 7],
        "the 3-token prefix was not padded onto the wide device; all 4 prompt and 3 decode steps ran narrow"
    );
}
