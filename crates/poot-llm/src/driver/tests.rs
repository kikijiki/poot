//! Driver rows on a counting fake executor (Card 734). The fake is a [`Device`] under the
//! real `poot_executor::Engine`: a step still traces through a [`Model`], compiles for a fixture
//! [`Target`] through the real planner, and loads (with real SPIR-V codegen from `nix develop`'s `llc`)
//! through the real contract, so planner refusals, slot binding and entry sharing are production
//! behavior; only the device is a fake. The fake records what each step bound (`Slot::Token`,
//! `Slot::Pos`, the sampler slots) and answers each output readback from a test script, so a row sees
//! exactly what reached the executor and chooses exactly what came back.

use std::cell::RefCell;
use std::collections::{BTreeSet, HashMap};
use std::num::{NonZeroU64, NonZeroUsize};
use std::rc::Rc;
use std::sync::{Arc, Mutex};

use poot_executor::{
    Device, DeviceDispatch, Engine, EntryId, ExecError, ExecutableId, Executor, ExecutorStats,
    HostSync, StateScope, StepInputs, StepOutputs,
};
use poot_graph_ir::{ElementwiseBinOp, Graph, Slot, SlotKey, StateRole, TensorType};
use poot_graph_plan::{CompileOptions, Target, staged::StagedProgram, staged::TargetSet};
use poot_models::components::embed::{EMBEDS, embeds_input};
use poot_models::components::linear::{Weight, linear};
use poot_models::components::rope::{MROPE, mrope_input};
use poot_models::components::standard::Step;
use poot_models::io::{
    Fill, InputId, ModelSchema, PadValue, Per, Presence, ProgramId, ProgramSpec, RequestForm,
    RequestInput, StateSpec,
};
use poot_models::model::{
    ConfigReason, FamilyKey, KvDtype, LogitRows, Model, ModelConfig, ModelError, ModelOutput,
    ShapeReason, StepShape, StepSpec, TraceError,
};
use poot_models::registry::{ConfigSource, FamilyEntry, ModelParts, RawConfig, Registry};
use poot_quant::StoredBytes;
use poot_quant::weights::{DenseWeight, WeightEntry, WeightKey, WeightStore};
use poot_runtime_common::BufferRole;
use poot_target::{Backend, ElementKind};
use poot_tensor::DType;
use poot_text::{ChatFormat, HermesToolCodec};
use poot_weights::{AttnRole, WeightId, WeightMap, WeightRole, WeightView};
use tokenizers::Tokenizer;
use tokenizers::models::wordlevel::WordLevel;

use crate::GenerationControl;
use crate::core::sampler::{Sampler, SamplerFault};
use crate::driver::error::{
    DriverError, InvalidOptions, InvalidRequest, ModelLoadError, PreparedSetRefusal, Unsupported,
};
use crate::driver::{
    AdmittedKvLayout, Driver, DriverOptions, EntrySuffix, Feature, FinishReason, GenerateRequest,
    Generation, Incompatible, LoadOptions, ModelHandle, PreparedSetLimits, Retention, Serving,
    ServingShapes, State, Unprepared, Warm,
};
use poot_text::{
    ChatRenderError, ChatTemplate, ChatTemplateError, ChatTemplateOverride, TextCodec,
};

/// The fake model's vocabulary: `<unk>` and `a` .. `k`, ids 0 ..= 11.
const VOCAB: usize = 12;
const EOS: u32 = 11;

fn nz(n: usize) -> NonZeroUsize {
    NonZeroUsize::new(n).unwrap()
}

// ---------------------------------------------------------------------------------------------
// The fake model: a family registered from outside the crate, tracing a tiny graph over the step's
// own slots (its logits depend on the last token and position, so both slots stay live).
// ---------------------------------------------------------------------------------------------

type TraceLog = Arc<Mutex<Vec<(StepKind, StepShape)>>>;

/// How a traced step is used: the model has one `step` program, so the kind is read off the shape
/// (one token per row, last logits row only, is a decode step), as the driver classifies it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StepKind {
    Prefill,
    Decode,
}

impl StepKind {
    fn of(shape: StepShape) -> Self {
        if shape.is_decode() {
            Self::Decode
        } else {
            Self::Prefill
        }
    }
}

const TINY: FamilyKey = FamilyKey::new("tiny");

/// What state or extra input the fake family carries beside its logits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Variant {
    /// Positions and tokens only: nothing carried.
    Plain,
    /// One `StateRole::Recurrent` conv-like state, a `[4]` row per sequence, folded with every token.
    Recurrent,
    /// A recurrent state whose row axis is axis 1 (`[4, rows]`): malformed.
    BadRowAxis,
    /// One `w.l0.attn.q` projection `[VOCAB, 4]` the LoRA pass can adapt, added into the logits.
    Lora,
    /// The projection of [`Variant::Lora`] and one `StateRole::Positional` `[rows, 2, capacity, 4]` cache
    /// the step folds in place: the weights and the cache a read-traffic row counts.
    Positional,
    /// Nothing carried; the step reads sectioned positions (`components::rope::MROPE`, defaulted to
    /// the text positions), as a Qwen-VL text tower does.
    Sectioned,
    /// Nothing carried; the step may carry one padded per-row tensor ([`ROWS`], optional, bound when a
    /// row starts) of at most [`ROWS_EXTENT`] values.
    Rows,
    /// One `StateRole::Blocked` (`axis = 2, ratio = 4`) `[seqs, 1, capacity / 4, 4]` state with no
    /// `StateRole::Recurrent` companion: exercises `StatePolicy::seq_tokens` when `residency == KvOnly`.
    Blocked,
}

/// The request input of the [`Variant::Rows`] family: a per-row I32 tensor padded to [`ROWS_EXTENT`].
pub(super) const ROWS: InputId = InputId::new("rows");
/// The leading extent the [`Variant::Rows`] family traces its per-row tensor at.
pub(super) const ROWS_EXTENT: usize = 4;

impl Variant {
    fn parse(name: Option<&str>) -> Option<Self> {
        Some(match name {
            None | Some("plain") => Self::Plain,
            Some("recurrent") => Self::Recurrent,
            Some("bad_row_axis") => Self::BadRowAxis,
            Some("lora") => Self::Lora,
            Some("positional") => Self::Positional,
            Some("sectioned") => Self::Sectioned,
            Some("rows") => Self::Rows,
            Some("blocked") => Self::Blocked,
            Some(_) => return None,
        })
    }

    fn name(self) -> &'static str {
        match self {
            Self::Plain => "plain",
            Self::Recurrent => "recurrent",
            Self::BadRowAxis => "bad_row_axis",
            Self::Lora => "lora",
            Self::Positional => "positional",
            Self::Sectioned => "sectioned",
            Self::Rows => "rows",
            Self::Blocked => "blocked",
        }
    }

    /// Whether the family's checkpoint holds the `[VOCAB, 4]` projection.
    fn has_projection(self) -> bool {
        matches!(self, Self::Lora | Self::Positional)
    }
}

#[derive(Debug)]
struct Tiny {
    config: ModelConfig,
    schema: ModelSchema,
    weights: WeightMap,
    log: TraceLog,
    variant: Variant,
}

impl Model for Tiny {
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
        let kind = StepKind::of(shape);
        let refuse = |reason| {
            Err(TraceError::ShapeUnsupported {
                family: TINY,
                shape,
                reason,
            })
        };
        let granule = self.config.prefill_granule.get();
        if kind == StepKind::Prefill && !shape.tokens.get().is_multiple_of(granule) {
            return refuse(ShapeReason::Granule { granule });
        }
        if shape.capacity.get() > self.config.max_positions {
            return refuse(ShapeReason::CapacityAboveMax {
                max: self.config.max_positions,
            });
        }
        if shape.tokens > shape.capacity {
            return refuse(ShapeReason::TokensAboveCapacity);
        }
        self.log.lock().unwrap().push((kind, shape));
        let mut step = Step::new(&b, shape)?;
        if spec.carries(EMBEDS) {
            step = step.with_embeds(&b, 4)?;
        }
        if self.variant == Variant::Sectioned {
            step = step.with_mrope(&b)?;
        }
        if spec.carries(ROWS) {
            b.slot_named(
                Slot::Activation,
                "rows_in",
                TensorType::new(vec![shape.rows.get(), ROWS_EXTENT], DType::I32),
            )?;
        }
        let (n, rows) = (shape.tokens.get(), shape.rows.get());
        // The logits rows the shape asks for: every position under `All`, else the last.
        let first = if shape.logits == LogitRows::All {
            0
        } else {
            n - 1
        };
        let out = n - first;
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
        match self.variant {
            Variant::Plain | Variant::Rows => {}
            Variant::Recurrent => {
                let state = step.recurrent_state(&b, "toy.state", DType::F32, &[4])?;
                if step.emits_recurrent() {
                    let mut cur = state.current();
                    let mut states = Vec::with_capacity(out);
                    for t in 0..out {
                        let spread = b.broadcast(b.slice(seed, 1, t, t + 1)?, vec![rows, 4])?;
                        cur = b.binary(ElementwiseBinOp::Add, cur, spread)?;
                        states.push(cur);
                    }
                    step.carry_recurrent_positions(&b, state, &states)?;
                } else {
                    // The last position's seed, whatever width the step has.
                    let spread = b.broadcast(b.slice(seed, 1, out - 1, out)?, vec![rows, 4])?;
                    let folded = b.binary(ElementwiseBinOp::Add, state.current(), spread)?;
                    step.carry_recurrent(&b, state, folded)?;
                }
            }
            Variant::BadRowAxis => {
                let dims = vec![4, rows];
                let state = b.state_input(
                    "toy.state",
                    TensorType::f32(dims.clone()),
                    StateRole::Recurrent,
                )?;
                let spread = b.broadcast(b.reshape(seed, vec![1, rows])?, dims)?;
                let folded = b.binary(ElementwiseBinOp::Add, state, spread)?;
                step.carry(state, folded);
            }
            Variant::Lora | Variant::Sectioned => {}
            Variant::Positional => {
                let cache = b.state_input(
                    "toy.kv",
                    TensorType::f32(vec![rows, 2, shape.capacity.get(), 4]),
                    StateRole::Positional { axis: 2 },
                )?;
                step.carry(cache, b.binary(ElementwiseBinOp::Mul, cache, cache)?);
            }
            Variant::Blocked => {
                let nb = shape.capacity.get() / 4;
                let blocks = step.blocked_pool(
                    &b,
                    "toy.index_blocks",
                    DType::F32,
                    &[1, nb, 4],
                    2,
                    std::num::NonZeroU32::new(4).unwrap(),
                )?;
                let mut writes = Vec::with_capacity(rows);
                for row in 0..rows {
                    let row_pos = b.reshape(
                        b.slice(step.pos(), 0, row, row + 1)?,
                        vec![shape.tokens.get()],
                    )?;
                    let first_pos = b.reshape(b.slice(row_pos, 0, 0, 1)?, Vec::new())?;
                    let first_block = b.binary_scalar(
                        ElementwiseBinOp::Shr,
                        first_pos,
                        poot_graph_ir::Scalar::I32(2),
                    )?;
                    let row_seed = b.slice(seed, 0, row, row + 1)?;
                    let update = b.broadcast(
                        b.reshape(b.slice(row_seed, 1, out - 1, out)?, vec![1, 1, 1, 1])?,
                        vec![1, 1, 1, 4],
                    )?;
                    writes.push((first_block, update));
                }
                let _ = step.commit_blocked_blocks(&b, blocks, 1, &writes)?;
            }
        }
        let mut logits =
            b.broadcast(b.reshape(seed, vec![rows, out, 1])?, vec![rows, out, VOCAB])?;
        if self.variant.has_projection() {
            let q = Weight::new(&self.weights, tiny_projection(), &[VOCAB, 4])
                .expect("the lora variant's store holds its projection");
            let inputs = b.broadcast(b.reshape(seed, vec![rows, out, 1])?, vec![rows, out, 4])?;
            logits = b.binary(ElementwiseBinOp::Add, logits, linear(&b, inputs, &q, None)?)?;
        }
        // The request inputs the step reads reach its logits, so their slots stay live in the graph.
        let mut seen = Vec::new();
        if let Some(embeds) = step.embeds() {
            let at = b.cast(step.pos(), DType::F32)?;
            let base = b.broadcast(b.reshape(at, vec![rows, n, 1])?, vec![rows, n, 4])?;
            seen.push(b.slice(embeds.scatter(&b, base)?, 2, 0, 1)?);
        }
        if let Some(mrope) = step.mrope() {
            let temporal = b.cast(
                b.guard_index_bounds(b.slice(mrope, 0, 0, 1)?, VOCAB)
                    .expect("the sectioned positions are a rank-2 I32 tensor")
                    .guarded,
                DType::F32,
            )?;
            seen.push(b.reshape(temporal, vec![rows, n, 1])?);
        }
        for column in seen {
            let column = b.slice(column, 1, first, n)?;
            let spread = b.broadcast(column, vec![rows, out, VOCAB])?;
            logits = b.binary(ElementwiseBinOp::Add, logits, spread)?;
        }
        Ok(step.finish(b, logits)?)
    }
}

/// `config.json` of the fake family: `{"model_type": "tiny", "granule": G, "max_positions": M,
/// "eos_token_id": [..]}`.
fn build_tiny(
    raw: &RawConfig<'_>,
    store: &WeightStore,
    log: TraceLog,
) -> Result<ModelParts, ModelError> {
    let RawConfig::HfJson { config, .. } = raw else {
        unreachable!("the fake family names only HF configs")
    };
    let field = |name: &'static str| {
        config
            .get(name)
            .and_then(|v| v.as_u64())
            .map(|v| v as usize)
            .ok_or(ModelError::Config {
                family: TINY,
                field: name,
                reason: ConfigReason::Missing,
            })
    };
    let eos: BTreeSet<u32> = config
        .get("eos_token_id")
        .and_then(|v| v.as_array())
        .map(|ids| {
            ids.iter()
                .filter_map(|v| v.as_u64())
                .map(|v| v as u32)
                .collect()
        })
        .unwrap_or_default();
    let granule = NonZeroUsize::new(field("granule")?).ok_or(ModelError::Config {
        family: TINY,
        field: "granule",
        reason: ConfigReason::Zero,
    })?;
    // The KV dtype the family prefers, when its config names one.
    let kv_dtype = config
        .get("kv_dtype")
        .and_then(|v| v.as_str())
        .map(str::parse::<KvDtype>)
        .transpose()
        .map_err(|_| ModelError::Config {
            family: TINY,
            field: "kv_dtype",
            reason: ConfigReason::Unsupported,
        })?;
    let variant =
        Variant::parse(config.get("state").and_then(|v| v.as_str())).ok_or(ModelError::Config {
            family: TINY,
            field: "state",
            reason: ConfigReason::Unsupported,
        })?;
    // The states the graph carries: the schema declares exactly them, as `trace` checks. The `encode`
    // program is the same graph (the fake's output is its logits).
    let program = |id| {
        let program = ProgramSpec::new(id, ModelOutput::Logits { vocab: VOCAB });
        match variant {
            Variant::Plain | Variant::Lora | Variant::Sectioned | Variant::Rows => program,
            Variant::Recurrent | Variant::BadRowAxis => {
                program.carrying(StateSpec::recurrent("toy.state"))
            }
            Variant::Positional => program.carrying(StateSpec::kv()),
            Variant::Blocked => program.carrying(StateSpec::new(
                "toy.index_blocks",
                StateRole::Blocked {
                    axis: 2,
                    ratio: std::num::NonZeroU32::new(4).unwrap(),
                },
            )),
        }
    };
    let mut step = program(ProgramId::STEP);
    // Every variant may carry embedding rows over a prompt's positions (`EMBEDS`, optional); the
    // sectioned one also reads `MROPE`, defaulted to the text positions.
    step = step.reading(EMBEDS, Presence::Optional);
    let mut schema = ModelSchema::builder().input(embeds_input(4));
    if variant == Variant::Sectioned {
        step = step.reading(MROPE, Presence::Defaulted(Fill::Positions));
        schema = schema.input(mrope_input());
    }
    if variant == Variant::Rows {
        step = step.reading(ROWS, Presence::Optional);
        schema = schema.input(RequestInput::new(
            ROWS,
            SlotKey::new(Slot::Activation, Some("rows_in")),
            RequestForm::new(
                DType::I32,
                Per::Row {
                    trailing: vec![],
                    padded: true,
                    valid: None,
                },
                PadValue::I32(0),
            ),
        ));
    }
    let schema = schema
        .step(step)
        .encode(if variant == Variant::Rows {
            program(ProgramId::ENCODE).reading(ROWS, Presence::Optional)
        } else {
            program(ProgramId::ENCODE)
        })
        .build_for(TINY)?;
    Ok(ModelParts::new(Box::new(Tiny {
        variant,
        schema,
        config: ModelConfig {
            family: TINY,
            vocab: VOCAB,
            max_positions: field("max_positions")?,
            eos,
            bos: None,
            prompt_bos: None,
            prefill_granule: granule,
            kv_dtype,
            chat: ChatFormat::ChatML,
            tool_codec: Some(Arc::new(HermesToolCodec)),
        },
        weights: tiny_weights(variant, store),
        log,
    })))
}

/// The one projection the lora variant carries.
fn tiny_projection() -> WeightId {
    WeightId::layer(0, WeightRole::Attn(AttnRole::Q))
}

/// The checkpoint of the fake family: empty, except the lora variant's `[VOCAB, 4]` projection.
fn tiny_store(variant: Variant) -> WeightStore {
    let mut builder = WeightStore::builder();
    if variant.has_projection() {
        let values: Vec<u8> = (0..VOCAB * 4)
            .flat_map(|i| (((i * 7) % 11) as f32 / 11.0 - 0.4).to_le_bytes())
            .collect();
        builder
            .insert(
                "q",
                WeightEntry::Dense(
                    DenseWeight::try_new(DType::F32, vec![VOCAB, 4], StoredBytes::from(values))
                        .unwrap(),
                ),
            )
            .unwrap();
    }
    builder.build()
}

fn tiny_weights(variant: Variant, store: &WeightStore) -> WeightMap {
    let mut map = WeightMap::builder(store);
    if variant.has_projection() {
        map.map(tiny_projection(), WeightView::Stored(WeightKey::from("q")))
            .unwrap();
    }
    map.build()
}

fn tiny_config(granule: usize, max_positions: usize, variant: Variant) -> serde_json::Value {
    serde_json::json!({
        "model_type": "tiny",
        "granule": granule,
        "max_positions": max_positions,
        "eos_token_id": [EOS],
        "state": variant.name(),
    })
}

/// The fake family's text services: a word-level tokenizer over `a`..`k` (decode joins with spaces).
pub(super) fn tiny_text() -> TextCodec {
    let mut vocab = ahash::AHashMap::new();
    vocab.insert("<unk>".to_string(), 0u32);
    for (i, w) in ["a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k"]
        .iter()
        .enumerate()
    {
        vocab.insert((*w).to_string(), (i + 1) as u32);
    }
    let model = WordLevel::builder()
        .vocab(vocab)
        .unk_token("<unk>".to_string())
        .build()
        .unwrap();
    let mut tokenizer = Tokenizer::new(model);
    tokenizer.with_pre_tokenizer(Some(
        tokenizers::pre_tokenizers::whitespace::WhitespaceSplit,
    ));
    TextCodec::with_tokenizer(
        tokenizer,
        None,
        EOS,
        ChatFormat::ChatML,
        ChatTemplate::default(),
    )
}

// ---------------------------------------------------------------------------------------------
// The fake device and the world a row observes it through.
// ---------------------------------------------------------------------------------------------

/// What one replayed step had bound.
#[derive(Clone, Debug, Default)]
struct StepRecord {
    kind: Option<StepKind>,
    shape: Option<StepShape>,
    tokens: Vec<i32>,
    positions: Vec<i32>,
    seed: Vec<i32>,
    params: Vec<f32>,
    top_k: Vec<i32>,
    /// Every input buffer the entry owns, in allocation order, as the step left it.
    inputs: Vec<Vec<u8>>,
    /// The slot key of each of `inputs`, in the same order.
    slot_keys: Vec<String>,
    /// The dtype and shape of the entry's primary output.
    output: Option<(DType, Vec<usize>)>,
}

impl StepRecord {
    /// The bytes the step left in the input buffer of slot `key` (`"sampler.mask"`, ..), `None` when the
    /// entry declares no such slot.
    fn slot(&self, key: &str) -> Option<&[u8]> {
        let at = self.slot_keys.iter().position(|k| k == key)?;
        Some(&self.inputs[at])
    }

    /// The f32 words of slot `key`.
    fn slot_f32(&self, key: &str) -> Option<Vec<f32>> {
        self.slot(key).map(floats)
    }

    /// The i32 words of slot `key`.
    fn slot_i32(&self, key: &str) -> Option<Vec<i32>> {
        self.slot(key).map(|bytes| ints(ElementKind::I32, bytes))
    }
}

/// Answers a committed step's output readback: `(record of the step, requested byte length)`.
type Script = Box<dyn FnMut(&StepRecord, usize) -> Vec<u8>>;

struct World {
    script: Script,
    /// `(kind, shape)` of each entry in `add_entry` order, from the model's trace log.
    entries: Vec<(StepKind, StepShape)>,
    /// Input-role buffers allocated by each entry, in graph input order.
    entry_inputs: Vec<Vec<usize>>,
    allocated: Vec<(BufferRole, usize, ElementKind)>,
    writes: HashMap<usize, Vec<u8>>,
    /// Every write into a state buffer, in order: `(byte offset, byte length)`. A row reset is one.
    state_writes: Vec<(usize, usize)>,
    /// The bytes of each of `state_writes`.
    state_bytes: Vec<Vec<u8>>,
    /// The slot keys of each entry's input buffers, in allocation order, and its output's dtype and shape.
    entry_slots: Vec<EntrySlots>,
    /// What the device was asked to do, in order.
    events: Vec<DeviceEvent>,
    last: StepRecord,
    steps: Vec<StepRecord>,
    weight_allocations: usize,
    add_entry_calls: usize,
    /// Make `remove_entry` fail, for the unload-atomicity row.
    fail_remove: bool,
    /// Make `unload` fail, for the unload-ordering row.
    fail_unload: bool,
    /// Make the device's `synchronize` fail, for the encode-step recovery rows.
    fail_synchronize: bool,
    /// Make the device's `abort` fail: the engine poisons, as a lost device does.
    fail_abort: bool,
    /// Make `reset_state` fail, for the failed-open row.
    fail_reset: bool,
    /// Make `add_entry` fail, for the entry-observer row.
    fail_add_entry: bool,
}

/// One thing the fake device was asked to do, for rows that order the host's work against the device's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DeviceEvent {
    /// A recording was replayed.
    Replay,
    /// The host wrote an input buffer (by allocation id).
    Write(usize),
    /// The host blocked on the device.
    Wait,
    /// The host read a buffer back.
    Read,
}

/// An entry's input slot keys, in input-buffer allocation order, and the dtype and shape of its output.
type EntrySlots = (Vec<String>, (DType, Vec<usize>));

type Shared = Rc<RefCell<World>>;

#[derive(Clone)]
pub(super) struct FakeBuffer {
    id: usize,
    role: BufferRole,
    /// The native element capacity the buffer was allocated with.
    elems: usize,
}

pub(super) struct FakeDevice {
    world: Shared,
    memory: poot_runtime_common::MemoryCounters,
}

#[derive(Debug, thiserror::Error)]
#[error("fake device error")]
pub(super) struct FakeError;

/// The values of a slot buffer, in the lane the plan stored it in: an index slot (`Slot::Pos`) the
/// planner reads as f32 arrives as f32 words, an I32 one as I32 words.
fn ints(kind: ElementKind, bytes: &[u8]) -> Vec<i32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| match kind {
            ElementKind::F32 => f32::from_le_bytes(*c) as i32,
            _ => i32::from_le_bytes(*c),
        })
        .collect()
}

fn floats(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

impl Device for FakeDevice {
    type Buffer = FakeBuffer;
    type Kernel = ();
    type Recording = ();
    type Error = FakeError;

    fn memory_topology(&self) -> poot_target::MemoryTopology {
        poot_target::MemoryTopology::unmeasured(poot_target::MemoryDomain::Host)
    }

    fn copy_mechanism(&mut self) -> poot_executor::CopyMechanism<'_, Self::Error> {
        poot_executor::CopyMechanism::Native
    }
    fn backend_name(&self) -> &'static str {
        "fake"
    }

    fn target(&self) -> Target {
        Target::Gpu {
            backend: Backend::SpirvVulkan,
            caps: poot_test_util::device_caps::wgpu_rdna3_igpu(),
        }
    }

    fn memory(&self) -> Vec<(BufferRole, poot_runtime_common::MemoryCounterSnapshot)> {
        self.memory.snapshot_all()
    }

    fn allocate(
        &mut self,
        role: BufferRole,
        storage: poot_target::BufferStorage,
        elems: usize,
    ) -> Result<FakeBuffer, FakeError> {
        let bytes = (elems * storage.element().byte_width()) as u64;
        std::mem::forget(self.memory.record_alloc(role, bytes));
        let mut world = self.world.borrow_mut();
        let id = world.allocated.len();
        world.allocated.push((role, elems, storage.element()));
        if role == BufferRole::Weight {
            world.weight_allocations += 1;
        }
        Ok(FakeBuffer { id, role, elems })
    }

    fn view(
        &self,
        buffer: &FakeBuffer,
        _storage: poot_target::BufferStorage,
    ) -> Result<FakeBuffer, Self::Error> {
        // A view shares the allocation; this fake states no per-storage bound.
        Ok(buffer.clone())
    }
    fn buffer_elems(&self, buffer: &FakeBuffer) -> usize {
        buffer.elems
    }

    fn load_kernel(
        &mut self,
        _key: &str,
        _kernel: poot_codegen::CompiledKernel,
    ) -> Result<(), FakeError> {
        Ok(())
    }

    fn begin(&mut self) -> Result<(), FakeError> {
        Ok(())
    }

    fn dispatch(&mut self, _d: DeviceDispatch<'_, Self>) -> Result<(), FakeError> {
        Ok(())
    }

    fn copy(
        &mut self,
        _src: &FakeBuffer,
        _src_offset: u64,
        _dst: &FakeBuffer,
    ) -> Result<(), FakeError> {
        Ok(())
    }

    fn finish(&mut self) -> Result<(), FakeError> {
        Ok(())
    }

    /// A replay is one step: the writes since the last one, grouped by the entry that owns them,
    /// become its record.
    fn replay(&mut self, _recording: &()) -> Result<(), FakeError> {
        let mut world = self.world.borrow_mut();
        world.events.push(DeviceEvent::Replay);
        let written: Vec<usize> = world.writes.keys().copied().collect();
        let Some(entry) = world
            .entry_inputs
            .iter()
            .position(|inputs| written.iter().any(|w| inputs.contains(w)))
        else {
            return Ok(());
        };
        let (kind, shape) = world.entries[entry];
        let bound = |world: &World, ordinal: usize| -> (ElementKind, Vec<u8>) {
            let id = world.entry_inputs[entry].get(ordinal).copied();
            (
                id.map_or(ElementKind::I32, |id| world.allocated[id].2),
                id.and_then(|id| world.writes.get(&id))
                    .cloned()
                    .unwrap_or_default(),
            )
        };
        let ints_at = |world: &World, ordinal| {
            let (kind, bytes) = bound(world, ordinal);
            ints(kind, &bytes)
        };
        // Input buffers are allocated in graph input order: token, pos, then the sampler suffix's
        // seed, params and top_k when the head declares them.
        let record = StepRecord {
            kind: Some(kind),
            shape: Some(shape),
            tokens: ints_at(&world, 0),
            positions: ints_at(&world, 1),
            seed: ints_at(&world, 2),
            params: floats(&bound(&world, 3).1),
            top_k: ints_at(&world, 4),
            inputs: world.entry_inputs[entry]
                .iter()
                .map(|id| world.writes.get(id).cloned().unwrap_or_default())
                .collect(),
            slot_keys: world.entry_slots[entry].0.clone(),
            output: Some(world.entry_slots[entry].1.clone()),
        };
        let owned = world.entry_inputs[entry].clone();
        for id in owned {
            world.writes.remove(&id);
        }
        world.steps.push(record.clone());
        world.last = record;
        Ok(())
    }

    fn write_with(
        &mut self,
        dst: &FakeBuffer,
        offset: usize,
        len: usize,
        fill: &mut dyn FnMut(std::ops::Range<usize>, &mut [u8]),
    ) -> Result<(), FakeError> {
        let mut world = self.world.borrow_mut();
        match dst.role {
            BufferRole::Input => {
                let mut bytes = vec![0u8; len];
                fill(offset..offset + len, &mut bytes);
                world.writes.insert(dst.id, bytes);
                world.events.push(DeviceEvent::Write(dst.id));
            }
            BufferRole::State => {
                let mut bytes = vec![0u8; len];
                fill(offset..offset + len, &mut bytes);
                world.state_writes.push((offset, len));
                world.state_bytes.push(bytes);
            }
            _ => {}
        }
        Ok(())
    }

    /// The only readback a step makes is its primary output (a zero-lane validation packet reads
    /// nothing), so every read is answered by the script.
    fn read(&mut self, _src: &FakeBuffer, out: &mut [u8]) -> Result<(), FakeError> {
        let mut world = self.world.borrow_mut();
        world.events.push(DeviceEvent::Read);
        let record = world.last.clone();
        let bytes = (world.script)(&record, out.len());
        assert_eq!(
            bytes.len(),
            out.len(),
            "the script answers the requested length"
        );
        out.copy_from_slice(&bytes);
        Ok(())
    }

    fn synchronize(&mut self) -> Result<(), FakeError> {
        self.world.borrow_mut().events.push(DeviceEvent::Wait);
        if self.world.borrow().fail_synchronize {
            return Err(FakeError);
        }
        Ok(())
    }

    fn device_time(&self) -> poot_executor::DeviceTime {
        poot_executor::DeviceTime::Unknown
    }

    fn abort(&mut self) -> Result<(), FakeError> {
        if self.world.borrow().fail_abort {
            return Err(FakeError);
        }
        Ok(())
    }
}

/// `Engine<FakeDevice>` plus the bookkeeping that tells the fake which buffers an entry owns.
struct Counting {
    inner: Engine<FakeDevice>,
    world: Shared,
    log: TraceLog,
}

impl Executor for Counting {
    fn target_set(&self) -> TargetSet {
        self.inner.target_set()
    }
    fn device_options(
        &self,
        limits: poot_graph_plan::CompileLimits,
    ) -> poot_graph_plan::DeviceOptions {
        self.inner.device_options(limits)
    }
    fn device_memory(&self) -> Vec<poot_executor::DeviceMemory> {
        self.inner.device_memory()
    }
    fn free_memory_bytes(&self) -> Option<u64> {
        self.inner.free_memory_bytes()
    }
    fn set_hosted_residency(&mut self, residency: poot_executor::HostedResidency) {
        self.inner.set_hosted_residency(residency);
    }
    fn hosted_residency(&self) -> poot_executor::HostedResidency {
        self.inner.hosted_residency()
    }

    fn load_weights(
        &mut self,
        store: Arc<WeightStore>,
        weights: Arc<WeightMap>,
        residency: Option<Arc<poot_graph_plan::multi_device::ResidencyPlan>>,
    ) -> Result<ExecutableId, ExecError> {
        self.inner.load_weights(store, weights, residency)
    }

    fn add_entry(
        &mut self,
        exe: ExecutableId,
        program: &StagedProgram,
    ) -> Result<EntryId, ExecError> {
        if self.world.borrow().fail_add_entry {
            return Err(ExecError::Device(Box::new(poot_executor::DeviceError {
                backend: "fake",
                source: Box::new(FakeError),
            })));
        }
        let before = self.world.borrow().allocated.len();
        let id = self.inner.add_entry(exe, program)?;
        let mut world = self.world.borrow_mut();
        // Loading an entry writes its computed constants into input buffers: not a step's binding.
        world.writes.clear();
        world.add_entry_calls += 1;
        let inputs: Vec<usize> = (before..world.allocated.len())
            .filter(|&i| world.allocated[i].0 == BufferRole::Input)
            .collect();
        // The entry's input buffers are allocated in the order of the program's stages' inputs, a slot
        // two stages declare once.
        let mut keys: Vec<String> = Vec::new();
        for (_, _, compiled) in program.stages() {
            let graph = compiled.graph();
            for &id in graph.inputs() {
                let meta = graph.meta(id);
                let key = match meta.storage {
                    poot_graph_ir::Storage::Computed(_) => format!("computed.{id}"),
                    poot_graph_ir::Storage::Slot(Slot::Owned(role))
                        if role == poot_graph_plan::EXPERT_POOL
                            || role == poot_graph_plan::EXPERT_POOL_MAP =>
                    {
                        continue;
                    }
                    poot_graph_ir::Storage::Slot(_) => {
                        meta.slot_key().expect("a slot carries its key").to_string()
                    }
                    _ => continue,
                };
                // A boundary between stages is the producer's buffer, not an input of its own.
                if key.contains("boundary.") {
                    continue;
                }
                if !keys.contains(&key) {
                    keys.push(key);
                }
            }
        }
        assert_eq!(
            keys.len(),
            inputs.len(),
            "one input buffer per slot or computed input: {keys:?}"
        );
        let (_, _, last) = program.stages().last().expect("a program has a stage");
        let output = last.graph().aval(last.graph().result());
        world
            .entry_slots
            .push((keys, (output.dtype, output.shape.clone())));
        world.entry_inputs.push(inputs);
        let traced = *self
            .log
            .lock()
            .unwrap()
            .last()
            .expect("the model traced this entry");
        world.entries.push(traced);
        Ok(id)
    }

    fn step(
        &mut self,
        exe: ExecutableId,
        entry: EntryId,
        inputs: &StepInputs<'_>,
        sync: &mut dyn HostSync,
    ) -> Result<StepOutputs<'_>, ExecError> {
        self.inner.step(exe, entry, inputs, sync)
    }

    fn step_chain(
        &mut self,
        exe: ExecutableId,
        steps: &[poot_executor::ChainStep<'_, '_>],
        feed: &poot_executor::ChainFeed,
        sync: &mut dyn HostSync,
    ) -> Result<poot_executor::ChainOutputs<'_>, ExecError> {
        self.inner.step_chain(exe, steps, feed, sync)
    }
    fn step_late(
        &mut self,
        exe: ExecutableId,
        entry: EntryId,
        inputs: &StepInputs<'_>,
        late: &mut dyn poot_executor::LateInputs,
        sync: &mut dyn HostSync,
    ) -> Result<StepOutputs<'_>, ExecError> {
        self.inner.step_late(exe, entry, inputs, late, sync)
    }
    fn reset_state(&mut self, exe: ExecutableId, scope: StateScope) -> Result<(), ExecError> {
        if self.world.borrow().fail_reset {
            return Err(ExecError::Device(Box::new(poot_executor::DeviceError {
                backend: "fake",
                source: Box::new(FakeError),
            })));
        }
        self.inner.reset_state(exe, scope)
    }

    fn write_state_range(
        &mut self,
        exe: ExecutableId,
        name: &str,
        row: usize,
        from: usize,
        values: poot_tensor::HostView<'_>,
    ) -> Result<(), ExecError> {
        self.inner.write_state_range(exe, name, row, from, values)
    }
    fn remove_entry(&mut self, exe: ExecutableId, entry: EntryId) -> Result<(), ExecError> {
        if self.world.borrow().fail_remove {
            return Err(ExecError::Device(Box::new(poot_executor::DeviceError {
                backend: "fake",
                source: Box::new(FakeError),
            })));
        }
        self.inner.remove_entry(exe, entry)
    }

    fn stats(&self) -> ExecutorStats {
        self.inner.stats()
    }

    fn unload(&mut self, exe: ExecutableId) -> Result<(), ExecError> {
        if self.world.borrow().fail_unload {
            return Err(ExecError::Device(Box::new(poot_executor::DeviceError {
                backend: "fake",
                source: Box::new(FakeError),
            })));
        }
        self.inner.unload(exe)
    }
}

/// The fixed logits the fake device answers with, per committed step: `rows[i]` answers the i-th
/// readback, the last row repeats. A request for the suffix's `[token, non_finite_index]` is answered
/// with the greedy argmax of the row (or its first non-finite index), what the device would have
/// computed; a request for the logits row is answered with the row itself.
fn logits_script(rows: Vec<Vec<f32>>) -> Script {
    let mut reads = 0usize;
    Box::new(move |record, len| {
        let mut row = rows[reads.min(rows.len() - 1)].clone();
        reads += 1;
        // An adjusted head adds the guided mask the step bound to the logits before the draw.
        if let Some(mask) = record.slot_f32("sampler.mask") {
            for (logit, add) in row.iter_mut().zip(mask) {
                *logit += add;
            }
        }
        if len == 8 {
            let non_finite = row.iter().position(|v| !v.is_finite());
            let token = row
                .iter()
                .enumerate()
                .fold((0usize, f32::NEG_INFINITY), |best, (i, &v)| {
                    if v > best.1 { (i, v) } else { best }
                })
                .0;
            let mut out = (token as i32).to_le_bytes().to_vec();
            out.extend((non_finite.map_or(-1, |i| i as i32)).to_le_bytes());
            out
        } else {
            assert_eq!(len, VOCAB * 4, "the logits row is [1, 1, vocab] f32");
            row.iter().flat_map(|v| v.to_le_bytes()).collect()
        }
    })
}

/// A row that favors `token`.
fn favoring(token: usize) -> Vec<f32> {
    let mut row = vec![0.0; VOCAB];
    row[token] = 5.0;
    row
}

struct Rig<S: State = Unprepared> {
    driver: Driver<S>,
    world: Shared,
}

impl Rig {
    /// The rig serving the contiguous layout, nothing prepared: a request prepares what it needs.
    fn serve(self) -> Rig<Serving> {
        Rig {
            driver: self.driver.serve(AdmittedKvLayout::Contiguous),
            world: self.world,
        }
    }

    /// The rig serving `shapes`, or the typed refusal (the refused rig's driver is dropped).
    fn prepare(self, shapes: &ServingShapes<'_>) -> Result<Rig<Serving>, DriverError> {
        Ok(Rig {
            driver: self.driver.prepare(shapes)?,
            world: self.world,
        })
    }
}

pub(super) struct RigOptions {
    variant: Variant,
    granule: usize,
    chunk: usize,
    capacity: usize,
    max_entries: usize,
    max_retained_bytes: u64,
    charge: crate::driver::RetentionCharge,
    max_positions: usize,
    /// Speculate with the rig's own model as the draft, `k` tokens a round.
    draft_model_k: Option<NonZeroUsize>,
    /// Speculate by prompt lookup `(ngram, k)`.
    draft_lookup: Option<(NonZeroUsize, NonZeroUsize)>,
    /// The KV dtype the driver options name.
    kv_dtype: Option<KvDtype>,
    /// The KV dtype the family's config prefers.
    model_kv: Option<KvDtype>,
}

impl Default for RigOptions {
    fn default() -> Self {
        Self {
            variant: Variant::Plain,
            granule: 1,
            chunk: 4,
            capacity: 64,
            max_entries: 64,
            max_retained_bytes: 1 << 40,
            charge: crate::driver::program_retention,
            max_positions: 256,
            draft_model_k: None,
            draft_lookup: None,
            kv_dtype: None,
            model_kv: None,
        }
    }
}

fn build_rig(options: RigOptions, script: Script) -> Result<Rig, DriverError> {
    let log: TraceLog = Arc::default();
    let family_log = log.clone();
    // The registry holds fn pointers; the fake family reads its trace log through a thread-local so the
    // build function stays a plain `fn`.
    TRACE_LOG.with(|slot| *slot.borrow_mut() = Some(family_log));
    let registry = Registry::of(&[FamilyEntry {
        family: TINY,
        keys: &[(ConfigSource::HfModelType, "tiny")],
        build: |raw, store| {
            let log = TRACE_LOG.with(|slot| slot.borrow().clone().expect("rig sets the log"));
            build_tiny(raw, store, log)
        },
    }])
    .unwrap();
    let mut config = tiny_config(options.granule, options.max_positions, options.variant);
    if let Some(kv) = options.model_kv {
        config["kv_dtype"] = serde_json::json!(kv.as_str());
    }
    let raw = RawConfig::HfJson {
        config: &config,
        generation: None,
        preprocessor: None,
    };
    let handle =
        ModelHandle::from_checkpoint(&raw, tiny_store(options.variant), &registry, |_| {
            Ok(tiny_text())
        })?;
    let world: Shared = Rc::new(RefCell::new(World {
        script,
        entries: Vec::new(),
        entry_inputs: Vec::new(),
        allocated: Vec::new(),
        writes: HashMap::new(),
        state_writes: Vec::new(),
        state_bytes: Vec::new(),
        entry_slots: Vec::new(),
        events: Vec::new(),
        last: StepRecord::default(),
        steps: Vec::new(),
        weight_allocations: 0,
        add_entry_calls: 0,
        fail_remove: false,
        fail_unload: false,
        fail_synchronize: false,
        fail_abort: false,
        fail_reset: false,
        fail_add_entry: false,
    }));
    let device = FakeDevice {
        world: world.clone(),
        memory: poot_runtime_common::MemoryCounters::default(),
    };
    let executor = Counting {
        inner: Engine::new(device),
        world: world.clone(),
        log,
    };
    let compile = CompileOptions::new(poot_graph_plan::CompileLimits::STANDARD);
    let handle = Arc::new(handle);
    let draft = match (options.draft_model_k, options.draft_lookup) {
        (Some(k), _) => crate::driver::DraftPolicy::DraftModel {
            handle: Arc::clone(&handle),
            k,
        },
        (None, Some((ngram, k))) => crate::driver::DraftPolicy::PromptLookup { ngram, k },
        (None, None) => crate::driver::DraftPolicy::Off,
    };
    let driver = Driver::new(
        handle,
        Box::new(executor),
        DriverOptions {
            kv_dtype: options.kv_dtype,
            prefill: compile.clone(),
            decode: compile,
            capacity: nz(options.capacity),
            prefill_chunk: nz(options.chunk),
            trace: poot_graph_ir::TraceLimits::for_tests_with_tokens(nz(64)),
            prepared: PreparedSetLimits {
                max_entries: nz(options.max_entries),
                max_retained_bytes: NonZeroU64::new(options.max_retained_bytes).unwrap(),
            },
            charge: options.charge,
            draft,
            hidden_window: None,
            matmul_precision: None,
        },
    )?;
    Ok(Rig { driver, world })
}

thread_local! {
    static TRACE_LOG: RefCell<Option<TraceLog>> = const { RefCell::new(None) };
}

fn rig_default(script: Script) -> Rig<Serving> {
    build_rig(RigOptions::default(), script).unwrap().serve()
}

fn request(prompt: &[u32], max_new: usize, sampler: Sampler) -> GenerateRequest {
    GenerateRequest {
        prompt: prompt.to_vec(),
        max_new,
        sampler,
        stops: Vec::new(),
        ignore_eos: false,
    }
}

fn run(rig: &mut Rig<Serving>, request: GenerateRequest) -> Result<Generation, DriverError> {
    rig.driver.generate(request, &mut |_: u32, _: &str| {
        GenerationControl::Continue(())
    })
}

/// The `(kind, tokens)` of every replayed step, in order.
fn step_shapes(rig: &Rig<Serving>) -> Vec<(StepKind, usize)> {
    rig.world
        .borrow()
        .steps
        .iter()
        .map(|s| (s.kind.unwrap(), s.tokens.len()))
        .collect()
}

// ---------------------------------------------------------------------------------------------
// Rows.
// ---------------------------------------------------------------------------------------------

/// POOT-1395: every step a driver traces stores the KV dtype it resolved: the user's
/// [`DriverOptions::kv_dtype`], else the model's preference ([`ModelConfig::kv_dtype`]), else f16. The
/// shapes are the ones the model's `trace` received, prefill and decode alike. Mutation: resolve the model's
/// preference before the user's (`model.or(user)` in `KvDtype::resolve`); the user-over-model case goes red.
#[test]
fn every_traced_step_stores_the_kv_dtype_the_driver_resolved() {
    let cases = [
        (None, None, KvDtype::F16),
        (None, Some(KvDtype::Bf16), KvDtype::Bf16),
        (Some(KvDtype::F32), Some(KvDtype::Bf16), KvDtype::F32),
        (Some(KvDtype::Bf16), None, KvDtype::Bf16),
    ];
    for (user, model, want) in cases {
        let options = RigOptions {
            kv_dtype: user,
            model_kv: model,
            ..RigOptions::default()
        };
        let mut rig = build_rig(
            options,
            logits_script(vec![favoring(1), favoring(2), favoring(3)]),
        )
        .unwrap()
        .serve();
        run(&mut rig, request(&[5, 6], 3, Sampler::greedy())).unwrap();
        assert_eq!(
            rig.driver.kv_dtype(),
            want,
            "user {user:?}, model {model:?}"
        );
        let log = TRACE_LOG.with(|slot| slot.borrow().clone().expect("the rig set the log"));
        let traced = log.lock().unwrap().clone();
        let kinds: Vec<StepKind> = traced.iter().map(|&(kind, _)| kind).collect();
        assert!(
            kinds.contains(&StepKind::Prefill) && kinds.contains(&StepKind::Decode),
            "a prefill and a decode step were traced: {kinds:?}"
        );
        for (kind, shape) in traced {
            assert_eq!(
                shape.kv_dtype, want,
                "user {user:?}, model {model:?}: a traced {kind:?} step"
            );
        }
    }
}

/// POOT-1391: a driver hands its executor back unloaded, and a driver of another capacity opens on it and
/// serves the same request: the way one process measures several capacities when the runtime cannot open a
/// second executor (ROCm). An executor that refuses the unload is the answer, not an executor handed back
/// with the weights still loaded. Mutation: drop the `unload` loop in `Driver::into_executor`; the refusal
/// half then gets an executor where it expects `ExecError`.
#[test]
fn a_returned_executor_serves_a_driver_of_another_capacity() {
    let script = || {
        logits_script(vec![
            favoring(1),
            favoring(2),
            favoring(3),
            favoring(1),
            favoring(2),
            favoring(3),
        ])
    };
    let mut first = build_rig(RigOptions::default(), script()).unwrap().serve();
    let before = run(&mut first, request(&[5, 6], 3, Sampler::greedy())).unwrap();
    assert_eq!(before.tokens, [1, 2, 3]);
    let handle = Arc::clone(&first.driver.handle);
    let options = DriverOptions {
        capacity: nz(first.driver.settings.options.capacity.get() * 2),
        ..first.driver.settings.options.clone()
    };
    let executor = first.driver.into_executor().unwrap();
    let mut second = Rig {
        driver: Driver::new(handle, executor, options)
            .unwrap()
            .serve(AdmittedKvLayout::Contiguous),
        world: first.world,
    };
    let after = run(&mut second, request(&[5, 6], 3, Sampler::greedy())).unwrap();
    assert_eq!(
        after.tokens,
        [1, 2, 3],
        "the second capacity decodes the same request"
    );

    let refusing = build_rig(RigOptions::default(), script()).unwrap().serve();
    refusing.world.borrow_mut().fail_unload = true;
    assert!(
        matches!(
            refusing.driver.into_executor().err(),
            Some(DriverError::Device(_))
        ),
        "a refused unload is the driver's error"
    );
}

/// SC-002 (EOS): the model's end-of-sequence token ends the run and is not part of the output; no
/// step runs after it. Mutation: treat EOS as an ordinary token (skip the `is_eos` break); the run
/// then continues to `max_new` and the tokens hold the EOS id.
#[test]
fn eos_ends_the_run_and_is_not_emitted() {
    let mut rig = rig_default(logits_script(vec![
        favoring(1),
        favoring(2),
        favoring(EOS as usize),
        favoring(3),
    ]));
    let out = run(&mut rig, request(&[5, 6], 10, Sampler::greedy())).unwrap();
    assert_eq!(out.tokens, [1, 2]);
    assert_eq!(out.finish, FinishReason::Eos);
    // 2 prefill tokens (one chunk), then one decode step per token that was fed back: 1 and 2.
    assert_eq!(rig.driver.stats().steps, 3);
}

/// `ignore_eos` keeps the run going through the end-of-sequence token, which is then an ordinary
/// token of the output (fixed-length measurements). Mutation: ignore the flag when building the stop
/// rule; the run ends at the EOS and the tokens are `[1]`.
#[test]
fn ignore_eos_runs_through_the_end_of_sequence_token() {
    let mut rig = rig_default(logits_script(vec![
        favoring(1),
        favoring(EOS as usize),
        favoring(2),
    ]));
    let mut req = request(&[5], 3, Sampler::greedy());
    req.ignore_eos = true;
    let out = run(&mut rig, req).unwrap();
    assert_eq!(out.tokens, [1, EOS, 2]);
    assert_eq!(out.finish, FinishReason::MaxTokens);
}

/// SC-002 (`max_new = 0`): zero tokens, and nothing is traced, compiled, added or dispatched.
/// Mutation: let a request of no token reach the loop (answer `NonZeroUsize::new(max_new.max(1))` from
/// `Driver::token_budget`); the loop then prefills and emits a token.
#[test]
fn max_new_zero_generates_nothing_and_touches_no_device() {
    let mut rig = rig_default(logits_script(vec![favoring(1)]));
    let out = run(&mut rig, request(&[5, 6], 0, Sampler::greedy())).unwrap();
    assert!(out.tokens.is_empty());
    let stats = rig.driver.stats();
    assert_eq!(
        (stats.steps, stats.compiles, stats.entries_added),
        (0, 0, 0)
    );
    assert_eq!(rig.world.borrow().add_entry_calls, 0);
}

/// POOT-1257 SC-003: a turn of `max_new = 0` emits no token and runs no step, on a new conversation and
/// on one that holds a sequence, and leaves the conversation as it was: the next turn prefills what it
/// would have. Mutation: let a request of no token reach the loop (answer `NonZeroUsize::new(max_new.max(1))`
/// from `Driver::token_budget`); the sink receives a token.
#[test]
fn a_turn_of_max_new_zero_emits_no_token() {
    let mut rig = rig_default(logits_script(vec![favoring(1)]));
    let mut conversation = crate::driver::Conversation::default();
    let silent = |rig: &mut Rig<Serving>,
                  conversation: &mut crate::driver::Conversation,
                  context: &[u32]| {
        let steps = rig.driver.stats().steps;
        let mut sunk = Vec::new();
        let out = rig
            .driver
            .generate_turn(
                conversation,
                request(context, 0, Sampler::greedy()),
                &mut |token: u32, _: &str| {
                    sunk.push(token);
                    GenerationControl::Continue(())
                },
            )
            .unwrap();
        assert_eq!((sunk, out.tokens), (Vec::new(), Vec::new()));
        assert_eq!(out.finish, FinishReason::MaxTokens);
        assert_eq!(rig.driver.stats().steps, steps, "no step ran");
    };

    silent(&mut rig, &mut conversation, &[5, 6, 7]);
    assert_eq!(rig.driver.stats().compiles, 0, "nothing was prepared");
    let (_, positions) = turn(&mut rig, &mut conversation, &[5, 6, 7], 3);
    assert_eq!(prefill_positions(&positions, 3, 0), [0, 1, 2]);

    silent(&mut rig, &mut conversation, &[5, 6, 7, 1, 1, 1, 8]);
    let context = [5, 6, 7, 1, 1, 1, 8, 9];
    let (_, positions) = turn(&mut rig, &mut conversation, &context, 2);
    assert_eq!(prefill_positions(&positions, context.len(), 5), [5, 6, 7]);
}

/// Every generation entry checks the prompt and `max_new` before it prepares anything, a request of no
/// token included. Mutation: skip `check_admission` in `Driver::token_budget`; the empty prompt of no
/// token is answered, and the over-long turn compiles its entries before it is refused.
#[test]
fn every_generation_entry_checks_the_request_before_preparing_anything() {
    let mut rig = rig_default(logits_script(vec![favoring(1)]));
    let capacity = rig.driver.settings.options.capacity.get();
    for (prompt, max_new) in [(vec![], 0), (vec![5], capacity), (vec![5], capacity + 1)] {
        let once = run(&mut rig, request(&prompt, max_new, Sampler::greedy())).unwrap_err();
        let turned = rig
            .driver
            .generate_turn(
                &mut crate::driver::Conversation::default(),
                request(&prompt, max_new, Sampler::greedy()),
                &mut |_: u32, _: &str| GenerationControl::Continue(()),
            )
            .unwrap_err();
        for error in [once, turned] {
            assert!(
                matches!(
                    error,
                    DriverError::InvalidRequest(
                        InvalidRequest::EmptyPrompt | InvalidRequest::Capacity { .. }
                    )
                ),
                "{error:?}"
            );
        }
        assert_eq!(rig.driver.stats().compiles, 0, "max_new {max_new}");
    }
}

/// SC-002 (stop strings): generation ends at the token that completes a stop string, with no decode
/// step after it. Mutation: check the stop after the next decode step instead of before it; one more
/// step is dispatched and the step count assertion fails.
#[test]
fn a_stop_string_ends_generation_without_decoding_past_it() {
    let mut rig = rig_default(logits_script(vec![
        favoring(1),
        favoring(2),
        favoring(3),
        favoring(4),
    ]));
    let mut req = request(&[5], 10, Sampler::greedy());
    req.stops = vec!["b c".to_string()];
    let out = run(&mut rig, req).unwrap();
    assert_eq!(out.tokens, [1, 2, 3]);
    assert_eq!(out.finish, FinishReason::Stop);
    // one prefill token, then the decode steps that fed back 1 and 2 (3 completed the stop).
    assert_eq!(rig.driver.stats().steps, 3);
}

/// SC-002 (penalty history): the adjusted head reads the sequence's history row on the device, and the
/// driver seeds that row once from the host sampler (the prompt's counts, the bias) and binds the penalty
/// triple. The row is seeded before the first picking step and not again while every draw is committed:
/// the head adds each draw to the row itself.
/// Mutations: skip `seed_context` (the seeded row lacks the prompt token's count) and bind the penalty
/// slot from a default sampler (the triple is `(1, 0, 0)`).
#[test]
fn the_penalty_history_is_seeded_once_from_the_prompt_and_the_penalties_are_bound() {
    let mut rig = rig_default(logits_script(vec![favoring(3)]));
    let sampler = Sampler::greedy()
        .with_penalties(1.0, 1.0, 0.0)
        .with_logit_bias(std::collections::HashMap::from([(7u32, 0.5f32)]));
    run(&mut rig, request(&[3], 2, sampler)).unwrap();

    let mut reference = Sampler::greedy()
        .with_penalties(1.0, 1.0, 0.0)
        .with_logit_bias(std::collections::HashMap::from([(7u32, 0.5f32)]));
    reference.seed_context(&[3]);
    let seeded: Vec<u8> = reference
        .history_row(VOCAB)
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let world = rig.world.borrow();
    let seeds: Vec<&Vec<u8>> = world
        .state_bytes
        .iter()
        .filter(|bytes| bytes.len() == seeded.len() && bytes.iter().any(|&b| b != 0))
        .collect();
    assert_eq!(
        seeds,
        [&seeded],
        "one history seed holding the prompt's counts and the bias"
    );
    for step in &world.steps {
        assert_eq!(step.slot_f32("sampler.penalty").unwrap(), [1.0, 1.0, 0.0]);
        assert_eq!(step.slot_i32("sampler.history_read").unwrap(), [0]);
    }
    drop(world);
    assert_eq!(
        rig.driver.stats().host_picks,
        0,
        "a penalty is a device request: no pick took the host path"
    );
}

/// SC-002 (guided exhaustion forces EOS): once a choice constraint has produced its whole sequence
/// it allows only EOS, so the run ends with it even though the logits favor a token the mask
/// forbids. The mask is bound to the device head each step; the fake device adds it to the logits.
/// Mutation: do not advance the constraint with each generated token (skip `observe`); the
/// constraint never completes and the run reaches `max_new` repeating the first token.
#[test]
fn an_exhausted_constraint_forces_eos() {
    let text = tiny_text();
    let constraint = text.build_choice_constraint(&["ab".to_string()]).unwrap();
    let mut rig = rig_default(logits_script(vec![favoring(9)]));
    let sampler = Sampler::greedy().with_constraint(constraint);
    let out = run(&mut rig, request(&[5], 10, sampler)).unwrap();
    assert_eq!(out.tokens, [1, 2]);
    assert_eq!(out.finish, FinishReason::Eos);
}

/// SC-003 (suffix path): a non-finite logit the device reports is a typed sampler error from the
/// driver, not a token. Mutation: ignore the readback's non-finite index in `read_tokens`.
#[test]
fn a_non_finite_logit_on_the_device_suffix_is_a_typed_error() {
    let mut row = favoring(1);
    row[5] = f32::NAN;
    let mut rig = rig_default(logits_script(vec![row]));
    let err = run(&mut rig, request(&[5], 3, Sampler::greedy())).unwrap_err();
    assert!(
        matches!(
            err,
            DriverError::Sampler(SamplerFault::NonFiniteLogit {
                index: 5,
                value: None
            })
        ),
        "{err:?}"
    );
}

/// SC-003 (adjusted head): a non-finite logit under penalties is the same typed error naming the index,
/// from the adjusted head's readback. The raw NaN survives the adjustment, so the draw flags it.
/// Mutation: ignore the readback's non-finite index in `read_pick`.
#[test]
fn a_non_finite_logit_under_an_adjusted_head_is_a_typed_error() {
    let mut row = favoring(1);
    row[2] = f32::NAN;
    let mut rig = rig_default(logits_script(vec![row]));
    let sampler = Sampler::greedy().with_penalties(1.0, 1.0, 0.0);
    let err = run(&mut rig, request(&[5], 3, sampler)).unwrap_err();
    assert!(
        matches!(
            err,
            DriverError::Sampler(SamplerFault::NonFiniteLogit {
                index: 2,
                value: None
            })
        ),
        "{err:?}"
    );
}

/// SC-005: with the capacity at 8x the live length, every step still binds `Slot::Pos` to the live
/// absolute positions, and capacity sizes only the step's shape. Mutation: fill `Pos` from the
/// capacity (`capacity - 1`); the positions assertion fails.
#[test]
fn pos_is_the_live_position_whatever_the_capacity() {
    let options = RigOptions {
        capacity: 64,
        ..RigOptions::default()
    };
    let mut rig = build_rig(options, logits_script(vec![favoring(1)]))
        .unwrap()
        .serve();
    run(&mut rig, request(&[5, 6, 7], 3, Sampler::greedy())).unwrap();
    let world = rig.world.borrow();
    let positions: Vec<Vec<i32>> = world.steps.iter().map(|s| s.positions.clone()).collect();
    // 3 prompt tokens plan as [2, 1] at chunk 4, then two decode steps.
    assert_eq!(positions, [vec![0, 1], vec![2], vec![3], vec![4]]);
    for step in &world.steps {
        assert_eq!(
            step.shape.unwrap().capacity.get(),
            64,
            "capacity sizes buffers"
        );
    }
}

/// SC-006: a guided request runs the adjusted head and gets a token its mask allows, reading back only
/// the token pair, and an ordinary request runs the plain head. Neither picks on the host.
/// Mutation: make `step_head` return the logits head for an adjusted need; the guided request reads
/// back the whole logits row and the byte count is no longer eight.
#[test]
fn a_guided_request_masks_on_the_device_and_reads_back_only_its_token() {
    let text = tiny_text();
    let constraint = text.build_choice_constraint(&["c".to_string()]).unwrap();
    let mut rig = rig_default(logits_script(vec![favoring(9)]));
    let guided = Sampler::greedy().with_constraint(constraint);
    let out = run(&mut rig, request(&[5], 1, guided)).unwrap();
    assert_eq!(
        out.tokens,
        [3],
        "the mask allows only `c` (id 3), the logits favor 9"
    );
    assert_eq!(rig.driver.stats().host_picks, 0);
    assert_eq!(
        rig.driver.executor_stats().output_read_bytes,
        8,
        "one (token, flag) pair came back, not a vocabulary of logits"
    );

    let mut rig = rig_default(logits_script(vec![favoring(9)]));
    let out = run(&mut rig, request(&[5], 1, Sampler::greedy())).unwrap();
    assert_eq!(out.tokens, [9]);
    assert_eq!(rig.driver.stats().host_picks, 0);
}

/// SC-001 (host side): a sampled request binds the sampler slots the suffix declares from its own
/// `Sampler`: one seed per committed step, in the stream order a host draw would use, and a
/// placeholder (which does not advance the stream) on each prefill step whose output is discarded.
/// Mutation: draw a sampler seed for every row including discarded prefill steps; the discarded prefill
/// steps consume seeds and every committed seed shifts.
#[test]
fn a_sampled_request_binds_its_sampler_slots_and_discarded_steps_leave_the_stream_alone() {
    let mut rig = rig_default(logits_script(vec![favoring(1)]));
    run(
        &mut rig,
        request(&[1; 11], 3, Sampler::new(1.0, 0, 1.0, 42)),
    )
    .unwrap();
    let mut reference = Sampler::new(1.0, 0, 1.0, 42);
    let drawn: Vec<i32> = (0..3)
        .map(|_| reference.next_device_seed() as i32)
        .collect();
    let world = rig.world.borrow();
    let seeds: Vec<Vec<i32>> = world.steps.iter().map(|s| s.seed.clone()).collect();
    assert_eq!(
        seeds,
        [
            vec![0],
            vec![0],
            vec![0],
            vec![drawn[0]],
            vec![drawn[1]],
            vec![drawn[2]]
        ]
    );
    for step in &world.steps {
        assert_eq!(
            step.params,
            [1.0, f32::NEG_INFINITY, 1.0],
            "[inv_temp, floor_offset, noise]"
        );
        assert!(
            step.top_k.is_empty(),
            "a plain temperature draw declares no top_k slot"
        );
    }
    drop(world);

    let mut rig = rig_default(logits_script(vec![favoring(1)]));
    run(&mut rig, request(&[1; 2], 1, Sampler::new(1.0, 5, 1.0, 7))).unwrap();
    let world = rig.world.borrow();
    assert_eq!(world.steps[0].top_k, [5]);
}

/// The token count of every replayed step, in order.
fn piece_sizes(rig: &Rig<Serving>) -> Vec<usize> {
    step_shapes(rig).into_iter().map(|(_, n)| n).collect()
}

/// SC-007: chunk 4 / granule 1 plans an 11-token prompt as [4, 4, 2, 1] through the real loop, and
/// every tail 0..3 stays in the admitted set {1, 2, 4}. Mutation: plan the tail as one piece of 3
/// ([4, 4, 3]); the exact-sequence assertion fails.
#[test]
fn the_chunk_plan_runs_as_exactly_its_pieces() {
    let mut rig = rig_default(logits_script(vec![favoring(1)]));
    run(&mut rig, request(&[1; 11], 1, Sampler::greedy())).unwrap();
    assert_eq!(piece_sizes(&rig), [4, 4, 2, 1]);

    let mut seen = BTreeSet::new();
    for tail in 0..4 {
        let mut rig = rig_default(logits_script(vec![favoring(1)]));
        run(&mut rig, request(&vec![1; 8 + tail], 1, Sampler::greedy())).unwrap();
        seen.extend(piece_sizes(&rig));
    }
    assert_eq!(seen, BTreeSet::from([1, 2, 4]));
}

/// SC-007 (granule 2): a 5-token prompt is [4, decode(1)] and a 7-token prompt [4, 2, decode(1)];
/// the tail below one granule runs as decode steps and the model never sees a misaligned prefill.
#[test]
fn a_tail_below_the_granule_runs_as_decode_steps() {
    let options = || RigOptions {
        granule: 2,
        ..RigOptions::default()
    };
    let mut rig = build_rig(options(), logits_script(vec![favoring(1)]))
        .unwrap()
        .serve();
    run(&mut rig, request(&[1; 5], 1, Sampler::greedy())).unwrap();
    assert_eq!(
        step_shapes(&rig),
        [(StepKind::Prefill, 4), (StepKind::Decode, 1)]
    );
    let mut rig = build_rig(options(), logits_script(vec![favoring(1)]))
        .unwrap()
        .serve();
    run(&mut rig, request(&[1; 7], 1, Sampler::greedy())).unwrap();
    assert_eq!(
        step_shapes(&rig),
        [
            (StepKind::Prefill, 4),
            (StepKind::Prefill, 2),
            (StepKind::Decode, 1)
        ]
    );
}

/// SC-009: after `prepare` warms the admitted set at one capacity and head, requests drawn from it
/// compile and add nothing, however their prompts, tokens and seeds vary. Mutations: key the entry
/// cache on the live position (every new position compiles), and skip the decode entry in `prepare`
/// (the first request compiles it).
#[test]
fn a_prepared_set_replays_without_compiling() {
    let options = RigOptions {
        capacity: 32,
        ..RigOptions::default()
    };
    let rig = build_rig(options, logits_script(vec![favoring(1), favoring(2)])).unwrap();
    let mut rig = rig
        .prepare(&ServingShapes::turn(
            AdmittedKvLayout::Contiguous,
            &[EntrySuffix::GREEDY],
        ))
        .unwrap();
    let warmed = rig.driver.stats();
    let entries = rig.driver.prepared_entries();
    for (prompt, max_new) in [(vec![1u32; 4], 3usize), (vec![2; 7], 4), (vec![3; 11], 5)] {
        run(&mut rig, request(&prompt, max_new, Sampler::greedy())).unwrap();
    }
    let after = rig.driver.stats();
    assert_eq!(
        (after.compiles, after.entries_added),
        (warmed.compiles, warmed.entries_added)
    );
    assert_eq!(
        rig.world.borrow().add_entry_calls as u64,
        warmed.entries_added
    );
    assert_eq!(rig.driver.prepared_entries(), entries);
    assert_eq!(
        entries, 3,
        "prefill 4 and 2, and the one-token step prefill 1 and decode share"
    );
}

/// SC-010 (entry limit): with `max_entries = 2` and a fixed charge of 32 bytes per entry against 96,
/// the first two candidates enter, the third is a typed entry refusal, and both earlier entries stay
/// usable (a request that needs only them replays with no compile). Mutations: omit the entry check
/// (the third enters); drop the prepared entries when refusing (the replay recompiles).
#[test]
fn the_entry_limit_refuses_the_third_and_keeps_the_first_two() {
    let options = RigOptions {
        max_entries: 2,
        max_retained_bytes: 96,
        charge: |_| Retention::private(32),
        capacity: 8,
        ..RigOptions::default()
    };
    let rig = build_rig(options, logits_script(vec![favoring(1)])).unwrap();
    let refused = rig
        .driver
        .prepare(&ServingShapes::turn(
            AdmittedKvLayout::Contiguous,
            &[EntrySuffix::GREEDY],
        ))
        .unwrap_err();
    let err = refused.error;
    assert!(
        matches!(
            err,
            DriverError::PreparedSet(PreparedSetRefusal::Entries { held: 2, limit: 2 })
        ),
        "{err:?}"
    );
    // the refusal gives the driver back with the two entries it prepared.
    let mut rig = Rig {
        driver: refused.driver.serve(AdmittedKvLayout::Contiguous),
        world: rig.world,
    };
    assert_eq!(rig.driver.prepared_entries(), 2);
    assert_eq!(rig.driver.retained_bytes(), 64);
    // the first admitted candidate is prefill(4): a 4-token prompt replays it.
    let before = rig.driver.stats();
    let steps_before = rig.world.borrow().steps.len();
    let out = rig
        .driver
        .generate(
            request(&[1; 4], 1, Sampler::greedy()),
            &mut |_: u32, _: &str| GenerationControl::Continue(()),
        )
        .unwrap();
    assert_eq!(out.tokens, [1]);
    let after = rig.driver.stats();
    assert_eq!(
        after.compiles, before.compiles,
        "a prepared entry replays without compiling"
    );
    assert_eq!(rig.world.borrow().steps.len(), steps_before + 1);
}

/// SC-010 (byte limit): with room for four entries but 63 bytes at 32 per entry, the second candidate
/// is refused on bytes and the counters do not move. Mutation: omit the byte check; the second enters.
#[test]
fn the_byte_limit_refuses_the_second_without_moving_the_counters() {
    let options = RigOptions {
        max_entries: 4,
        max_retained_bytes: 63,
        charge: |_| Retention::private(32),
        ..RigOptions::default()
    };
    let rig = build_rig(options, logits_script(vec![favoring(1)])).unwrap();
    let refused = rig
        .driver
        .prepare(&ServingShapes::turn(
            AdmittedKvLayout::Contiguous,
            &[EntrySuffix::GREEDY],
        ))
        .unwrap_err();
    let (err, driver) = (refused.error, refused.driver);
    assert!(
        matches!(
            err,
            DriverError::PreparedSet(PreparedSetRefusal::Bytes {
                charge: 32,
                held: 32,
                would_retain: 64,
                limit: 63
            })
        ),
        "{err:?}"
    );
    assert_eq!(driver.prepared_entries(), 1);
    assert_eq!(driver.retained_bytes(), 32);
    assert_eq!(rig.world.borrow().add_entry_calls, 1);
}

/// A chunk the model's granule does not divide, and one above the trace limit, are typed option
/// errors before any entry exists.
#[test]
fn options_the_model_cannot_honor_are_typed_errors() {
    let misaligned = build_rig(
        RigOptions {
            granule: 2,
            chunk: 5,
            ..RigOptions::default()
        },
        logits_script(vec![favoring(1)]),
    );
    assert!(matches!(
        misaligned,
        Err(DriverError::InvalidOptions(
            InvalidOptions::ChunkNotGranuleAligned {
                chunk: 5,
                granule: 2
            }
        ))
    ));
    let too_big = build_rig(
        RigOptions {
            capacity: 512,
            ..RigOptions::default()
        },
        logits_script(vec![favoring(1)]),
    );
    assert!(matches!(
        too_big,
        Err(DriverError::InvalidOptions(
            InvalidOptions::CapacityAboveMax {
                capacity: 512,
                max_positions: 256
            }
        ))
    ));
    let over = build_rig(
        RigOptions {
            chunk: 128,
            ..RigOptions::default()
        },
        logits_script(vec![favoring(1)]),
    );
    assert!(matches!(
        over,
        Err(DriverError::InvalidOptions(
            InvalidOptions::ChunkAboveTraceLimit {
                chunk: 128,
                max_tokens: 64
            }
        ))
    ));
}

#[test]
fn an_invalid_request_is_a_typed_error_that_dispatches_nothing() {
    let mut rig = rig_default(logits_script(vec![favoring(1)]));
    let err = run(&mut rig, request(&[], 3, Sampler::greedy())).unwrap_err();
    assert!(matches!(
        err,
        DriverError::InvalidRequest(InvalidRequest::EmptyPrompt)
    ));
    let err = run(&mut rig, request(&[1; 60], 10, Sampler::greedy())).unwrap_err();
    assert!(matches!(
        err,
        DriverError::InvalidRequest(InvalidRequest::Capacity {
            prompt: 60,
            max_new: 10,
            max: 64
        })
    ));
    assert_eq!(rig.driver.stats().steps, 0);
}

/// A family the registry does not hold is a typed `Unsupported::Registry`, not a panic or a string.
#[test]
fn an_unregistered_family_is_a_typed_refusal() {
    let config = serde_json::json!({"model_type": "no-such-family"});
    let raw = RawConfig::HfJson {
        config: &config,
        generation: None,
        preprocessor: None,
    };
    let err = ModelHandle::from_checkpoint(
        &raw,
        WeightStore::default(),
        &Registry::of(&[]).unwrap(),
        |_| Ok(tiny_text()),
    )
    .unwrap_err();
    assert!(
        matches!(err, DriverError::Unsupported(Unsupported::Registry(_))),
        "{err:?}"
    );
}

/// A sink that stops ends the run after the token it consumed, with no further step.
#[test]
fn a_sink_that_stops_ends_the_run() {
    let mut rig = rig_default(logits_script(vec![favoring(1), favoring(2), favoring(3)]));
    let mut seen = Vec::new();
    let out = rig
        .driver
        .generate(
            request(&[5], 10, Sampler::greedy()),
            &mut |id: u32, _: &str| {
                seen.push(id);
                if seen.len() == 2 {
                    GenerationControl::Break(())
                } else {
                    GenerationControl::Continue(())
                }
            },
        )
        .unwrap();
    assert_eq!(out.tokens, [1, 2]);
    assert_eq!(out.finish, FinishReason::Cancelled);
    assert_eq!(rig.driver.stats().steps, 2);
}

// ---------------------------------------------------------------------------------------------
// The production loader: `ModelHandle::load` over an HF directory and a GGUF file, model-free.
// ---------------------------------------------------------------------------------------------

/// `ModelHandle::load` of an HF directory builds the model from `config.json`, takes the end-of-sequence
/// set from the union of `config.json` and `generation_config.json`, reads the weights as stored and
/// the tokenizer from `tokenizer.json`. The checkpoint is the registry's own qwen2 fixture written out.
#[test]
fn a_hf_directory_loads_through_the_registry() {
    let registry = Registry::builtin().unwrap();
    let fixture = poot_models::test_support::family_fixtures::base(registry.entries()[0].family);
    let dir = poot_test_util::unique_temp_path("driver_hf_checkpoint");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("config.json"), fixture.config.to_string()).unwrap();
    std::fs::write(
        dir.join("generation_config.json"),
        serde_json::json!({"eos_token_id": [46, 47]}).to_string(),
    )
    .unwrap();
    poot_quant::test_support::safetensors::write(&dir.join("model.safetensors"), &fixture.store);
    tiny_text()
        .tokenizer()
        .save(dir.join("tokenizer.json"), false)
        .unwrap();

    let handle =
        ModelHandle::load(&dir, &registry, &crate::driver::LoadOptions::default()).unwrap();
    let config = handle.config();
    assert_eq!(config.family.as_str(), "qwen2");
    assert_eq!(config.vocab, 48);
    assert_eq!(
        config.eos,
        BTreeSet::from([46, 47]),
        "the union of both configs"
    );
    assert_eq!(handle.store(), &fixture.store, "weights exactly as stored");
    assert_eq!(handle.text().encode("a b").unwrap(), [1, 2]);

    let missing = ModelHandle::load(
        &dir.join("absent"),
        &registry,
        &crate::driver::LoadOptions::default(),
    )
    .unwrap_err();
    assert!(matches!(missing, DriverError::Load(_)), "{missing:?}");
}

/// The hex SHA-256 of `bytes`.
fn sha256_hex(bytes: &[u8]) -> String {
    poot_load::packed_safetensors::sha256_digest(bytes)
        .as_bytes()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

/// The integrity manifest text pinning every file of `dir` with its real digest, except that `wrong`
/// (when `Some`) replaces the digest of `file`.
fn manifest_text(dir: &std::path::Path, file: &str, wrong: Option<&str>) -> String {
    let mut files = serde_json::Map::new();
    for entry in std::fs::read_dir(dir).unwrap() {
        let name = entry.unwrap().file_name().to_string_lossy().into_owned();
        if name == "integrity.json" {
            continue;
        }
        let bytes = std::fs::read(dir.join(&name)).unwrap();
        let digest = match wrong {
            Some(wrong) if name == file => wrong.to_string(),
            _ => sha256_hex(&bytes),
        };
        files.insert(
            name,
            serde_json::json!({"length": bytes.len(), "sha256": digest}),
        );
    }
    serde_json::json!({ "files": files }).to_string()
}

/// The registry's qwen2 fixture as an HF directory, written with the shared safetensors writer, and
/// a manifest pinning every file of it (`model.safetensors` with `sha256_hex`, the real digest when `None`).
fn pinned_hf_directory(
    name: &str,
    weights: Option<&[u8]>,
    wrong_weights_digest: Option<&str>,
) -> (poot_test_util::UniqueTempPath, std::path::PathBuf) {
    let fixture = poot_models::test_support::family_fixtures::base(
        Registry::builtin().unwrap().entries()[0].family,
    );
    let dir = poot_test_util::unique_temp_path(name);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("config.json"), fixture.config.to_string()).unwrap();
    let weights_path = dir.join("model.safetensors");
    match weights {
        Some(bytes) => std::fs::write(&weights_path, bytes).unwrap(),
        None => poot_quant::test_support::safetensors::write(&weights_path, &fixture.store),
    }
    tiny_text()
        .tokenizer()
        .save(dir.join("tokenizer.json"), false)
        .unwrap();
    let manifest = dir.join("integrity.json");
    std::fs::write(
        &manifest,
        manifest_text(&dir, "model.safetensors", wrong_weights_digest),
    )
    .unwrap();
    (dir, manifest)
}

/// SC-006: a dense fixture written with the `poot-test-util` writer loads with no manifest and with
/// its right manifest; a manifest whose digest for `model.safetensors` is wrong is the typed
/// integrity error. Mutation: skip `check_pin_reader` in `Pins::check_weights`; the wrong-digest row loads.
#[test]
fn an_integrity_manifest_pins_the_weights_file() {
    let registry = Registry::builtin().unwrap();
    let (dir, manifest) = pinned_hf_directory("driver_integrity_ok", None, None);
    ModelHandle::load(&dir, &registry, &LoadOptions::default()).unwrap();
    let pinned = LoadOptions {
        integrity: Some(manifest),
        ..LoadOptions::default()
    };
    ModelHandle::load(&dir, &registry, &pinned).expect("the right pin admits the checkpoint");

    let wrong = "00".repeat(32);
    let (dir, manifest) = pinned_hf_directory("driver_integrity_bad", None, Some(&wrong));
    let pinned = LoadOptions {
        integrity: Some(manifest),
        ..LoadOptions::default()
    };
    let err = ModelHandle::load(&dir, &registry, &pinned).unwrap_err();
    assert!(
        matches!(
            err,
            DriverError::Load(ModelLoadError::Integrity(
                poot_load::packed_safetensors::PackedSafetensorsError::DigestMismatch { ref file }
            )) if file == "model.safetensors"
        ),
        "{err:?}"
    );
}

/// POOT-1258 SC-002: with an integrity manifest, every file the load reads is pinned and parsed from the
/// bytes that were hashed. A modified `tokenizer.json` (the pin is of the original) fails the load with the
/// digest mismatch naming it, and a manifest that leaves `tokenizer.json` or `config.json` out is the typed
/// `Unpinned`. Mutation: read `tokenizer.json` without `Pins::read` (no pin check); the modified-tokenizer
/// row loads.
#[test]
fn a_manifest_pins_the_tokenizer_and_the_config_not_only_the_weights() {
    let registry = Registry::builtin().unwrap();
    let (dir, manifest) = pinned_hf_directory("driver_integrity_tokenizer", None, None);
    let pinned = || LoadOptions {
        integrity: Some(manifest.clone()),
        ..LoadOptions::default()
    };
    ModelHandle::load(&dir, &registry, &pinned()).expect("the untouched directory loads");

    // The tokenizer changes after the manifest was written: same document, one more added space.
    let tokenizer = dir.join("tokenizer.json");
    let mut bytes = std::fs::read(&tokenizer).unwrap();
    bytes.push(b'\n');
    std::fs::write(&tokenizer, bytes).unwrap();
    let err = ModelHandle::load(&dir, &registry, &pinned()).unwrap_err();
    assert!(
        matches!(
            err,
            DriverError::Load(ModelLoadError::Integrity(
                poot_load::packed_safetensors::PackedSafetensorsError::ArtifactChanged { ref file }
                    | poot_load::packed_safetensors::PackedSafetensorsError::DigestMismatch { ref file }
            )) if file == "tokenizer.json"
        ),
        "{err:?}"
    );

    // A manifest that does not list a file the load reads admits nothing unchecked.
    for left_out in ["tokenizer.json", "config.json"] {
        let (dir, manifest) = pinned_hf_directory("driver_integrity_left_out", None, None);
        let mut text: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&manifest).unwrap()).unwrap();
        text["files"].as_object_mut().unwrap().remove(left_out);
        std::fs::write(&manifest, text.to_string()).unwrap();
        let options = LoadOptions {
            integrity: Some(manifest),
            ..LoadOptions::default()
        };
        let err = ModelHandle::load(&dir, &registry, &options).unwrap_err();
        assert!(
            matches!(&err, DriverError::Load(ModelLoadError::Unpinned { file }) if file == left_out),
            "{left_out}: {err:?}"
        );
    }
}

const OVERRIDE_TEMPLATE: &str = "{% for m in messages %}[{{ m['role'] }}:{{ m['content'] }}]{% endfor %}{% if add_generation_prompt %}[assistant:{% endif %}";

/// An HF directory (the integrity fixture) that ships `tokenizer_config.json` with `model_template`, or
/// none.
fn hf_directory_with_template(
    name: &str,
    model_template: Option<&str>,
) -> poot_test_util::UniqueTempPath {
    let (dir, _) = pinned_hf_directory(name, None, None);
    if let Some(template) = model_template {
        std::fs::write(
            dir.join("tokenizer_config.json"),
            serde_json::json!({ "chat_template": template }).to_string(),
        )
        .unwrap();
    }
    dir
}

fn first_user_turn(handle: &ModelHandle) -> Option<String> {
    handle
        .text()
        .render_user_turn(None, "Hi")
        .unwrap()
        .map(|chat| chat.prompt)
}

/// A chat template given at load (as text, or as a file) renders a known turn to the expected prompt, in
/// place of the checkpoint's own and for a base model that ships none; with no override the checkpoint's
/// own template is unchanged. Mutation: make `TextCodec::with_chat_template` ignore its template
/// (`let _ = template.0`); the override rows keep the checkpoint's template (or none).
#[test]
fn a_chat_template_override_replaces_the_checkpoints_own() {
    let registry = Registry::builtin().unwrap();
    let own = "<own>{{ messages[0]['content'] }}";
    let shipping = hf_directory_with_template("driver_template_own", Some(own));
    let base = hf_directory_with_template("driver_template_base", None);
    let file = shipping.join("override.jinja");
    std::fs::write(&file, OVERRIDE_TEMPLATE).unwrap();
    let load = |dir: &std::path::Path, chat_template| {
        ModelHandle::load(
            dir,
            &registry,
            &LoadOptions {
                chat_template,
                ..LoadOptions::default()
            },
        )
        .unwrap()
    };

    assert_eq!(
        first_user_turn(&load(&shipping, None)).as_deref(),
        Some("<own>Hi")
    );
    assert_eq!(first_user_turn(&load(&base, None)), None);
    for template in [
        ChatTemplateOverride::Jinja(OVERRIDE_TEMPLATE.into()),
        ChatTemplateOverride::File(file),
    ] {
        for dir in [&shipping, &base] {
            assert_eq!(
                first_user_turn(&load(dir, Some(template.clone()))).as_deref(),
                Some("[user:Hi][assistant:"),
                "{template:?} over {dir:?}"
            );
        }
    }
}

/// A template poot cannot use is refused at load with the typed reason: a built-in name (poot has none),
/// a file that cannot be read, and text that does not compile. Mutations: in `ChatTemplateOverride::check`,
/// make the built-in-name arm never match (the name loads as literal text); skip `check_compiles`.
#[test]
fn an_unusable_chat_template_is_refused_at_load() {
    let registry = Registry::builtin().unwrap();
    let dir = hf_directory_with_template("driver_template_refused", None);
    let refused = |template| {
        let err = ModelHandle::load(
            &dir,
            &registry,
            &LoadOptions {
                chat_template: Some(template),
                ..LoadOptions::default()
            },
        )
        .unwrap_err();
        match err {
            DriverError::Load(ModelLoadError::ChatTemplate(error)) => error,
            other => panic!("not a chat template refusal: {other:?}"),
        }
    };
    assert!(matches!(
        refused(ChatTemplateOverride::Jinja("chatml".into())),
        ChatTemplateError::UnknownBuiltin { name } if name == "chatml"
    ));
    assert!(matches!(
        refused(ChatTemplateOverride::File(dir.join("absent.jinja"))),
        ChatTemplateError::Unreadable { .. }
    ));
    assert!(matches!(
        refused(ChatTemplateOverride::Jinja("{% if %}".into())),
        ChatTemplateError::Invalid(_)
    ));
}

const FAILING_TEMPLATE: &str = "{{ raise_exception('no such conversation') }}";

/// A template that compiles but fails to render is a typed error, whether it is the checkpoint's own or the
/// override: no other format answers in its place. Mutation: fall back to the family's chat format on a
/// failed render in `TextCodec::render_chat_value`; the checkpoint's own row renders in ChatML.
#[test]
fn a_template_that_fails_to_render_is_an_error_not_a_fallback() {
    let registry = Registry::builtin().unwrap();
    let own = hf_directory_with_template("driver_template_failing_own", Some(FAILING_TEMPLATE));
    let own = ModelHandle::load(&own, &registry, &LoadOptions::default()).unwrap();
    let err = own.text().render_user_turn(None, "Hi").unwrap_err();
    assert!(
        matches!(
            err,
            poot_text::TextError::ChatTemplate(ChatTemplateError::Render(
                ChatRenderError::Template(ref cause),
            )) if cause.to_string().contains("no such conversation")
        ),
        "{err:?}"
    );

    let base = hf_directory_with_template("driver_template_failing_override", None);
    let overridden = ModelHandle::load(
        &base,
        &registry,
        &LoadOptions {
            chat_template: Some(ChatTemplateOverride::Jinja(FAILING_TEMPLATE.into())),
            ..LoadOptions::default()
        },
    )
    .unwrap();
    let err = overridden.text().render_user_turn(None, "Hi").unwrap_err();
    assert!(
        matches!(
            err,
            poot_text::TextError::ChatTemplate(ChatTemplateError::Render(
                ChatRenderError::Template(ref cause),
            )) if cause.to_string().contains("no such conversation")
        ),
        "{err:?}"
    );
}

/// A refused chat template fails the load before any weight file is read. The checkpoint's weights file
/// is not a safetensors file, so a load that reached it would fail as `ModelLoadError::Weights`; the
/// template's own typed refusal is what comes back. Mutation: swallow the refusal at the top of
/// `ModelHandle::load` (`check().ok()`); the load reaches the weights and the error is `Weights`.
#[test]
fn a_refused_chat_template_fails_the_load_before_the_weights_are_read() {
    let (dir, _) =
        pinned_hf_directory("driver_template_before_weights", Some(b"not weights"), None);
    let err = ModelHandle::load(
        &dir,
        &Registry::builtin().unwrap(),
        &LoadOptions {
            chat_template: Some(ChatTemplateOverride::Jinja("chatml".into())),
            ..LoadOptions::default()
        },
    )
    .unwrap_err();
    assert!(
        matches!(
            err,
            DriverError::Load(ModelLoadError::ChatTemplate(
                ChatTemplateError::UnknownBuiltin { .. }
            ))
        ),
        "{err:?}"
    );
}

/// SC-006, an ORDER WITNESS (there is no read counter): the pin is checked before any tensor is
/// parsed. The weights file here is not a
/// safetensors file at all, so reading any tensor would be a parse error; the wrong pin is refused
/// first, and without a manifest the same file is the parse error (the control). Mutation: move the
/// check after the weights are loaded; the pinned load is the parse error and the row fails.
#[test]
fn a_wrong_pin_is_refused_before_any_tensor_is_read() {
    let registry = Registry::builtin().unwrap();
    let garbage = b"not a safetensors file".as_slice();
    let wrong = "11".repeat(32);
    let (dir, manifest) =
        pinned_hf_directory("driver_integrity_unread", Some(garbage), Some(&wrong));
    let control = ModelHandle::load(&dir, &registry, &LoadOptions::default()).unwrap_err();
    assert!(
        matches!(control, DriverError::Load(ModelLoadError::Weights(_))),
        "without a manifest the file is read and fails to parse: {control:?}"
    );
    let pinned = LoadOptions {
        integrity: Some(manifest),
        ..LoadOptions::default()
    };
    let err = ModelHandle::load(&dir, &registry, &pinned).unwrap_err();
    assert!(
        matches!(err, DriverError::Load(ModelLoadError::Integrity(_))),
        "the pin is checked before the parse: {err:?}"
    );
}

/// An integrity manifest that does not name the GGUF file checks nothing, so it is refused: the
/// typed `Unpinned` naming the file, before the file is opened (it is garbage here, so opening it
/// would be a `Weights` error, which is also what the no-manifest control gives). Mutation: admit a
/// weight file the manifest does not list (drop the `required` check in `Pins::check_weights`); the
/// load then fails as `Weights` and the row goes red.
#[test]
fn a_manifest_that_does_not_pin_the_gguf_is_refused() {
    let registry = Registry::builtin().unwrap();
    let dir = poot_test_util::unique_temp_path("driver_integrity_gguf");
    std::fs::create_dir_all(&dir).unwrap();
    let gguf = dir.join("model.gguf");
    std::fs::write(&gguf, b"not a gguf").unwrap();
    let manifest = dir.join("integrity.json");
    std::fs::write(
        &manifest,
        serde_json::json!({"files": {"other.gguf": {"length": 1, "sha256": "00".repeat(32)}}})
            .to_string(),
    )
    .unwrap();
    let control = ModelHandle::load(&gguf, &registry, &LoadOptions::default()).unwrap_err();
    assert!(
        matches!(control, DriverError::Load(ModelLoadError::Weights(_))),
        "{control:?}"
    );
    let pinned = LoadOptions {
        integrity: Some(manifest),
        ..LoadOptions::default()
    };
    let err = ModelHandle::load(&gguf, &registry, &pinned).unwrap_err();
    assert!(
        matches!(&err, DriverError::Load(ModelLoadError::Unpinned { file }) if file == "model.gguf"),
        "{err:?}"
    );
}

/// Every `*.safetensors` shard of an HF directory must be pinned: with `model.safetensors` pinned and
/// a second shard not, the load is the typed `Unpinned` naming the second shard. Mutation: check
/// only the shards the manifest lists (drop the `required` check in `Pins::check_weights`); the load
/// then reaches the garbage shard and fails as `Weights`, so the row goes red.
#[test]
fn an_unpinned_shard_is_refused() {
    let registry = Registry::builtin().unwrap();
    let (dir, manifest) = pinned_hf_directory("driver_integrity_shard", None, None);
    std::fs::write(dir.join("model-extra.safetensors"), b"an unpinned shard").unwrap();
    let pinned = LoadOptions {
        integrity: Some(manifest),
        ..LoadOptions::default()
    };
    let err = ModelHandle::load(&dir, &registry, &pinned).unwrap_err();
    assert!(
        matches!(&err, DriverError::Load(ModelLoadError::Unpinned { file }) if file == "model-extra.safetensors"),
        "{err:?}"
    );
}

/// A tiny qwen2 GGUF checkpoint: dense F32 tensors, the family's metadata and a byte-pair tokenizer.
fn qwen2_gguf_fixture() -> Vec<u8> {
    use poot_load::gguf::{GgufValue, write_gguf};
    let (h, inter, vocab) = (8usize, 16usize, 8usize);
    let mut tensors = Vec::new();
    for (name, shape) in [
        ("token_embd.weight", vec![h, vocab]),
        ("output.weight", vec![h, vocab]),
        ("output_norm.weight", vec![h]),
        ("blk.0.attn_q.weight", vec![h, h]),
        ("blk.0.attn_k.weight", vec![h, h]),
        ("blk.0.attn_v.weight", vec![h, h]),
        ("blk.0.attn_output.weight", vec![h, h]),
        ("blk.0.attn_q.bias", vec![h]),
        ("blk.0.attn_k.bias", vec![h]),
        ("blk.0.attn_v.bias", vec![h]),
        ("blk.0.attn_norm.weight", vec![h]),
        ("blk.0.ffn_norm.weight", vec![h]),
        ("blk.0.ffn_gate.weight", vec![h, inter]),
        ("blk.0.ffn_up.weight", vec![h, inter]),
        ("blk.0.ffn_down.weight", vec![inter, h]),
    ] {
        let n: usize = shape.iter().product();
        let bytes: Vec<u8> = (0..n)
            .flat_map(|i| (((i % 7) as f32) * 0.1 - 0.3).to_le_bytes())
            .collect();
        tensors.push((
            name,
            shape.into_iter().map(|d| d as u64).collect(),
            0,
            bytes,
        ));
    }
    let kvs = vec![
        ("general.architecture", GgufValue::Str("qwen2".into())),
        ("qwen2.embedding_length", GgufValue::U32(h as u32)),
        ("qwen2.block_count", GgufValue::U32(1)),
        ("qwen2.attention.head_count", GgufValue::U32(1)),
        ("qwen2.attention.head_count_kv", GgufValue::U32(1)),
        ("qwen2.feed_forward_length", GgufValue::U32(inter as u32)),
        ("qwen2.context_length", GgufValue::U32(64)),
        ("tokenizer.ggml.eos_token_id", GgufValue::U32(7)),
        (
            "tokenizer.ggml.tokens",
            GgufValue::Array(
                ["a", "b", "c", "d", "e", "f", "g", "ab"]
                    .into_iter()
                    .map(|s| GgufValue::Str(s.into()))
                    .collect(),
            ),
        ),
        (
            "tokenizer.ggml.merges",
            GgufValue::Array(vec![GgufValue::Str("a b".into())]),
        ),
    ];
    write_gguf(&kvs, &tensors)
}

/// `ModelHandle::load` of a GGUF file: the family comes from `general.architecture`, the weights from
/// `read_gguf`, the end-of-sequence id and tokenizer from the file's own metadata.
#[test]
fn a_gguf_file_loads_through_the_registry() {
    let path = poot_test_util::unique_temp_path("driver_gguf_checkpoint.gguf");
    std::fs::write(&path, qwen2_gguf_fixture()).unwrap();

    let handle = ModelHandle::load(
        &path,
        &Registry::builtin().unwrap(),
        &crate::driver::LoadOptions::default(),
    )
    .unwrap();
    assert_eq!(handle.config().family.as_str(), "qwen2");
    assert_eq!(handle.config().eos, BTreeSet::from([7]));
    assert_eq!(handle.config().max_positions, 64);
    assert_eq!(
        handle.text().encode("ab").unwrap(),
        [7],
        "the file's own merges"
    );
}

/// MB-8: a pinned GGUF is hashed from the mapping the header and tensors are read from. The right pin
/// admits the file; a wrong digest is the typed `DigestMismatch`, a wrong length `ArtifactChanged`.
/// (A regression row: hashing a second open of the path instead would still pass, because the file does
/// not change under the load; the single-inode claim is structural, see `load_gguf`.)
#[test]
fn a_gguf_pin_is_checked_against_the_mapped_file() {
    use poot_load::packed_safetensors::PackedSafetensorsError;
    let registry = Registry::builtin().unwrap();
    let bytes = qwen2_gguf_fixture();
    let dir = poot_test_util::unique_temp_path("driver_integrity_gguf_pinned");
    std::fs::create_dir_all(&dir).unwrap();
    let gguf = dir.join("model.gguf");
    std::fs::write(&gguf, &bytes).unwrap();
    let real: String = poot_load::packed_safetensors::sha256_digest(&bytes)
        .as_bytes()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    let pin_with = |length: usize, sha256: &str| {
        let manifest = dir.join("integrity.json");
        std::fs::write(
            &manifest,
            serde_json::json!({"files": {"model.gguf": {"length": length, "sha256": sha256}}})
                .to_string(),
        )
        .unwrap();
        LoadOptions {
            integrity: Some(manifest),
            ..LoadOptions::default()
        }
    };
    ModelHandle::load(&gguf, &registry, &pin_with(bytes.len(), &real))
        .expect("the right pin admits the GGUF");
    let wrong = "00".repeat(32);
    let err = ModelHandle::load(&gguf, &registry, &pin_with(bytes.len(), &wrong)).unwrap_err();
    assert!(
        matches!(
            err,
            DriverError::Load(ModelLoadError::Integrity(PackedSafetensorsError::DigestMismatch { ref file }))
                if file == "model.gguf"
        ),
        "{err:?}"
    );
    let err = ModelHandle::load(&gguf, &registry, &pin_with(bytes.len() + 1, &real)).unwrap_err();
    assert!(
        matches!(
            err,
            DriverError::Load(ModelLoadError::Integrity(PackedSafetensorsError::ArtifactChanged { ref file }))
                if file == "model.gguf"
        ),
        "{err:?}"
    );
}

/// ADR-0103 amendment (MB-8, and its HF-directory twin): a pin is checked against the mapping the store
/// views, never against a second open of the path. The row drives `Pins::check_weights` where the two sides
/// differ: the file is replaced by rename after it was mapped, so the mapping holds the pinned bytes and
/// the path holds others (and the reverse). Mutation: hash `File::open(dir.join(name))` instead of the
/// mapping; the first assertion fails with `DigestMismatch`.
#[test]
fn a_pin_is_checked_over_the_mapping_not_the_path() {
    use super::handle::Pins;
    use poot_load::packed_safetensors::PackedSafetensorsError;
    let dir = poot_test_util::unique_temp_path("driver_pin_over_mapping");
    std::fs::create_dir_all(&dir).unwrap();
    let weights = dir.join("model.safetensors");
    let pinned_bytes = vec![7u8; 64];
    std::fs::write(&weights, &pinned_bytes).unwrap();
    let mapped = StoredBytes::map(std::fs::File::open(&weights).unwrap()).unwrap();
    let hex = |bytes: &[u8]| -> String {
        poot_load::packed_safetensors::sha256_digest(bytes)
            .as_bytes()
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect()
    };
    let options = |bytes: &[u8]| {
        let manifest = dir.join("integrity.json");
        std::fs::write(
            &manifest,
            serde_json::json!({"files": {"model.safetensors": {
                "length": bytes.len(),
                "sha256": hex(bytes),
            }}})
            .to_string(),
        )
        .unwrap();
        LoadOptions {
            integrity: Some(manifest),
            ..LoadOptions::default()
        }
    };
    let files = [("model.safetensors".to_string(), mapped)];
    // The path now names other bytes; the mapping still holds the pinned ones.
    let replacement = dir.join("replacement");
    std::fs::write(&replacement, vec![9u8; 64]).unwrap();
    std::fs::rename(&replacement, &weights).unwrap();
    let check = |bytes: &[u8]| {
        Pins::load(&options(bytes))
            .unwrap()
            .check_weights(&dir, None, &files)
    };
    check(&pinned_bytes).expect("the pin matches the mapped bytes, whatever the path holds now");
    // A pin for what the path holds now does not match the mapping the store would view.
    let err = check(&[9u8; 64]).unwrap_err();
    assert!(
        matches!(
            err,
            ModelLoadError::Integrity(PackedSafetensorsError::DigestMismatch { ref file })
                if file == "model.safetensors"
        ),
        "{err:?}"
    );
}

#[path = "feature_tests.rs"]
mod feature_tests;
#[path = "serving_tests.rs"]
mod serving_tests;

/// The generation budget of a window: the whole rest of it by default, an explicit count only when it
/// fits, and a prompt that leaves no position is refused rather than run for zero tokens. Mutation: the
/// default drops the prompt from the subtraction, or the explicit bound is `<` instead of `<=`.
#[test]
fn max_new_within_defaults_to_the_rest_of_the_window_and_refuses_an_overrun() {
    let within = GenerateRequest::max_new_within;
    assert_eq!(within(10, 64, None), Ok(54));
    assert_eq!(within(10, 64, Some(54)), Ok(54));
    assert_eq!(within(10, 64, Some(0)), Ok(0));
    assert_eq!(
        within(10, 64, Some(55)),
        Err(InvalidRequest::Capacity {
            prompt: 10,
            max_new: 55,
            max: 64
        })
    );
    assert_eq!(
        within(64, 64, None),
        Err(InvalidRequest::Capacity {
            prompt: 64,
            max_new: 1,
            max: 64
        })
    );
    assert_eq!(within(0, 64, None), Err(InvalidRequest::EmptyPrompt));
}

/// Phase timing is opt-in: a driver that is not built `with_phase_timing` never snapshots the
/// executor's timing (the serving path pays nothing) and reports none, and one that is reports the
/// phases. Mutation: build every driver with phase timing on (the plain driver reports a timing).
#[test]
fn phase_timing_is_reported_only_when_asked_for() {
    let mut plain = rig_default(logits_script(vec![favoring(1)]));
    let generation = run(&mut plain, request(&[1, 2, 3], 2, Sampler::greedy())).unwrap();
    assert_eq!(generation.timing, None);
    let mut timed = build_rig(RigOptions::default(), logits_script(vec![favoring(1)])).unwrap();
    timed.driver = timed.driver.with_phase_timing();
    let mut timed = timed.serve();
    let generation = run(&mut timed, request(&[1, 2, 3], 2, Sampler::greedy())).unwrap();
    let timing = generation.timing.expect("a timed driver reports phases");
    assert_eq!(timing.prefill.tokens, 3);
}

/// POOT-1347: the first turn of a driver prepared for `ServingShapes::turn` compiles no entry and retains no
/// byte: what a device was fitted for is what the turn allocates. Mutation: make `ServingShapes::turn`
/// ignore its heads (`heads: &[EntrySuffix::Logits]`); the turn's extension compiles the logits head's entries and
/// the compile count moves (3 to 6).
#[test]
fn a_driver_prepared_for_the_turn_shapes_adds_nothing_on_its_first_turn() {
    let heads = [EntrySuffix::GREEDY];
    let mut rig = build_rig(RigOptions::default(), logits_script(vec![favoring(1)]))
        .unwrap()
        .prepare(&ServingShapes {
            layout: AdmittedKvLayout::Contiguous,
            rows: &[NonZeroUsize::MIN],
            heads: &heads,
            warm: Warm::Admitted,
            windows: &[],
            adapters: &[],
            chain: None,
        })
        .unwrap();
    let (compiles, retained) = (rig.driver.compile_count(), rig.driver.retained_bytes());
    let mut conversation = crate::driver::Conversation::default();
    turn(&mut rig, &mut conversation, &[5, 6, 7], 3);
    assert_eq!(
        (rig.driver.compile_count(), rig.driver.retained_bytes()),
        (compiles, retained),
        "the turn extended the prepared set past what was prepared"
    );
}

/// One turn of `conversation` over the whole `context`: the generation, and the positions each prefill
/// and decode step of the turn fed (the steps the rig recorded since the turn began).
fn turn(
    rig: &mut Rig<Serving>,
    conversation: &mut crate::driver::Conversation,
    context: &[u32],
    max_new: usize,
) -> (Generation, Vec<Vec<i32>>) {
    let before = rig.world.borrow().steps.len();
    let generation = rig
        .driver
        .generate_turn(
            conversation,
            request(context, max_new, Sampler::greedy()),
            &mut |_: u32, _: &str| GenerationControl::Continue(()),
        )
        .unwrap();
    let positions = rig.world.borrow().steps[before..]
        .iter()
        .map(|step| step.positions.clone())
        .collect();
    (generation, positions)
}

/// The positions of the prefill steps of a turn: every step before the decode steps, which feed one.
fn prefill_positions(positions: &[Vec<i32>], prompt_len: usize, first: usize) -> Vec<i32> {
    let flat: Vec<i32> = positions.iter().flatten().copied().collect();
    flat.into_iter().take(prompt_len - first).collect()
}

/// POOT-1094 SC-001: a conversation's next turn prefills only the context the sequence does not hold.
/// Turn one generates three tokens over a three-token prompt, so positions 0..=4 hold K/V (the last
/// token has none yet); a second turn whose context extends all six tokens feeds positions 5, 6 and 7
/// and no earlier one. Mutation: `Driver::resume` keeps nothing (`reused = 0`); turn two feeds
/// positions from 0.
#[test]
fn a_conversations_next_turn_prefills_only_the_new_context() {
    let mut rig = rig_default(logits_script(vec![favoring(1)]));
    let mut conversation = crate::driver::Conversation::default();
    let (first, _) = turn(&mut rig, &mut conversation, &[5, 6, 7], 3);
    assert_eq!(first.tokens, [1, 1, 1]);
    let context = [5, 6, 7, 1, 1, 1, 8, 9];
    let (second, positions) = turn(&mut rig, &mut conversation, &context, 2);
    assert_eq!(second.tokens, [1, 1]);
    assert_eq!(prefill_positions(&positions, context.len(), 5), [5, 6, 7]);
}

/// POOT-1094 SC-002: a context that changes the history keeps the run it still shares and re-prefills
/// from the first difference, the same K/V a fresh run would compute. The second context differs from the
/// sequence's tokens at index 2, so positions 2.. are fed. Mutation: keep the whole resident run without
/// comparing it to the new context (`shared = resident`); turn two feeds from position 5 over a changed
/// history.
#[test]
fn a_changed_history_is_reprefilled_from_the_first_difference() {
    let mut rig = rig_default(logits_script(vec![favoring(1)]));
    let mut conversation = crate::driver::Conversation::default();
    turn(&mut rig, &mut conversation, &[5, 6, 7], 3);
    let context = [5, 6, 9, 1, 1, 1, 8];
    let (_, positions) = turn(&mut rig, &mut conversation, &context, 2);
    assert_eq!(
        prefill_positions(&positions, context.len(), 2),
        [2, 3, 4, 5, 6]
    );
}

/// POOT-1094 SC-003: a context that the resident K/V covers whole (here the first five tokens, all
/// resident) still prefills its last token, whose pick is the turn's first. Mutation: drop the
/// `prompt.len() - 1` bound on the kept run; the turn has nothing to prefill and the driver refuses it.
#[test]
fn an_unchanged_context_still_prefills_its_last_token() {
    let mut rig = rig_default(logits_script(vec![favoring(1)]));
    let mut conversation = crate::driver::Conversation::default();
    turn(&mut rig, &mut conversation, &[5, 6, 7], 3);
    let (_, positions) = turn(&mut rig, &mut conversation, &[5, 6, 7, 1, 1], 1);
    assert_eq!(positions[0], [4]);
}

/// POOT-1094 SC-004: a recurrent state cannot be rewound, so a turn resumes only when the new context
/// holds all that the state has consumed; otherwise the row restarts from zero (its state reset) and the
/// whole context is prefilled. Mutation: drop the `residency == Recurrent` restart; the changed context
/// resumes at position 2 over a state that consumed the old tokens.
#[test]
fn a_recurrent_conversation_resumes_only_over_what_its_state_consumed() {
    let options = || RigOptions {
        variant: Variant::Recurrent,
        ..RigOptions::default()
    };
    let mut rig = build_rig(options(), logits_script(vec![favoring(1)]))
        .unwrap()
        .serve();
    let mut conversation = crate::driver::Conversation::default();
    turn(&mut rig, &mut conversation, &[5, 6, 7], 3);
    let resets = rig.world.borrow().state_writes.len();
    let extended = [5, 6, 7, 1, 1, 1, 8];
    let (_, positions) = turn(&mut rig, &mut conversation, &extended, 1);
    assert_eq!(prefill_positions(&positions, extended.len(), 5), [5, 6]);
    assert_eq!(
        rig.world.borrow().state_writes.len(),
        resets,
        "the state of the shared run was kept"
    );

    let mut rig = build_rig(options(), logits_script(vec![favoring(1)]))
        .unwrap()
        .serve();
    let mut conversation = crate::driver::Conversation::default();
    turn(&mut rig, &mut conversation, &[5, 6, 7], 3);
    let resets = rig.world.borrow().state_writes.len();
    let changed = [5, 6, 9, 1, 1, 1, 8];
    let (_, positions) = turn(&mut rig, &mut conversation, &changed, 1);
    assert_eq!(
        prefill_positions(&positions, changed.len(), 0),
        [0, 1, 2, 3, 4, 5, 6]
    );
    assert_eq!(
        rig.world.borrow().state_writes.len(),
        resets + 1,
        "the row's state restarted from zero"
    );
}

/// POOT-1687: `Driver::resume` counts only positions that were actually written to K/V or recurrent
/// state. Resuming right after `open` (before any prefill) keeps 0 positions and prefills the whole
/// prompt; resuming after one chunk of a multi-chunk prompt keeps only that chunk; resuming a
/// recurrent conversation whose previous turn ended on EOS keeps the query token that decode step
/// already folded instead of folding it a second time.
/// Mutation: `let resident = state.done.max(state.tokens.len() - 1)` in `Driver::resume`.
#[test]
fn resume_keeps_only_the_positions_actually_written_to_state() {
    use crate::driver::{AdapterRef, Admission, RowWork, SeqRequest, StepRow};

    // 1. `open` followed by `resume` with zero prefill steps run: 0 positions are resident.
    let mut rig = build_rig(RigOptions::default(), logits_script(vec![favoring(1)]))
        .unwrap()
        .prepare(&ServingShapes::turn(
            AdmittedKvLayout::Contiguous,
            &[EntrySuffix::GREEDY],
        ))
        .unwrap();
    let Admission::Opened { seq, reused } = rig
        .driver
        .open(SeqRequest::new(&[5, 6, 7], 2, AdapterRef::Base))
        .unwrap()
    else {
        panic!("the contiguous slot is free");
    };
    assert_eq!(reused, 0);
    let kept = rig.driver.resume(seq, &[5, 6, 7], 2).unwrap();
    assert_eq!(kept, 0, "nothing was prefilled before resume");
    let before = rig.world.borrow().steps.len();
    let mut sampler = Sampler::greedy();
    let mut fed_tokens = Vec::new();
    let mut fed_positions = Vec::new();
    loop {
        let mut rows = [StepRow {
            seq,
            work: RowWork::Prefill { upto: 3 },
            sampler: &mut sampler,
        }];
        let out = rig.driver.step(&mut rows).unwrap().remove(0);
        if !out.tokens.is_empty() {
            break;
        }
    }
    for step in &rig.world.borrow().steps[before..] {
        fed_tokens.extend_from_slice(&step.tokens);
        fed_positions.extend_from_slice(&step.positions);
    }
    assert_eq!(fed_positions, [0, 1, 2]);
    assert_eq!(fed_tokens, [5, 6, 7]);

    // 2. Partly prefilled sequence (2 of 4 prompt tokens fed): `resume` keeps 2, not `len - 1 = 3`.
    let mut rig = build_rig(
        RigOptions {
            chunk: 2,
            ..RigOptions::default()
        },
        logits_script(vec![favoring(1)]),
    )
    .unwrap()
    .prepare(&ServingShapes::turn(
        AdmittedKvLayout::Contiguous,
        &[EntrySuffix::GREEDY],
    ))
    .unwrap();
    let Admission::Opened { seq, .. } = rig
        .driver
        .open(SeqRequest::new(&[5, 6, 7, 8], 2, AdapterRef::Base))
        .unwrap()
    else {
        panic!("the contiguous slot is free");
    };
    let mut sampler = Sampler::greedy();
    let first_piece = rig
        .driver
        .step(&mut [StepRow {
            seq,
            work: RowWork::Prefill { upto: 4 },
            sampler: &mut sampler,
        }])
        .unwrap()
        .remove(0);
    assert_eq!(
        (first_piece.consumed, first_piece.tokens.is_empty()),
        (2, true)
    );
    let kept = rig.driver.resume(seq, &[5, 6, 7, 8], 2).unwrap();
    assert_eq!(kept, 2, "only the first two prompt tokens were prefilled");
    let before = rig.world.borrow().steps.len();
    let rest = rig
        .driver
        .step(&mut [StepRow {
            seq,
            work: RowWork::Prefill { upto: 4 },
            sampler: &mut sampler,
        }])
        .unwrap()
        .remove(0);
    assert_eq!((rest.consumed, rest.tokens.as_slice()), (2, &[1][..]));
    let tail = &rig.world.borrow().steps[before];
    assert_eq!(
        (tail.positions.as_slice(), tail.tokens.as_slice()),
        (&[2, 3][..], &[7, 8][..])
    );

    // 3. Recurrent turn ending on EOS (`commit(0)` after decode folded token 1 at position 3):
    //    the next turn keeps all 4 folded positions instead of folding position 3 twice.
    let mut rig = build_rig(
        RigOptions {
            variant: Variant::Recurrent,
            ..RigOptions::default()
        },
        logits_script(vec![favoring(1), favoring(EOS as usize), favoring(1)]),
    )
    .unwrap()
    .serve();
    let mut conversation = crate::driver::Conversation::default();
    let (first, _) = turn(&mut rig, &mut conversation, &[5, 6, 7], 4);
    assert_eq!(
        (first.tokens.as_slice(), first.finish),
        (&[1][..], FinishReason::Eos)
    );
    let resets = rig.world.borrow().state_writes.len();
    let extended = [5, 6, 7, 1, 8, 9];
    let (_, positions) = turn(&mut rig, &mut conversation, &extended, 1);
    assert_eq!(prefill_positions(&positions, extended.len(), 4), [4, 5]);
    assert_eq!(
        rig.world.borrow().state_writes.len(),
        resets,
        "recurrent state already holds [5, 6, 7, 1] and is kept without reset"
    );
}

/// POOT-1687: a `RowWork::Chain` step on a recurrent target folds `seq.tokens[start]` plus the first
/// `steps - 1` chain picks (`pending_resident`) into recurrent state on the device. Committing fewer
/// than `pending_resident` tokens leaves discarded chain tokens folded into the slot's recurrent
/// state, so a follow-on `Decode` or `Chain` step is refused with `InvalidRequest::RecurrentStateAhead`
/// and `Driver::resume` resets the row's recurrent state (`kept == 0`) so prefill matches a fresh run.
/// Mutation: leave `seq.folded = 0` when `target_recurrent && chain.is_some()` in `Driver::step`.
#[test]
fn a_short_recurrent_chain_commit_refuses_decode_and_resets_on_resume() {
    use crate::driver::{AdapterRef, Admission, RowWork, SeqRequest, StepRow};

    let depth = nz(3);
    let shapes = ServingShapes {
        chain: Some(depth),
        ..ServingShapes::turn(AdmittedKvLayout::Contiguous, &[EntrySuffix::GREEDY])
    };
    let mut rig = build_rig(
        RigOptions {
            variant: Variant::Recurrent,
            ..RigOptions::default()
        },
        logits_script(vec![
            favoring(1),
            favoring(2),
            favoring(3),
            favoring(4),
            favoring(7),
        ]),
    )
    .unwrap()
    .prepare(&shapes)
    .unwrap();
    let Admission::Opened { seq, reused } = rig
        .driver
        .open(SeqRequest::new(&[5, 6], 5, AdapterRef::Base))
        .unwrap()
    else {
        panic!("the contiguous slot is free");
    };
    assert_eq!(reused, 0);
    let mut sampler = Sampler::greedy();
    let prefill = rig
        .driver
        .step(&mut [StepRow {
            seq,
            work: RowWork::Prefill { upto: 2 },
            sampler: &mut sampler,
        }])
        .unwrap()
        .remove(0);
    assert_eq!((prefill.consumed, prefill.tokens.as_slice()), (2, &[1][..]));
    rig.driver.commit(seq, 1, &mut sampler).unwrap();

    // Chain of 3 decode steps folds query `1` (pos 2), `2` (pos 3), and `3` (pos 4), picking `4`.
    let chained = rig
        .driver
        .step(&mut [StepRow {
            seq,
            work: RowWork::Chain { steps: depth },
            sampler: &mut sampler,
        }])
        .unwrap()
        .remove(0);
    assert_eq!(chained.tokens, [2, 3, 4]);
    // Short commit (`kept = 1 < pending_resident = 2`) drops `3`, which was already folded at pos 4.
    rig.driver.commit(seq, 1, &mut sampler).unwrap();

    let replays_before = rig.world.borrow().steps.len();
    for work in [
        RowWork::Decode { ahead: &[] },
        RowWork::Chain { steps: depth },
    ] {
        let err = rig
            .driver
            .step(&mut [StepRow {
                seq,
                work,
                sampler: &mut sampler,
            }])
            .expect_err("recurrent state holds discarded chain token 3");
        assert!(
            matches!(
                err,
                DriverError::InvalidRequest(InvalidRequest::RecurrentStateAhead(s)) if s == seq
            ),
            "{err:?}"
        );
    }
    assert_eq!(
        rig.world.borrow().steps.len(),
        replays_before,
        "refused steps replay nothing"
    );

    let resets = rig.world.borrow().state_writes.len();
    let extended = [5, 6, 1, 2, 8, 9];
    let kept = rig.driver.resume(seq, &extended, 2).unwrap();
    assert_eq!(kept, 0, "polluted recurrent state must reset on resume");
    assert_eq!(
        rig.world.borrow().state_writes.len(),
        resets + 1,
        "row state was reset before prefilling the resumed prompt"
    );
    assert!(
        rig.world
            .borrow()
            .state_bytes
            .last()
            .is_some_and(|bytes| bytes.iter().all(|&b| b == 0)),
        "recurrent state row was zeroed"
    );

    let prefill_all = |rig: &mut Rig<Serving>, seq, upto: usize| {
        let before = rig.world.borrow().steps.len();
        let mut sampler = Sampler::greedy();
        let pick = loop {
            let out = rig
                .driver
                .step(&mut [StepRow {
                    seq,
                    work: RowWork::Prefill { upto },
                    sampler: &mut sampler,
                }])
                .unwrap()
                .remove(0);
            if !out.tokens.is_empty() {
                break out.tokens;
            }
        };
        let pieces: Vec<(Vec<i32>, Vec<i32>)> = rig.world.borrow().steps[before..]
            .iter()
            .map(|step| (step.positions.clone(), step.tokens.clone()))
            .collect();
        (pieces, pick)
    };
    let (resumed_pieces, resumed_pick) = prefill_all(&mut rig, seq, extended.len());

    let mut fresh = build_rig(
        RigOptions {
            variant: Variant::Recurrent,
            ..RigOptions::default()
        },
        logits_script(vec![favoring(7)]),
    )
    .unwrap()
    .prepare(&shapes)
    .unwrap();
    let Admission::Opened { seq: fresh_seq, .. } = fresh
        .driver
        .open(SeqRequest::new(&extended, 2, AdapterRef::Base))
        .unwrap()
    else {
        panic!("the contiguous slot is free");
    };
    let (fresh_pieces, fresh_pick) = prefill_all(&mut fresh, fresh_seq, extended.len());
    assert_eq!(resumed_pieces, fresh_pieces);
    assert_eq!(resumed_pick, fresh_pick);
}

/// POOT-1687: when a recurrent sequence commits `0` tokens after a plain decode (or commits exactly
/// `pending_resident` tokens after a device chain, such as EOS on the final chain step), every token
/// in `seq.tokens` has already been folded once and nothing past `seq.tokens` was folded. Calling
/// `Decode` or `Chain` next would fold `seq.tokens[start]` a second time and is refused with
/// `InvalidRequest::RecurrentStateAhead`, while `Driver::resume` with an extended prompt reuses the
/// exact folded prefix in place without resetting.
/// Mutations: drop `seq.resident > start` in `Driver::plan_rows`, or set `seq.folded = tokens.len()`
/// instead of `seq.pending_resident` for `target_recurrent && chain.is_some()`.
#[test]
fn a_recurrent_zero_or_chain_boundary_commit_refuses_decode_yet_resumes_in_place() {
    use crate::driver::{AdapterRef, Admission, RowWork, SeqRequest, StepRow};

    let depth = nz(3);
    let shapes = ServingShapes {
        chain: Some(depth),
        ..ServingShapes::turn(AdmittedKvLayout::Contiguous, &[EntrySuffix::GREEDY])
    };

    // 1. Plain decode `commit(0)` on a recurrent target: `seq.tokens[3] = 1` is already folded.
    let mut rig = build_rig(
        RigOptions {
            variant: Variant::Recurrent,
            ..RigOptions::default()
        },
        logits_script(vec![favoring(1), favoring(EOS as usize), favoring(7)]),
    )
    .unwrap()
    .prepare(&shapes)
    .unwrap();
    let Admission::Opened { seq, .. } = rig
        .driver
        .open(SeqRequest::new(&[5, 6, 7], 5, AdapterRef::Base))
        .unwrap()
    else {
        panic!("the contiguous slot is free");
    };
    let mut sampler = Sampler::greedy();
    let first = loop {
        let out = rig
            .driver
            .step(&mut [StepRow {
                seq,
                work: RowWork::Prefill { upto: 3 },
                sampler: &mut sampler,
            }])
            .unwrap()
            .remove(0);
        if !out.tokens.is_empty() {
            break out;
        }
    };
    assert_eq!(first.tokens, [1]);
    rig.driver.commit(seq, 1, &mut sampler).unwrap();

    let eos_step = rig
        .driver
        .step(&mut [StepRow {
            seq,
            work: RowWork::Decode { ahead: &[] },
            sampler: &mut sampler,
        }])
        .unwrap()
        .remove(0);
    assert_eq!(eos_step.tokens, [EOS]);
    rig.driver.commit(seq, 0, &mut sampler).unwrap();

    for work in [
        RowWork::Decode { ahead: &[] },
        RowWork::Chain { steps: depth },
    ] {
        let err = rig
            .driver
            .step(&mut [StepRow {
                seq,
                work,
                sampler: &mut sampler,
            }])
            .expect_err("seq.tokens[start] was already folded by the decode step");
        assert!(
            matches!(
                err,
                DriverError::InvalidRequest(InvalidRequest::RecurrentStateAhead(s)) if s == seq
            ),
            "{err:?}"
        );
    }

    let resets = rig.world.borrow().state_writes.len();
    let extended = [5, 6, 7, 1, 8, 9];
    let kept = rig.driver.resume(seq, &extended, 2).unwrap();
    assert_eq!(kept, 4, "all 4 tokens in seq.tokens were folded once");
    assert_eq!(
        rig.world.borrow().state_writes.len(),
        resets,
        "exact folded prefix is reused without reset"
    );
    let before = rig.world.borrow().steps.len();
    let resumed = rig
        .driver
        .step(&mut [StepRow {
            seq,
            work: RowWork::Prefill {
                upto: extended.len(),
            },
            sampler: &mut sampler,
        }])
        .unwrap()
        .remove(0);
    assert_eq!((resumed.consumed, resumed.tokens.as_slice()), (2, &[7][..]));
    let tail = &rig.world.borrow().steps[before];
    assert_eq!(
        (tail.positions.as_slice(), tail.tokens.as_slice()),
        (&[4, 5][..], &[8, 9][..])
    );

    // 2. Chain `commit(pending_resident)` (`depth = 3`, `kept = 2`, dropping EOS on the final step):
    //    `[5, 6, 1, 2, 3]` were folded once and nothing past them was folded.
    let mut rig = build_rig(
        RigOptions {
            variant: Variant::Recurrent,
            ..RigOptions::default()
        },
        logits_script(vec![
            favoring(1),
            favoring(2),
            favoring(3),
            favoring(EOS as usize),
            favoring(7),
        ]),
    )
    .unwrap()
    .prepare(&shapes)
    .unwrap();
    let Admission::Opened { seq, .. } = rig
        .driver
        .open(SeqRequest::new(&[5, 6], 6, AdapterRef::Base))
        .unwrap()
    else {
        panic!("the contiguous slot is free");
    };
    let mut sampler = Sampler::greedy();
    let first = rig
        .driver
        .step(&mut [StepRow {
            seq,
            work: RowWork::Prefill { upto: 2 },
            sampler: &mut sampler,
        }])
        .unwrap()
        .remove(0);
    assert_eq!(first.tokens, [1]);
    rig.driver.commit(seq, 1, &mut sampler).unwrap();

    let chained = rig
        .driver
        .step(&mut [StepRow {
            seq,
            work: RowWork::Chain { steps: depth },
            sampler: &mut sampler,
        }])
        .unwrap()
        .remove(0);
    assert_eq!(chained.tokens, [2, 3, EOS]);
    rig.driver.commit(seq, 2, &mut sampler).unwrap();

    for work in [
        RowWork::Decode { ahead: &[] },
        RowWork::Chain { steps: depth },
    ] {
        let err = rig
            .driver
            .step(&mut [StepRow {
                seq,
                work,
                sampler: &mut sampler,
            }])
            .expect_err("token 3 at start was already folded by the last chain step");
        assert!(
            matches!(
                err,
                DriverError::InvalidRequest(InvalidRequest::RecurrentStateAhead(s)) if s == seq
            ),
            "{err:?}"
        );
    }

    let resets = rig.world.borrow().state_writes.len();
    let extended = [5, 6, 1, 2, 3, 8, 9];
    let kept = rig.driver.resume(seq, &extended, 2).unwrap();
    assert_eq!(kept, 5, "all 5 tokens in seq.tokens were folded once");
    assert_eq!(
        rig.world.borrow().state_writes.len(),
        resets,
        "exact folded chain prefix is reused without reset"
    );
    let before = rig.world.borrow().steps.len();
    let resumed = rig
        .driver
        .step(&mut [StepRow {
            seq,
            work: RowWork::Prefill {
                upto: extended.len(),
            },
            sampler: &mut sampler,
        }])
        .unwrap()
        .remove(0);
    assert_eq!((resumed.consumed, resumed.tokens.as_slice()), (2, &[7][..]));
    let tail = &rig.world.borrow().steps[before];
    assert_eq!(
        (tail.positions.as_slice(), tail.tokens.as_slice()),
        (&[5, 6][..], &[8, 9][..])
    );
}

/// `Resume` on a paged pool: a paged sequence shares earlier turns through the prefix cache, so the
/// conversation's next turn is refused `resume`.
pub(super) fn witness_resume_paged() -> DriverError {
    let mut paged = build_rig(RigOptions::default(), logits_script(vec![favoring(1)]))
        .unwrap()
        .prepare(&ServingShapes {
            layout: AdmittedKvLayout::Paged(crate::driver::PoolShape {
                blocks: nz(4),
                max_seqs: nz(1),
            }),
            rows: &[NonZeroUsize::MIN],
            heads: &[EntrySuffix::GREEDY],
            warm: Warm::Admitted,
            windows: &[],
            adapters: &[],
            chain: None,
        })
        .unwrap();
    let mut conversation = crate::driver::Conversation::default();
    let (_, _) = turn(&mut paged, &mut conversation, &[5, 6, 7], 2);
    paged
        .driver
        .generate_turn(
            &mut conversation,
            request(&[5, 6, 7, 1, 1, 8], 1, Sampler::greedy()),
            &mut |_: u32, _: &str| GenerationControl::Continue(()),
        )
        .unwrap_err()
}

/// `DraftModel` with a draft that carries recurrent state: the rig's own recurrent model as its draft,
/// refused when `prepare` compiles the draft's entry.
pub(super) fn witness_recurrent_draft_model() -> DriverError {
    build_rig(
        RigOptions {
            variant: Variant::Recurrent,
            draft_model_k: Some(nz(2)),
            ..RigOptions::default()
        },
        logits_script(vec![favoring(1)]),
    )
    .unwrap()
    .prepare(&ServingShapes::turn(
        AdmittedKvLayout::Contiguous,
        &[EntrySuffix::GREEDY],
    ))
    .map(|_| ())
    .expect_err("a draft model with recurrent state is refused")
}

/// `PromptLookup` or `DraftModel` combined with `DecodeChain`: `prepare` refuses it before compiling.
pub(super) fn witness_speculation_chain(draft_feature: Feature) -> DriverError {
    let options = match draft_feature {
        Feature::PromptLookup => RigOptions {
            draft_lookup: Some((nz(2), nz(2))),
            ..RigOptions::default()
        },
        Feature::DraftModel => RigOptions {
            draft_model_k: Some(nz(2)),
            ..RigOptions::default()
        },
        other => panic!("{other} is not a host-rig draft policy"),
    };
    build_rig(options, logits_script(vec![favoring(1)]))
        .unwrap()
        .prepare(&ServingShapes {
            chain: Some(nz(2)),
            ..ServingShapes::turn(AdmittedKvLayout::Contiguous, &[EntrySuffix::GREEDY])
        })
        .map(|_| ())
        .expect_err("a decode chain under speculation is refused")
}

/// POOT-1094 SC-005: a conversation holds the contiguous layout's one slot between its turns and
/// `end_conversation` frees it; a paged sequence is refused a resume with the typed error. Mutations:
/// release the sequence after each turn (the second `generate` succeeds while the conversation is open);
/// drop the paged check in `resume`.
#[test]
fn a_conversation_holds_its_slot_until_it_ends_and_a_paged_one_is_not_resumed() {
    let mut rig = rig_default(logits_script(vec![favoring(1)]));
    let mut conversation = crate::driver::Conversation::default();
    turn(&mut rig, &mut conversation, &[5, 6, 7], 2);
    let busy = run(&mut rig, request(&[1, 2], 1, Sampler::greedy())).unwrap_err();
    assert!(
        matches!(busy, DriverError::InvalidRequest(InvalidRequest::SlotsBusy)),
        "{busy:?}"
    );
    rig.driver.end_conversation(conversation).unwrap();
    run(&mut rig, request(&[1, 2], 1, Sampler::greedy())).unwrap();

    let refused = witness_resume_paged();
    assert!(
        matches!(
            refused,
            DriverError::Unsupported(Unsupported::Incompatible(Incompatible {
                first: Feature::Resume,
                second: Feature::PagedKv,
                ..
            }))
        ),
        "{refused:?}"
    );
}

// ---------------------------------------------------------------------------------------------
// POOT-746: recovery and the expert pool's per-graph placement.
// ---------------------------------------------------------------------------------------------

/// A run that dies on the device leaves the executable refusing steps; with nothing else open the
/// driver resets its executables (and their residency managers), so the next run proceeds. Mutation: drop
/// the `recover_after` call in generation; the second run is `NeedsReset` and this row goes red.
#[test]
fn a_failed_run_with_nothing_else_open_recovers_its_executables() {
    let mut rig = rig_default(logits_script(vec![favoring(1)]));
    rig.world.borrow_mut().fail_synchronize = true;
    let failed = run(&mut rig, request(&[1, 2], 2, Sampler::greedy()));
    assert!(
        matches!(failed, Err(DriverError::Device(ExecError::Device(_)))),
        "got {failed:?}"
    );
    rig.world.borrow_mut().fail_synchronize = false;
    run(&mut rig, request(&[1, 2], 2, Sampler::greedy()))
        .expect("the executable was reset by the failed run's recovery");
}

/// POOT-1659: a device lost during a run (the abort fails too, so the engine poisons and the recovery's
/// reset is refused) reports the step's own error, which holds what the backend said, not the reset's
/// `Poisoned`. A later run reports `Poisoned`. Mutation: answer the reset's error in `recover_after`; the
/// first run reads `Poisoned`.
#[test]
fn a_device_lost_during_a_run_reports_the_steps_own_error() {
    let mut rig = rig_default(logits_script(vec![favoring(1)]));
    {
        let mut world = rig.world.borrow_mut();
        world.fail_synchronize = true;
        world.fail_abort = true;
    }
    let lost = run(&mut rig, request(&[1, 2], 2, Sampler::greedy()));
    assert!(
        matches!(lost, Err(DriverError::Device(ExecError::Device(_)))),
        "got {lost:?}"
    );
    let later = run(&mut rig, request(&[1, 2], 2, Sampler::greedy()));
    assert!(
        matches!(later, Err(DriverError::Device(ExecError::Poisoned))),
        "got {later:?}"
    );
}

/// A pooled driver pages the graphs that have routed experts and keeps every other graph resident: a
/// dense model's trace (a draft model's, an encode graph's) compiles and runs under a pool. Mutation: make
/// `Driver::compile` answer `Pooled` for every graph; the first compile is `NoRoutedExperts` and this
/// row goes red.
#[test]
fn a_pooled_driver_keeps_graphs_without_routed_experts_resident() {
    let mut rig = rig_default(logits_script(vec![favoring(1)]));
    rig.driver.runtime.pool = Some(super::ExpertPool {
        slots: nz(3),
        managers: HashMap::new(),
    });
    run(&mut rig, request(&[1, 2, 3], 3, Sampler::greedy()))
        .expect("a dense graph compiles resident under a pool");
}

/// The driver counts what the plan reads: each decode step streams the projection once and reads the
/// cache once per attended position (`pos + 1` for a token at `pos`), and prefill steps count in their
/// own counter. The expected figure is rebuilt from the positions the fake device recorded for each
/// step. Mutations: count `pos` for `pos + 1`; swap the decode and prefill counters.
#[test]
fn read_bytes_are_the_weights_per_step_plus_the_cache_per_attended_position() {
    let mut rig = build_rig(
        RigOptions {
            variant: Variant::Positional,
            ..RigOptions::default()
        },
        logits_script(vec![favoring(1)]),
    )
    .unwrap()
    .serve();
    run(&mut rig, request(&[1, 2, 3], 4, Sampler::greedy())).unwrap();
    let weights = (VOCAB * 4 * 4) as u64;
    let per_position = (2 * 4 * 4) as u64;
    let expected = |decode: bool| {
        rig.world
            .borrow()
            .steps
            .iter()
            .filter(|step| (step.kind == Some(StepKind::Decode)) == decode)
            .map(|step| {
                let attended: i64 = step.positions.iter().map(|&p| i64::from(p) + 1).sum();
                weights + per_position * attended as u64
            })
            .sum::<u64>()
    };
    let (decode, prefill) = (expected(true), expected(false));
    assert!(decode > 0 && prefill > 0, "the run took both kinds of step");
    let stats = rig.driver.stats();
    assert_eq!(stats.decode_read_bytes, decode);
    assert_eq!(stats.prefill_read_bytes, prefill);
}
