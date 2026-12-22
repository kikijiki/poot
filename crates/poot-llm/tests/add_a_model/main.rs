//! The add-a-model standing test (ADR-0104 rule 3, "adding a model touches only the model").
//!
//! The fixture family ([`family`]) is defined in this test target, outside every production crate, and
//! reaches the product only through its public surface: `Registry::builtin_plus`, `ModelHandle::load`, the
//! shared components and `Driver::generate`. If a production edit were needed to serve it, this file
//! could not be written; the rows below fail the other way, when production starts to treat a family
//! it was not compiled with differently from a built-in one.
//!
//! - Host half (model-free): the family registers, loads from a written checkpoint, compiles Prefill and
//!   Decode for the wgpu, ROCm and PTX reference targets, and greedy-decodes the pinned tokens on the
//!   CPU oracle. A driver over a fake device prepares and serves it under the same typed limits as a
//!   built-in family.
//! - Device half: `Driver::generate` on a real device equals the oracle's tokens.

mod driver_is_family_free;
mod family;
mod no_model_type_reads;
mod parallel;
mod parallel_rows;
mod tagged;
mod tagged_rows;
mod vlm;
mod vlm_rows;

use std::cell::Cell;
use std::num::{NonZeroU64, NonZeroUsize};
use std::path::Path;
use std::rc::Rc;
use std::sync::Arc;

use poot_eval::test_support::weight_map_oracle::eval_mapped;
use poot_executor::{
    Device, DeviceDispatch, Engine, EntryId, ExecError, ExecutableId, Executor, ExecutorStats,
    HostSync, StateScope, StepInputs, StepOutputs,
};
use poot_graph_ir::SampleRule;
use poot_graph_ir::{Slot, SlotKey};
use poot_graph_plan::{
    CompileLimits, CompileOptions, Target, WeightFormats, bind_packed_weights, compile,
    staged::StagedProgram, staged::TargetSet,
};
use poot_llm::driver::error::{DriverError, InvalidOptions, Unsupported};
use poot_llm::driver::{
    AdapterRef, Admission, AdmittedKvLayout, BackendChoice, DraftPolicy, Driver, DriverOptions,
    EntrySuffix, GenerateRequest, LoadOptions, MatmulPrecision, ModelHandle, PoolShape,
    PreparedSetLimits, Release, RowWork, SeqRequest, ServingShapes, State, StepRow, Warm,
    open_executor, program_retention,
};
use poot_llm::{GenerationControl, Sampler};
use poot_models::model::{KV_BLOCK, KvDtype, KvLayout, Model, StepShape, StepSpec, TraceError};
use poot_models::registry::{ConfigSource, Fixture, Registry, RegistryError};
use poot_quant::weights::WeightStore;
use poot_runtime_common::{BufferRole, DeviceBackend};
use poot_target::{AmdArch, Backend};
use poot_tensor::HostTensor;
use poot_test_util::device_caps::default_caps_for;
use poot_weights::WeightMap;
use tokenizers::Tokenizer;
use tokenizers::models::wordlevel::WordLevel;
use tokenizers::pre_tokenizers::whitespace::WhitespaceSplit;

use family::{ENTRY, FAMILY, VOCAB};

/// The prompt, as token ids: the family's tokenizer is only needed because the loader reads one.
const PROMPT: [u32; 6] = [3, 17, 8, 29, 5, 21];
/// How many tokens every row generates.
const NEW_TOKENS: usize = 8;
/// The KV positions of every step and driver in this file.
const CAPACITY: usize = 32;
/// The greedy tokens of [`PROMPT`] on the CPU oracle, pinned: the fixture's weights are fixed bytes,
/// so a different token here is a different model.
const PINNED: [u32; NEW_TOKENS] = [7, 39, 21, 18, 16, 29, 29, 26];

fn nz(n: usize) -> NonZeroUsize {
    NonZeroUsize::new(n).unwrap()
}

// ---------------------------------------------------------------------------------------------
// The checkpoint: config, weights and a tokenizer, written the way a downloaded one is laid out.
// ---------------------------------------------------------------------------------------------

/// A word-level tokenizer over the fixture's 48-word vocabulary (`a`..`z`, `0`..`9`, `p0`..`p11`).
fn tokenizer() -> Tokenizer {
    let mut words: Vec<String> = ('a'..='z').map(String::from).collect();
    words.extend(('0'..='9').map(String::from));
    words.extend((0..VOCAB - words.len()).map(|i| format!("p{i}")));
    assert_eq!(words.len(), VOCAB);
    let vocab = words
        .into_iter()
        .enumerate()
        .map(|(i, w)| (w, i as u32))
        .collect();
    let model = WordLevel::builder()
        .vocab(vocab)
        .unk_token("a".to_string())
        .build()
        .unwrap();
    let mut tokenizer = Tokenizer::new(model);
    tokenizer.with_pre_tokenizer(Some(WhitespaceSplit));
    tokenizer
}

fn write_checkpoint(dir: &Path, fixture: &Fixture) {
    std::fs::create_dir_all(dir).unwrap();
    std::fs::write(dir.join("config.json"), fixture.config.to_string()).unwrap();
    tokenizer().save(dir.join("tokenizer.json"), false).unwrap();
    poot_quant::test_support::safetensors::write(&dir.join("model.safetensors"), &fixture.store);
}

/// A family registered from outside the production crates names its own tool-call codec in its
/// `ModelConfig`, and the loaded model's text services parse through it: no chat-format variant, no
/// serve change. Mutation: drop `with_tool_codec(config.tool_codec.clone())` in `ModelHandle::load`; the
/// call is no longer found.
#[test]
fn an_external_family_names_its_own_tool_call_codec() {
    let dir = poot_test_util::unique_temp_path("neoxish_tool_codec");
    write_checkpoint(&dir, &family::fixture());
    let handle = load(&dir);
    let calls = handle
        .text()
        .parse_tool_calls("@neoxish get_weather {\"city\":\"Paris\"}");
    assert_eq!(calls.len(), 1, "the family's codec found the call");
    assert_eq!(calls[0].name, "get_weather");
    assert_eq!(calls[0].arguments, "{\"city\":\"Paris\"}");
    assert!(handle.text().parse_tool_calls("plain reply").is_empty());
}

/// The built-in families plus the fixture family, registered from outside the production crates.
fn registry() -> Registry {
    Registry::builtin_plus(&[ENTRY]).unwrap()
}

fn load(dir: &Path) -> ModelHandle {
    ModelHandle::load(dir, &registry(), &LoadOptions::default()).unwrap()
}

// ---------------------------------------------------------------------------------------------
// The CPU oracle: the family's own traced graphs evaluated by `poot_eval`, one state across steps.
// ---------------------------------------------------------------------------------------------

fn shape(tokens: usize) -> StepShape {
    StepShape::new(NonZeroUsize::MIN, nz(tokens), nz(CAPACITY))
}

/// One oracle step: `tokens` at positions `start..`, over the carried `state` (zeros on the first
/// step). Returns the last token's logits and leaves the new state in `state`.
fn oracle_step(
    model: &dyn Model,
    store: &WeightStore,
    tokens: &[u32],
    start: usize,
    state: &mut Vec<HostTensor>,
) -> Vec<f32> {
    let n = tokens.len();
    let graph = model
        .trace(
            &StepSpec::step(shape(n)),
            poot_graph_ir::TraceLimits::for_tests(),
        )
        .unwrap();
    if state.is_empty() {
        *state = graph
            .state()
            .map(|(input, _)| {
                HostTensor::zeros_of(graph.aval(input).dtype, graph.aval(input).shape.clone())
            })
            .collect();
    }
    let slots = [
        (
            SlotKey::new(Slot::Token, None),
            HostTensor::i32(vec![1, n], tokens.iter().map(|&t| t as i32).collect()),
        ),
        (
            SlotKey::new(Slot::Pos, None),
            HostTensor::i32(vec![1, n], (start..start + n).map(|p| p as i32).collect()),
        ),
    ];
    let (logits, next) = eval_mapped(&graph, store, model.weights(), &slots, state);
    *state = next;
    logits.as_f32().expect("f32 logits").to_vec()
}

/// The first index of the largest logit, and how far it leads the runner-up.
fn greedy(logits: &[f32]) -> (u32, f32) {
    let best = logits
        .iter()
        .enumerate()
        .fold(0, |best, (i, &v)| if v > logits[best] { i } else { best });
    let runner_up = logits
        .iter()
        .enumerate()
        .filter(|&(i, _)| i != best)
        .map(|(_, &v)| v)
        .fold(f32::NEG_INFINITY, f32::max);
    (best as u32, logits[best] - runner_up)
}

/// `new` greedy tokens after `prompt`: prefill once, then one decode step per token. Each token's
/// lead over the runner-up is returned beside it, so a caller can tell a decided token from a tie.
fn oracle_tokens(
    model: &dyn Model,
    store: &WeightStore,
    prompt: &[u32],
    new: usize,
    decode_position: impl Fn(usize) -> usize,
) -> Vec<(u32, f32)> {
    let mut state = Vec::new();
    let mut out = vec![greedy(&oracle_step(model, store, prompt, 0, &mut state))];
    for i in 1..new {
        let last = out[i - 1].0;
        out.push(greedy(&oracle_step(
            model,
            store,
            &[last],
            decode_position(prompt.len() + i - 1),
            &mut state,
        )));
    }
    out
}

fn fixture_model(fixture: &Fixture) -> Box<dyn Model> {
    registry()
        .build(&fixture.raw(), &fixture.store)
        .unwrap()
        .model
}

// ---------------------------------------------------------------------------------------------
// Host half.
// ---------------------------------------------------------------------------------------------

/// SC-001: the family registers through `Registry::builtin_plus`, loads from a written
/// checkpoint through `ModelHandle::load`, and its Prefill and Decode graphs compile for the wgpu,
/// ROCm and PTX reference targets. Before registration the same checkpoint is refused with the
/// typed unregistered-family error. Mutation: make `Registry::builtin_plus` private; this file
/// fails to compile (E0624).
#[test]
fn the_fixture_family_registers_loads_and_compiles_for_every_reference_target() {
    let fixture = family::fixture();
    let dir = poot_test_util::unique_temp_path("neoxish_checkpoint");
    write_checkpoint(&dir, &fixture);

    let raw = fixture.raw();
    assert!(
        matches!(
            Registry::builtin().unwrap().resolve(&raw),
            Err(RegistryError::Unregistered { key, .. }) if key == "poot_fixture_neoxish"
        ),
        "the built-in registry does not know the fixture family"
    );
    let handle = load(&dir);
    assert_eq!(handle.config().family, FAMILY);
    assert_eq!(handle.config().vocab, VOCAB);
    assert_eq!(handle.store().len(), fixture.store.len());

    let model = registry().build(&raw, handle.store()).unwrap();
    let targets = [
        (
            "wgpu",
            Target::Gpu {
                backend: Backend::SpirvVulkan,
                caps: default_caps_for(Backend::SpirvVulkan),
            },
        ),
        (
            "ROCm",
            Target::Gpu {
                backend: Backend::AmdGcn(AmdArch::gfx1151()),
                caps: default_caps_for(Backend::AmdGcn(AmdArch::gfx1151())),
            },
        ),
        (
            "PTX",
            Target::Gpu {
                backend: Backend::Nvptx,
                caps: default_caps_for(Backend::Nvptx),
            },
        ),
    ];
    let options = CompileOptions::new(CompileLimits::STANDARD);
    let formats = WeightFormats::from_weight_map(model.model.weights());
    for (name, target) in &targets {
        for (step, tokens) in [("prefill", 4), ("decode", 1)] {
            let graph = model
                .model
                .trace(
                    &StepSpec::step(shape(tokens)),
                    poot_graph_ir::TraceLimits::for_tests(),
                )
                .unwrap();
            let graph = bind_packed_weights(&graph, &formats).unwrap();
            compile(&graph, target, &options)
                .unwrap_or_else(|e| panic!("{step} does not compile for {name}: {e}"));
        }
    }
}

/// An unregistered `model_type` is refused by the one `ModelHandle::load` entry point as
/// `Unsupported::Registry(Unregistered { origin, key })` naming it, whether the checkpoint is a family
/// this registry lacks (the fixture family against the built-ins alone: no production code treats it as
/// known) or a name nobody registered. Mutation: add a `model_type` predicate in `ModelHandle::load`
/// that accepts the fixture's name; the built-in-only load succeeds and the first assertion goes red.
#[test]
fn an_unregistered_model_type_is_refused_by_load_naming_origin_and_key() {
    let fixture = family::fixture();
    let dir = poot_test_util::unique_temp_path("unregistered_checkpoint");
    write_checkpoint(&dir, &fixture);

    let refused = |dir: &Path| match ModelHandle::load(
        dir,
        &Registry::builtin().unwrap(),
        &LoadOptions::default(),
    ) {
        Err(DriverError::Unsupported(Unsupported::Registry(RegistryError::Unregistered {
            origin,
            key,
        }))) => (origin, key),
        Err(other) => panic!("expected Unregistered, got {other:?}"),
        Ok(_) => panic!("an unregistered family loaded"),
    };
    assert_eq!(
        refused(&dir),
        (
            ConfigSource::HfModelType,
            "poot_fixture_neoxish".to_string()
        )
    );

    let mut config = fixture.config.clone();
    config["model_type"] = "nobody-registered-this".into();
    std::fs::write(dir.join("config.json"), config.to_string()).unwrap();
    assert_eq!(
        refused(&dir),
        (
            ConfigSource::HfModelType,
            "nobody-registered-this".to_string()
        )
    );
}

/// SC-001: 8 greedy tokens of the oracle equal the pinned list. The oracle is the family's own
/// graphs evaluated on the CPU, prefill then eight decode-continued steps, and every token leads
/// its runner-up by a margin no device rounding closes. A second, state-free derivation (prefill
/// over the whole prefix) gives every token again, so the pin is not a number the carried state
/// made up. Mutation: change the family's RoPE width (`rotary_pct`); the tokens differ.
#[test]
fn the_oracle_decodes_the_pinned_tokens() {
    let fixture = family::fixture();
    let model = fixture_model(&fixture);
    let tokens = oracle_tokens(&*model, &fixture.store, &PROMPT, NEW_TOKENS, |p| p);
    for (i, &(token, lead)) in tokens.iter().enumerate() {
        assert!(lead > 0.05, "token {i} ({token}) leads by only {lead}");
    }
    let tokens: Vec<u32> = tokens.into_iter().map(|(token, _)| token).collect();
    assert_eq!(tokens, PINNED, "the oracle's greedy tokens");

    let mut prefix = PROMPT.to_vec();
    for (i, &token) in tokens.iter().enumerate() {
        let mut fresh = Vec::new();
        let logits = oracle_step(&*model, &fixture.store, &prefix, 0, &mut fresh);
        assert_eq!(
            greedy(&logits).0,
            token,
            "token {i}: a stateless prefill over the prefix disagrees with the carried state"
        );
        prefix.push(token);
    }
}

/// The pin can see a wrong position: an oracle whose decode steps read position 0 every time (the
/// SC-002 mutation, applied to the oracle) decodes different tokens. Without this the device row's
/// mutation could be inert at this fixture.
#[test]
fn the_pinned_tokens_depend_on_the_decode_position() {
    let fixture = family::fixture();
    let model = fixture_model(&fixture);
    let at_zero: Vec<u32> = oracle_tokens(&*model, &fixture.store, &PROMPT, NEW_TOKENS, |_| 0)
        .into_iter()
        .map(|(token, _)| token)
        .collect();
    assert_ne!(
        at_zero, PINNED,
        "position 0 at every decode step decodes the pinned tokens"
    );
}

// ---------------------------------------------------------------------------------------------
// A driver over a fake device: the real driver, engine and planner; only the device is fake.
// ---------------------------------------------------------------------------------------------

#[derive(Debug, thiserror::Error)]
#[error("fake device error")]
struct FakeError;

/// The fake device; it keeps every byte run the engine uploads (inputs among them), so a row can see what
/// the driver bound.
#[derive(Clone, Default)]
struct FakeDevice {
    writes: Rc<std::cell::RefCell<Vec<Vec<u8>>>>,
}

impl Device for FakeDevice {
    type Buffer = ();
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
        Vec::new()
    }
    fn allocate(
        &mut self,
        _role: BufferRole,
        _storage: poot_target::BufferStorage,
        _elems: usize,
    ) -> Result<(), FakeError> {
        Ok(())
    }
    fn view(&self, _buffer: &(), _storage: poot_target::BufferStorage) -> Result<(), Self::Error> {
        // This fake keeps no storage: a view is the same nothing.
        Ok(())
    }
    /// This fake keeps no storage, so it states no bound: the engine's length check passes every
    /// dispatch it records.
    fn buffer_elems(&self, _buffer: &()) -> usize {
        usize::MAX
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
    fn copy(&mut self, _src: &(), _src_offset: u64, _dst: &()) -> Result<(), FakeError> {
        Ok(())
    }
    fn finish(&mut self) -> Result<(), FakeError> {
        Ok(())
    }
    fn replay(&mut self, _recording: &()) -> Result<(), FakeError> {
        Ok(())
    }
    fn write_with(
        &mut self,
        _dst: &(),
        _offset: usize,
        len: usize,
        fill: &mut dyn FnMut(std::ops::Range<usize>, &mut [u8]),
    ) -> Result<(), FakeError> {
        let mut bytes = vec![0; len];
        fill(0..len, &mut bytes);
        self.writes.borrow_mut().push(bytes);
        Ok(())
    }
    /// Every row picks token 1: the sampling suffix answers `[token, non_finite_index]`, the logits
    /// head a row favouring token 1.
    fn read(&mut self, _src: &(), out: &mut [u8]) -> Result<(), FakeError> {
        let bytes: Vec<u8> = if out.len().is_multiple_of(VOCAB * 4) {
            (0..out.len() / (VOCAB * 4))
                .flat_map(|_| (0..VOCAB).map(|t| if t == 1 { 5.0f32 } else { 0.0 }))
                .flat_map(f32::to_le_bytes)
                .collect()
        } else {
            (0..out.len() / 8)
                .flat_map(|_| {
                    let mut row = 1i32.to_le_bytes().to_vec();
                    row.extend((-1i32).to_le_bytes());
                    row
                })
                .collect()
        };
        out.copy_from_slice(&bytes);
        Ok(())
    }
    fn synchronize(&mut self) -> Result<(), FakeError> {
        Ok(())
    }
    fn device_time(&self) -> poot_executor::DeviceTime {
        poot_executor::DeviceTime::Unknown
    }
    fn abort(&mut self) -> Result<(), FakeError> {
        Ok(())
    }
}

/// The fake's engine, counting the executables a driver loads: a refused driver must load none.
struct Counting {
    inner: Engine<FakeDevice>,
    loads: Rc<Cell<usize>>,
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
        self.loads.set(self.loads.get() + 1);
        self.inner.load_weights(store, weights, residency)
    }
    fn add_entry(
        &mut self,
        exe: ExecutableId,
        program: &StagedProgram,
    ) -> Result<EntryId, ExecError> {
        self.inner.add_entry(exe, program)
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
        self.inner.remove_entry(exe, entry)
    }
    fn stats(&self) -> ExecutorStats {
        self.inner.stats()
    }
    fn unload(&mut self, exe: ExecutableId) -> Result<(), ExecError> {
        self.inner.unload(exe)
    }
}

/// A row that compares a device with the f32 CPU oracle measures the program the oracle evaluates: exact
/// contraction and an f32 cache. `driver` holds both (the policy it resolved, not the options asked for), so a
/// default that moves under the row (2022c8ad7 made Narrow and an f16 cache the engine's) fails here by name
/// instead of as a token flip (POOT-1648).
fn assert_runs_the_oracles_program<S: State>(driver: &Driver<S>) {
    assert_eq!(
        driver.matmul_precision(),
        MatmulPrecision::Exact,
        "the oracle evaluates f32 contractions"
    );
    assert_eq!(
        driver.kv_dtype(),
        KvDtype::F32,
        "the oracle traces an f32 cache"
    );
}

fn driver_options(chunk: usize, max_trace_tokens: usize) -> DriverOptions {
    let compile = CompileOptions::new(CompileLimits::STANDARD);
    DriverOptions {
        // The CPU oracle traces the f32 cache; the engine default (f16) would put the device a cache rounding
        // away from the oracle (POOT-1648).
        kv_dtype: Some(KvDtype::F32),
        prefill: compile.clone(),
        decode: compile,
        capacity: nz(CAPACITY),
        prefill_chunk: nz(chunk),
        trace: poot_graph_ir::TraceLimits::for_tests_with_tokens(nz(max_trace_tokens)),
        prepared: PreparedSetLimits {
            max_entries: nz(64),
            max_retained_bytes: NonZeroU64::new(1 << 32).unwrap(),
        },
        charge: program_retention,
        draft: DraftPolicy::Off,
        hidden_window: None,
        // Design 6.4 (POOT-1438): this row compares device tokens with the f32 CPU oracle's; pinned to the
        // exact class so the row holds when the engine default narrows.
        matmul_precision: Some(poot_llm::driver::MatmulPrecision::Exact),
    }
}

/// A driver over the fixture family on the fake device, and the number of executables it loaded.
fn fake_driver(
    options: DriverOptions,
) -> (
    Result<Driver, DriverError>,
    Rc<Cell<usize>>,
    poot_test_util::UniqueTempPath,
) {
    let dir = poot_test_util::unique_temp_path("neoxish_driver_checkpoint");
    write_checkpoint(&dir, &family::fixture());
    let loads = Rc::new(Cell::new(0));
    let executor = Counting {
        inner: Engine::new(FakeDevice::default()),
        loads: loads.clone(),
    };
    let driver = Driver::new(Arc::new(load(&dir)), Box::new(executor), options);
    (driver, loads, dir)
}

const GREEDY: EntrySuffix = EntrySuffix::GREEDY;
const SAMPLED: EntrySuffix =
    EntrySuffix::Sample(poot_blocks::sampling::SampleSpec::draw(SampleRule::Gumbel));

fn admitted(heads: &[EntrySuffix]) -> ServingShapes<'_> {
    ServingShapes {
        layout: AdmittedKvLayout::Contiguous,
        rows: &[NonZeroUsize::MIN],
        heads,
        warm: Warm::Admitted,
        windows: &[],
        adapters: &[],
        chain: None,
    }
}

fn request(prompt_len: usize, sampler: Sampler) -> GenerateRequest {
    GenerateRequest {
        prompt: (0..prompt_len as u32).map(|t| t % 40 + 2).collect(),
        max_new: 3,
        sampler,
        stops: Vec::new(),
        ignore_eos: false,
    }
}

/// SC-003: the driver prepares a family that is not a shipped one exactly as it prepares a
/// built-in one: every admitted entry (the step extents 4, 2 and 1, per head) compiles through the common planner and is added to the executor. Mutation: add a family match to
/// `Driver::prepared` (`match family { "qwen2" => .., _ => refuse }`); the fixture family is refused
/// and this row is red.
#[test]
fn the_driver_prepares_the_fixture_family_with_no_family_branch() {
    let (driver, _, _dir) = fake_driver(driver_options(4, 64));
    let driver = driver
        .unwrap()
        .prepare(&admitted(&[GREEDY, SAMPLED]))
        .unwrap_or_else(|e| panic!("{e}"));
    // chunk 4 over granule 1: the step extents 4, 2 and 1 (the one-token step serves decode and a
    // one-token prefill tail), for two heads.
    assert_eq!(driver.prepared_entries(), 2 * 3);
    let stats = driver.stats();
    assert_eq!(stats.compiles, 6);
    assert_eq!(stats.entries_added, 6);
}

/// SC-004 (max_eqns): a driver whose caller limits allow two equations refuses the fixture family's
/// third attempted equation, raised by the common `Builder` through the family's shared components, as
/// the typed budget cause: the driver publishes no entry and compiles nothing. The same family under
/// roomy limits prepares. Mutation: the driver traces under `TraceLimits::for_tests()` instead of its
/// options; the refusal row is red.
#[test]
fn the_fixture_familys_third_equation_is_refused_under_max_eqns_2() {
    use poot_graph_ir::{Attempted, BudgetResource};

    let mut options = driver_options(4, 64);
    options.trace.max_eqns = nz(2);
    let (driver, _, _dir) = fake_driver(options);
    let refusal = driver.unwrap().prepare(&admitted(&[GREEDY])).unwrap_err();
    let (refused, driver) = (refusal.error, refusal.driver);
    let DriverError::Unsupported(Unsupported::Trace(TraceError::Budget(budget))) = &refused else {
        panic!("expected the typed trace-budget cause: {refused:?}");
    };
    assert_eq!(budget.resource, BudgetResource::Equations);
    assert_eq!((budget.limit, budget.used, budget.requested), (2, 2, 1));
    assert_eq!(budget.attempted, Attempted::Total(3));
    assert_eq!(driver.prepared_entries(), 0, "no entry was published");
    assert_eq!(driver.stats().compiles, 0, "nothing was compiled");
}

/// SC-004 (trace limit): a 6-token chunk is aligned to the family's granule, and a driver whose
/// trace limit is 4 tokens refuses it with the typed error before it loads any executable; the same
/// chunk under an adequate limit constructs and loads one. Mutation: apply `max_trace_tokens` only
/// to the built-in family names (in `Driver::new`); the refusal row is red.
#[test]
fn a_chunk_above_the_trace_limit_is_refused_before_construction_for_an_external_family() {
    let granule = {
        let fixture = family::fixture();
        fixture_model(&fixture).config().prefill_granule.get()
    };
    assert_eq!(
        6 % granule,
        0,
        "the chunk is granule-aligned: only the limit refuses it"
    );

    let (refused, loads, _dir) = fake_driver(driver_options(6, 4));
    assert!(
        matches!(
            refused,
            Err(DriverError::InvalidOptions(
                InvalidOptions::ChunkAboveTraceLimit {
                    chunk: 6,
                    max_tokens: 4
                }
            ))
        ),
        "{:?}",
        refused.err()
    );
    assert_eq!(loads.get(), 0, "a refused driver loads no executable");

    let (admitted, loads, _dir) = fake_driver(driver_options(6, 6));
    admitted.unwrap();
    assert_eq!(loads.get(), 1);
}

/// SC-004 (warm reuse): once the admitted set is prepared, generating with prompts of other lengths
/// (other positions) and other sampler seeds compiles nothing and adds no entry: positions and seeds
/// are bound inputs, never part of an entry's key.
#[test]
fn replaying_the_prepared_set_compiles_nothing_as_positions_and_seeds_change() {
    let (driver, _, _dir) = fake_driver(driver_options(4, 64));
    let mut driver = driver
        .unwrap()
        .prepare(&admitted(&[GREEDY, SAMPLED]))
        .unwrap();
    let warmed = driver.stats();
    let entries = driver.prepared_entries();
    assert_eq!(warmed.compiles as usize, entries);

    let mut sink = |_: u32, _: &str| GenerationControl::Continue(());
    for (prompt_len, seed) in [(1, 11), (2, 12), (3, 13), (7, 14), (9, 15), (13, 16)] {
        for sampler in [Sampler::greedy(), Sampler::new(0.8, 0, 1.0, seed)] {
            driver
                .generate(request(prompt_len, sampler), &mut sink)
                .unwrap_or_else(|e| panic!("a prompt of {prompt_len} tokens: {e}"));
        }
    }
    let after = driver.stats();
    assert_eq!(
        after.compiles, warmed.compiles,
        "replaying the prepared set compiled"
    );
    assert_eq!(after.entries_added, warmed.entries_added);
    assert_eq!(driver.prepared_entries(), entries);
    assert!(
        after.steps > warmed.steps,
        "the rows ran steps ({} before, {} after)",
        warmed.steps,
        after.steps
    );
    assert!(
        driver.executor_stats().replays > 0,
        "the steps replayed recordings"
    );
}

// ---------------------------------------------------------------------------------------------
// Device half.
// ---------------------------------------------------------------------------------------------

/// `Driver::generate` on `choice`'s device over the loaded fixture checkpoint: the tokens equal the
/// oracle's, which are the pinned list. The device skips cleanly when absent (and fails when the lane
/// requires it).
fn assert_generate_matches_the_oracle(choice: BackendChoice, backend: DeviceBackend) {
    let Some(executor) =
        poot_runtime_common::device_skip::open_or_skip(backend, open_executor(choice))
    else {
        return;
    };
    let fixture = family::fixture();
    let dir = poot_test_util::unique_temp_path("neoxish_device_checkpoint");
    write_checkpoint(&dir, &fixture);
    let handle = Arc::new(load(&dir));
    let oracle: Vec<u32> = oracle_tokens(
        &*fixture_model(&fixture),
        &fixture.store,
        &PROMPT,
        NEW_TOKENS,
        |p| p,
    )
    .into_iter()
    .map(|(token, _)| token)
    .collect();
    assert_eq!(oracle, PINNED);

    let mut driver = Driver::new(handle, executor, driver_options(8, 64))
        .unwrap()
        .serve(AdmittedKvLayout::Contiguous);
    assert_runs_the_oracles_program(&driver);
    let generation = driver
        .generate(
            GenerateRequest {
                prompt: PROMPT.to_vec(),
                max_new: NEW_TOKENS,
                sampler: Sampler::greedy(),
                stops: Vec::new(),
                ignore_eos: true,
            },
            &mut |_: u32, _: &str| GenerationControl::Continue(()),
        )
        .unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(
        generation.tokens, oracle,
        "the device's greedy tokens differ from the oracle's"
    );
}

/// SC-002 on wgpu. Mutation: bind position 0 at every step of the driver's decode input; the
/// device's tokens diverge from the oracle's.
#[test]
fn generate_equals_the_oracle_tokens_wgpu() {
    assert_generate_matches_the_oracle(BackendChoice::Wgpu, DeviceBackend::Wgpu);
}

/// SC-002 on ROCm (without an AMD GPU the device does not open and the row skips).
#[test]
fn generate_equals_the_oracle_tokens_rocm() {
    assert_generate_matches_the_oracle(BackendChoice::Rocm, DeviceBackend::Rocm);
}

/// SC-002 on PTX, in the M5 family pod batch.
#[test]
fn generate_equals_the_oracle_tokens_ptx() {
    assert_generate_matches_the_oracle(BackendChoice::Ptx, DeviceBackend::Ptx);
}

// ---------------------------------------------------------------------------------------------
// Four rows, paged (POOT-579 SC-001): batching and paging are binding choices, so a family that was
// written for one row serves four with no edit.
// ---------------------------------------------------------------------------------------------

/// Four distinct prompts of four tokens.
const ROW_PROMPTS: [[u32; 4]; 4] = [
    [3, 17, 8, 29],
    [5, 21, 2, 13],
    [40, 9, 31, 6],
    [11, 25, 44, 7],
];

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}

/// One paged step of the fixture on the oracle: row `r` feeds `feed[r]` at positions `start..` and owns
/// pool slots `r * CAPACITY ..` (the blocks of its own region), so no two rows share a slot. Returns the last token's logits of every row
/// and the carried pool.
fn oracle_paged_step(
    model: &dyn Model,
    store: &WeightStore,
    feed: &[Vec<u32>],
    start: usize,
    state: &mut Vec<HostTensor>,
) -> Vec<f32> {
    let (rows, n) = (feed.len(), feed[0].len());
    let pool = rows * CAPACITY;
    let shape = StepShape::new(nz(rows), nz(n), nz(CAPACITY)).with_kv(KvLayout::Paged {
        pool_slots: nz(pool),
        seqs: nz(rows),
    });
    let graph = model
        .trace(
            &StepSpec::step(shape),
            poot_graph_ir::TraceLimits::for_tests(),
        )
        .unwrap();
    if state.is_empty() {
        *state = graph
            .state()
            .map(|(input, _)| {
                HostTensor::zeros_of(graph.aval(input).dtype, graph.aval(input).shape.clone())
            })
            .collect();
    }
    // Row `r`'s blocks are the pool blocks `r * blocks ..`: its block table is the identity over its own region.
    let blocks = CAPACITY / KV_BLOCK;
    let table: Vec<i32> = (0..rows * blocks).map(|block| block as i32).collect();
    // The block table is the host's: bound anew every step.
    *state = graph
        .state()
        .zip(state.iter())
        .map(|((input, _), carried)| {
            if graph.state_role(input) == Some(poot_graph_ir::StateRole::BlockTable) {
                HostTensor::i32(graph.aval(input).shape.clone(), table.clone())
            } else {
                carried.clone()
            }
        })
        .collect();
    // Flat token `r * n + j` is written at row `r`'s slot of position `start + j`.
    let write: Vec<i32> = (0..rows)
        .flat_map(|r| (0..n).map(move |j| (r * CAPACITY + start + j) as i32))
        .collect();
    let slots = [
        (
            SlotKey::new(Slot::Token, None),
            HostTensor::i32(
                vec![rows, n],
                feed.iter().flatten().map(|&t| t as i32).collect(),
            ),
        ),
        (
            SlotKey::new(Slot::Pos, None),
            HostTensor::i32(
                vec![rows, n],
                (0..rows)
                    .flat_map(|_| (start..start + n).map(|p| p as i32))
                    .collect(),
            ),
        ),
        (
            SlotKey::new(Slot::Activation, Some("state_read")),
            HostTensor::i32(vec![rows], (0..rows as i32).collect()),
        ),
        (
            SlotKey::new(Slot::WriteMap, Some("write")),
            HostTensor::i32(vec![rows * n], write),
        ),
    ];
    let (logits, next) = eval_mapped(&graph, store, model.weights(), &slots, state);
    *state = next;
    logits.as_f32().expect("f32 logits").to_vec()
}

/// SC-001 (tier 1): the fixture family's four paged rows - a prefill of four tokens each, then one decode
/// step - give, for every row, the bits of that prompt's single-row contiguous run on the oracle. The
/// family traces a slot dimension and a paged pool it never declared: `standard_stack` reads both from the
/// step shape. Mutation: give `standard_stack` a slot parameter only qwen2 passes; this file no longer
/// compiles against it (the family's `standard_stack` call lacks the argument).
#[test]
fn four_paged_rows_equal_four_single_row_runs_on_the_oracle() {
    let fixture = family::fixture();
    let model = fixture_model(&fixture);
    let feed: Vec<Vec<u32>> = ROW_PROMPTS.iter().map(|p| p.to_vec()).collect();
    let mut pool = Vec::new();
    let paged_prefill = oracle_paged_step(&*model, &fixture.store, &feed, 0, &mut pool);
    let vocab = paged_prefill.len() / feed.len();
    let next: Vec<Vec<u32>> = (0..feed.len())
        .map(|r| vec![greedy(&paged_prefill[r * vocab..(r + 1) * vocab]).0])
        .collect();
    let paged_decode = oracle_paged_step(&*model, &fixture.store, &next, 4, &mut pool);

    for (r, prompt) in ROW_PROMPTS.iter().enumerate() {
        let mut state = Vec::new();
        let prefill = oracle_step(&*model, &fixture.store, prompt, 0, &mut state);
        assert_eq!(
            bits(&paged_prefill[r * vocab..(r + 1) * vocab]),
            bits(&prefill),
            "row {r}: the paged prefill differs from the single-row run"
        );
        let decode = oracle_step(&*model, &fixture.store, &next[r], 4, &mut state);
        assert_eq!(
            bits(&paged_decode[r * vocab..(r + 1) * vocab]),
            bits(&decode),
            "row {r}: the paged decode differs from the single-row run"
        );
    }
    // The rows are different prompts: one row's logits are not another's, so a row bound to the wrong
    // pool slots would show.
    assert_ne!(
        bits(&paged_prefill[..vocab]),
        bits(&paged_prefill[vocab..2 * vocab])
    );
}

/// SC-001 (tier 3): four sequences decode paged through the driver, a step per round over the unfinished
/// rows, and each produces the tokens of its own single-row `generate`. Mutation: bind KV as one row (every
/// row reads row 0's block table); the other rows decode against row 0's K/V and the tokens differ.
fn assert_four_paged_rows_equal_single_row_runs(choice: BackendChoice, backend: DeviceBackend) {
    let Some(executor) =
        poot_runtime_common::device_skip::open_or_skip(backend, open_executor(choice))
    else {
        return;
    };
    let Some(reference) =
        poot_runtime_common::device_skip::open_or_skip(backend, open_executor(choice))
    else {
        return;
    };
    let fixture = family::fixture();
    let dir = poot_test_util::unique_temp_path("neoxish_four_rows_checkpoint");
    write_checkpoint(&dir, &fixture);
    let handle = Arc::new(load(&dir));
    let mut alone = Driver::new(Arc::clone(&handle), reference, driver_options(8, 64))
        .unwrap()
        .serve(AdmittedKvLayout::Contiguous);
    let batched = Driver::new(handle, executor, driver_options(8, 64)).unwrap();

    let want: Vec<Vec<u32>> = ROW_PROMPTS
        .iter()
        .map(|prompt| {
            alone
                .generate(
                    GenerateRequest {
                        prompt: prompt.to_vec(),
                        max_new: NEW_TOKENS,
                        sampler: Sampler::greedy(),
                        stops: Vec::new(),
                        ignore_eos: true,
                    },
                    &mut |_: u32, _: &str| GenerationControl::Continue(()),
                )
                .unwrap()
                .tokens
        })
        .collect();

    let mut batched = batched
        .prepare(&ServingShapes {
            layout: AdmittedKvLayout::Paged(PoolShape {
                blocks: nz(8),
                max_seqs: nz(4),
            }),
            rows: &[nz(4)],
            heads: &[EntrySuffix::GREEDY],
            warm: Warm::Admitted,
            windows: &[],
            adapters: &[],
            chain: None,
        })
        .unwrap();
    struct Lane {
        seq: poot_llm::driver::SeqId,
        prefilled: usize,
        out: Vec<u32>,
        sampler: Sampler,
    }
    let mut lanes: Vec<Lane> = ROW_PROMPTS
        .iter()
        .map(|prompt| {
            let admission = batched
                .open(SeqRequest::new(prompt, NEW_TOKENS, AdapterRef::Base))
                .unwrap();
            let Admission::Opened { seq, reused } = admission else {
                panic!("no room for a row: {admission:?}");
            };
            Lane {
                seq,
                prefilled: reused,
                out: Vec::new(),
                sampler: Sampler::greedy(),
            }
        })
        .collect();
    while lanes.iter().any(|lane| lane.out.len() < NEW_TOKENS) {
        let results = {
            let mut rows: Vec<StepRow<'_>> = lanes
                .iter_mut()
                .zip(ROW_PROMPTS.iter())
                .filter(|(lane, _)| lane.out.len() < NEW_TOKENS)
                .map(|(lane, prompt)| StepRow {
                    seq: lane.seq,
                    work: if lane.prefilled < prompt.len() {
                        RowWork::Prefill { upto: prompt.len() }
                    } else {
                        RowWork::Decode { ahead: &[] }
                    },
                    sampler: &mut lane.sampler,
                })
                .collect();
            batched.step(&mut rows).unwrap()
        };
        for result in results {
            let lane = lanes.iter_mut().find(|l| l.seq == result.seq).unwrap();
            lane.prefilled += result.consumed;
            let kept = result.tokens.len();
            lane.out.extend(&result.tokens);
            batched.commit(result.seq, kept, &mut lane.sampler).unwrap();
        }
    }
    for (r, lane) in lanes.iter().enumerate() {
        assert_eq!(
            lane.out, want[r],
            "row {r}: four paged rows vs its single-row run"
        );
    }
    poot_test_util::lane_evidence::batched_decode(batched.stats().batched_decode_steps);
    for lane in &lanes {
        batched.release(lane.seq, Release::Finished).unwrap();
    }
}

#[test]
fn four_paged_rows_equal_single_row_runs_wgpu() {
    assert_four_paged_rows_equal_single_row_runs(BackendChoice::Wgpu, DeviceBackend::Wgpu);
}

#[test]
fn four_paged_rows_equal_single_row_runs_rocm() {
    assert_four_paged_rows_equal_single_row_runs(BackendChoice::Rocm, DeviceBackend::Rocm);
}

#[test]
fn four_paged_rows_equal_single_row_runs_ptx() {
    assert_four_paged_rows_equal_single_row_runs(BackendChoice::Ptx, DeviceBackend::Ptx);
}
