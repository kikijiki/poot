//! Speculative decoding as a driver policy (Card 751, dserve.md ruling V4/S7), on the add-a-model fixture
//! family: a family defined in this test target, outside every production crate, speculates through
//! `Driver::step` exactly as a built-in one does, because no list of families decides it.
//!
//! - Host half (model-free): a recurrent family is refused at `prepare` and the dense one prepares; a
//!   draft the target cannot verify is refused before anything compiles or uploads; the policy's window
//!   entry is published.
//! - Device half: greedy speculation (prompt lookup, and a perturbed copy of the fixture as the draft
//!   model) returns the tokens `DraftPolicy::Off` returns; sampled speculation returns the tokens a host
//!   replay of the same rounds returns.

#[path = "add_a_model/family.rs"]
mod family;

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
use poot_graph_ir::{Slot, SlotKey};
use poot_graph_plan::{
    CompileLimits, CompileOptions, Target, staged::StagedProgram, staged::TargetSet,
};
use poot_llm::driver::error::{DraftMismatch, DriverError, SpeculationRefusal, Unsupported};
use poot_llm::driver::speculate::{DRAFT_STREAM_SALT, propose_lookup, spec_sample_round};
use poot_llm::driver::{
    AdapterRef, Admission, AdmittedKvLayout, BackendChoice, DraftPolicy, Driver, DriverOptions,
    EntrySuffix, GenerateRequest, LoadOptions, ModelHandle, NotSpeculated, PoolShape,
    PositionAcceptance, PreparedSetLimits, Release, RowResult, RowSpeculation, RowWork, SeqRequest,
    Serving, ServingShapes, SpeculationStats, StepRow, Warm, open_executor, program_retention,
};
use poot_llm::{GenerationControl, Sampler};
use poot_models::model::{KvDtype, LogitRows, StepShape, StepSpec};
use poot_models::registry::{Fixture, Registry};
use poot_quant::weights::{DenseWeight, WeightEntry, WeightStore};
use poot_runtime_common::{BufferRole, DeviceBackend};
use poot_target::Backend;
use poot_tensor::HostTensor;
use poot_weights::WeightMap;
use tokenizers::Tokenizer;
use tokenizers::models::wordlevel::WordLevel;
use tokenizers::pre_tokenizers::whitespace::WhitespaceSplit;

use family::{ENTRY, VOCAB};

/// The KV positions of every driver in this file (the fixture family's `max_position_embeddings`).
const CAPACITY: usize = 64;
/// Tokens every device row generates.
const NEW_TOKENS: usize = 32;
/// Drafts a round proposes.
const K: usize = 4;

fn nz(n: usize) -> NonZeroUsize {
    NonZeroUsize::new(n).unwrap()
}

// ---------------------------------------------------------------------------------------------
// Checkpoints: the fixture, a perturbed copy of it (the draft), and variants a draft may not be.
// ---------------------------------------------------------------------------------------------

/// A word-level tokenizer over `words` (`a`..`z`, `0`..`9`, then `p0`..): the fixture's, or one
/// that names a different vocabulary.
fn tokenizer(vocab: usize, swap_first_two: bool) -> Tokenizer {
    let mut words: Vec<String> = ('a'..='z').map(String::from).collect();
    words.extend(('0'..='9').map(String::from));
    words.extend((0..vocab - words.len()).map(|i| format!("p{i}")));
    if swap_first_two {
        words.swap(0, 1);
    }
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

fn write_checkpoint(dir: &Path, fixture: &Fixture, tokenizer: &Tokenizer) {
    std::fs::create_dir_all(dir).unwrap();
    std::fs::write(dir.join("config.json"), fixture.config.to_string()).unwrap();
    tokenizer.save(dir.join("tokenizer.json"), false).unwrap();
    poot_quant::test_support::safetensors::write(&dir.join("model.safetensors"), &fixture.store);
}

/// The built-in families plus the fixture family, registered from outside the production crates.
fn registry() -> Registry {
    Registry::builtin_plus(&[ENTRY]).unwrap()
}

fn load(dir: &Path) -> Arc<ModelHandle> {
    Arc::new(ModelHandle::load(dir, &registry(), &LoadOptions::default()).unwrap())
}

/// The fixture checkpoint, loaded.
fn target_handle() -> (Arc<ModelHandle>, poot_test_util::UniqueTempPath) {
    let dir = poot_test_util::unique_temp_path("speculate_target");
    write_checkpoint(&dir, &family::fixture(), &tokenizer(VOCAB, false));
    (load(&dir), dir)
}

/// Every BF16 weight of `fixture` scaled by `1 + scale * u`, `u` a deterministic value in
/// `[-0.5, 0.5)`: a model that mostly agrees with the fixture and sometimes does not.
fn perturbed(fixture: &Fixture, scale: f32) -> Fixture {
    let mut store = WeightStore::builder();
    let mut seed = 0x51ed_270bu32;
    for (key, entry) in fixture.store.iter() {
        let WeightEntry::Dense(dense) = entry else {
            panic!("the fixture is dense")
        };
        let mut bytes = Vec::with_capacity(dense.bytes().len());
        for pair in dense.bytes().as_slice().as_chunks::<2>().0 {
            let value = f32::from_bits(u32::from(u16::from_le_bytes(*pair)) << 16);
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            let u = (seed >> 8) as f32 / (1u32 << 24) as f32 - 0.5;
            let value = value * (1.0 + scale * u);
            bytes.extend_from_slice(&((value.to_bits() >> 16) as u16).to_le_bytes());
        }
        let weight = DenseWeight::try_new(dense.dtype(), dense.shape().to_vec(), bytes.into())
            .expect("the bytes keep their shape");
        store
            .insert(key.as_str(), WeightEntry::Dense(weight))
            .expect("the names are unique");
    }
    Fixture {
        config: fixture.config.clone(),
        generation: None,
        preprocessor: None,
        store: store.build(),
    }
}

/// The draft of the device rows: the fixture with its weights perturbed by `scale`.
fn draft_handle(scale: f32) -> (Arc<ModelHandle>, poot_test_util::UniqueTempPath) {
    let dir = poot_test_util::unique_temp_path("speculate_draft");
    write_checkpoint(
        &dir,
        &perturbed(&family::fixture(), scale),
        &tokenizer(VOCAB, false),
    );
    (load(&dir), dir)
}

// ---------------------------------------------------------------------------------------------
// A driver over a fake device: the real driver, engine and planner; only the device is fake.
// ---------------------------------------------------------------------------------------------

#[derive(Debug, thiserror::Error)]
#[error("fake device error")]
struct FakeError;

struct FakeDevice;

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
        _len: usize,
        _fill: &mut dyn FnMut(std::ops::Range<usize>, &mut [u8]),
    ) -> Result<(), FakeError> {
        Ok(())
    }
    fn read(&mut self, _src: &(), out: &mut [u8]) -> Result<(), FakeError> {
        out.fill(0);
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

/// The fake's engine, counting the executables a driver loads: a refused policy must load none.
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

fn options(draft: DraftPolicy) -> DriverOptions {
    let compile = CompileOptions::new(CompileLimits::STANDARD)
        .with_matmul_precision(poot_graph_ir::MatmulPrecision::Exact);
    DriverOptions {
        kv_dtype: None,
        prefill: compile.clone(),
        decode: compile,
        capacity: nz(CAPACITY),
        prefill_chunk: nz(8),
        trace: poot_graph_ir::TraceLimits::for_tests_with_tokens(nz(64)),
        prepared: PreparedSetLimits {
            max_entries: nz(64),
            max_retained_bytes: NonZeroU64::new(1 << 32).unwrap(),
        },
        charge: program_retention,
        draft,
        hidden_window: None,
        matmul_precision: Some(poot_graph_ir::MatmulPrecision::Exact),
    }
}

fn lookup() -> DraftPolicy {
    DraftPolicy::PromptLookup {
        ngram: nz(2),
        k: nz(K),
    }
}

fn draft_model(handle: Arc<ModelHandle>) -> DraftPolicy {
    DraftPolicy::DraftModel { handle, k: nz(K) }
}

/// A driver over `target` on the fake device, and the executables it has loaded.
fn fake_driver(target: Arc<ModelHandle>, draft: DraftPolicy) -> (Driver, Rc<Cell<usize>>) {
    let loads = Rc::new(Cell::new(0));
    let executor = Counting {
        inner: Engine::new(FakeDevice),
        loads: loads.clone(),
    };
    let driver = Driver::new(target, Box::new(executor), options(draft)).unwrap();
    (driver, loads)
}

fn contiguous(heads: &[EntrySuffix]) -> ServingShapes<'_> {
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

fn refusal(error: DriverError) -> SpeculationRefusal {
    match error {
        DriverError::Unsupported(Unsupported::Speculation(refusal)) => refusal,
        other => panic!("not a speculation refusal: {other:?}"),
    }
}

// ---------------------------------------------------------------------------------------------
// Host half.
// ---------------------------------------------------------------------------------------------

/// The dense fixture with prompt lookup prepares and publishes its window beside decode. (The
/// recurrent families' refusal and rollback rows are `speculate_recurrent.rs`.)
#[test]
fn the_dense_fixture_prepares_and_publishes_its_window() {
    let (dense, _dir) = target_handle();
    let (driver, _) = fake_driver(dense, lookup());
    let driver = driver
        .prepare(&contiguous(&[EntrySuffix::GREEDY]))
        .unwrap_or_else(|e| panic!("{e}"));
    let caps = driver.caps().unwrap();
    let speculation = caps.speculation.expect("the policy is published");
    assert_eq!((speculation.k.get(), speculation.window.get()), (K, K + 1));
    assert!(
        caps.windows
            .iter()
            .any(|w| w.rows.get() == 1 && w.width.get() == K + 1),
        "one verify entry beside decode: {:?}",
        caps.windows
    );
}

/// The window entry is compiled once beside decode, whatever the policy proposes: `Off` compiles
/// none, and a sampled head adds the logits-head window.
#[test]
fn the_policy_compiles_one_window_entry_per_head_and_off_compiles_none() {
    let (target, _dir) = target_handle();
    let (off, _) = fake_driver(target.clone(), DraftPolicy::Off);
    let off = off.prepare(&contiguous(&[EntrySuffix::GREEDY])).unwrap();
    assert!(off.caps().unwrap().windows.is_empty());
    assert!(off.caps().unwrap().speculation.is_none());
    let without = off.prepared_entries();

    let (greedy, _) = fake_driver(target.clone(), lookup());
    let greedy = greedy.prepare(&contiguous(&[EntrySuffix::GREEDY])).unwrap();
    assert_eq!(greedy.prepared_entries(), without + 1);

    let (sampled, _) = fake_driver(target, lookup());
    let sampled = sampled
        .prepare(&contiguous(&[
            EntrySuffix::GREEDY,
            EntrySuffix::Sample(poot_blocks::sampling::SampleSpec::draw(
                poot_graph_ir::SampleRule::Gumbel,
            )),
        ]))
        .unwrap();
    let sampled_off = {
        let (target, _dir) = target_handle();
        let (off, _) = fake_driver(target, DraftPolicy::Off);
        let off = off
            .prepare(&contiguous(&[
                EntrySuffix::GREEDY,
                EntrySuffix::Sample(poot_blocks::sampling::SampleSpec::draw(
                    poot_graph_ir::SampleRule::Gumbel,
                )),
            ]))
            .unwrap();
        off.prepared_entries()
    };
    assert_eq!(
        sampled.prepared_entries(),
        sampled_off + 2,
        "a greedy window and a logits window"
    );
}

/// A draft the target cannot verify fails `prepare` typed before anything compiles or loads: the
/// executor has loaded only the target's weights and no entry exists.
fn assert_refused_before_any_work(draft: Arc<ModelHandle>) -> DraftMismatch {
    let (target, _dir) = target_handle();
    let (driver, loads) = fake_driver(target, draft_model(draft));
    assert_eq!(loads.get(), 1, "the target's weights");
    let refused = driver
        .prepare(&contiguous(&[EntrySuffix::GREEDY]))
        .expect_err("the draft does not fit");
    let (error, driver) = (refused.error, refused.driver);
    let SpeculationRefusal::DraftMismatch(mismatch) = refusal(error) else {
        panic!("not a draft mismatch")
    };
    assert_eq!(loads.get(), 1, "the draft's weights were never uploaded");
    assert_eq!(driver.prepared_entries(), 0, "nothing compiled");
    assert_eq!(driver.stats().compiles, 0);
    mismatch
}

/// A draft checkpoint of the fixture family with the config and tokenizer edited.
fn edited_draft(
    edit: impl FnOnce(&mut Fixture),
    tokenizer: &Tokenizer,
) -> (Arc<ModelHandle>, poot_test_util::UniqueTempPath) {
    let mut fixture = family::fixture();
    edit(&mut fixture);
    let dir = poot_test_util::unique_temp_path("speculate_edited_draft");
    write_checkpoint(&dir, &fixture, tokenizer);
    (load(&dir), dir)
}

/// SC-005: a draft whose vocabulary exceeds the target's is `DraftMismatch::Vocab` at `prepare`,
/// before any upload (the executor loaded only the target's weights, upload counter unchanged) and
/// before any compile. The draft's embedding and head are widened with zero rows and its tokenizer
/// names the target's tokens with the same ids first, so only the vocabulary check refuses it.
/// Mutation: drop the vocab check in `check_draft`; `prepare` goes on to load and compile the draft
/// and the row is red.
#[test]
fn a_draft_with_a_larger_vocabulary_is_refused_before_any_upload() {
    const WIDER: usize = VOCAB + 8;
    let widen = |fixture: &mut Fixture| {
        fixture.config["vocab_size"] = WIDER.into();
        let mut store = WeightStore::builder();
        for (key, entry) in fixture.store.iter() {
            let WeightEntry::Dense(dense) = entry else {
                panic!("the fixture is dense")
            };
            let mut shape = dense.shape().to_vec();
            let mut bytes = dense.bytes().as_slice().to_vec();
            if key.as_str() == "gpt_neox.embed_in.weight" || key.as_str() == "embed_out.weight" {
                shape[0] = WIDER;
                bytes.resize(WIDER * shape[1] * 2, 0);
            }
            let weight = DenseWeight::try_new(dense.dtype(), shape, bytes.into()).unwrap();
            store
                .insert(key.as_str(), WeightEntry::Dense(weight))
                .unwrap();
        }
        fixture.store = store.build();
    };
    let (draft, _dir) = edited_draft(widen, &tokenizer(WIDER, false));
    assert_eq!(
        assert_refused_before_any_work(draft),
        DraftMismatch::Vocab {
            draft: WIDER,
            target: VOCAB
        }
    );
}

/// A draft whose tokenizer gives a token another id than the target does proposes tokens the target
/// would read as different ones: refused before any upload. Mutation: drop the token check; the
/// draft loads and the row is red.
#[test]
fn a_draft_that_names_tokens_differently_is_refused_before_any_upload() {
    let (draft, _dir) = edited_draft(|_| {}, &tokenizer(VOCAB, true));
    assert_eq!(assert_refused_before_any_work(draft), DraftMismatch::Tokens);
}

/// A draft that holds fewer positions than the driver's capacity cannot mirror the target's
/// sequences. Mutation: drop the positions check; the draft loads and the row is red.
#[test]
fn a_draft_with_fewer_positions_than_the_capacity_is_refused_before_any_upload() {
    let (draft, _dir) = edited_draft(
        |fixture| fixture.config["max_position_embeddings"] = (CAPACITY / 2).into(),
        &tokenizer(VOCAB, false),
    );
    assert_eq!(
        assert_refused_before_any_work(draft),
        DraftMismatch::Positions {
            draft: CAPACITY / 2,
            capacity: CAPACITY
        }
    );
}

/// One decode step of `seq` under the driver's policy, committing nothing.
fn decode_step(
    driver: &mut Driver<Serving>,
    seq: poot_llm::driver::SeqId,
    sampler: &mut Sampler,
) -> RowResult {
    let mut rows = [StepRow {
        seq,
        work: RowWork::Decode { ahead: &[] },
        sampler,
    }];
    driver
        .step(&mut rows)
        .unwrap_or_else(|e| panic!("{e}"))
        .remove(0)
}

/// Open `prompt` on a prepared driver, prefill it and commit its first token.
fn open_prefilled(
    driver: &mut Driver<Serving>,
    prompt: &[u32],
    max_new: usize,
    sampler: &mut Sampler,
) -> poot_llm::driver::SeqId {
    let Admission::Opened { seq, .. } = driver
        .open(SeqRequest::new(prompt, max_new, AdapterRef::Base))
        .unwrap()
    else {
        panic!("a fresh driver admits one sequence")
    };
    loop {
        let mut rows = [StepRow {
            seq,
            work: RowWork::Prefill { upto: prompt.len() },
            sampler: &mut *sampler,
        }];
        let result = driver
            .step(&mut rows)
            .unwrap_or_else(|e| panic!("{e}"))
            .remove(0);
        assert_eq!(
            result.speculation,
            RowSpeculation::NotApplicable,
            "a prefill piece"
        );
        if !result.tokens.is_empty() {
            break;
        }
    }
    driver.commit(seq, 1, sampler).unwrap();
    seq
}

// ---------------------------------------------------------------------------------------------
// The CPU oracle: the family's own traced graphs, evaluated state-free over a whole token prefix.
// ---------------------------------------------------------------------------------------------

/// The logits of every position of `tokens` under the fixture family with `store`'s weights, from one
/// prefill over the prefix at position 0.
fn oracle_rows(store: &WeightStore, tokens: &[u32]) -> Vec<Vec<f32>> {
    let n = tokens.len();
    let fixture = family::fixture();
    let model = registry().build(&fixture.raw(), store).unwrap();
    // The KV dtype the drivers under test resolve: the host replay evaluates the cache the device stores.
    let kv = KvDtype::resolve(None, model.model.config().kv_dtype);
    let shape = StepShape::new(NonZeroUsize::MIN, nz(n), nz(CAPACITY))
        .with_logits(LogitRows::All)
        .with_kv_dtype(kv);
    let graph = model
        .model
        .trace(
            &StepSpec::step(shape),
            poot_graph_ir::TraceLimits::for_tests(),
        )
        .unwrap();
    let state: Vec<HostTensor> = graph
        .state()
        .map(|(input, _)| {
            HostTensor::zeros_of(graph.aval(input).dtype, graph.aval(input).shape.clone())
        })
        .collect();
    let slots = [
        (
            SlotKey::new(Slot::Token, None),
            HostTensor::i32(vec![1, n], tokens.iter().map(|&t| t as i32).collect()),
        ),
        (
            SlotKey::new(Slot::Pos, None),
            HostTensor::i32(vec![1, n], (0..n as i32).collect()),
        ),
    ];
    let (logits, _) = eval_mapped(&graph, store, model.model.weights(), &slots, &state);
    logits
        .as_f32()
        .expect("f32 logits")
        .chunks(VOCAB)
        .map(<[f32]>::to_vec)
        .collect()
}

// ---------------------------------------------------------------------------------------------
// Device half.
// ---------------------------------------------------------------------------------------------

/// A prompt that repeats itself, so prompt lookup finds a continuation from the first round. Its 32
/// greedy tokens all lead their runner-up by more than 0.05.
const REPETITIVE: [u32; 9] = [5, 27, 3, 5, 27, 3, 5, 27, 3];
/// A prompt whose greedy continuation does not repeat itself, for the draft model (same margin).
const VARIED: [u32; 12] = [8, 22, 36, 4, 8, 22, 36, 4, 8, 22, 36, 4];
/// A short prompt for the sampled row.
const PROMPT: [u32; 6] = [3, 17, 8, 29, 5, 21];

fn nothing(_: u32, _: &str) -> GenerationControl {
    GenerationControl::Continue(())
}

/// `new` tokens after `prompt` by `Driver::generate`, ignoring the end-of-sequence token.
fn generate(
    driver: &mut Driver<Serving>,
    prompt: &[u32],
    new: usize,
    sampler: Sampler,
) -> Vec<u32> {
    driver
        .generate(
            GenerateRequest {
                prompt: prompt.to_vec(),
                max_new: new,
                sampler,
                stops: Vec::new(),
                ignore_eos: true,
            },
            &mut nothing,
        )
        .unwrap_or_else(|e| panic!("{e}"))
        .tokens
}

/// `new` tokens after `prompt` through the serving surface (`open`, `step`, `commit`): what each
/// step returned is kept, so a caller can see how many tokens a round committed.
fn serve(
    driver: &mut Driver<Serving>,
    prompt: &[u32],
    new: usize,
    sampler: &mut Sampler,
    heads: &[EntrySuffix],
) -> (Vec<u32>, Vec<usize>) {
    driver
        .extend(&ServingShapes {
            layout: AdmittedKvLayout::Contiguous,
            rows: &[NonZeroUsize::MIN],
            heads,
            warm: Warm::Prompts(&[prompt.len()]),
            windows: &[],
            adapters: &[],
            chain: None,
        })
        .unwrap_or_else(|e| panic!("{e}"));
    let compiled = driver.stats().compiles;
    let Admission::Opened { seq, .. } = driver
        .open(SeqRequest::new(prompt, new, AdapterRef::Base))
        .unwrap()
    else {
        panic!("a fresh driver admits one sequence")
    };
    let step = |driver: &mut Driver<Serving>, work, sampler: &mut Sampler| -> RowResult {
        let mut rows = [StepRow { seq, work, sampler }];
        driver
            .step(&mut rows)
            .unwrap_or_else(|e| panic!("{e}"))
            .remove(0)
    };
    let mut out = Vec::new();
    let mut rounds = Vec::new();
    let mut result = step(driver, RowWork::Prefill { upto: prompt.len() }, sampler);
    while result.tokens.is_empty() {
        result = step(driver, RowWork::Prefill { upto: prompt.len() }, sampler);
    }
    loop {
        let kept = result.tokens.len().min(new - out.len());
        driver.commit(seq, kept, sampler).unwrap();
        out.extend_from_slice(&result.tokens[..kept]);
        rounds.push(kept);
        if out.len() == new {
            break;
        }
        result = step(driver, RowWork::Decode { ahead: &[] }, sampler);
    }
    driver.release(seq, Release::Finished).unwrap();
    assert_eq!(
        driver.stats().compiles,
        compiled,
        "serving the prepared set compiles nothing, whatever the rounds propose"
    );
    (out, rounds)
}

/// A device driver for `policy`.
fn device_driver(
    handle: Arc<ModelHandle>,
    executor: Box<dyn Executor>,
    policy: DraftPolicy,
) -> Driver {
    let driver = Driver::new(Arc::clone(&handle), executor, options(policy)).unwrap();
    assert_runs_the_replayed_program(&driver, &handle);
    driver
}

/// The oracle these rows replay traces the cache dtype the driver resolves (the engine default, `` exact
/// contraction): `driver` must run both, or the replay and the device evaluate different programs (POOT-1648).
fn assert_runs_the_replayed_program(driver: &Driver, handle: &ModelHandle) {
    assert_eq!(
        driver.matmul_precision(),
        poot_graph_ir::MatmulPrecision::Exact,
        "the replay evaluates f32 contractions"
    );
    assert_eq!(
        driver.kv_dtype(),
        KvDtype::resolve(None, handle.config().kv_dtype),
        "the replay traces the cache dtype the driver resolves"
    );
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

/// The greedy tokens after `prompt` on the CPU oracle: what `DraftPolicy::Off` generates. Every
/// token leads its runner-up by a margin no device rounding closes, so the comparison is exact.
fn oracle_greedy(store: &WeightStore, prompt: &[u32], new: usize) -> Vec<u32> {
    let mut tokens = prompt.to_vec();
    for i in 0..new {
        let rows = oracle_rows(store, &tokens);
        let (token, lead) = greedy(rows.last().unwrap());
        assert!(lead > 0.05, "token {i} ({token}) leads by only {lead}");
        tokens.push(token);
    }
    tokens.split_off(prompt.len())
}

/// `DraftPolicy::Off` on a device generates the oracle's greedy tokens, for both prompts of the
/// speculation rows below: the reference they are compared with is what `Off` produces.
fn assert_off_equals_the_oracle(choice: BackendChoice, backend: DeviceBackend) {
    let Some(executor) =
        poot_runtime_common::device_skip::open_or_skip(backend, open_executor(choice))
    else {
        return;
    };
    let (target, _dir) = target_handle();
    let mut off = device_driver(target.clone(), executor, DraftPolicy::Off)
        .serve(AdmittedKvLayout::Contiguous);
    for prompt in [&REPETITIVE[..], &VARIED[..]] {
        let generated = generate(&mut off, prompt, NEW_TOKENS, Sampler::greedy());
        assert_eq!(
            generated,
            oracle_greedy(target.store(), prompt, NEW_TOKENS),
            "Off differs from the oracle on {prompt:?}"
        );
    }
}

#[test]
fn off_generate_equals_the_oracle_wgpu() {
    assert_off_equals_the_oracle(BackendChoice::Wgpu, DeviceBackend::Wgpu);
}

#[test]
fn off_generate_equals_the_oracle_rocm() {
    assert_off_equals_the_oracle(BackendChoice::Rocm, DeviceBackend::Rocm);
}

#[test]
fn off_generate_equals_the_oracle_ptx() {
    assert_off_equals_the_oracle(BackendChoice::Ptx, DeviceBackend::Ptx);
}

/// SC-001: with `policy`, the fixture family's greedy tokens equal `DraftPolicy::Off`'s (the oracle's,
/// per [`assert_off_equals_the_oracle`]), whether the request runs through `generate` or through
/// `open`/`step`/`commit`, and at least one round committed more than one token. Mutations: feed the
/// window one position short (leave the query token out of a speculative row's window) or accept
/// every draft; the tokens diverge from `Off`.
fn assert_greedy_speculation_equals_off(
    choice: BackendChoice,
    backend: DeviceBackend,
    policy: impl FnOnce() -> (DraftPolicy, Option<poot_test_util::UniqueTempPath>),
    prompt: &[u32],
) {
    let Some(executor) =
        poot_runtime_common::device_skip::open_or_skip(backend, open_executor(choice))
    else {
        return;
    };
    let (target, _target_dir) = target_handle();
    let reference = oracle_greedy(target.store(), prompt, NEW_TOKENS);
    let (policy, _dir) = policy();
    let mut driver = device_driver(target, executor, policy).serve(AdmittedKvLayout::Contiguous);
    let spoken = generate(&mut driver, prompt, NEW_TOKENS, Sampler::greedy());
    assert_eq!(
        spoken, reference,
        "generate under the policy differs from Off"
    );
    let (served, rounds) = serve(
        &mut driver,
        prompt,
        NEW_TOKENS,
        &mut Sampler::greedy(),
        &[EntrySuffix::GREEDY],
    );
    assert_eq!(served, reference, "step under the policy differs from Off");
    assert!(
        rounds.iter().any(|&kept| kept > 1),
        "no round committed more than one token: {rounds:?}"
    );
}

fn lookup_policy() -> (DraftPolicy, Option<poot_test_util::UniqueTempPath>) {
    (lookup(), None)
}

fn model_policy() -> (DraftPolicy, Option<poot_test_util::UniqueTempPath>) {
    let (draft, dir) = draft_handle(0.02);
    (draft_model(draft), Some(dir))
}

#[test]
fn greedy_prompt_lookup_equals_off_wgpu() {
    assert_greedy_speculation_equals_off(
        BackendChoice::Wgpu,
        DeviceBackend::Wgpu,
        lookup_policy,
        &REPETITIVE,
    );
}

#[test]
fn greedy_prompt_lookup_equals_off_rocm() {
    assert_greedy_speculation_equals_off(
        BackendChoice::Rocm,
        DeviceBackend::Rocm,
        lookup_policy,
        &REPETITIVE,
    );
}

#[test]
fn greedy_prompt_lookup_equals_off_ptx() {
    assert_greedy_speculation_equals_off(
        BackendChoice::Ptx,
        DeviceBackend::Ptx,
        lookup_policy,
        &REPETITIVE,
    );
}

#[test]
fn greedy_draft_model_equals_off_wgpu() {
    assert_greedy_speculation_equals_off(
        BackendChoice::Wgpu,
        DeviceBackend::Wgpu,
        model_policy,
        &VARIED,
    );
}

#[test]
fn greedy_draft_model_equals_off_rocm() {
    assert_greedy_speculation_equals_off(
        BackendChoice::Rocm,
        DeviceBackend::Rocm,
        model_policy,
        &VARIED,
    );
}

#[test]
fn greedy_draft_model_equals_off_ptx() {
    assert_greedy_speculation_equals_off(
        BackendChoice::Ptx,
        DeviceBackend::Ptx,
        model_policy,
        &VARIED,
    );
}

/// The seed of the sampled row, and the temperature (T = 1: the distribution is the softmax).
const SEED: u64 = 0x751;

/// Who proposes the drafts a sampled replay verifies.
#[derive(Clone, Copy)]
enum Proposer<'a> {
    /// A draft model: its oracle `q` rows, its proposals drawn from the stream forked off the row's
    /// sampler once.
    Model(&'a ModelHandle),
    /// Prompt lookup over `ngram` tokens: its proposals are the earlier continuation and its `q` is
    /// the one-hot row of each.
    Lookup { ngram: usize },
}

/// The tokens a host replay of the sampled rounds produces: the oracle's `p` rows for the target, the
/// `proposer`'s drafts and `q` rows, and `spec_sample_round` over them with the row's own sampler. A
/// round with no drafts is one ordinary pick.
fn sampled_reference(
    target: &ModelHandle,
    proposer: Proposer<'_>,
    prompt: &[u32],
    new: usize,
    temperature: f32,
    seed: u64,
) -> Vec<u32> {
    let target_store = target.store();
    let mut sampler = Sampler::new(temperature, 0, 1.0, seed);
    let mut tokens = prompt.to_vec();
    let first = {
        let rows = oracle_rows(target_store, &tokens);
        sampler.pick(rows.last().unwrap()).unwrap() as u32
    };
    tokens.push(first);
    let reserved = prompt.len() + new;
    let mut draws: Option<Sampler> = None;
    while tokens.len() < reserved {
        let committed = tokens.len();
        let room = (reserved - committed - 1).min(K);
        let mut drafts = Vec::new();
        let mut q = Vec::new();
        match proposer {
            Proposer::Model(draft) if room > 0 => {
                let draws = draws.get_or_insert_with(|| sampler.fork(DRAFT_STREAM_SALT));
                let mut prefix = tokens.clone();
                for _ in 0..room {
                    let rows = oracle_rows(draft.store(), &prefix);
                    let mut row = draws.probs(rows.last().unwrap()).unwrap();
                    row.resize(target.config().vocab, 0.0);
                    let token = draws.sample_from_probs(&row).unwrap();
                    q.push(row);
                    drafts.push(token);
                    prefix.push(token);
                }
            }
            Proposer::Model(_) => {}
            Proposer::Lookup { ngram } => {
                drafts = propose_lookup(&tokens, ngram, room);
                q = drafts
                    .iter()
                    .map(|&d| {
                        let mut row = vec![0.0; target.config().vocab];
                        row[d as usize] = 1.0;
                        row
                    })
                    .collect();
            }
        }
        let mut window = tokens.clone();
        window.extend_from_slice(&drafts);
        let rows = oracle_rows(target_store, &window);
        if drafts.is_empty() {
            let token = sampler.pick(&rows[committed - 1]).unwrap() as u32;
            tokens.push(token);
            continue;
        }
        let p: Vec<Vec<f32>> = rows[committed - 1..]
            .iter()
            .map(|row| sampler.probs(row).unwrap())
            .collect();
        let (accepted, next) = spec_sample_round(&drafts, &q, &p, &mut sampler).unwrap();
        tokens.extend_from_slice(&drafts[..accepted]);
        tokens.push(next);
    }
    tokens.split_off(prompt.len())
}

/// SC-003: the sampled device run (fixture, T = 1, a fixed seed, a perturbed draft model) returns the
/// tokens the host replay returns: the target's `p` and the draft's `q` come from the oracle, the
/// accept and residual draws from the same sampler stream. The draft is chosen far enough from the
/// target that rounds reject, so the residual path is part of the tokens. Mutation: take the argmax
/// for a sampled row's verify (greedy acceptance in `verify_row`); the tokens diverge.
fn assert_sampled_speculation_matches_the_host_replay(
    choice: BackendChoice,
    backend: DeviceBackend,
) {
    let Some(executor) =
        poot_runtime_common::device_skip::open_or_skip(backend, open_executor(choice))
    else {
        return;
    };
    let (target, _target_dir) = target_handle();
    let (draft, _draft_dir) = draft_handle(0.3);
    let reference = sampled_reference(
        &target,
        Proposer::Model(&draft),
        &PROMPT,
        NEW_TOKENS,
        1.0,
        SEED,
    );

    let mut driver =
        device_driver(target, executor, draft_model(draft)).serve(AdmittedKvLayout::Contiguous);
    let mut sampler = Sampler::new(1.0, 0, 1.0, SEED);
    let heads = [EntrySuffix::Sample(
        poot_blocks::sampling::SampleSpec::draw(poot_graph_ir::SampleRule::Gumbel),
    )];
    let (served, rounds) = serve(&mut driver, &PROMPT, NEW_TOKENS, &mut sampler, &heads);
    assert_eq!(
        served, reference,
        "the device's sampled rounds {rounds:?} differ from the host replay"
    );
    assert!(
        rounds.iter().any(|&kept| kept > 1) && rounds.iter().any(|&kept| kept < K + 1),
        "the draft neither agreed nor disagreed: {rounds:?}"
    );
}

#[test]
fn sampled_draft_model_matches_the_host_replay_wgpu() {
    assert_sampled_speculation_matches_the_host_replay(BackendChoice::Wgpu, DeviceBackend::Wgpu);
}

#[test]
fn sampled_draft_model_matches_the_host_replay_rocm() {
    assert_sampled_speculation_matches_the_host_replay(BackendChoice::Rocm, DeviceBackend::Rocm);
}

#[test]
fn sampled_draft_model_matches_the_host_replay_ptx() {
    assert_sampled_speculation_matches_the_host_replay(BackendChoice::Ptx, DeviceBackend::Ptx);
}

/// A decode row under a draft policy either verifies drafts or says why it decoded one token, and the
/// engine counts both: a row with a penalty (its draws are not the plain ones the window reproduces),
/// a sequence with no room for a window and a prompt lookup that finds nothing each report their own
/// reason; a row that verifies reports its drafts and what was accepted; and the driver's counters are
/// exactly the sum of what the rows reported. Mutation: make `speculation_sampler_ok` accept every
/// sampler; the penalty row verifies instead and the first assertion is red.
fn assert_rows_report_why_they_did_not_speculate(choice: BackendChoice, backend: DeviceBackend) {
    let Some(executor) =
        poot_runtime_common::device_skip::open_or_skip(backend, open_executor(choice))
    else {
        return;
    };
    let (target, _dir) = target_handle();
    let driver = device_driver(target, executor, lookup());
    let mut driver = driver
        .prepare(&ServingShapes {
            layout: AdmittedKvLayout::Contiguous,
            rows: &[NonZeroUsize::MIN],
            // The penalty row decodes one token a step through the adjusted head.
            heads: &[
                EntrySuffix::GREEDY,
                EntrySuffix::Sample(
                    poot_blocks::sampling::SampleSpec::draw(poot_graph_ir::SampleRule::Greedy)
                        .adjusted(),
                ),
                EntrySuffix::Logits,
            ],
            warm: Warm::Admitted,
            windows: &[],
            adapters: &[],
            chain: None,
        })
        .unwrap_or_else(|e| panic!("{e}"));
    let mut expected = SpeculationStats::default();
    let mut expected_positions = PositionAcceptance::default();
    let mut round = |driver: &mut Driver<Serving>,
                     prompt: &[u32],
                     max_new: usize,
                     sampler: &mut Sampler,
                     steps: usize| {
        let seq = open_prefilled(driver, prompt, max_new, sampler);
        let mut generated = 1;
        let mut results = Vec::new();
        for _ in 0..steps {
            let result = decode_step(driver, seq, sampler);
            match result.speculation {
                RowSpeculation::NotApplicable => {}
                RowSpeculation::Verified { proposed, accepted } => {
                    expected.rounds += 1;
                    expected.proposed += proposed as u64;
                    expected.accepted += accepted as u64;
                    // A draft at position `i` was proposed when `proposed > i` and kept when `accepted > i`.
                    let width = expected_positions.proposed.len().max(proposed);
                    expected_positions.proposed.resize(width, 0);
                    expected_positions.accepted.resize(width, 0);
                    for i in 0..proposed {
                        expected_positions.proposed[i] += 1;
                        expected_positions.accepted[i] += u64::from(i < accepted);
                    }
                }
                RowSpeculation::NotSpeculated(NotSpeculated::Sampler) => {
                    expected.skipped_sampler += 1;
                }
                RowSpeculation::NotSpeculated(NotSpeculated::NoRoom) => {
                    expected.skipped_no_room += 1;
                }
                RowSpeculation::NotSpeculated(NotSpeculated::NoProposal) => {
                    expected.skipped_no_proposal += 1;
                }
                RowSpeculation::NotSpeculated(NotSpeculated::Inputs) => {
                    expected.skipped_inputs += 1;
                }
            }
            let kept = result.tokens.len().min(max_new - generated);
            driver.commit(seq, kept, sampler).unwrap();
            generated += kept;
            results.push(result);
        }
        driver.release(seq, Release::Finished).unwrap();
        results
    };

    let mut penalised = Sampler::greedy().with_penalties(1.1, 0.0, 0.0);
    let results = round(&mut driver, &REPETITIVE, 16, &mut penalised, 6);
    assert!(
        results.iter().all(|r| r.speculation
            == RowSpeculation::NotSpeculated(NotSpeculated::Sampler)
            && r.tokens.len() == 1),
        "a penalty row decodes one token a step and says why: {results:?}"
    );

    let results = round(&mut driver, &REPETITIVE, 16, &mut Sampler::greedy(), 8);
    let verified: Vec<_> = results
        .iter()
        .filter_map(|r| match r.speculation {
            RowSpeculation::Verified { proposed, accepted } => Some((r, proposed, accepted)),
            _ => None,
        })
        .collect();
    assert!(!verified.is_empty(), "a repetitive prompt verifies drafts");
    for (result, proposed, accepted) in verified {
        assert!(accepted <= proposed);
        assert_eq!(result.tokens.len(), accepted + 1);
    }

    let results = round(
        &mut driver,
        &[10, 11, 12, 13],
        16,
        &mut Sampler::greedy(),
        1,
    );
    assert_eq!(
        results[0].speculation,
        RowSpeculation::NotSpeculated(NotSpeculated::NoProposal)
    );

    // One token reserved: once it is committed the sequence has no position left for a window.
    let results = round(&mut driver, &REPETITIVE, 1, &mut Sampler::greedy(), 1);
    assert_eq!(
        results[0].speculation,
        RowSpeculation::NotSpeculated(NotSpeculated::NoRoom)
    );

    let stats = driver.stats().speculation;
    assert_eq!(stats, expected, "the counters are what the rows reported");
    assert_eq!(
        driver.stats().positions,
        expected_positions,
        "the per-position counters are what the rows reported"
    );
    assert_eq!(stats.skipped_sampler, 6);
    assert!(stats.skipped_no_proposal >= 1 && stats.skipped_no_room >= 1);
    assert!(stats.rounds > 0 && stats.accepted <= stats.proposed);
}

#[test]
fn a_row_that_does_not_speculate_says_why_wgpu() {
    assert_rows_report_why_they_did_not_speculate(BackendChoice::Wgpu, DeviceBackend::Wgpu);
}

#[test]
fn a_row_that_does_not_speculate_says_why_rocm() {
    assert_rows_report_why_they_did_not_speculate(BackendChoice::Rocm, DeviceBackend::Rocm);
}

#[test]
fn a_row_that_does_not_speculate_says_why_ptx() {
    assert_rows_report_why_they_did_not_speculate(BackendChoice::Ptx, DeviceBackend::Ptx);
}

/// POOT-726: `Slot::Pos` declares `[0, capacity)`, so a verify window may never place a draft past the last
/// position. The proposer is clamped by the sequence's reservation (at most the capacity): a sequence that
/// fills its whole capacity under prompt lookup speculates up to the end, decodes its last positions one
/// token at a time (`NoRoom`), returns the tokens `Off` returns and never reaches a bind refusal.
/// Two clauses in `Driver::plan_rows` each keep the window inside the capacity (the room is the
/// reservation's remainder, and a window that would end past the capacity gets none). Mutation: remove
/// both (`room = caps.k`, no `start + window <= capacity`); the last windows place drafts at `capacity`,
/// the step is refused at bind (`slot pos: word 64 at index 2 is outside its declared range [0, 64)`) and
/// this row is red. Either clause alone is covered by the other.
fn assert_a_speculating_sequence_fills_its_capacity(choice: BackendChoice, backend: DeviceBackend) {
    let Some(executor) =
        poot_runtime_common::device_skip::open_or_skip(backend, open_executor(choice))
    else {
        return;
    };
    let (target, _dir) = target_handle();
    let prompt = &REPETITIVE[..];
    let new = CAPACITY - prompt.len();
    // The same device without speculation: `Off` equals the oracle (`off_generate_equals_the_oracle_*`),
    // and unlike the oracle it has no near-tie margin guard to trip on the fixture's late tokens.
    let Some(reference_executor) =
        poot_runtime_common::device_skip::open_or_skip(backend, open_executor(choice))
    else {
        return;
    };
    let mut off = device_driver(target.clone(), reference_executor, DraftPolicy::Off)
        .serve(AdmittedKvLayout::Contiguous);
    let reference = generate(&mut off, prompt, new, Sampler::greedy());
    assert_eq!(reference.len(), new);
    let mut driver = device_driver(target, executor, lookup()).serve(AdmittedKvLayout::Contiguous);
    let (served, rounds) = serve(
        &mut driver,
        prompt,
        new,
        &mut Sampler::greedy(),
        &[EntrySuffix::GREEDY],
    );
    assert_eq!(served, reference, "the filled sequence differs from Off");
    assert!(
        rounds.iter().any(|&kept| kept > 1),
        "the repetitive prompt speculates before the end: {rounds:?}"
    );
    let stats = driver.stats().speculation;
    assert!(
        stats.skipped_no_room >= 1,
        "the last positions hold no window and decode one token: {stats:?}"
    );
}

#[test]
fn a_speculating_sequence_fills_its_capacity_wgpu() {
    assert_a_speculating_sequence_fills_its_capacity(BackendChoice::Wgpu, DeviceBackend::Wgpu);
}

#[test]
fn a_speculating_sequence_fills_its_capacity_rocm() {
    assert_a_speculating_sequence_fills_its_capacity(BackendChoice::Rocm, DeviceBackend::Rocm);
}

#[test]
fn a_speculating_sequence_fills_its_capacity_ptx() {
    assert_a_speculating_sequence_fills_its_capacity(BackendChoice::Ptx, DeviceBackend::Ptx);
}

/// POOT-726: a caller-supplied `ahead` window past the capacity is a typed `InvalidRequest::Capacity` when
/// the step is planned, before any input is bound, so the position slot's `[0, capacity)` declaration is
/// never what refuses it. The sequence is left as it was: a window that fits still decodes afterwards.
/// Mutation: drop the `start + 1 + ahead.len() > capacity` check in `Driver::plan_rows`; the step is no
/// longer the typed capacity refusal (it reaches the prepared set and fails there) and this row is red.
fn assert_a_window_past_the_capacity_is_refused_at_plan_time(
    choice: BackendChoice,
    backend: DeviceBackend,
) {
    use poot_llm::driver::error::InvalidRequest;

    let Some(executor) =
        poot_runtime_common::device_skip::open_or_skip(backend, open_executor(choice))
    else {
        return;
    };
    let (target, _dir) = target_handle();
    let driver = device_driver(target, executor, DraftPolicy::Off);
    let mut driver = driver
        .prepare(&ServingShapes {
            layout: AdmittedKvLayout::Contiguous,
            rows: &[NonZeroUsize::MIN],
            heads: &[EntrySuffix::GREEDY],
            warm: Warm::Admitted,
            windows: &[nz(K + 1)],
            adapters: &[],
            chain: None,
        })
        .unwrap_or_else(|e| panic!("{e}"));
    let mut sampler = Sampler::greedy();
    let prompt = &REPETITIVE[..];
    let seq = open_prefilled(&mut driver, prompt, CAPACITY - prompt.len(), &mut sampler);
    // The next token sits at position `prompt.len()`; a window of `CAPACITY - prompt.len()` drafts after
    // it ends one position past the last.
    let ahead = vec![1u32; CAPACITY - prompt.len()];
    let mut rows = [StepRow {
        seq,
        work: RowWork::Decode { ahead: &ahead },
        sampler: &mut sampler,
    }];
    let error = driver.step(&mut rows).unwrap_err();
    assert!(
        matches!(
            error,
            DriverError::InvalidRequest(InvalidRequest::Capacity { max: CAPACITY, .. })
        ),
        "expected a plan-time capacity refusal, got {error:?}"
    );
    // Nothing was bound or committed: a window that fits (K drafts) still runs.
    let ahead = vec![1u32; K];
    let mut rows = [StepRow {
        seq,
        work: RowWork::Decode { ahead: &ahead },
        sampler: &mut sampler,
    }];
    driver.step(&mut rows).unwrap_or_else(|e| panic!("{e}"));
}

#[test]
fn a_window_past_the_capacity_is_refused_at_plan_time_wgpu() {
    assert_a_window_past_the_capacity_is_refused_at_plan_time(
        BackendChoice::Wgpu,
        DeviceBackend::Wgpu,
    );
}

#[test]
fn a_window_past_the_capacity_is_refused_at_plan_time_rocm() {
    assert_a_window_past_the_capacity_is_refused_at_plan_time(
        BackendChoice::Rocm,
        DeviceBackend::Rocm,
    );
}

#[test]
fn a_window_past_the_capacity_is_refused_at_plan_time_ptx() {
    assert_a_window_past_the_capacity_is_refused_at_plan_time(
        BackendChoice::Ptx,
        DeviceBackend::Ptx,
    );
}

/// The temperature of the lookup row: low enough that the target's distribution is peaked and a
/// proposed token is sometimes the likely one.
const COLD: f32 = 0.25;

/// A sampled row under prompt lookup (the one-hot `q` path: no draft distribution, so acceptance is
/// `u < p(d)`) returns the tokens a host replay returns, and the engine's counters show that drafts
/// were verified and some of them rejected. Mutation: draw the proposal's `q` from `p` instead of the
/// one-hot row (`propose`, prompt lookup's sampled `q`); the tokens diverge from the replay.
fn assert_sampled_prompt_lookup_matches_the_host_replay(
    choice: BackendChoice,
    backend: DeviceBackend,
) {
    let Some(executor) =
        poot_runtime_common::device_skip::open_or_skip(backend, open_executor(choice))
    else {
        return;
    };
    let (target, _target_dir) = target_handle();
    // Sampled tokens rarely repeat a bigram, so the lookup keys on one token: any token the prompt
    // already holds proposes what followed it.
    let prompt: Vec<u32> = PROMPT.iter().cycle().take(18).copied().collect();
    let reference = sampled_reference(
        &target,
        Proposer::Lookup { ngram: 1 },
        &prompt,
        NEW_TOKENS,
        COLD,
        SEED,
    );
    let policy = DraftPolicy::PromptLookup {
        ngram: nz(1),
        k: nz(K),
    };
    let mut driver = device_driver(target, executor, policy).serve(AdmittedKvLayout::Contiguous);
    let mut sampler = Sampler::new(COLD, 0, 1.0, SEED);
    let heads = [EntrySuffix::Sample(
        poot_blocks::sampling::SampleSpec::draw(poot_graph_ir::SampleRule::Gumbel),
    )];
    let (served, rounds) = serve(&mut driver, &prompt, NEW_TOKENS, &mut sampler, &heads);
    assert_eq!(
        served, reference,
        "the device's sampled rounds {rounds:?} differ from the host replay"
    );
    let stats = driver.stats().speculation;
    assert!(
        stats.rounds > 0 && stats.accepted > 0 && stats.accepted < stats.proposed,
        "lookup drafts were neither accepted nor rejected: {stats:?}"
    );
}

#[test]
fn sampled_prompt_lookup_matches_the_host_replay_wgpu() {
    assert_sampled_prompt_lookup_matches_the_host_replay(BackendChoice::Wgpu, DeviceBackend::Wgpu);
}

#[test]
fn sampled_prompt_lookup_matches_the_host_replay_rocm() {
    assert_sampled_prompt_lookup_matches_the_host_replay(BackendChoice::Rocm, DeviceBackend::Rocm);
}

#[test]
fn sampled_prompt_lookup_matches_the_host_replay_ptx() {
    assert_sampled_prompt_lookup_matches_the_host_replay(BackendChoice::Ptx, DeviceBackend::Ptx);
}

// ---------------------------------------------------------------------------------------------
// Several rows on the paged pool: one verify entry for the row count, mixed with prefill pieces.
// ---------------------------------------------------------------------------------------------

/// A row of the paged rows below: its prompt and the sampler its picks go through.
struct PagedRow {
    prompt: Vec<u32>,
    sampler: Sampler,
}

/// What a paged row produced: its tokens, and how many tokens each of its decode rounds committed.
struct PagedOutput {
    tokens: Vec<u32>,
    rounds: Vec<usize>,
}

/// Serve `rows` together on a paged pool of one two-row entry set: every step feeds each unfinished
/// row's next prefill piece or decode round, so a short prompt decodes (and speculates) while a long
/// one is still prefilling. Each row commits what its step returned, up to `new` tokens. The rows
/// must have decoded together in at least one step.
fn serve_paged(
    driver: Driver,
    mut rows: Vec<PagedRow>,
    new: usize,
    heads: &[EntrySuffix],
) -> Vec<PagedOutput> {
    let mut driver = driver
        .prepare(&ServingShapes {
            layout: AdmittedKvLayout::Paged(PoolShape {
                blocks: nz(16),
                max_seqs: nz(rows.len()),
            }),
            rows: &[nz(rows.len())],
            heads,
            warm: Warm::Admitted,
            windows: &[],
            adapters: &[],
            chain: None,
        })
        .unwrap_or_else(|e| panic!("{e}"));
    let compiled = driver.stats().compiles;
    let seqs: Vec<_> = rows
        .iter()
        .map(|row| {
            match driver
                .open(SeqRequest::new(&row.prompt, new, AdapterRef::Base))
                .unwrap()
            {
                Admission::Opened { seq, .. } => seq,
                Admission::NoRoom { .. } => panic!("the pool holds every row"),
            }
        })
        .collect();
    let mut out: Vec<PagedOutput> = rows
        .iter()
        .map(|_| PagedOutput {
            tokens: Vec::new(),
            rounds: Vec::new(),
        })
        .collect();
    let mut prefilled = vec![false; rows.len()];
    while out.iter().any(|o| o.tokens.len() < new) {
        let live: Vec<usize> = (0..rows.len())
            .filter(|&i| out[i].tokens.len() < new)
            .collect();
        let mut step_rows: Vec<StepRow<'_>> = rows
            .iter_mut()
            .enumerate()
            .filter(|(i, _)| live.contains(i))
            .map(|(i, row)| StepRow {
                seq: seqs[i],
                work: if prefilled[i] {
                    RowWork::Decode { ahead: &[] }
                } else {
                    RowWork::Prefill {
                        upto: row.prompt.len(),
                    }
                },
                sampler: &mut row.sampler,
            })
            .collect();
        let results = driver
            .step(&mut step_rows)
            .unwrap_or_else(|e| panic!("{e}"));
        drop(step_rows);
        for (&i, result) in live.iter().zip(results) {
            if result.tokens.is_empty() {
                continue;
            }
            let decoded = std::mem::replace(&mut prefilled[i], true);
            let kept = result.tokens.len().min(new - out[i].tokens.len());
            driver.commit(seqs[i], kept, &mut rows[i].sampler).unwrap();
            out[i].tokens.extend_from_slice(&result.tokens[..kept]);
            if decoded {
                out[i].rounds.push(kept);
            }
        }
    }
    for seq in seqs {
        driver.release(seq, Release::Finished).unwrap();
    }
    assert_eq!(
        driver.stats().compiles,
        compiled,
        "serving the prepared set compiles nothing, whatever the rows propose"
    );
    poot_test_util::lane_evidence::batched_decode(driver.stats().batched_decode_steps);
    out
}

/// A second prompt that repeats itself, for the second row: its 32 greedy tokens lead by more than 0.05.
const REPETITIVE_2: [u32; 12] = [1, 6, 12, 3, 1, 6, 12, 3, 1, 6, 12, 3];

/// Two greedy rows on the paged pool speculate together: each row's 32 tokens equal what `Off`
/// generates for its prompt (the oracle's), and each row had a round that committed more than one
/// token. The rows' prompts differ in length, so one decodes (and speculates) in a step where the
/// other still prefills. Mutation: read every row's picks from the first row's offset in the greedy
/// suffix readback (`run_plans`: drop `i * positions`); the second row decodes the first row's tokens.
fn assert_two_paged_greedy_rows_equal_off(choice: BackendChoice, backend: DeviceBackend) {
    let Some(executor) =
        poot_runtime_common::device_skip::open_or_skip(backend, open_executor(choice))
    else {
        return;
    };
    let (target, _dir) = target_handle();
    let prompts = [REPETITIVE.to_vec(), REPETITIVE_2.to_vec()];
    let references: Vec<_> = prompts
        .iter()
        .map(|prompt| oracle_greedy(target.store(), prompt, NEW_TOKENS))
        .collect();
    let driver = device_driver(target, executor, lookup());
    let rows = prompts
        .iter()
        .map(|prompt| PagedRow {
            prompt: prompt.clone(),
            sampler: Sampler::greedy(),
        })
        .collect();
    let served = serve_paged(driver, rows, NEW_TOKENS, &[EntrySuffix::GREEDY]);
    for (i, (row, reference)) in served.iter().zip(&references).enumerate() {
        assert_eq!(&row.tokens, reference, "row {i} differs from Off");
        assert!(
            row.rounds.iter().any(|&kept| kept > 1),
            "row {i} never committed more than one token in a round: {:?}",
            row.rounds
        );
    }
}

#[test]
fn two_paged_greedy_rows_equal_off_wgpu() {
    assert_two_paged_greedy_rows_equal_off(BackendChoice::Wgpu, DeviceBackend::Wgpu);
}

#[test]
fn two_paged_greedy_rows_equal_off_rocm() {
    assert_two_paged_greedy_rows_equal_off(BackendChoice::Rocm, DeviceBackend::Rocm);
}

#[test]
fn two_paged_greedy_rows_equal_off_ptx() {
    assert_two_paged_greedy_rows_equal_off(BackendChoice::Ptx, DeviceBackend::Ptx);
}

/// Three rows of different prompt lengths on one draft model on the paged pool: a greedy row and two
/// sampled rows of their own seeds. Each sampled row returns the tokens a host replay of its own
/// rounds returns and the greedy row the oracle's greedy tokens, so the host path reads each row's
/// window logits at its own offset, and each row's draft cache and settle are its own. The long
/// prompt prefills over several steps while the others already decode. Mutations: read every
/// sampled row's window logits from the first row's offset (`verify_row`: drop `index * positions`);
/// settle every row at the longest sequence's length (`step`: `committed` from the longest open
/// sequence); the tokens diverge from the replay.
fn assert_paged_mixed_draft_rows_match(choice: BackendChoice, backend: DeviceBackend) {
    let Some(executor) =
        poot_runtime_common::device_skip::open_or_skip(backend, open_executor(choice))
    else {
        return;
    };
    let (target, _target_dir) = target_handle();
    let (draft, _draft_dir) = draft_handle(0.3);
    let greedy_prompt = VARIED.to_vec();
    let short_prompt = PROMPT.to_vec();
    let long_prompt: Vec<u32> = PROMPT.iter().cycle().take(20).copied().collect();
    let greedy_reference = oracle_greedy(target.store(), &greedy_prompt, NEW_TOKENS);
    let replay = |prompt: &[u32], seed| {
        sampled_reference(
            &target,
            Proposer::Model(&draft),
            prompt,
            NEW_TOKENS,
            1.0,
            seed,
        )
    };
    let references = [replay(&short_prompt, SEED), replay(&long_prompt, SEED + 1)];

    let driver = device_driver(target.clone(), executor, draft_model(draft.clone()));
    let rows = vec![
        PagedRow {
            prompt: greedy_prompt,
            sampler: Sampler::greedy(),
        },
        PagedRow {
            prompt: short_prompt,
            sampler: Sampler::new(1.0, 0, 1.0, SEED),
        },
        PagedRow {
            prompt: long_prompt,
            sampler: Sampler::new(1.0, 0, 1.0, SEED + 1),
        },
    ];
    // Rows of different rules in one step pick on the host, from the logits entry.
    let heads = [
        EntrySuffix::GREEDY,
        EntrySuffix::Sample(poot_blocks::sampling::SampleSpec::draw(
            poot_graph_ir::SampleRule::Gumbel,
        )),
        EntrySuffix::Logits,
    ];
    let served = serve_paged(driver, rows, NEW_TOKENS, &heads);
    assert_eq!(
        served[0].tokens, greedy_reference,
        "the greedy row differs from Off"
    );
    for (i, reference) in references.iter().enumerate() {
        let row = &served[i + 1];
        assert_eq!(
            &row.tokens,
            reference,
            "sampled row {} (rounds {:?}) differs from the host replay",
            i + 1,
            row.rounds
        );
        assert!(
            row.rounds.iter().any(|&kept| kept > 1) && row.rounds.iter().any(|&kept| kept < K + 1),
            "the draft neither agreed nor disagreed on row {}: {:?}",
            i + 1,
            row.rounds
        );
    }
}

#[test]
fn paged_mixed_draft_rows_match_wgpu() {
    assert_paged_mixed_draft_rows_match(BackendChoice::Wgpu, DeviceBackend::Wgpu);
}

#[test]
fn paged_mixed_draft_rows_match_rocm() {
    assert_paged_mixed_draft_rows_match(BackendChoice::Rocm, DeviceBackend::Rocm);
}

#[test]
fn paged_mixed_draft_rows_match_ptx() {
    assert_paged_mixed_draft_rows_match(BackendChoice::Ptx, DeviceBackend::Ptx);
}
