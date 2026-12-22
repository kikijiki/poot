use super::*;
use crate::binder;
use crate::device::DeviceTime;
use crate::device::{CopyMechanism, DeviceDispatch, WeightUpload};
use crate::error::{BindError, ChainError};
use poot_graph_ir::{BoundaryId, Slot, SlotKey, TensorType, ValueId};
use poot_runtime_common::BufferRole;
use poot_target::Backend;
use poot_target::BufferStorage;

use crate::{NoSync, StepInputs};
use poot_graph_ir::test_support::const_weights::ConstWeights;
use poot_graph_ir::{Builder, ElementwiseBinOp, Graph, IndexRange, WeightRef};

use poot_graph_plan::{
    CompileOptions, WeightFormats, bind_packed_weights, staged::ExpertPlacement,
};
use poot_quant::WeightFormat;
use poot_quant::weights::{DenseWeight, WeightEntry, WeightKey};
use poot_quant::{PackedPayload, SourceRole, StoredBytes};
use poot_runtime_common::MemoryCounters;
use poot_weights::{AttnRole, WeightId, WeightMap, WeightMapError, WeightRole, WeightView};
use std::ops::Range;

/// Shared log of `(src, dst)` device copies replayed through [`Recorder`].
type CopyLog = Arc<std::sync::Mutex<Vec<(usize, usize)>>>;

/// Records every allocation (role, storage, native elements) and every write by buffer index,
/// and charges each allocation to the runtime memory counters `Engine::stats` reads. `cap`, when
/// set, is the target's single-buffer limit, so `compile`'s legalize sees it.
#[derive(Default)]
struct Recorder {
    allocations: Vec<(BufferRole, BufferStorage, usize)>,
    writes: Vec<(usize, Vec<u8>)>,
    /// The byte offset of each entry of `writes`.
    write_offsets: Vec<usize>,
    memory: MemoryCounters,
    cap: Option<u64>,
    upload: WeightUpload,
    /// When set, every replay and synchronize is appended, so a row can order them against a
    /// host's calls.
    log: Option<Arc<std::sync::Mutex<Vec<&'static str>>>>,
    /// Runs at the start of every write, before its first stored byte is read: the instant a checkpoint
    /// file can change under a runtime read.
    before_write: Option<Box<dyn FnMut()>>,
    /// What every read of a device buffer returns (a device-computed value the test scripts); a read of
    /// another length is zeros.
    read_bytes: Option<Vec<u8>>,
    /// Device copies recorded between `begin()` and `finish()`.
    pending_copies: Vec<(usize, usize)>,
    /// When set, every `(src, dst)` copy replayed through `Device::replay` is appended.
    replayed_copies: Option<CopyLog>,
}

impl Device for Recorder {
    type Buffer = usize;
    type Kernel = ();
    type Recording = Vec<(usize, usize)>;
    type Error = std::convert::Infallible;

    fn memory_topology(&self) -> poot_target::MemoryTopology {
        poot_target::MemoryTopology::unmeasured(poot_target::MemoryDomain::Host)
    }

    fn copy_mechanism(&mut self) -> CopyMechanism<'_, std::convert::Infallible> {
        CopyMechanism::Native
    }

    fn weight_upload(&self) -> WeightUpload {
        self.upload
    }

    fn backend_name(&self) -> &'static str {
        "fake"
    }

    fn target(&self) -> poot_graph_plan::Target {
        let mut caps = poot_test_util::device_caps::wgpu_rdna3_igpu();
        if let Some(cap) = self.cap {
            caps.max_buffer_bytes = cap;
        }
        poot_graph_plan::Target::Gpu {
            backend: Backend::SpirvVulkan,
            caps,
        }
    }
    fn memory(&self) -> Vec<(BufferRole, poot_runtime_common::MemoryCounterSnapshot)> {
        self.memory.snapshot_all()
    }
    fn allocate(
        &mut self,
        role: BufferRole,
        storage: BufferStorage,
        elems: usize,
    ) -> Result<usize, std::convert::Infallible> {
        let bytes = (elems * storage.element().byte_width()) as u64;
        std::mem::forget(self.memory.record_alloc(role, bytes));
        self.allocations.push((role, storage, elems));
        Ok(self.allocations.len() - 1)
    }
    fn view(&self, buffer: &usize, storage: BufferStorage) -> Result<usize, Self::Error> {
        // A view is the allocation's own id, admitted by the one storage rule.
        let (_, slot, elems) = self.allocations[*buffer];
        slot.view_elems(elems, storage)
            .expect("the engine views an arena slot it allocated");
        Ok(*buffer)
    }
    fn buffer_elems(&self, buffer: &usize) -> usize {
        self.allocations[*buffer].2
    }
    fn load_kernel(
        &mut self,
        _key: &str,
        _kernel: poot_codegen::CompiledKernel,
    ) -> Result<(), std::convert::Infallible> {
        Ok(())
    }
    fn begin(&mut self) -> Result<(), std::convert::Infallible> {
        self.pending_copies.clear();
        Ok(())
    }
    fn dispatch(&mut self, _d: DeviceDispatch<'_, Self>) -> Result<(), std::convert::Infallible> {
        Ok(())
    }
    fn copy(
        &mut self,
        src: &usize,
        _src_offset: u64,
        dst: &usize,
    ) -> Result<(), std::convert::Infallible> {
        self.pending_copies.push((*src, *dst));
        Ok(())
    }
    fn finish(&mut self) -> Result<Vec<(usize, usize)>, std::convert::Infallible> {
        Ok(std::mem::take(&mut self.pending_copies))
    }
    fn replay(&mut self, recording: &Vec<(usize, usize)>) -> Result<(), std::convert::Infallible> {
        if let Some(log) = &self.log {
            log.lock().unwrap().push("replay");
        }
        if let Some(copies) = &self.replayed_copies {
            copies.lock().unwrap().extend_from_slice(recording);
        }
        Ok(())
    }
    fn write_with(
        &mut self,
        dst: &usize,
        offset: usize,
        len: usize,
        fill: &mut dyn FnMut(std::ops::Range<usize>, &mut [u8]),
    ) -> Result<(), std::convert::Infallible> {
        if let Some(before_write) = &mut self.before_write {
            before_write();
        }
        let mut bytes = vec![0u8; len];
        fill(offset..offset + len, &mut bytes);
        if let Some(log) = &self.log {
            log.lock().unwrap().push("write");
        }
        self.writes.push((*dst, bytes));
        self.write_offsets.push(offset);
        Ok(())
    }
    fn read(&mut self, _src: &usize, out: &mut [u8]) -> Result<(), std::convert::Infallible> {
        if let Some(bytes) = self
            .read_bytes
            .as_deref()
            .filter(|bytes| bytes.len() == out.len())
        {
            out.copy_from_slice(bytes);
        }
        Ok(())
    }
    fn synchronize(&mut self) -> Result<(), std::convert::Infallible> {
        if let Some(log) = &self.log {
            log.lock().unwrap().push("synchronize");
        }
        Ok(())
    }
    fn device_time(&self) -> DeviceTime {
        DeviceTime::Unknown
    }
    fn abort(&mut self) -> Result<(), std::convert::Infallible> {
        Ok(())
    }
}

const N: usize = 4;
const K: usize = 32;

fn id(role: WeightRole) -> WeightId {
    WeightId::layer(0, role)
}

const Q: WeightRole = WeightRole::Attn(AttnRole::Q);
const KR: WeightRole = WeightRole::Attn(AttnRole::K);
const V: WeightRole = WeightRole::Attn(AttnRole::V);

fn f32_entry(shape: Vec<usize>, seed: u32) -> WeightEntry {
    let n: usize = shape.iter().product();
    let bytes: Vec<u8> = (0..n)
        .flat_map(|i| (seed as f32 * 1000.0 + i as f32).to_le_bytes())
        .collect();
    WeightEntry::Dense(DenseWeight::try_new(DType::F32, shape, StoredBytes::from(bytes)).unwrap())
}

fn store(entries: Vec<(&str, WeightEntry)>) -> Arc<WeightStore> {
    let mut store = WeightStore::builder();
    for (key, entry) in entries {
        store.insert(key, entry).unwrap();
    }
    Arc::new(store.build())
}

fn map(store: &WeightStore, views: Vec<(WeightId, WeightView)>) -> Arc<WeightMap> {
    let mut map = WeightMap::builder(store);
    for (id, view) in views {
        map.map(id, view).unwrap();
    }
    Arc::new(map.build())
}

fn compile(engine: &Engine<Recorder>, g: &Graph) -> StagedProgram {
    poot_graph_plan::test_support::compile_single(
        &g.clone(),
        engine.device().target(),
        &CompileOptions::new(poot_graph_plan::CompileLimits::STANDARD),
    )
    .expect("the fixture compiles")
}

/// `out = a + b`, both F32 `[N, K]` consts named `a` and `b`; returns the graph and `b`'s id.
fn sum_of(a: &str, b_name: &str) -> (Graph, ValueId) {
    let b = Builder::for_tests();
    let x = b.constant(a, TensorType::f32(vec![N, K])).unwrap();
    let y = b.constant(b_name, TensorType::f32(vec![N, K])).unwrap();
    let out = b.binary(ElementwiseBinOp::Add, x, y).unwrap();
    (b.finish(out).unwrap(), y.id())
}

fn weight_allocations(engine: &Engine<Recorder>) -> u64 {
    engine
        .stats()
        .memory
        .iter()
        .find(|(role, _)| *role == BufferRole::Weight)
        .map_or(0, |(_, snapshot)| snapshot.allocations)
}

fn written(engine: &Engine<Recorder>) -> Vec<&[u8]> {
    engine
        .device()
        .writes
        .iter()
        .map(|(_, bytes)| bytes.as_slice())
        .collect()
}

/// Load `g` over `weights` twice, once taking the bytes and once only sizing them, and require the
/// size-only engine to allocate exactly what the byte-taking one does while reading none of the store.
/// Mutation: have the engine read the store in `WeightUpload::SizeOnly`; the read counter goes red.
fn assert_size_only_matches_bytes(weights: &Arc<WeightStore>, mapped: &Arc<WeightMap>, g: &Graph) {
    let load = |upload| {
        let mut engine = Engine::new(Recorder {
            upload,
            ..Recorder::default()
        });
        let program = compile(&engine, g);
        let exe = engine
            .load_weights(Arc::clone(weights), Arc::clone(mapped), None)
            .unwrap();
        engine.add_entry(exe, &program).unwrap();
        engine
    };
    let bytes = load(WeightUpload::Bytes);
    let sized = load(WeightUpload::SizeOnly);
    assert_eq!(
        sized.device().allocations,
        bytes.device().allocations,
        "size-only allocates what the byte-taking upload allocates"
    );
    let held = |engine: &Engine<Recorder>| {
        engine
            .stats()
            .memory
            .iter()
            .map(|(role, s)| (*role, s.live_bytes))
            .collect::<Vec<_>>()
    };
    assert_eq!(held(&sized), held(&bytes));
    assert!(
        bytes.stats().weight_bytes_read > 0,
        "the byte-taking upload reads the store"
    );
    assert_eq!(
        sized.stats().weight_bytes_read,
        0,
        "size-only reads none of the store"
    );
}

fn unbound(result: Result<EntryId, ExecError>) -> (ValueId, String) {
    match result {
        Err(ExecError::Load(error)) => match *error {
            DeviceLoadError::Unbound { value, name } => (value, name),
            other => panic!("expected Unbound, got {other}"),
        },
        Err(other) => panic!("expected Unbound, got {other}"),
        Ok(_) => panic!("the entry loaded"),
    }
}

/// SC-002: a graph const with no store entry and no step value is a typed refusal naming the
/// value and the const, before any step runs.
///
/// Mutation: in `WeightBinder::locate`, answer a name no id spells with the first mapped id; the
/// entry loads and this row goes red.
#[test]
fn a_const_with_no_store_entry_and_no_step_value_is_unbound() {
    let mut engine = Engine::new(Recorder::default());
    let a = id(Q).const_name();
    let (g, missing) = sum_of(&a, "b");
    let program = compile(&engine, &g);
    let weights = store(vec![(a.as_str(), f32_entry(vec![N, K], 1))]);
    let mapped = map(
        &weights,
        vec![(id(Q), WeightView::Stored(a.as_str().into()))],
    );
    let exe = engine.load_weights(weights, mapped, None).unwrap();
    assert_eq!(
        unbound(engine.add_entry(exe, &program)),
        (missing, "b".to_string())
    );
}

fn weight_map_refusal(result: Result<ExecutableId, ExecError>) -> WeightMapError {
    match result {
        Err(ExecError::Load(error)) => match *error {
            DeviceLoadError::WeightMap(error) => error,
            other => panic!("expected WeightMap, got {other}"),
        },
        Err(other) => panic!("expected WeightMap, got {other}"),
        Ok(_) => panic!("the weights loaded"),
    }
}

/// POOT-1292: a map built against one store and loaded with another that lacks a key the map reads is
/// a typed refusal at `load_weights` naming the weight and the key, not a panic in the embed gather.
///
/// Mutation: delete the `check_store` call in `Engine::load_weights`; the weights load and this row
/// goes red.
#[test]
fn load_weights_refuses_a_store_missing_a_key_the_map_reads() {
    let mut engine = Engine::new(Recorder::default());
    let embed = WeightId::model(WeightRole::Embed);
    let built = store(vec![("w.embed", f32_entry(vec![N, K], 2))]);
    let mapped = map(&built, vec![(embed, WeightView::Stored("w.embed".into()))]);
    let forged = store(vec![("w.other", f32_entry(vec![N, K], 2))]);
    assert_eq!(
        weight_map_refusal(engine.load_weights(forged, mapped, None)),
        WeightMapError::Missing {
            id: embed,
            key: "w.embed".into()
        }
    );
}

/// POOT-1292: a store whose entry under a mapped key is smaller than the map's shape is a typed
/// refusal naming both shapes, not a slice panic when the embed rows are read.
///
/// Mutation: in `WeightMap::check_store`, skip the comparison against the recorded handle; the
/// weights load and this row goes red.
#[test]
fn load_weights_refuses_a_store_entry_smaller_than_the_mapped_shape() {
    let mut engine = Engine::new(Recorder::default());
    let embed = WeightId::model(WeightRole::Embed);
    let built = store(vec![("w.embed", f32_entry(vec![N, K], 2))]);
    let mapped = map(&built, vec![(embed, WeightView::Stored("w.embed".into()))]);
    let forged = store(vec![("w.embed", f32_entry(vec![N - 1, K], 2))]);
    let refusal = weight_map_refusal(engine.load_weights(forged, mapped, None));
    let WeightMapError::StoreMismatch { id, mapped, stored } = refusal else {
        panic!("expected StoreMismatch, got {refusal}");
    };
    assert_eq!(id, embed);
    assert_eq!(mapped.shape, vec![N, K]);
    assert_eq!(stored.shape, vec![N - 1, K]);
}

/// A matching pairing still loads: the check does not refuse what the loaders build.
#[test]
fn load_weights_accepts_the_store_the_map_was_built_against() {
    let mut engine = Engine::new(Recorder::default());
    let embed = WeightId::model(WeightRole::Embed);
    let built = store(vec![("w.embed", f32_entry(vec![N, K], 2))]);
    let mapped = map(&built, vec![(embed, WeightView::Stored("w.embed".into()))]);
    engine.load_weights(built, mapped, None).unwrap();
}

/// SC-003: under `Map`, a const whose name equals a store key but which the map does not name is
/// `Unbound`; a map that does name it binds the same graph over the same store, so the store key
/// is there.
///
/// Mutation: in `WeightBinder::locate`, fall back to a store lookup by the const's name when the
/// map has no id for it; the const binds and this row goes red.
#[test]
fn a_map_const_that_is_only_a_store_key_is_unbound() {
    let q = id(Q).const_name();
    let (g, embed) = sum_of(&q, "w.embed");
    let weights = store(vec![
        (q.as_str(), f32_entry(vec![N, K], 1)),
        ("w.embed", f32_entry(vec![N, K], 2)),
    ]);
    let mapped = map(
        &weights,
        vec![(id(Q), WeightView::Stored(q.as_str().into()))],
    );

    let mut engine = Engine::new(Recorder::default());
    let program = compile(&engine, &g);
    let exe = engine
        .load_weights(Arc::clone(&weights), mapped, None)
        .unwrap();
    assert_eq!(
        unbound(engine.add_entry(exe, &program)),
        (embed, "w.embed".to_string())
    );

    let embed_id = WeightId::model(WeightRole::Embed);
    let both = map(
        &weights,
        vec![
            (id(Q), WeightView::Stored(q.as_str().into())),
            (embed_id, WeightView::Stored("w.embed".into())),
        ],
    );
    let named = engine.load_weights(weights, both, None).unwrap();
    engine
        .add_entry(named, &program)
        .expect("once the map names it the store key binds");
}

/// SC-005 (S62-9 at the map level): one stored entry viewed by two ids (a head tied to the
/// embedding) uploads once; two entries upload twice.
///
/// Mutation: key `Loaded::residency` on the const name (`(name.to_string(), storage)`) instead
/// of the stored spans; the tied map uploads twice and this row goes red.
#[test]
fn a_store_entry_viewed_by_two_ids_uploads_once() {
    let embed = WeightId::model(WeightRole::Embed);
    let head = WeightId::model(WeightRole::Head);
    let (g, _) = sum_of(&embed.const_name(), &head.const_name());

    let tied_store = store(vec![("tok", f32_entry(vec![N, K], 1))]);
    let tied = map(
        &tied_store,
        vec![
            (embed, WeightView::Stored("tok".into())),
            (head, WeightView::Stored("tok".into())),
        ],
    );
    let mut engine = Engine::new(Recorder::default());
    let program = compile(&engine, &g);
    let exe = engine.load_weights(tied_store, tied, None).unwrap();
    engine.add_entry(exe, &program).unwrap();
    assert_eq!(weight_allocations(&engine), 1, "a tied head uploads once");

    let untied_store = store(vec![
        ("tok", f32_entry(vec![N, K], 1)),
        ("lm", f32_entry(vec![N, K], 2)),
    ]);
    let untied = map(
        &untied_store,
        vec![
            (embed, WeightView::Stored("tok".into())),
            (head, WeightView::Stored("lm".into())),
        ],
    );
    let mut engine = Engine::new(Recorder::default());
    let exe = engine.load_weights(untied_store, untied, None).unwrap();
    engine.add_entry(exe, &program).unwrap();
    assert_eq!(weight_allocations(&engine), 2, "two entries upload twice");
}

/// `x @ w^T` for each of `ids`' weights, `[N, K]` each, summed; `x` is an activation slot.
fn projections(ids: &[WeightId], formats: &WeightFormats) -> Graph {
    let b = Builder::for_tests();
    let x = b
        .slot(Slot::Activation, TensorType::f32(vec![2, K]))
        .unwrap();
    let mut out = None;
    for id in ids {
        let w = b
            .weight(WeightRef::whole(*id), TensorType::f32(vec![N, K]))
            .unwrap();
        let y = b.matmul(x, b.transpose(w, vec![1, 0]).unwrap()).unwrap();
        out = Some(match out {
            Some(acc) => b.binary(ElementwiseBinOp::Add, acc, y).unwrap(),
            None => y,
        });
    }
    bind_packed_weights(&b.finish(out.unwrap()).unwrap(), formats).unwrap()
}

/// Row views upload exactly the stored rows they name (SC-004's bytes; the device rows are in
/// the backend suites): a fused `[3N, K]` entry viewed as Q/K/V by `RowRange`, for a dense F32
/// store, uploaded as the stored element rows.
#[test]
fn dense_row_views_upload_their_stored_rows() {
    let fused = f32_entry(vec![3 * N, K], 1);
    let WeightEntry::Dense(dense) = &fused else {
        unreachable!()
    };
    let row = |r: usize| dense.bytes().as_slice()[r * K * 4..(r + 1) * K * 4].to_vec();
    let rows = |range: Range<usize>| range.flat_map(row).collect::<Vec<u8>>();
    let weights = store(vec![("qkv", fused.clone())]);
    let row_range = |r: Range<usize>| WeightView::RowRange {
        key: "qkv".into(),
        rows: r,
    };
    let mapped = map(
        &weights,
        vec![
            (id(Q), row_range(0..N)),
            (id(KR), row_range(N..2 * N)),
            (id(V), row_range(2 * N..3 * N)),
        ],
    );
    let g = projections(&[id(Q), id(KR), id(V)], &WeightFormats::default());
    let mut engine = Engine::new(Recorder::default());
    let program = compile(&engine, &g);
    let exe = engine
        .load_weights(Arc::clone(&weights), Arc::clone(&mapped), None)
        .unwrap();
    engine.add_entry(exe, &program).unwrap();
    let writes = written(&engine);
    for (label, want) in [
        ("q", rows(0..N)),
        ("k", rows(N..2 * N)),
        ("v", rows(2 * N..3 * N)),
    ] {
        assert!(
            writes.contains(&want.as_slice()),
            "{label}: no upload holds its stored rows"
        );
    }
    assert_eq!(weight_allocations(&engine), 3);
    assert_size_only_matches_bytes(&weights, &mapped, &g);
}

/// A `RowOrder` view uploads the stored rows it names in the order it names them, one byte run per row
/// (llama.cpp's paired Q/K rows read back in half-split order): rows `[3, 0, 2, 1]` of a dense F32 entry
/// upload as those four rows in that order, not as a range.
/// Mutation: in `WeightBinder::spans`, build the `Part::Ordered` runs from the sorted order; the upload
/// holds rows `[0, 1, 2, 3]` and this row goes red.
#[test]
fn a_row_order_view_uploads_its_rows_in_the_order_it_names() {
    let entry = f32_entry(vec![N, K], 1);
    let WeightEntry::Dense(dense) = &entry else {
        unreachable!()
    };
    let row = |r: usize| dense.bytes().as_slice()[r * K * 4..(r + 1) * K * 4].to_vec();
    let order = [3usize, 0, 2, 1];
    let want: Vec<u8> = order.iter().flat_map(|&r| row(r)).collect();
    let weights = store(vec![("w", entry.clone())]);
    let mapped = map(
        &weights,
        vec![(
            id(Q),
            WeightView::RowOrder {
                key: "w".into(),
                order: order.into(),
            },
        )],
    );
    let g = projections(&[id(Q)], &WeightFormats::default());
    let mut engine = Engine::new(Recorder::default());
    let program = compile(&engine, &g);
    let exe = engine
        .load_weights(Arc::clone(&weights), Arc::clone(&mapped), None)
        .unwrap();
    engine.add_entry(exe, &program).unwrap();
    assert!(
        written(&engine).contains(&want.as_slice()),
        "no upload holds the rows in the named order"
    );
}

/// An I64 index table viewed by `IndexNarrow` uploads its words as I32, narrowed from the
/// stored I64 bytes (negative words included) and range-checked when the map was built.
///
/// Mutation: in `WeightWriter::read_stream`, copy a narrowed span's stored bytes unchanged; the upload
/// holds the eight-byte words, the declared I32 const is read at the wrong size and this row
/// goes red.
#[test]
fn an_i64_index_table_view_uploads_its_words_as_i32() {
    let words = [3i64, -1, 7, i64::from(i32::MAX)];
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let weights = store(vec![(
        "tid2eid",
        WeightEntry::Dense(
            DenseWeight::try_new(DType::I64, vec![2, 2], StoredBytes::from(bytes)).unwrap(),
        ),
    )]);
    let table = WeightId::layer(0, WeightRole::Moe(poot_weights::MoeRole::HashTable));
    let mapped = map(
        &weights,
        vec![(table, WeightView::IndexNarrow("tid2eid".into()))],
    );
    let b = Builder::for_tests();
    let tokens = b
        .slot(Slot::Token, TensorType::new(vec![1], DType::I32))
        .unwrap();
    let rows = b
        .gather(
            b.constant(&table.const_name(), TensorType::new(vec![2, 2], DType::I32))
                .unwrap(),
            0,
            tokens,
        )
        .unwrap();
    // The gathered words are the output as they are: the table's range is not declared, so no
    // `I32 -> F32` cast of it is provable (POOT-726).
    let g = b.finish(rows).unwrap();
    let mut engine = Engine::new(Recorder::default());
    let program = compile(&engine, &g);
    let exe = engine
        .load_weights(Arc::clone(&weights), Arc::clone(&mapped), None)
        .unwrap();
    engine.add_entry(exe, &program).unwrap();
    let narrowed: Vec<u8> = words
        .iter()
        .flat_map(|&w| (w as i32).to_le_bytes())
        .collect();
    assert!(
        written(&engine).iter().any(|bytes| *bytes == narrowed),
        "no upload holds the table as its narrowed I32 words"
    );
    assert_size_only_matches_bytes(&weights, &mapped, &g);
}

/// A hash-routing table declared in `[0, experts)` ([`Builder::constant_ranged`]) is a checked
/// fact: the weight binder reads every stored word (here narrowed from I64, as the checkpoint
/// stores `tid2eid`) and refuses a table with one outside, naming the word and the range, before
/// anything uploads. The same graph over an in-range table loads.
///
/// Mutation: skip the `check_range` call in `weight_buffer`; the out-of-range table uploads and
/// this row goes red (`load` returns Ok where a `WeightRange` refusal is required).
#[test]
fn a_ranged_index_table_with_a_word_outside_its_range_is_refused_at_weight_bind() {
    const EXPERTS: usize = 4;
    let table = WeightId::layer(0, WeightRole::Moe(poot_weights::MoeRole::HashTable));
    let load = |words: [i64; 4]| {
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let weights = store(vec![(
            "tid2eid",
            WeightEntry::Dense(
                DenseWeight::try_new(DType::I64, vec![2, 2], StoredBytes::from(bytes)).unwrap(),
            ),
        )]);
        let mapped = map(
            &weights,
            vec![(table, WeightView::IndexNarrow("tid2eid".into()))],
        );
        let b = Builder::for_tests();
        let tokens = b
            .slot(Slot::Token, TensorType::new(vec![1], DType::I32))
            .unwrap();
        let rows = b
            .gather(
                b.constant_ranged(
                    &table.const_name(),
                    TensorType::new(vec![2, 2], DType::I32),
                    IndexRange::below(EXPERTS).unwrap(),
                )
                .unwrap(),
                0,
                tokens,
            )
            .unwrap();
        let g = b.finish(rows).unwrap();
        let mut engine = Engine::new(Recorder::default());
        let program = compile(&engine, &g);
        let exe = engine.load_weights(weights, mapped, None).unwrap();
        engine.add_entry(exe, &program)
    };

    load([0, 3, 2, 1]).expect("a table inside [0, 4) loads");
    let error = load([0, 3, 4, 1]).expect_err("word 4 is outside [0, 4)");
    match &error {
        ExecError::Load(load) => match &**load {
            DeviceLoadError::WeightRange {
                name,
                index,
                value,
                range,
            } => {
                assert_eq!(name, &table.const_name());
                assert_eq!((*index, *value), (2, 4));
                assert_eq!(*range, IndexRange::below(EXPERTS).unwrap());
            }
            other => panic!("expected a weight range refusal, got {other:?}"),
        },
        other => panic!("expected a load refusal, got {other:?}"),
    }
    assert!(
        error.to_string().contains("[0, 4)"),
        "the refusal names the declared range: {error}"
    );
}

/// A cast of a gathered ranged table compiles (its words are proven inside the exactly
/// representable integers of `f32` from the declaration, through the `Gather` rule), and the
/// same graph over an undeclared table is refused as an unproven cast.
///
/// Mutation: make `Builder::declare_constant` record `None` for a ranged const; the declared
/// graph is refused and this row goes red naming the cast.
#[test]
fn a_cast_of_a_gathered_ranged_table_compiles_and_an_undeclared_one_is_refused() {
    let graph = |range: Option<IndexRange>| {
        let b = Builder::for_tests();
        let tokens = b
            .slot(Slot::Token, TensorType::new(vec![1], DType::I32))
            .unwrap();
        let aval = TensorType::new(vec![2, 2], DType::I32);
        let table = match range {
            Some(range) => b.constant_ranged("hash.table", aval, range).unwrap(),
            None => b.constant("hash.table", aval).unwrap(),
        };
        let out = b
            .cast(b.gather(table, 0, tokens).unwrap(), DType::F32)
            .unwrap();
        b.finish(out).unwrap()
    };
    let engine = Engine::new(Recorder::default());
    let compiled = |g: &Graph| {
        poot_graph_plan::test_support::compile_single(
            g,
            engine.device().target(),
            &CompileOptions::new(poot_graph_plan::CompileLimits::STANDARD),
        )
    };
    compiled(&graph(Some(IndexRange::below(4).unwrap())))
        .expect("a gathered table declared in [0, 4) casts to F32");
    let Err(refused) = compiled(&graph(None)) else {
        panic!("an undeclared table's cast is refused");
    };
    assert!(
        matches!(
            refused,
            poot_graph_plan::staged::StagedCompileError::Compile(
                poot_graph_plan::CompileError::Admission(ref admission)
            ) if matches!(**admission, poot_graph_plan::AdmissionError::CastRange(_))
        ),
        "expected the cast-range refusal, got {refused:?}"
    );
}

/// The packed half of the row-view bytes: a fused Q8_0 `[3N, K]` payload viewed as Q/K/V by
/// `RowRange` uploads whole block rows (`K / 32` blocks of 34 bytes per row), each as the packed
/// source's `u32` words.
///
/// Mutation: in `WeightBinder::span`, compute a packed row range's byte offset from element rows
/// (`rows.start * K`) instead of block rows (`rows.start * row_bytes`); K and V upload the wrong
/// bytes and this row goes red.
#[test]
fn packed_row_views_upload_whole_block_rows() {
    let fused = poot_quant::test_support::packed::random_payload(WeightFormat::Q8_0, [3 * N, K], 7);
    let blocks = fused.bytes(SourceRole::Blocks).to_vec();
    let row_bytes = blocks.len() / (3 * N);
    let words = |bytes: &[u8]| -> Vec<u8> {
        poot_quant::packed_source_words(bytes)
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect()
    };
    let rows = |r: Range<usize>| words(&blocks[r.start * row_bytes..r.end * row_bytes]);
    let packed = |payload: &PackedPayload| WeightEntry::Packed(Arc::new(payload.clone()));
    let weights = store(vec![("qkv", packed(&fused))]);
    let row_range = |r: Range<usize>| WeightView::RowRange {
        key: "qkv".into(),
        rows: r,
    };
    let mapped = map(
        &weights,
        vec![
            (id(Q), row_range(0..N)),
            (id(KR), row_range(N..2 * N)),
            (id(V), row_range(2 * N..3 * N)),
        ],
    );
    let g = projections(
        &[id(Q), id(KR), id(V)],
        &WeightFormats::from_weight_map(&mapped),
    );
    let mut engine = Engine::new(Recorder::default());
    let program = compile(&engine, &g);
    let exe = engine
        .load_weights(Arc::clone(&weights), Arc::clone(&mapped), None)
        .unwrap();
    engine.add_entry(exe, &program).unwrap();
    // Golden, recorded from the per-candidate full-load path at 79bbd35479: Q, K and V
    // are three Q8_0 sources of four 34-byte block rows, 136 bytes = 34 words + 1 pad word each.
    let weight_elems: Vec<usize> = engine
        .device()
        .allocations
        .iter()
        .filter(|a| a.0 == BufferRole::Weight)
        .map(|a| a.2)
        .collect();
    assert_eq!(weight_elems, [35, 35, 35]);
    let writes = written(&engine);
    for (label, want) in [
        ("q", rows(0..N)),
        ("k", rows(N..2 * N)),
        ("v", rows(2 * N..3 * N)),
    ] {
        // The device buffer is zero-filled by allocation, so an upload writes the stored rows and
        // leaves the transport's zero guard word to the allocation: the bytes written followed by
        // zeros are the whole transport layout (`packed_source_words`).
        assert!(
            writes
                .iter()
                .any(|w| want.starts_with(w) && want[w.len()..].iter().all(|&b| b == 0)),
            "{label}: no upload holds its stored block rows"
        );
    }
    assert_size_only_matches_bytes(&weights, &mapped, &g);
}

/// ADR-0103 amendment of 2026-10-27 (POOT-1416): a packed weight whose stored scale is non-finite is
/// refused by the upload that reads its bytes, as the typed `DeviceLoadError::WeightContent` naming the weight
/// and the first bad element, and no entry is published. The control is the same weight with finite
/// scales, which loads: the refusal is the content, not the path.
///
/// Mutation: drop the `writer.finish(name)?` after the write in `WeightResidency::upload`; the weight
/// uploads zeros and `add_entry` returns `Ok`, so this row goes red.
#[test]
fn a_packed_weight_with_a_non_finite_scale_is_refused_by_the_upload_that_reads_it() {
    let load = |nan: bool| {
        let good = poot_quant::test_support::packed::random_payload(WeightFormat::Q8_0, [N, K], 7);
        let mut bytes = good.bytes(SourceRole::Blocks).to_vec();
        // Q8_0 block: an f16 scale `d` then 32 int8 quants; poison the last block's scale.
        let last = bytes.len() - 34;
        bytes[last..last + 2].copy_from_slice(&if nan { 0x7e00u16 } else { 0x3c00 }.to_le_bytes());
        let deferred = PackedPayload::try_new_deferred(
            good.weight(),
            [(SourceRole::Blocks, StoredBytes::from(bytes))],
        )
        .expect("the structure is sound");
        let weights = store(vec![("w", WeightEntry::Packed(Arc::new(deferred)))]);
        let mapped = map(
            &weights,
            vec![(id(Q), WeightView::Stored(WeightKey::from("w")))],
        );
        let g = projections(&[id(Q)], &WeightFormats::from_weight_map(&mapped));
        let mut engine = Engine::new(Recorder::default());
        let program = compile(&engine, &g);
        let exe = engine.load_weights(weights, mapped, None).unwrap();
        let result = engine.add_entry(exe, &program);
        (result, engine.stats().weight_bytes_read)
    };
    let (control, _) = load(false);
    control.expect("finite scales load");
    let (refused, _) = load(true);
    match refused {
        Err(ExecError::Load(error)) => match *error {
            DeviceLoadError::WeightContent { name, source } => {
                assert!(name.starts_with(&id(Q).const_name()), "{name}");
                assert!(
                    matches!(
                        source,
                        poot_quant::PackedWeightError::NonFiniteField { element, .. }
                            if element == (N * K / 32 - 1) * 32
                    ),
                    "{source:?}"
                );
            }
            other => panic!("expected WeightContent, got {other:?}"),
        },
        other => panic!("expected a load refusal, got {:?}", other.map(|_| ())),
    }
}

/// An engine and an embed gather of `w.embed` by the step's tokens, a `[rows, K]` F32 table: the planner
/// hosts the gather whatever the target's buffer limit is, so the table never reaches the device.
fn hosted_embed(rows: usize, tokens: usize) -> (Engine<Recorder>, StagedProgram) {
    let engine = Engine::new(Recorder::default());
    let b = Builder::for_tests();
    let embed = WeightId::model(WeightRole::Embed);
    let table = b
        .weight(WeightRef::whole(embed), TensorType::f32(vec![rows, K]))
        .unwrap();
    let ids = b
        .slot(Slot::Token, TensorType::new(vec![1, tokens], DType::I32))
        .unwrap();
    let out = b.gather(table, 0, ids).unwrap();
    let program = compile(&engine, &b.finish(out).unwrap());
    assert_hosts_the_gather(&program);
    (engine, program)
}

/// [`hosted_embed`] over a `format` table of `[rows, K]`: its carriers are the sources of a packed weight,
/// each hosted as stored rows, and the decode stays in the graph.
fn hosted_packed_embed(
    format: WeightFormat,
    rows: usize,
    tokens: usize,
) -> (Engine<Recorder>, StagedProgram) {
    let engine = Engine::new(Recorder::default());
    let descriptor = poot_quant::PackedWeight::try_new(format, [rows, K]).unwrap();
    let b = Builder::for_tests();
    let embed = WeightId::model(WeightRole::Embed);
    let sources: Vec<poot_graph_ir::Traced> = descriptor
        .sources()
        .into_iter()
        .map(|role| {
            b.weight(
                WeightRef::whole(embed).with_source(role),
                poot_graph_ir::packed_source_type(descriptor, role),
            )
            .unwrap()
        })
        .collect();
    let table = b.packed_dequant(&sources, descriptor).unwrap();
    let ids = b
        .slot(Slot::Token, TensorType::new(vec![1, tokens], DType::I32))
        .unwrap();
    let out = b.gather(table, 0, ids).unwrap();
    let program = compile(&engine, &b.finish(out).unwrap());
    assert_hosts_the_gather(&program);
    (engine, program)
}

fn assert_hosts_the_gather(program: &StagedProgram) {
    let (_, _, stage) = program.stages().next().unwrap();
    assert!(
        stage
            .graph()
            .slots()
            .iter()
            .any(|&(_, slot)| slot == Slot::Owned(poot_graph_plan::HOSTED_ROWS)),
        "the planner hosts the gather"
    );
    assert_eq!(program.hosted().len(), 1);
}

fn step_tokens(engine: &mut Engine<Recorder>, exe: ExecutableId, entry: EntryId, ids: &[i32]) {
    let shape = [1, ids.len()];
    let bytes: Vec<u8> = ids.iter().flat_map(|t| t.to_le_bytes()).collect();
    let mut inputs = StepInputs::new();
    inputs.push(
        SlotKey::new(Slot::Token, None),
        &shape,
        poot_tensor::HostView::new(DType::I32, ids.len(), &bytes).unwrap(),
    );
    engine.step(exe, entry, &inputs, &mut NoSync).unwrap();
}

/// The binder fills a hosted gather from the step's tokens and the map's embed view, with the rows as STORED: a dense table's
/// rows as the checkpoint holds them, a Q8_0 table's raw block rows as `u32` words (SC-006: the host
/// decodes nothing; the device graph does).
///
/// Mutation: in `WeightBinder::gather_rows`, read row 0 for every id; the filled bytes are the first row
/// repeated and this row goes red.
#[test]
fn a_hosted_gather_is_filled_with_the_stored_rows_of_the_ids() {
    let embed = WeightId::model(WeightRole::Embed);
    let ids = [5, 0, 3, 5];
    let packed = poot_quant::test_support::packed::random_payload(WeightFormat::Q8_0, [6, K], 3);
    for (label, table) in [
        ("dense", f32_entry(vec![6, K], 1)),
        ("q8_0", WeightEntry::Packed(Arc::new(packed))),
    ] {
        // The stored bytes of row `token`, as the entry holds them.
        let row = |token: i32| -> Vec<u8> {
            let row = token as usize;
            match &table {
                WeightEntry::Dense(d) => {
                    d.bytes().as_slice()[row * K * 4..(row + 1) * K * 4].to_vec()
                }
                WeightEntry::Packed(p) => {
                    let row_bytes = p.weight().source_shape(SourceRole::Blocks)[1];
                    p.bytes(SourceRole::Blocks)[row * row_bytes..(row + 1) * row_bytes].to_vec()
                }
            }
        };
        let mut want: Vec<u8> = ids.iter().flat_map(|&t| row(t)).collect();
        want.resize(want.len().next_multiple_of(4), 0);
        let weights = store(vec![("e", table.clone())]);
        let mapped = map(
            &weights,
            vec![(embed, WeightView::Stored(WeightKey::from("e")))],
        );
        let (mut engine, program) = if label == "dense" {
            hosted_embed(6, ids.len())
        } else {
            hosted_packed_embed(WeightFormat::Q8_0, 6, ids.len())
        };
        let exe = engine.load_weights(weights, mapped, None).unwrap();
        let entry = engine.add_entry(exe, &program).unwrap();
        step_tokens(&mut engine, exe, entry, &ids);
        assert!(
            written(&engine).contains(&want.as_slice()),
            "{label}: no step write holds the ids' stored rows"
        );
        let stats = engine.stats();
        assert_eq!(stats.hosted_rows, ids.len() as u64, "{label}");
        assert_eq!(stats.hosted_bytes, want.len() as u64, "{label}");
    }
}

/// POOT-1424 / POOT-1770: a hosted table in a mapped checkpoint never uploads as a device `Weight`. Under
/// `HostedResidency::Stream`, `add_entry` evicts the table's page cache (`POSIX_FADV_DONTNEED`) and runtime
/// row gathers read only the touched rows via `pread`. Under `HostedResidency::Resident`, `add_entry`
/// pre-populates the evicted file back into clean file-backed PTEs (`MADV_POPULATE_READ`) and gathers the
/// exact same stored row bytes directly from the mapping with zero `pread` calls.
///
/// Mutations: allocate the table as a `Weight` in the `HOSTED_ROWS` branch of `EntryLoader::load_entry`
/// (`Weight` bytes reach `table_bytes`); skip eviction in `Stream` (the cached-pages assert goes red);
/// skip population or use `read_at` in `Resident` (the populated-pages or `bytes_read == 0` assert goes red).
#[test]
fn a_hosted_table_uploads_nothing_and_leaves_the_page_cache() {
    const ROWS: usize = 16384;
    let table_bytes = ROWS * K * 4;
    let path = poot_test_util::unique_temp_path("hosted_residency.bin");
    let fill: Vec<u8> = (0..ROWS * K)
        .flat_map(|i| (i as f32).to_le_bytes())
        .collect();
    {
        let file = std::fs::File::create(&path).unwrap();
        std::io::Write::write_all(&mut &file, &fill).unwrap();
        file.sync_all().unwrap();
    }
    let mapped = StoredBytes::map(std::fs::File::open(&path).unwrap()).unwrap();
    let dense = DenseWeight::try_new(
        DType::F32,
        vec![ROWS, K],
        mapped.slice(0..table_bytes).unwrap(),
    )
    .unwrap();
    let embed = WeightId::model(WeightRole::Embed);
    let weights = store(vec![("e0", WeightEntry::Dense(dense))]);
    let mapping = map(
        &weights,
        vec![(embed, WeightView::Stored(WeightKey::from("e0")))],
    );
    let (engine, program) = hosted_embed(ROWS, 1);
    let mut stream_engine = engine.with_hosted_residency(crate::HostedResidency::Stream);
    let exe = stream_engine
        .load_weights(Arc::clone(&weights), Arc::clone(&mapping), None)
        .unwrap();
    let (cached, pages) = poot_test_util::cached_pages(&path);
    assert!(
        cached * 10 > pages * 9,
        "control: the written file is cached ({cached} of {pages} pages)"
    );

    let entry = stream_engine.add_entry(exe, &program).unwrap();
    let stats = stream_engine.stats();
    let weight_bytes: u64 = stats
        .memory
        .iter()
        .filter(|(role, _)| *role == BufferRole::Weight)
        .map(|(_, memory)| memory.peak_bytes)
        .sum();
    assert!(
        weight_bytes < table_bytes as u64 / 8,
        "the {table_bytes}-byte hosted table reached the device as {weight_bytes} Weight bytes"
    );
    assert_eq!(stats.hosted_table_bytes, table_bytes as u64);
    let (left, pages) = poot_test_util::cached_pages(&path);
    assert!(
        left * 10 < pages,
        "under Stream the hosted table left the page cache ({left} of {pages} pages remain)"
    );

    step_tokens(&mut stream_engine, exe, entry, &[ROWS as i32 - 1]);
    assert!(
        written(&stream_engine).contains(&&fill[(ROWS - 1) * K * 4..]),
        "the Stream step wrote the table's last row"
    );
    assert!(mapped.bytes_read() > 0, "Stream gathers read through pread");

    // Now map a fresh descriptor of the evicted file and bind under `HostedResidency::Resident`: `add_entry`
    // pre-populates all pages and `step` copies the identical row with zero `pread` syscalls.
    mapped.evict(0..table_bytes);
    let (cold_before, pages) = poot_test_util::cached_pages(&path);
    assert!(
        cold_before * 10 < pages,
        "control: evicted before Resident bind ({cold_before} of {pages} pages)"
    );
    let res_mapped = StoredBytes::map(std::fs::File::open(&path).unwrap()).unwrap();
    let res_dense = DenseWeight::try_new(
        DType::F32,
        vec![ROWS, K],
        res_mapped.slice(0..table_bytes).unwrap(),
    )
    .unwrap();
    let res_weights = store(vec![("e0", WeightEntry::Dense(res_dense))]);
    let res_map = map(
        &res_weights,
        vec![(embed, WeightView::Stored(WeightKey::from("e0")))],
    );
    let mut res_engine =
        Engine::new(Recorder::default()).with_hosted_residency(crate::HostedResidency::Resident);
    let res_exe = res_engine.load_weights(res_weights, res_map, None).unwrap();
    let res_entry = res_engine.add_entry(res_exe, &program).unwrap();
    let (populated, pages) = poot_test_util::cached_pages(&path);
    assert_eq!(
        populated, pages,
        "under Resident the hosted table was pre-populated ({populated} of {pages} pages)"
    );
    step_tokens(&mut res_engine, res_exe, res_entry, &[ROWS as i32 - 1]);
    assert!(
        written(&res_engine).contains(&&fill[(ROWS - 1) * K * 4..]),
        "the Resident step wrote the exact same last row"
    );
    assert_eq!(
        res_mapped.bytes_read(),
        0,
        "Resident bind and step perform zero pread syscalls"
    );
    let _ = std::fs::remove_file(&path);
}

/// POOT-1770: `HostedResidency::Resident` and `HostedResidency::Stream` produce bit-identical device writes
/// across dense and deferred `Q8_0` hosted tables for both step-input (bind-time) and device-computed
/// (sync-time) row gathers, while `Resident` issues zero `pread` calls.
#[test]
fn resident_and_stream_hosted_gathers_are_bit_identical_for_bind_and_sync() {
    let embed = WeightId::model(WeightRole::Embed);
    let ids = [5i32, 1, 7, 0, 3, 6];

    // 1. Deferred Q8_0 bind-time hosted gather over a mapped file.
    let q8_good = poot_quant::test_support::packed::random_payload(WeightFormat::Q8_0, [8, K], 41);
    let q8_raw = q8_good.bytes(SourceRole::Blocks).to_vec();
    let q8_path = poot_test_util::unique_temp_path("hosted_q8_parity.bin");
    std::fs::write(&q8_path, &q8_raw).unwrap();

    let run_q8 = |policy: crate::HostedResidency| -> (Vec<Vec<u8>>, u64) {
        let mapped = StoredBytes::map(std::fs::File::open(&q8_path).unwrap()).unwrap();
        let deferred = PackedPayload::try_new_deferred(
            q8_good.weight(),
            [(SourceRole::Blocks, mapped.clone())],
        )
        .unwrap();
        let weights = store(vec![("e0", WeightEntry::Packed(Arc::new(deferred)))]);
        let mapping = map(
            &weights,
            vec![(embed, WeightView::Stored(WeightKey::from("e0")))],
        );
        let (engine, program) = hosted_packed_embed(WeightFormat::Q8_0, 8, ids.len());
        let mut engine = engine.with_hosted_residency(policy);
        let exe = engine.load_weights(weights, mapping, None).unwrap();
        let entry = engine.add_entry(exe, &program).unwrap();
        let before = engine.device().writes.len();
        step_tokens(&mut engine, exe, entry, &ids);
        let step_writes: Vec<Vec<u8>> = engine.device().writes[before..]
            .iter()
            .map(|(_, bytes)| bytes.clone())
            .collect();
        (step_writes, mapped.bytes_read())
    };

    let (res_writes, res_pread) = run_q8(crate::HostedResidency::Resident);
    let (stream_writes, stream_pread) = run_q8(crate::HostedResidency::Stream);
    assert_eq!(
        res_writes, stream_writes,
        "Q8_0 bind writes must be bit-identical"
    );
    assert_eq!(
        res_pread, 0,
        "Resident Q8_0 gather must issue 0 pread bytes"
    );
    assert!(stream_pread > 0, "Stream Q8_0 gather must read via pread");
    let _ = std::fs::remove_file(&q8_path);

    // 2. Device-indexed (sync-time) hosted gather over a mapped file.
    let sync_ids = [4i32, 0, 5, 2];
    let sync_path = poot_test_util::unique_temp_path("hosted_sync_parity.bin");
    let dense_weights = mapped_store(
        &sync_path,
        &[
            ("w.embed".to_string(), f32_entry(vec![6, K], 11)),
            ("scale".to_string(), f32_entry(vec![K], 22)),
        ],
    );
    let sync_map = map(
        &dense_weights,
        vec![
            (
                WeightId::model(WeightRole::Embed),
                WeightView::Stored(WeightKey::from("w.embed")),
            ),
            (
                WeightId::model(WeightRole::Head),
                WeightView::Stored(WeightKey::from("scale")),
            ),
        ],
    );
    let run_sync = |policy: crate::HostedResidency| -> Vec<Vec<u8>> {
        let (engine, program) = hosted_device_indexed(6, sync_ids.len(), &sync_ids);
        let mut engine = engine.with_hosted_residency(policy);
        let exe = engine
            .load_weights(Arc::clone(&dense_weights), Arc::clone(&sync_map), None)
            .unwrap();
        let entry = engine.add_entry(exe, &program).unwrap();
        let before = engine.device().writes.len();
        let tokens = [3i32, 1, 4, 1];
        let shape = [tokens.len()];
        let bytes: Vec<u8> = tokens.iter().flat_map(|t| t.to_le_bytes()).collect();
        let mut inputs = StepInputs::new();
        inputs.push(
            SlotKey::new(Slot::Token, None),
            &shape,
            poot_tensor::HostView::new(DType::I32, tokens.len(), &bytes).unwrap(),
        );
        engine.step(exe, entry, &inputs, &mut NoSync).unwrap();
        engine.device().writes[before..]
            .iter()
            .map(|(_, b)| b.clone())
            .collect()
    };
    assert_eq!(
        run_sync(crate::HostedResidency::Resident),
        run_sync(crate::HostedResidency::Stream),
        "sync-time hosted gather writes must be bit-identical"
    );
    let _ = std::fs::remove_file(&sync_path);
}

/// POOT-1770 / ADR-0103 safety in `HostedResidency::Resident`:
/// (a) non-finite (`NaN` and `-Inf`) `Q8_0` block scales in a mapped hosted table are refused as
///     `DeviceLoadError::WeightContent` at the step that reads the bad row (writing nothing to the device),
///     while steps reading finite rows succeed with zero `pread`s; and
/// (b) mid-session in-place modification (`modify_in_place` and truncation) of a mapped hosted checkpoint
///     file after step 1 is refused at step 2 with `DeviceLoadError::SourceChanged` via the deduplicated
///     pre-step `fstat` check (writing nothing and never `SIGBUS`ing on truncation).
#[test]
fn resident_mode_enforces_adr_0103_q8_0_scale_finiteness_and_mid_session_source_changed() {
    let embed = WeightId::model(WeightRole::Embed);

    // (a) Bad NaN/Inf Q8_0 scales in a mapped file under Resident mode.
    let good = poot_quant::test_support::packed::random_payload(WeightFormat::Q8_0, [4, K], 29);
    let row_bytes = good.weight().source_shape(SourceRole::Blocks)[1];
    let mut raw = good.bytes(SourceRole::Blocks).to_vec();
    raw[row_bytes..row_bytes + 2].copy_from_slice(&0x7e00u16.to_le_bytes()); // row 1: NaN
    raw[2 * row_bytes..2 * row_bytes + 2].copy_from_slice(&0xfc00u16.to_le_bytes()); // row 2: -Inf
    let q8_path = poot_test_util::unique_temp_path("resident_bad_q8.bin");
    std::fs::write(&q8_path, &raw).unwrap();
    let q8_mapped = StoredBytes::map(std::fs::File::open(&q8_path).unwrap()).unwrap();
    let deferred =
        PackedPayload::try_new_deferred(good.weight(), [(SourceRole::Blocks, q8_mapped.clone())])
            .unwrap();
    let weights = store(vec![("e0", WeightEntry::Packed(Arc::new(deferred)))]);
    let mapping = map(
        &weights,
        vec![(embed, WeightView::Stored(WeightKey::from("e0")))],
    );
    let (engine, program) = hosted_packed_embed(WeightFormat::Q8_0, 4, 2);
    let mut engine = engine.with_hosted_residency(crate::HostedResidency::Resident);
    let exe = engine.load_weights(weights, mapping, None).unwrap();
    let entry = engine.add_entry(exe, &program).unwrap();

    // Finite rows [0, 3] succeed with zero pread calls.
    step_tokens(&mut engine, exe, entry, &[0, 3]);
    assert_eq!(q8_mapped.bytes_read(), 0);

    // Both NaN (row 1) and -Inf (row 2) fail closed with WeightContent and write nothing.
    for bad in [[0i32, 1], [3i32, 2]] {
        let writes_before = engine.device().writes.len();
        let bytes: Vec<u8> = bad.iter().flat_map(|t| t.to_le_bytes()).collect();
        let mut inputs = StepInputs::new();
        inputs.push(
            SlotKey::new(Slot::Token, None),
            &[1, 2],
            poot_tensor::HostView::new(DType::I32, 2, &bytes).unwrap(),
        );
        match engine.step(exe, entry, &inputs, &mut NoSync) {
            Err(ExecError::Load(error)) => {
                assert!(
                    matches!(*error, DeviceLoadError::WeightContent { .. }),
                    "{bad:?}: {error:?}"
                );
            }
            other => panic!(
                "expected WeightContent for {bad:?}, got {:?}",
                other.map(drop)
            ),
        }
        assert_eq!(
            engine.device().writes.len(),
            writes_before,
            "no bytes written on WeightContent refusal for {bad:?}"
        );
    }

    // (b) Mid-session in-place modification after step 1 triggers SourceChanged at step 2 in Resident mode.
    modify_in_place(&q8_path);
    let writes_before = engine.device().writes.len();
    let ok_bytes: Vec<u8> = [0i32, 3].iter().flat_map(|t| t.to_le_bytes()).collect();
    let mut ok_inputs = StepInputs::new();
    ok_inputs.push(
        SlotKey::new(Slot::Token, None),
        &[1, 2],
        poot_tensor::HostView::new(DType::I32, 2, &ok_bytes).unwrap(),
    );
    match engine.step(exe, entry, &ok_inputs, &mut NoSync) {
        Err(ExecError::Load(error)) => {
            assert!(
                matches!(*error, DeviceLoadError::SourceChanged(_)),
                "expected SourceChanged after mid-session modify_in_place, got {error:?}"
            );
        }
        other => panic!("expected SourceChanged, got {:?}", other.map(drop)),
    }
    assert_eq!(
        engine.device().writes.len(),
        writes_before,
        "no bytes written after mid-session SourceChanged"
    );
    let _ = std::fs::remove_file(&q8_path);
}

/// POOT-1416 (ADR-0103 amendment of 2026-10-27): a hosted gather of a deferred packed table checks the
/// rows it reads. A step naming only finite rows fills them; a step naming a row whose stored scale is
/// non-finite is the typed `DeviceLoadError::WeightContent` and writes nothing for that step.
///
/// Mutation: in `WeightBinder::gather_rows`, read the packed row with `payload.bytes(role)` (unchecked);
/// the bad row is gathered and this row goes red.
#[test]
fn a_hosted_gather_refuses_a_row_whose_stored_scale_is_non_finite() {
    let embed = WeightId::model(WeightRole::Embed);
    let good = poot_quant::test_support::packed::random_payload(WeightFormat::Q8_0, [3, K], 3);
    let mut bytes = good.bytes(SourceRole::Blocks).to_vec();
    let row_bytes = good.weight().source_shape(SourceRole::Blocks)[1];
    bytes[row_bytes..row_bytes + 2].copy_from_slice(&0x7e00u16.to_le_bytes()); // row 1's scale
    let deferred = PackedPayload::try_new_deferred(
        good.weight(),
        [(SourceRole::Blocks, StoredBytes::from(bytes))],
    )
    .unwrap();
    let weights = store(vec![("e0", WeightEntry::Packed(Arc::new(deferred)))]);
    let mapped = map(
        &weights,
        vec![(embed, WeightView::Stored(WeightKey::from("e0")))],
    );
    let (mut engine, program) = hosted_packed_embed(WeightFormat::Q8_0, 3, 2);
    let exe = engine.load_weights(weights, mapped, None).unwrap();
    let entry = engine.add_entry(exe, &program).unwrap();
    step_tokens(&mut engine, exe, entry, &[0, 2]);
    let ids = [0i32, 1];
    let bytes: Vec<u8> = ids.iter().flat_map(|t| t.to_le_bytes()).collect();
    let shape = [1, ids.len()];
    let mut inputs = StepInputs::new();
    inputs.push(
        SlotKey::new(Slot::Token, None),
        &shape,
        poot_tensor::HostView::new(DType::I32, ids.len(), &bytes).unwrap(),
    );
    match engine.step(exe, entry, &inputs, &mut NoSync) {
        Err(ExecError::Load(error)) => {
            assert!(
                matches!(*error, DeviceLoadError::WeightContent { .. }),
                "{error:?}"
            );
        }
        other => panic!("expected WeightContent, got {:?}", other.map(|_| ())),
    }
}

/// A `[rows, K]` F32 table gathered by `tokens` ids the DEVICE computes (`token + 1`), then scaled: the
/// planner hosts the table, cuts the program after the ids and syncs the host there.
fn hosted_device_indexed(
    rows: usize,
    tokens: usize,
    read_ids: &[i32],
) -> (Engine<Recorder>, StagedProgram) {
    let engine = Engine::new(Recorder {
        read_bytes: Some(read_ids.iter().flat_map(|id| id.to_le_bytes()).collect()),
        ..Recorder::default()
    });
    let b = Builder::for_tests();
    let embed = WeightId::model(WeightRole::Embed);
    let table = b
        .weight(WeightRef::whole(embed), TensorType::f32(vec![rows, K]))
        .unwrap();
    let token = b
        .slot(Slot::Token, TensorType::new(vec![tokens], DType::I32))
        .unwrap();
    let ids = b
        .binary_scalar(ElementwiseBinOp::Add, token, poot_graph_ir::Scalar::I32(1))
        .unwrap();
    let gathered = b.gather(table, 0, ids).unwrap();
    let scale = b
        .weight(
            WeightRef::whole(WeightId::model(WeightRole::Head)),
            TensorType::f32(vec![K]),
        )
        .unwrap();
    let scale = b.broadcast(scale, vec![tokens, K]).unwrap();
    let out = b.binary(ElementwiseBinOp::Mul, gathered, scale).unwrap();
    let program = compile(&engine, &b.finish(out).unwrap());
    assert_eq!(program.stages().count(), 2, "cut at the sync");
    assert!(matches!(
        program.sync_points()[0].action,
        poot_graph_plan::staged::SyncAction::GatherRows(_)
    ));
    (engine, program)
}

fn device_indexed_store() -> (Arc<WeightStore>, Arc<WeightMap>) {
    let weights = store(vec![
        ("w.embed", f32_entry(vec![6, K], 1)),
        ("scale", f32_entry(vec![K], 2)),
    ]);
    let mapped = map(
        &weights,
        vec![
            (
                WeightId::model(WeightRole::Embed),
                WeightView::Stored(WeightKey::from("w.embed")),
            ),
            (
                WeightId::model(WeightRole::Head),
                WeightView::Stored(WeightKey::from("scale")),
            ),
        ],
    );
    (weights, mapped)
}

/// SC-005 (sync half): a gather whose ids the device computes is filled at the host sync: the engine reads
/// the exported ids back, copies THOSE rows' stored bytes into the slot before the next stage runs, calls no
/// host handler, and counts the sync, the rows and the bytes.
///
/// Mutation: in `write_hosted_rows`, gather `ids` shifted by one row; the written bytes are the wrong rows
/// and the `contains` below goes red.
#[test]
fn a_device_indexed_gather_copies_the_rows_the_exported_ids_name_at_the_sync() {
    let ids = [4, 0, 5];
    let (mut engine, program) = hosted_device_indexed(6, ids.len(), &ids);
    let (weights, mapped) = device_indexed_store();
    let WeightEntry::Dense(table) = weights.get("w.embed").unwrap() else {
        unreachable!("the fixture table is dense")
    };
    let want: Vec<u8> = ids
        .iter()
        .flat_map(|&id| {
            table.bytes().as_slice()[id as usize * K * 4..(id as usize + 1) * K * 4].to_vec()
        })
        .collect();
    let exe = engine.load_weights(weights, mapped, None).unwrap();
    let entry = engine.add_entry(exe, &program).unwrap();
    let tokens = [3i32, 4, 5];
    let bytes: Vec<u8> = tokens.iter().flat_map(|t| t.to_le_bytes()).collect();
    let mut inputs = StepInputs::new();
    inputs.push(
        SlotKey::new(Slot::Token, None),
        &[3],
        poot_tensor::HostView::new(DType::I32, 3, &bytes).unwrap(),
    );
    engine.step(exe, entry, &inputs, &mut NoSync).unwrap();
    assert!(
        written(&engine).contains(&want.as_slice()),
        "no write holds the stored rows of the exported ids"
    );
    let stats = engine.stats();
    assert_eq!(stats.syncs, 1);
    assert_eq!(stats.hosted_rows, ids.len() as u64);
    assert_eq!(stats.hosted_bytes, want.len() as u64);
    assert_eq!(stats.hosted_table_bytes, (6 * K * 4) as u64);
    assert!(
        stats.hosted_sync_ns > 0 && stats.sync_wait_ns > 0,
        "the sync's wait and the rows' copy are timed"
    );
}

/// SC-007 (sync half): an exported id past the table is the typed row-range refusal, before any row is
/// written.
#[test]
fn an_exported_id_outside_the_hosted_table_is_refused_at_the_sync() {
    let ids = [4, 6, 5];
    let (mut engine, program) = hosted_device_indexed(6, ids.len(), &ids);
    let (weights, mapped) = device_indexed_store();
    let exe = engine.load_weights(weights, mapped, None).unwrap();
    let entry = engine.add_entry(exe, &program).unwrap();
    let bytes: Vec<u8> = [3i32, 4, 5].iter().flat_map(|t| t.to_le_bytes()).collect();
    let mut inputs = StepInputs::new();
    inputs.push(
        SlotKey::new(Slot::Token, None),
        &[3],
        poot_tensor::HostView::new(DType::I32, 3, &bytes).unwrap(),
    );
    let writes_before = engine.device().writes.len();
    match engine.step(exe, entry, &inputs, &mut NoSync) {
        Err(ExecError::Bind(error)) => match *error {
            BindError::HostedRowOutOfRange { name, id, rows } => {
                assert_eq!((name.as_str(), id, rows), ("w.embed", 6, 6));
            }
            other => panic!("expected HostedRowOutOfRange, got {other}"),
        },
        other => panic!("expected HostedRowOutOfRange, got {:?}", other.map(drop)),
    }
    let rows_written = engine.device().writes[writes_before..]
        .iter()
        .filter(|(_, bytes)| bytes.len() == 3 * K * 4)
        .count();
    assert_eq!(rows_written, 0, "no row was written for the refused ids");
}

/// SC-008 (executor half): a chain over a host-fed entry is refused before any device work, whichever way
/// the entry is host-fed (a hosted gather at bind time or at a sync).
#[test]
fn a_chain_over_a_hosted_gather_is_refused_before_any_work() {
    let (mut engine, program) = hosted_embed(6, 2);
    let weights = store(vec![("w.embed", f32_entry(vec![6, K], 1))]);
    let mapped = map(
        &weights,
        vec![(
            WeightId::model(WeightRole::Embed),
            WeightView::Stored("w.embed".into()),
        )],
    );
    let exe = engine.load_weights(weights, mapped, None).unwrap();
    let entry = engine.add_entry(exe, &program).unwrap();
    let inputs = StepInputs::new();
    let steps = [ChainStep {
        entry,
        inputs: &inputs,
    }];
    let feed = ChainFeed {
        picked: BoundaryId(ValueId::new(0)),
        slot: SlotKey::new(Slot::Token, None),
    };
    let replays_before = engine.stats().replays;
    match engine.step_chain(exe, &steps, &feed, &mut NoSync) {
        Err(ExecError::Chain(error)) => {
            assert!(
                matches!(*error, ChainError::NeedsHost(e) if e == entry),
                "{error}"
            );
        }
        other => panic!("expected NeedsHost, got {:?}", other.map(drop)),
    }
    assert_eq!(engine.stats().replays, replays_before);
}

/// POOT-1017: a head over the target's buffer cap, read as the tracers read every dense weight
/// (`x @ Transpose(w)`), is split by `compile`'s legalize into `<head>.chunkN` consts; the binder
/// binds chunk `N` as the next rows of the head's own bytes. The parent is never uploaded whole:
/// every weight buffer and every weight upload fits the cap, and the uploads, in chunk order, are
/// the head's row blocks.
///
/// Mutations (each red): shift a chunk's row range by one row in `chunks` (wrong offset); sort
/// `chunks`' members descending (order reversed); in `locate_chunk` keep the parent's whole parts
/// instead of cutting them to the chunk's rows (the 1280-byte parent uploads under a 512-byte cap).
#[test]
fn a_head_over_the_cap_binds_as_row_chunks_of_its_own_bytes() {
    const ROWS: usize = 10;
    const CAP: u64 = 512; // four 128-byte rows per chunk: row blocks 0..4, 4..8, 8..10.
    let head = WeightId::model(WeightRole::Head);
    let weights = store(vec![("head", f32_entry(vec![ROWS, K], 7))]);
    let mapped = map(
        &weights,
        vec![(head, WeightView::Stored(WeightKey::from("head")))],
    );
    let mut engine = Engine::new(Recorder {
        cap: Some(CAP),
        ..Recorder::default()
    });
    let b = Builder::for_tests();
    let x = b
        .slot_named(Slot::Activation, "x", TensorType::f32(vec![1, K]))
        .unwrap();
    let w = b
        .weight(WeightRef::whole(head), TensorType::f32(vec![ROWS, K]))
        .unwrap();
    let out = b.matmul(x, b.transpose(w, vec![1, 0]).unwrap()).unwrap();
    let program = compile(&engine, &b.finish(out).unwrap());
    let exe = engine
        .load_weights(Arc::clone(&weights), mapped, None)
        .unwrap();
    engine.add_entry(exe, &program).unwrap();

    let WeightEntry::Dense(parent) = weights.get("head").unwrap() else {
        unreachable!("the fixture head is dense")
    };
    let parent = parent.bytes().as_slice();
    let row_block = |rows: Range<usize>| parent[rows.start * K * 4..rows.end * K * 4].to_vec();
    let device = engine.device();
    let uploads: Vec<&Vec<u8>> = device
        .writes
        .iter()
        .filter(|(buffer, _)| device.allocations[*buffer].0 == BufferRole::Weight)
        .map(|(_, bytes)| bytes)
        .collect();
    for (role, storage, elems) in &device.allocations {
        if *role == BufferRole::Weight {
            let bytes = (elems * storage.element().byte_width()) as u64;
            assert!(
                bytes <= CAP,
                "a {bytes}-byte weight buffer exceeds the {CAP}-byte cap"
            );
        }
    }
    for upload in &uploads {
        assert!(
            upload.len() as u64 <= CAP,
            "a {}-byte weight upload exceeds the {CAP}-byte cap: the parent went up whole",
            upload.len()
        );
    }
    assert_eq!(
        uploads,
        [row_block(0..4), row_block(4..8), row_block(8..10)]
            .iter()
            .collect::<Vec<_>>(),
        "the weight uploads are the head's row blocks, in chunk order"
    );
}

/// Chunks that do not tile from index 0 are a graph no binder can place: refused by name, never
/// bound to guessed rows.
#[test]
fn a_chunk_set_with_a_missing_index_is_refused() {
    let shape = [4usize, K];
    let head = WeightRef::whole(WeightId::model(WeightRole::Head));
    let refused = binder::chunks([
        (ValueId::new(0), head.with_chunk(0), shape.as_slice()),
        (ValueId::new(1), head.with_chunk(2), shape.as_slice()),
    ])
    .expect_err("chunk 1 is missing");
    assert!(
        matches!(&refused, DeviceLoadError::Unbound { name, .. } if name.contains("chunk 1 of w.head is missing")),
        "got {refused}"
    );
}

/// `entries` (dense) as views of one mapped file at `path`, back to back, under the same keys.
fn mapped_store(path: &std::path::Path, entries: &[(String, WeightEntry)]) -> Arc<WeightStore> {
    let mut file = Vec::new();
    let mut spans = Vec::new();
    for (key, entry) in entries {
        let WeightEntry::Dense(dense) = entry else {
            unreachable!("the fixtures are dense")
        };
        let at = file.len();
        file.extend_from_slice(dense.bytes().as_slice());
        spans.push((key, dense.dtype(), dense.shape().to_vec(), at..file.len()));
    }
    std::fs::write(path, &file).unwrap();
    let mapped = StoredBytes::map(std::fs::File::open(path).unwrap()).unwrap();
    store(
        spans
            .into_iter()
            .map(|(key, dtype, shape, span)| {
                let view = mapped.slice(span).unwrap();
                (
                    key.as_str(),
                    WeightEntry::Dense(DenseWeight::try_new(dtype, shape, view).unwrap()),
                )
            })
            .collect(),
    )
}

/// Modifies the file in place with the same length, so only its timestamps show it; `mtime` is set
/// explicitly (nanosecond identity), so a coarse-timestamp filesystem cannot hide the write.
fn modify_in_place(path: &std::path::Path) {
    let len = std::fs::metadata(path).unwrap().len() as usize;
    std::fs::write(path, vec![0x5au8; len]).unwrap();
    std::fs::OpenOptions::new()
        .write(true)
        .open(path)
        .unwrap()
        .set_modified(std::time::UNIX_EPOCH + std::time::Duration::from_secs(1_000_000_000))
        .unwrap();
}

/// A hosted gather's rows are read at every step, long after the load's identity check: a checkpoint file
/// truncated after `add_entry` is refused by the step as the typed `DeviceLoadError::SourceChanged`, without a
/// page of the truncated file being read, and no embed row is written to the device.
///
/// Mutation: make `WeightBinder::check_table_sources`, the check that opens `gather_rows`, return `Ok`; the
/// row read meets the truncated file and the step fails with `DeviceLoadError::WeightRead` instead (observed on
/// 2026-10-28: `Io(UnexpectedEof)`). (The check that closes `gather_rows` guards a file modified while the
/// rows are read, which no device hook can interleave with; it is not exercised here.)
#[test]
fn a_hosted_embed_refuses_a_file_truncated_after_the_load() {
    let path = poot_test_util::unique_temp_path("embed_modified.bin");
    let weights = mapped_store(&path, &[("w.embed".to_string(), f32_entry(vec![6, K], 1))]);
    let (mut engine, program) = hosted_embed(6, 2);
    let embed = map(
        &weights,
        vec![(
            WeightId::model(WeightRole::Embed),
            WeightView::Stored("w.embed".into()),
        )],
    );
    let exe = engine.load_weights(weights, embed, None).unwrap();
    let entry = engine.add_entry(exe, &program).unwrap();
    let writes_before = engine.device().writes.len();
    std::fs::OpenOptions::new()
        .write(true)
        .open(&path)
        .unwrap()
        .set_len(0)
        .unwrap();
    let bytes: Vec<u8> = [1i32, 2].iter().flat_map(|t| t.to_le_bytes()).collect();
    let mut inputs = StepInputs::new();
    inputs.push(
        SlotKey::new(Slot::Token, None),
        &[1, 2],
        poot_tensor::HostView::new(DType::I32, 2, &bytes).unwrap(),
    );
    let Err(error) = engine.step(exe, entry, &inputs, &mut NoSync) else {
        panic!("a step over a modified file");
    };
    assert!(
        matches!(&error, ExecError::Load(load) if matches!(**load, DeviceLoadError::SourceChanged(_))),
        "{error:?}"
    );
    assert_eq!(
        engine.device().writes.len(),
        writes_before,
        "no embed row was written"
    );
}

/// SC-007: an id past the hosted table's rows is a typed refusal naming the table, raised before any row
/// is written, never a read past the table.
///
/// Mutation: delete the `filter(|&row| row < total)` of `WeightBinder::gather_rows`; the slice of the
/// store panics out of range (or reads another entry's bytes) and this row goes red.
#[test]
fn an_id_outside_the_hosted_table_is_refused_before_any_write() {
    let weights = store(vec![("w.embed", f32_entry(vec![6, K], 1))]);
    let (mut engine, program) = hosted_embed(6, 2);
    let embed = map(
        &weights,
        vec![(
            WeightId::model(WeightRole::Embed),
            WeightView::Stored("w.embed".into()),
        )],
    );
    let exe = engine.load_weights(weights, embed, None).unwrap();
    let entry = engine.add_entry(exe, &program).unwrap();
    let bytes: Vec<u8> = [1i32, 6].iter().flat_map(|t| t.to_le_bytes()).collect();
    let mut inputs = StepInputs::new();
    inputs.push(
        SlotKey::new(Slot::Token, None),
        &[1, 2],
        poot_tensor::HostView::new(DType::I32, 2, &bytes).unwrap(),
    );
    let writes_before = engine.device().writes.len();
    match engine.step(exe, entry, &inputs, &mut NoSync) {
        Err(ExecError::Bind(error)) => match *error {
            BindError::HostedRowOutOfRange { name, id, rows } => {
                assert_eq!((name.as_str(), id, rows), ("w.embed", 6, 6));
            }
            other => panic!("expected HostedRowOutOfRange, got {other}"),
        },
        Err(other) => panic!("expected HostedRowOutOfRange, got {other}"),
        Ok(_) => panic!("an id past the table bound"),
    }
    assert_eq!(
        engine.device().writes.len(),
        writes_before,
        "the in-range id's row was not written either"
    );
}

/// POOT-1289: `reset_state(Row(r))` for a row past the carried state's leading axis is a typed
/// `StateRow` refusal naming the state and its row count, and zeroes nothing (the pool is written only
/// after every buffer passed).
///
/// Mutation: relax the guard in `Engine::reset_state` from `row >= leading` to `row > leading`; row 4
/// of a 4-row pool passes the check and this row goes red (`expected StateRow, got Ok(())`).
#[test]
fn a_state_row_past_the_pool_is_a_state_row_refusal_that_zeroes_nothing() {
    use poot_graph_ir::StateRole;
    const POOL: usize = 4;
    let mut engine = Engine::new(Recorder::default());
    let b = Builder::for_tests();
    let pool = b
        .state_input("pool", TensorType::f32(vec![POOL, K]), StateRole::Recurrent)
        .unwrap();
    let src = b
        .slot_named(Slot::Activation, "src", TensorType::f32(vec![2, K]))
        .unwrap();
    let slots = b.write_map("write", 2, POOL).unwrap();
    let out = b.scatter_update(pool, src, slots).unwrap();
    let graph = b
        .finish(poot_graph_ir::Outputs::new(out).with_state(&[(pool, out)]))
        .unwrap();
    let program = compile(&engine, &graph);
    let weights = store(vec![]);
    let exe = engine
        .load_weights(Arc::clone(&weights), map(&weights, vec![]), None)
        .unwrap();
    engine.add_entry(exe, &program).unwrap();

    let writes_before = engine.device().writes.len();
    match engine.reset_state(exe, StateScope::Row(POOL)) {
        Err(ExecError::Bind(error)) => match *error {
            BindError::StateRow { name, row, rows } => {
                assert_eq!((name.as_str(), row, rows), ("pool", POOL, POOL));
            }
            other => panic!("expected StateRow, got {other}"),
        },
        other => panic!("expected StateRow, got {other:?}"),
    }
    assert_eq!(
        engine.device().writes.len(),
        writes_before,
        "a refused row reset writes nothing"
    );
    engine
        .reset_state(exe, StateScope::Row(POOL - 1))
        .expect("the last row of the pool resets");
    assert!(engine.device().writes.len() > writes_before);
}

/// POOT-1452: `reset_state(Row(r))` zeroes the recurrent pool's row and leaves a private KV cache
/// alone. The cache's readers hide an entry past the committed length by position, so clearing it
/// for a new sequence costs the capacity (the whole `[kv_heads, capacity, head_dim]` row, every
/// layer) where the prompt needs only its own positions.
///
/// Mutation: in `Engine::reset_state` select the rows with `state.role != StateRole::Positional { axis: 0 }`
/// again; the cache row is written too and this row goes red (`left: 2, right: 1`).
#[test]
fn a_row_reset_zeroes_the_recurrent_row_and_leaves_the_kv_cache_alone() {
    use poot_graph_ir::StateRole;
    const POOL: usize = 3;
    const CAPACITY: usize = 64;
    let mut engine = Engine::new(Recorder::default());
    let b = Builder::for_tests();
    let pool = b
        .state_input("pool", TensorType::f32(vec![POOL, K]), StateRole::Recurrent)
        .unwrap();
    let cache = b
        .state_input(
            "cache",
            TensorType::f32(vec![POOL, 2, CAPACITY, 4]),
            StateRole::Positional { axis: 2 },
        )
        .unwrap();
    let src = b
        .slot_named(Slot::Activation, "src", TensorType::f32(vec![2, K]))
        .unwrap();
    let slots = b.write_map("write", 2, POOL).unwrap();
    let pool_out = b.scatter_update(pool, src, slots).unwrap();
    let new = b
        .slot_named(
            Slot::Activation,
            "new",
            TensorType::f32(vec![POOL, 2, 1, 4]),
        )
        .unwrap();
    let at = b
        .slot_named(Slot::Activation, "at", TensorType::new(vec![], DType::I32))
        .unwrap();
    let cache_out = b.dynamic_update_slice_dyn(cache, new, at, 2).unwrap();
    let graph = b
        .finish(
            poot_graph_ir::Outputs::new(pool_out)
                .with_state(&[(pool, pool_out), (cache, cache_out)]),
        )
        .unwrap();
    let program = compile(&engine, &graph);
    let weights = store(vec![]);
    let exe = engine
        .load_weights(Arc::clone(&weights), map(&weights, vec![]), None)
        .unwrap();
    engine.add_entry(exe, &program).unwrap();

    let writes_before = engine.device().writes.len();
    engine.reset_state(exe, StateScope::Row(1)).unwrap();
    let writes = &engine.device().writes[writes_before..];
    assert_eq!(writes.len(), 1, "only the recurrent pool's row is written");
    assert_eq!(writes[0].1.len(), K * 4, "one pool row of f32");
}

/// POOT-1289, POOT-1292: `load_weights` takes the store and the map separately, so a map built over one
/// store can meet another whose packed entry under the same key is a different width. That pairing is
/// refused at `load_weights` with both handles, so no embed row is decoded into a buffer of the map's
/// width from a payload of another. The control binds the matching store.
///
/// Mutation: in `WeightMap::check_store`, skip the comparison against the recorded handle; the
/// mismatched pairing loads and the later bind panics on the decode (`a mapped row of a checked payload
/// decodes`).
#[test]
fn a_packed_embed_of_another_width_than_the_map_is_refused_at_load_weights() {
    let embed = WeightId::model(WeightRole::Embed);
    let packed = |k: usize| {
        WeightEntry::Packed(Arc::new(poot_quant::test_support::packed::random_payload(
            WeightFormat::Q8_0,
            [6, k],
            5,
        )))
    };
    let mapped_over = store(vec![("e", packed(K))]);
    let map = map(
        &mapped_over,
        vec![(embed, WeightView::Stored(WeightKey::from("e")))],
    );
    let step_over = |weights: Arc<WeightStore>| {
        let (mut engine, program) = hosted_packed_embed(WeightFormat::Q8_0, 6, 1);
        let exe = engine.load_weights(weights, Arc::clone(&map), None)?;
        let entry = engine.add_entry(exe, &program)?;
        let bytes = 3i32.to_le_bytes();
        let mut inputs = StepInputs::new();
        inputs.push(
            SlotKey::new(Slot::Token, None),
            &[1, 1],
            poot_tensor::HostView::new(DType::I32, 1, &bytes).unwrap(),
        );
        engine.step(exe, entry, &inputs, &mut NoSync).map(drop)
    };
    step_over(mapped_over.clone()).expect("control: the store the map was built over binds");
    match step_over(store(vec![("e", packed(2 * K))])) {
        Err(ExecError::Load(error)) => match *error {
            DeviceLoadError::WeightMap(WeightMapError::StoreMismatch { id, mapped, stored }) => {
                assert_eq!(id, embed);
                assert_eq!(mapped.shape, vec![6, K]);
                assert_eq!(stored.shape, vec![6, 2 * K]);
            }
            other => panic!("expected StoreMismatch, got {other}"),
        },
        other => panic!("expected StoreMismatch, got {other:?}"),
    }
}

/// A step-input buffer larger than the device's single-buffer limit is refused with a typed
/// [`DeviceLoadError::BufferExceedsDeviceLimit`] naming the backend and its limit, before the device is asked
/// to allocate it; the same input exactly at the limit loads (POOT-1317). The planner's constant check
/// sees only constants and state, so this is the engine's own cap on the real allocation (activations,
/// arena slots, a packed source's word count).
///
/// Mutation: drop the `max_buffer_bytes` comparison in `allocate_native`; the oversize input is
/// handed to the device and the first assertion goes red.
#[test]
fn an_allocation_over_the_device_buffer_limit_is_a_typed_refusal() {
    let load = |rows: usize, cap: u64| {
        let mut engine = Engine::new(Recorder {
            cap: Some(cap),
            ..Recorder::default()
        });
        let b = Builder::for_tests();
        let src = b
            .slot_named(Slot::Activation, "src", TensorType::f32(vec![rows, K]))
            .unwrap();
        let out = b.binary(ElementwiseBinOp::Add, src, src).unwrap();
        let program = compile(&engine, &b.finish(out).unwrap());
        let weights = store(vec![]);
        let exe = engine
            .load_weights(Arc::clone(&weights), map(&weights, vec![]), None)
            .unwrap();
        engine.add_entry(exe, &program).map(|_| ())
    };
    let bytes = (4 * K * 4) as u64;
    let ExecError::Load(refusal) = load(4, bytes - 4).unwrap_err() else {
        panic!("expected a load refusal");
    };
    assert!(
        matches!(
            *refusal,
            DeviceLoadError::BufferExceedsDeviceLimit { backend: "fake", bytes: got, limit, .. }
                if got == bytes && limit == bytes - 4
        ),
        "got {refusal}"
    );
    load(4, bytes).expect("an input exactly at the limit loads");
}

/// POOT-1148: a forward write map is the one input whose words the scatter kernel stores through, so it
/// binds only as a checked `ForwardSlotMap`. A raw I32 view of the slot is refused by name; a typed map
/// checked against a larger pool than the graph declares meets the slot's declared range at the bind; a
/// typed map to a slot that is not a write map is refused; a map of distinct in-pool slots steps.
///
/// Mutation: drop the `UncheckedWriteMap` arm in `bind`: the raw view binds and the first row goes red.
#[test]
fn a_write_map_binds_only_as_a_checked_forward_slot_map() {
    use poot_graph_ir::{ForwardSlotMap, StateRole};
    let mut engine = Engine::new(Recorder::default());
    let b = Builder::for_tests();
    let pool = b
        .state_input("pool", TensorType::f32(vec![4, K]), StateRole::Recurrent)
        .unwrap();
    let src = b
        .slot_named(Slot::Activation, "src", TensorType::f32(vec![2, K]))
        .unwrap();
    let slots = b.write_map("write", 2, 4).unwrap();
    let out = b.scatter_update(pool, src, slots).unwrap();
    let graph = b
        .finish(poot_graph_ir::Outputs::new(out).with_state(&[(pool, out)]))
        .unwrap();
    let program = compile(&engine, &graph);
    let weights = store(vec![]);
    let exe = engine
        .load_weights(Arc::clone(&weights), map(&weights, vec![]), None)
        .unwrap();
    let entry = engine.add_entry(exe, &program).unwrap();

    let rows = [0u8; 2 * K * 4];
    let src_key = SlotKey::new(Slot::Activation, Some("src"));
    let write_key = SlotKey::new(Slot::WriteMap, Some("write"));
    let words: Vec<u8> = [3i32, -1].iter().flat_map(|w| w.to_le_bytes()).collect();
    let src_shape = [2, K];
    let src_view = poot_tensor::HostView::new(DType::F32, 2 * K, &rows).unwrap();
    let mut refusal = |inputs: &StepInputs<'_>| match engine.step(exe, entry, inputs, &mut NoSync) {
        Err(ExecError::Bind(error)) => Some(*error),
        Err(other) => panic!("expected a bind refusal, got {other}"),
        Ok(_) => None,
    };

    let mut raw = StepInputs::new();
    raw.push(src_key.clone(), &src_shape, src_view);
    raw.push(
        write_key.clone(),
        &[2],
        poot_tensor::HostView::new(DType::I32, 2, &words).unwrap(),
    );
    assert!(
        matches!(refusal(&raw), Some(BindError::UncheckedWriteMap { key }) if key == write_key),
        "a raw view of a write map must be refused"
    );

    let wide = ForwardSlotMap::new(vec![5, -1], 8).unwrap();
    let mut over_declared = StepInputs::new();
    over_declared.push(src_key.clone(), &src_shape, src_view);
    over_declared.push_write_map(write_key.clone(), &wide);
    assert!(
        matches!(
            refusal(&over_declared),
            Some(BindError::Range {
                index: 0,
                value: 5,
                ..
            })
        ),
        "a map checked against a larger pool meets the slot's declared range"
    );

    let ok = ForwardSlotMap::new(vec![3, -1], 4).unwrap();
    let mut misplaced = StepInputs::new();
    misplaced.push(src_key.clone(), &src_shape, src_view);
    misplaced.push_write_map(write_key.clone(), &ok);
    misplaced.push_write_map(SlotKey::new(Slot::Activation, Some("src")), &ok);
    assert!(
        matches!(refusal(&misplaced), Some(BindError::Duplicate { .. })),
        "a second bind of the src slot is a duplicate"
    );
    let mut wrong_kind = StepInputs::new();
    wrong_kind.push_write_map(write_key.clone(), &ok);
    wrong_kind.push_write_map(src_key.clone(), &ok);
    assert!(
        matches!(refusal(&wrong_kind), Some(BindError::NotAWriteMap { key }) if key == src_key),
        "a checked map binds only a write-map slot"
    );

    let mut good = StepInputs::new();
    good.push(src_key, &src_shape, src_view);
    good.push_write_map(write_key, &ok);
    assert!(refusal(&good).is_none(), "distinct in-pool slots step");
}

/// POOT-1268: the host seeds one row of a carried state it then leaves to the device. The row lands at
/// its own byte offset of the state's buffer; a name the executable does not hold, a row past the
/// leading axis and a row of another dtype or length are typed refusals that write nothing; every step
/// is one host wait and a step output read is counted by its bytes.
///
/// Mutation: write the row at offset 0 in `write_state_range`; the offset assertion goes red.
#[test]
fn the_host_seeds_one_row_of_a_carried_state() {
    use poot_graph_ir::StateRole;
    const POOL: usize = 3;
    const WIDTH: usize = 4;
    let mut engine = Engine::new(Recorder::default());
    let b = Builder::for_tests();
    let history = b
        .state_input(
            "sampler.history",
            TensorType::f32(vec![POOL, 2, WIDTH]),
            StateRole::Sampler,
        )
        .unwrap();
    let out = b
        .binary_scalar(
            poot_graph_ir::ElementwiseBinOp::Add,
            history,
            poot_graph_ir::Scalar::F32(1.0),
        )
        .unwrap();
    let graph = b
        .finish(poot_graph_ir::Outputs::new(out).with_state(&[(history, out)]))
        .unwrap();
    let program = compile(&engine, &graph);
    let weights = store(vec![]);
    let exe = engine
        .load_weights(Arc::clone(&weights), map(&weights, vec![]), None)
        .unwrap();
    let entry = engine.add_entry(exe, &program).unwrap();

    let row: Vec<u8> = (0..2 * WIDTH)
        .flat_map(|i| (i as f32).to_le_bytes())
        .collect();
    let view = poot_tensor::HostView::new(DType::F32, 2 * WIDTH, &row).unwrap();
    let before = engine.device().writes.len();
    engine
        .write_state_range(exe, "sampler.history", 2, 0, view)
        .unwrap();
    let device = engine.device();
    assert_eq!(device.writes.len(), before + 1, "one write");
    assert_eq!(device.writes[before].1, row, "the row's own bytes");
    assert_eq!(
        device.write_offsets[before],
        2 * 2 * WIDTH * 4,
        "pool row 2 starts after two rows of two channels of {WIDTH} floats"
    );

    let refused = |engine: &mut Engine<Recorder>, name: &str, at: usize, from: usize, view| {
        let before = engine.device().writes.len();
        let error = engine
            .write_state_range(exe, name, at, from, view)
            .expect_err("a refused write");
        assert_eq!(
            engine.device().writes.len(),
            before,
            "a refusal writes nothing"
        );
        match error {
            ExecError::Bind(error) => *error,
            other => panic!("expected a bind refusal, got {other}"),
        }
    };
    assert!(matches!(
        refused(&mut engine, "sampler.nothing", 0, 0, view),
        BindError::UnknownState { .. }
    ));
    assert!(matches!(
        refused(&mut engine, "sampler.history", POOL, 0, view),
        BindError::StateRow { rows: POOL, .. }
    ));
    // A range that starts inside the row but runs past its end is refused; the same values from the start fit.
    let short = poot_tensor::HostView::new(DType::F32, WIDTH, &row[..WIDTH * 4]).unwrap();
    assert!(matches!(
        refused(&mut engine, "sampler.history", 0, WIDTH + 1, short),
        BindError::StateRowValues { from, .. } if from == WIDTH + 1
    ));
    let words = poot_tensor::HostView::new(DType::I32, 2 * WIDTH, &row).unwrap();
    assert!(matches!(
        refused(&mut engine, "sampler.history", 0, 0, words),
        BindError::StateRowValues { .. }
    ));

    let waits = engine.stats().waits;
    engine
        .step(exe, entry, &StepInputs::new(), &mut NoSync)
        .unwrap();
    engine
        .step(exe, entry, &StepInputs::new(), &mut NoSync)
        .unwrap();
    assert_eq!(engine.stats().waits, waits + 2, "a step waits once");
}

/// POOT-1240: the host updates a block table by the entries that changed, not by the row. The range lands
/// at its own byte offset inside the row (`row * row_bytes + from * 4`) and costs only its own bytes; a
/// range past the row's end and a word outside the range the state declares (a block the pool does not
/// hold, which the attention kernel would read unchecked) are typed refusals that write nothing.
///
/// Mutation: skip the declared-range check in `write_state_range`; the out-of-range write lands and the
/// refusal assertion goes red. Or write at `row * row_bytes` alone: the offset assertion goes red.
#[test]
fn the_host_writes_a_range_of_a_block_table_row_inside_its_declared_range() {
    use poot_graph_ir::{IndexRange, StateRole};
    const SEQS: usize = 3;
    const BLOCKS: usize = 8;
    const POOL_BLOCKS: usize = 5;
    let mut engine = Engine::new(Recorder::default());
    let b = Builder::for_tests();
    let table = b
        .block_table_state(
            "kv.table",
            TensorType::new(vec![SEQS, BLOCKS], DType::I32),
            IndexRange::below(POOL_BLOCKS).unwrap(),
        )
        .unwrap();
    let slot = b
        .slot_named(Slot::Activation, "x", TensorType::f32(vec![1]))
        .unwrap();
    let graph = b
        .finish(poot_graph_ir::Outputs::new(slot).with_state(&[(table, table)]))
        .unwrap();
    assert_eq!(graph.state_role(table.id()), Some(StateRole::BlockTable));
    let program = compile(&engine, &graph);
    let weights = store(vec![]);
    let exe = engine
        .load_weights(Arc::clone(&weights), map(&weights, vec![]), None)
        .unwrap();
    engine.add_entry(exe, &program).unwrap();

    let words =
        |values: &[i32]| -> Vec<u8> { values.iter().flat_map(|v| v.to_le_bytes()).collect() };
    let good = words(&[4, 0, 2]);
    let view = poot_tensor::HostView::new(DType::I32, 3, &good).unwrap();
    let before = engine.device().writes.len();
    let bytes_before = engine.stats().host_write_bytes;
    engine
        .write_state_range(exe, "kv.table", 1, 2, view)
        .unwrap();
    let device = engine.device();
    assert_eq!(device.writes.len(), before + 1, "one write");
    assert_eq!(device.writes[before].1, good, "the entries' own bytes");
    assert_eq!(
        device.write_offsets[before],
        (BLOCKS + 2) * 4,
        "row 1, entry 2"
    );
    assert_eq!(
        engine.stats().host_write_bytes - bytes_before,
        12,
        "three entries cost three words, not the row"
    );

    let mut refused = |from: usize, values: &[i32]| {
        let bytes = words(values);
        let view = poot_tensor::HostView::new(DType::I32, values.len(), &bytes).unwrap();
        let before = engine.device().writes.len();
        let error = engine
            .write_state_range(exe, "kv.table", 0, from, view)
            .expect_err("a refused write");
        assert_eq!(
            engine.device().writes.len(),
            before,
            "a refusal writes nothing"
        );
        match error {
            ExecError::Bind(error) => *error,
            other => panic!("expected a bind refusal, got {other}"),
        }
    };
    assert!(matches!(
        refused(0, &[1, POOL_BLOCKS as i32, 2]),
        BindError::StateWordOutOfRange { at: 1, word, .. } if word == POOL_BLOCKS as i32
    ));
    assert!(matches!(
        refused(0, &[-1]),
        BindError::StateWordOutOfRange { word: -1, .. }
    ));
    assert!(matches!(
        refused(BLOCKS - 1, &[1, 2]),
        BindError::StateRowValues { from, .. } if from == BLOCKS - 1
    ));
}

/// A late-input fixture: `y = x + 1` (exported), `out = y * 2 + late`, over F32 `[2]` slots `x` and
/// `late`. Returns the graph and the exported boundary.
fn late_graph() -> (Graph, poot_graph_ir::BoundaryId) {
    use poot_graph_ir::{ElementwiseBinOp, Outputs, Scalar};
    let b = Builder::for_tests();
    let x = b
        .slot_named(Slot::Activation, "x", TensorType::f32(vec![2]))
        .unwrap();
    let late = b
        .slot_named(Slot::Activation, "late", TensorType::f32(vec![2]))
        .unwrap();
    let y = b
        .binary_scalar(ElementwiseBinOp::Add, x, Scalar::F32(1.0))
        .unwrap();
    let out = b
        .binary(
            ElementwiseBinOp::Add,
            b.binary_scalar(ElementwiseBinOp::Mul, y, Scalar::F32(2.0))
                .unwrap(),
            late,
        )
        .unwrap();
    let boundary = poot_graph_ir::BoundaryId(y.id());
    let graph = b
        .finish(Outputs::new(out).with_export(boundary, y))
        .unwrap();
    (graph, boundary)
}

/// The late values of [`late_graph`], in the order the device events show them.
struct LateMask {
    keys: [SlotKey; 1],
    values: usize,
    log: Arc<std::sync::Mutex<Vec<&'static str>>>,
}

impl crate::LateInputs for LateMask {
    fn keys(&self) -> &[SlotKey] {
        &self.keys
    }

    fn build(&mut self) -> Result<Vec<poot_tensor::HostTensor>, ExecError> {
        self.log.lock().unwrap().push("build");
        Ok(vec![
            poot_tensor::HostTensor::f32(vec![2], vec![0.5, 0.25]);
            self.values
        ])
    }
}

fn step_late_log(late_cut: bool, values: usize) -> (Result<(), ExecError>, Vec<&'static str>) {
    let log = Arc::new(std::sync::Mutex::new(Vec::new()));
    let mut engine = Engine::new(Recorder {
        log: Some(Arc::clone(&log)),
        ..Recorder::default()
    });
    let (graph, boundary) = late_graph();
    let mut options = CompileOptions::new(poot_graph_plan::CompileLimits::STANDARD);
    if late_cut {
        options = options.with_late(boundary);
    }
    let program =
        poot_graph_plan::test_support::compile_single(&graph, engine.device().target(), &options)
            .expect("the fixture compiles");
    assert_eq!(program.late_after().is_some(), late_cut);
    let weights = store(vec![]);
    let exe = engine
        .load_weights(Arc::clone(&weights), map(&weights, vec![]), None)
        .unwrap();
    let entry = engine.add_entry(exe, &program).unwrap();
    let x: Vec<u8> = [1.0f32, 2.0].iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut inputs = StepInputs::new();
    inputs.push(
        SlotKey::new(Slot::Activation, Some("x")),
        &[2],
        poot_tensor::HostView::new(DType::F32, 2, &x).unwrap(),
    );
    let mut late = LateMask {
        keys: [SlotKey::new(Slot::Activation, Some("late"))],
        values,
        log: Arc::clone(&log),
    };
    log.lock().unwrap().clear();
    let result = engine
        .step_late(exe, entry, &inputs, &mut late, &mut NoSync)
        .map(|_| ());
    let events = log.lock().unwrap().clone();
    (result, events)
}

/// POOT-1268: a program cut after the stage that produces a value builds its late inputs once the
/// first stage is on the device and writes them before the second is enqueued: the device sees the
/// ordinary input written, the first stage replayed, the late input built and written, the second stage
/// replayed, one wait. A program with no cut binds them before anything runs. The late values are the
/// same either way; only the overlap differs.
///
/// Mutation: bind the late inputs before the first stage in `replay_entry` whatever the program; the
/// cut program's events lose the replay in front of the late write.
#[test]
fn late_inputs_are_built_between_the_stages_of_a_cut_program() {
    let (result, events) = step_late_log(true, 1);
    result.unwrap();
    assert_eq!(
        events,
        ["write", "replay", "build", "write", "replay", "synchronize"],
        "the late value is built and written between the two stages"
    );
    let (result, events) = step_late_log(false, 1);
    result.unwrap();
    assert_eq!(
        events,
        ["write", "build", "write", "replay", "synchronize"],
        "an uncut program binds its late value before the one stage runs"
    );
}

/// A late input that builds a different number of values than it names keys is a typed refusal, not a
/// partial bind.
#[test]
fn late_inputs_that_build_the_wrong_number_of_values_are_refused() {
    let (result, _) = step_late_log(true, 0);
    match result {
        Err(ExecError::Bind(error)) => {
            assert!(
                matches!(*error, BindError::LateValues { keys: 1, values: 0 }),
                "{error}"
            );
        }
        other => panic!("expected LateValues, got {other:?}"),
    }
}

/// An engine, an executable, two entries, the feed between them and the device event log.
type ChainFixture = (
    Engine<Recorder>,
    ExecutableId,
    [EntryId; 2],
    crate::ChainFeed,
    Arc<std::sync::Mutex<Vec<&'static str>>>,
);

/// A chain fixture: `next = tok + 1` over an I32 `[2, 1]` token slot, exported as the picked token and
/// returned. Two entries of it, the second fed the first's pick. Returns the engine, the executable,
/// the entries, the feed and the event log.
fn chain_fixture() -> ChainFixture {
    use poot_graph_ir::{ElementwiseBinOp, Outputs, Scalar};
    let log = Arc::new(std::sync::Mutex::new(Vec::new()));
    let mut engine = Engine::new(Recorder {
        log: Some(Arc::clone(&log)),
        ..Recorder::default()
    });
    let b = Builder::for_tests();
    let tok = b
        .slot_named(Slot::Token, "tok", TensorType::new(vec![2, 1], DType::I32))
        .unwrap();
    let next = b
        .binary_scalar(ElementwiseBinOp::Add, tok, Scalar::I32(1))
        .unwrap();
    let picked = poot_graph_ir::BoundaryId(next.id());
    let graph = b
        .finish(Outputs::new(next).with_export(picked, next))
        .unwrap();
    let program = compile(&engine, &graph);
    let weights = store(vec![]);
    let exe = engine
        .load_weights(Arc::clone(&weights), map(&weights, vec![]), None)
        .unwrap();
    let entries = [
        engine.add_entry(exe, &program).unwrap(),
        engine.add_entry(exe, &program).unwrap(),
    ];
    let feed = crate::ChainFeed {
        picked,
        slot: SlotKey::new(Slot::Token, Some("tok")),
    };
    (engine, exe, entries, feed, log)
}

/// POOT-1268: a chain enqueues step 0, the copy of its picked token into step 1's token slot, then
/// step 1, behind one completion wait, with the first step's token the only input written; the chain
/// is refused before any device work when it is empty, names an entry twice, or its entries export no
/// picked token or need the host between their stages.
///
/// Mutation: complete after each step in `step_chain`; the wait count is no longer one.
#[test]
fn a_chain_enqueues_every_step_and_waits_once() {
    let (mut engine, exe, entries, feed, log) = chain_fixture();
    let tokens: Vec<u8> = [4i32, 9].iter().flat_map(|t| t.to_le_bytes()).collect();
    let shape = [2usize, 1];
    let mut first = StepInputs::new();
    first.push(
        feed.slot.clone(),
        &shape,
        poot_tensor::HostView::new(DType::I32, 2, &tokens).unwrap(),
    );
    let second = StepInputs::new();
    let steps = [
        crate::ChainStep {
            entry: entries[0],
            inputs: &first,
        },
        crate::ChainStep {
            entry: entries[1],
            inputs: &second,
        },
    ];
    let waits = engine.stats().waits;
    log.lock().unwrap().clear();
    let outputs = engine.step_chain(exe, &steps, &feed, &mut NoSync).unwrap();
    assert_eq!(outputs.len(), 2);
    drop(outputs);
    assert_eq!(
        *log.lock().unwrap(),
        ["write", "replay", "replay", "replay", "synchronize"],
        "write the first token; step 0; the copy into step 1; step 1; one wait"
    );
    assert_eq!(engine.stats().waits - waits, 1);
    assert_eq!(engine.stats().replays, 2, "both entries counted a replay");

    let refused = |engine: &mut Engine<Recorder>, steps: &[crate::ChainStep<'_, '_>], feed| {
        let before = log.lock().unwrap().len();
        let error = match engine.step_chain(exe, steps, feed, &mut NoSync) {
            Err(ExecError::Chain(error)) => *error,
            Err(other) => panic!("expected a chain refusal, got {other}"),
            Ok(_) => panic!("the chain was admitted"),
        };
        assert_eq!(
            log.lock().unwrap().len(),
            before,
            "a refusal did no device work"
        );
        error
    };
    assert!(matches!(
        refused(&mut engine, &[], &feed),
        crate::ChainError::Empty
    ));
    let twice = [
        crate::ChainStep {
            entry: entries[0],
            inputs: &first,
        },
        crate::ChainStep {
            entry: entries[0],
            inputs: &second,
        },
    ];
    assert!(matches!(
        refused(&mut engine, &twice, &feed),
        crate::ChainError::RepeatedEntry(_)
    ));
    let unexported = crate::ChainFeed {
        picked: poot_graph_ir::BoundaryId(poot_graph_ir::ValueId::new(99)),
        ..feed.clone()
    };
    assert!(matches!(
        refused(&mut engine, &steps, &unexported),
        crate::ChainError::NoFeed { .. }
    ));
}

/// POOT-1749 (P2-04): `run_chain` validates each adjacent pair `steps[j].picked` against
/// `steps[j + 1].slot` rather than checking each entry against itself, while keeping the
/// `RepeatedEntry` self-loop check. Two entries that are each internally self-consistent but differ
/// in element count or buffer storage are refused with `ChainError::FeedLanes` before any device
/// work.
///
/// Mutation: restore the self-step check (`slot` vs `picked` on the same step) in `run_chain`; both
/// incompatible pairs are admitted and this row goes red.
#[test]
fn a_chain_validates_adjacent_picked_against_next_slot() {
    use poot_graph_ir::{ElementwiseBinOp, Outputs, Scalar};
    let log = Arc::new(std::sync::Mutex::new(Vec::new()));
    let mut engine = Engine::new(Recorder {
        log: Some(Arc::clone(&log)),
        ..Recorder::default()
    });
    let picked_id = BoundaryId(ValueId::new(1));
    let build_entry = |engine: &Engine<Recorder>, slot: Slot, shape: Vec<usize>, dtype: DType| {
        let b = Builder::for_tests();
        let tok = b
            .slot_named(slot, "tok", TensorType::new(shape, dtype))
            .unwrap();
        let next = match dtype {
            DType::I32 => b
                .binary_scalar(ElementwiseBinOp::Add, tok, Scalar::I32(1))
                .unwrap(),
            DType::F32 => b
                .binary_scalar(ElementwiseBinOp::Add, tok, Scalar::F32(1.0))
                .unwrap(),
            DType::F16 => {
                let f = b.cast(tok, DType::F32).unwrap();
                let inc = b
                    .binary_scalar(ElementwiseBinOp::Add, f, Scalar::F32(1.0))
                    .unwrap();
                b.cast(inc, DType::F16).unwrap()
            }
            other => panic!("unexpected dtype {other:?}"),
        };
        let graph = b
            .finish(Outputs::new(next).with_export(picked_id, next))
            .unwrap();
        compile(engine, &graph)
    };
    let p_i32_2 = build_entry(&engine, Slot::Token, vec![2, 1], DType::I32);
    let p_i32_4 = build_entry(&engine, Slot::Token, vec![4, 1], DType::I32);
    let p_f32_2 = build_entry(&engine, Slot::Activation, vec![2, 1], DType::F32);
    let p_f16_2 = build_entry(&engine, Slot::Activation, vec![2, 1], DType::F16);
    let weights = store(vec![]);
    let exe = engine
        .load_weights(Arc::clone(&weights), map(&weights, vec![]), None)
        .unwrap();
    let e_i32_2 = engine.add_entry(exe, &p_i32_2).unwrap();
    let e_i32_4 = engine.add_entry(exe, &p_i32_4).unwrap();
    let e_f32_2 = engine.add_entry(exe, &p_f32_2).unwrap();
    let e_f16_2 = engine.add_entry(exe, &p_f16_2).unwrap();
    let tok_feed = crate::ChainFeed {
        picked: picked_id,
        slot: SlotKey::new(Slot::Token, Some("tok")),
    };
    let act_feed = crate::ChainFeed {
        picked: picked_id,
        slot: SlotKey::new(Slot::Activation, Some("tok")),
    };
    let tokens: Vec<u8> = [4i32, 9].iter().flat_map(|t| t.to_le_bytes()).collect();
    let f32s: Vec<u8> = [1.0f32, 2.0].iter().flat_map(|v| v.to_le_bytes()).collect();
    let shape = [2usize, 1];
    let mut first_tok = StepInputs::new();
    first_tok.push(
        tok_feed.slot.clone(),
        &shape,
        poot_tensor::HostView::new(DType::I32, 2, &tokens).unwrap(),
    );
    let mut first_act = StepInputs::new();
    first_act.push(
        act_feed.slot.clone(),
        &shape,
        poot_tensor::HostView::new(DType::F32, 2, &f32s).unwrap(),
    );
    let second = StepInputs::new();
    let refused = |engine: &mut Engine<Recorder>,
                   a: EntryId,
                   b: EntryId,
                   first: &StepInputs<'_>,
                   feed: &crate::ChainFeed| {
        let before = log.lock().unwrap().len();
        let steps = [
            crate::ChainStep {
                entry: a,
                inputs: first,
            },
            crate::ChainStep {
                entry: b,
                inputs: &second,
            },
        ];
        let error = match engine.step_chain(exe, &steps, feed, &mut NoSync) {
            Err(ExecError::Chain(error)) => *error,
            Err(other) => panic!("expected a chain refusal, got {other}"),
            Ok(_) => panic!("incompatible chain ({a:?} -> {b:?}) was admitted"),
        };
        assert_eq!(log.lock().unwrap().len(), before, "refusal did no work");
        error
    };
    assert!(matches!(
        refused(&mut engine, e_i32_2, e_i32_4, &first_tok, &tok_feed),
        ChainError::FeedLanes {
            entry,
            picked: (picked_storage, 2),
            slot: (slot_storage, 4),
        } if entry == e_i32_4
            && picked_storage == BufferStorage::i32()
            && slot_storage == BufferStorage::i32()
    ));
    assert!(matches!(
        refused(&mut engine, e_f32_2, e_f16_2, &first_act, &act_feed),
        ChainError::FeedLanes {
            entry,
            picked: (picked_storage, 2),
            slot: (slot_storage, 2),
        } if entry == e_f16_2
            && picked_storage == BufferStorage::f32()
            && slot_storage != BufferStorage::f32()
    ));
    assert!(matches!(
        refused(&mut engine, e_i32_2, e_i32_2, &first_tok, &tok_feed),
        ChainError::RepeatedEntry(entry) if entry == e_i32_2
    ));
}

/// POOT-1749 (P2-12): cached chain copy links are keyed by `(from, to, feed)` rather than
/// `(from, to)` alone, so re-chaining the same entry pair with a different `ChainFeed` records and
/// replays the new copy link instead of silently replaying the stale one.
///
/// Mutation: ignore `feed` when looking up cached links in `ensure_link`/`replay_link`; the second
/// chain replays the first feed's `(src, dst)` buffers and this row goes red.
#[test]
fn re_chaining_entries_with_a_different_feed_records_a_distinct_copy_link() {
    use poot_graph_ir::{ElementwiseBinOp, Outputs, Scalar};
    let copies = Arc::new(std::sync::Mutex::new(Vec::new()));
    let mut engine = Engine::new(Recorder {
        replayed_copies: Some(Arc::clone(&copies)),
        ..Recorder::default()
    });
    let slot_a = SlotKey::new(Slot::Token, Some("tok_a"));
    let slot_b = SlotKey::new(Slot::Token, Some("tok_b"));
    let picked_a = BoundaryId(ValueId::new(10));
    let picked_b = BoundaryId(ValueId::new(11));

    // Entry 0 exports two distinct buffers (`picked_a` and `picked_b`).
    let b0 = Builder::for_tests();
    let t0 = b0
        .slot_named(
            Slot::Token,
            "tok_a",
            TensorType::new(vec![2, 1], DType::I32),
        )
        .unwrap();
    let out_a = b0
        .binary_scalar(ElementwiseBinOp::Add, t0, Scalar::I32(1))
        .unwrap();
    let out_b = b0
        .binary_scalar(ElementwiseBinOp::Add, t0, Scalar::I32(2))
        .unwrap();
    let g0 = b0
        .finish(
            Outputs::new(out_a)
                .with_export(picked_a, out_a)
                .with_export(picked_b, out_b),
        )
        .unwrap();
    let p0 = compile(&engine, &g0);

    // Entry 1 accepts two distinct token slots (`tok_a` and `tok_b`).
    let b1 = Builder::for_tests();
    let in_a = b1
        .slot_named(
            Slot::Token,
            "tok_a",
            TensorType::new(vec![2, 1], DType::I32),
        )
        .unwrap();
    let in_b = b1
        .slot_named(
            Slot::Token,
            "tok_b",
            TensorType::new(vec![2, 1], DType::I32),
        )
        .unwrap();
    let sum = b1.binary(ElementwiseBinOp::Add, in_a, in_b).unwrap();
    let g1 = b1.finish(Outputs::new(sum)).unwrap();
    let p1 = compile(&engine, &g1);

    let weights = store(vec![]);
    let exe = engine
        .load_weights(Arc::clone(&weights), map(&weights, vec![]), None)
        .unwrap();
    let e0 = engine.add_entry(exe, &p0).unwrap();
    let e1 = engine.add_entry(exe, &p1).unwrap();

    let feed_a = crate::ChainFeed {
        picked: picked_a,
        slot: slot_a.clone(),
    };
    let feed_b = crate::ChainFeed {
        picked: picked_b,
        slot: slot_b.clone(),
    };
    let bytes: Vec<u8> = [3i32, 7].iter().flat_map(|t| t.to_le_bytes()).collect();
    let shape = [2usize, 1];
    let make_inputs = |key: &SlotKey| {
        let mut inputs = StepInputs::new();
        inputs.push(
            key.clone(),
            &shape,
            poot_tensor::HostView::new(DType::I32, 2, &bytes).unwrap(),
        );
        inputs
    };
    let step0_in = make_inputs(&slot_a);
    let step1_in_for_feed_a = make_inputs(&slot_b);
    let step1_in_for_feed_b = make_inputs(&slot_a);

    copies.lock().unwrap().clear();
    engine
        .step_chain(
            exe,
            &[
                crate::ChainStep {
                    entry: e0,
                    inputs: &step0_in,
                },
                crate::ChainStep {
                    entry: e1,
                    inputs: &step1_in_for_feed_a,
                },
            ],
            &feed_a,
            &mut NoSync,
        )
        .unwrap();
    let copy_a = copies.lock().unwrap().clone();
    assert_eq!(copy_a.len(), 1, "feed_a must replay one copy link");

    copies.lock().unwrap().clear();
    engine
        .step_chain(
            exe,
            &[
                crate::ChainStep {
                    entry: e0,
                    inputs: &step0_in,
                },
                crate::ChainStep {
                    entry: e1,
                    inputs: &step1_in_for_feed_b,
                },
            ],
            &feed_b,
            &mut NoSync,
        )
        .unwrap();
    let copy_b = copies.lock().unwrap().clone();
    assert_eq!(copy_b.len(), 1, "feed_b must replay one copy link");
    assert_ne!(
        copy_a[0].0, copy_b[0].0,
        "feed_b must copy from picked_b, not stale picked_a"
    );
    assert_ne!(
        copy_a[0].1, copy_b[0].1,
        "feed_b must copy into tok_b, not stale tok_a"
    );

    // Re-running feed_a replays its cached link.
    copies.lock().unwrap().clear();
    engine
        .step_chain(
            exe,
            &[
                crate::ChainStep {
                    entry: e0,
                    inputs: &step0_in,
                },
                crate::ChainStep {
                    entry: e1,
                    inputs: &step1_in_for_feed_a,
                },
            ],
            &feed_a,
            &mut NoSync,
        )
        .unwrap();
    assert_eq!(*copies.lock().unwrap(), copy_a);
}

/// POOT-1149: the paged attention kernel reads its pools through the block table without a bound check, so a
/// table word outside the pool is refused at the bind, naming the slot, the word and its index, before
/// anything dispatches; the same step with every word in the pool runs.
///
/// Mutation: declare the table unranged in `Builder::block_table_slot` (`slot_named` instead of
/// `slot_named_ranged`): the out-of-pool step binds and the first assertion goes red with "expected a typed
/// range refusal".
#[test]
fn a_paged_block_table_word_outside_the_pool_is_a_typed_bind_refusal() {
    use poot_graph_ir::{ForwardSlotMap, StateRole};
    const BLOCK: usize = 2;
    const SLOTS: usize = 4;
    const POOL_BLOCKS: usize = SLOTS / BLOCK;
    let mut engine = Engine::new(Recorder::default());
    let b = Builder::for_tests();
    let pool = |name: &str| {
        b.state_input(
            name,
            TensorType::f32(vec![SLOTS, 2, 4]),
            StateRole::Positional { axis: 0 },
        )
        .unwrap()
    };
    let (k_pool, v_pool) = (pool("k_pool"), pool("v_pool"));
    let activation = |name: &str, shape: Vec<usize>| {
        b.slot_named(Slot::Activation, name, TensorType::f32(shape))
            .unwrap()
    };
    let write = b.write_map("write", 1, SLOTS).unwrap();
    let read = b.block_table_slot("read", 1, 2, POOL_BLOCKS).unwrap();
    let k_written = b
        .scatter_update(k_pool, activation("new_k", vec![1, 2, 4]), write)
        .unwrap();
    let v_written = b
        .scatter_update(v_pool, activation("new_v", vec![1, 2, 4]), write)
        .unwrap();
    let block = std::num::NonZeroUsize::new(BLOCK).unwrap();
    let k = poot_graph_ir::ops::paged_view(&b, k_written, read, block).unwrap();
    let v = poot_graph_ir::ops::paged_view(&b, v_written, read, block).unwrap();
    let q = activation("q", vec![1, 2, 1, 4]);
    let mask = activation("mask", vec![1, 1, 1, 4]);
    let out = poot_graph_ir::ops::attention_masked(&b, q, k, v, 1, 0.5, mask).unwrap();
    let graph = b
        .finish(
            poot_graph_ir::Outputs::new(out)
                .with_state(&[(k_pool, k_written), (v_pool, v_written)]),
        )
        .unwrap();
    let program = compile(&engine, &graph);
    let weights = store(vec![]);
    let exe = engine
        .load_weights(Arc::clone(&weights), map(&weights, vec![]), None)
        .unwrap();
    let entry = engine.add_entry(exe, &program).unwrap();

    let floats = |n: usize| vec![0u8; n * 4];
    let (new_rows, q_row, mask_row) = (floats(8), floats(8), floats(4));
    let words =
        |words: [i32; 2]| -> Vec<u8> { words.iter().flat_map(|w| w.to_le_bytes()).collect() };
    let write_map = ForwardSlotMap::new(vec![2], SLOTS).unwrap();
    let read_key = SlotKey::new(Slot::SlotMap, Some("read"));
    let mut step = |read_words: [i32; 2]| {
        let read_bytes = words(read_words);
        fn f32_view(bytes: &[u8]) -> poot_tensor::HostView<'_> {
            poot_tensor::HostView::new(DType::F32, bytes.len() / 4, bytes).unwrap()
        }
        let mut inputs = StepInputs::new();
        inputs.push(
            SlotKey::new(Slot::Activation, Some("new_k")),
            &[1, 2, 4],
            f32_view(&new_rows),
        );
        inputs.push(
            SlotKey::new(Slot::Activation, Some("new_v")),
            &[1, 2, 4],
            f32_view(&new_rows),
        );
        inputs.push(
            SlotKey::new(Slot::Activation, Some("q")),
            &[1, 2, 1, 4],
            f32_view(&q_row),
        );
        inputs.push(
            SlotKey::new(Slot::Activation, Some("mask")),
            &[1, 1, 1, 4],
            f32_view(&mask_row),
        );
        inputs.push_write_map(SlotKey::new(Slot::WriteMap, Some("write")), &write_map);
        inputs.push(
            read_key.clone(),
            &[1, 2],
            poot_tensor::HostView::new(DType::I32, 2, &read_bytes).unwrap(),
        );
        engine.step(exe, entry, &inputs, &mut NoSync).map(|_| ())
    };
    match step([0, POOL_BLOCKS as i32]) {
        Err(ExecError::Bind(error)) => assert!(
            matches!(
                *error,
                BindError::Range { ref key, index: 1, value, .. }
                    if *key == read_key && value == POOL_BLOCKS as i32
            ),
            "{error:?}"
        ),
        other => panic!("expected a typed range refusal, got {other:?}"),
    }
    match step([0, -1]) {
        Err(ExecError::Bind(error)) => assert!(
            matches!(
                *error,
                BindError::Range {
                    index: 1,
                    value: -1,
                    ..
                }
            ),
            "{error:?}"
        ),
        other => panic!("expected a typed range refusal, got {other:?}"),
    }
    assert!(
        step([0, POOL_BLOCKS as i32 - 1]).is_ok(),
        "every word in the pool steps"
    );
}

const EXPERTS: usize = 6;
const POOL: usize = 3;
const WIDTH: usize = 4;
const INTER: usize = 2;

fn moe_roles(layer: usize) -> [WeightId; 3] {
    use poot_weights::{ExpertProj, MoeRole};
    [
        WeightId::layer(layer, WeightRole::Moe(MoeRole::Router)),
        WeightId::layer(layer, WeightRole::Moe(MoeRole::Stack(ExpertProj::GateUp))),
        WeightId::layer(layer, WeightRole::Moe(MoeRole::Stack(ExpertProj::Down))),
    ]
}

/// `layers` routed decode layers over a one-token activation `x`.
fn routed_decode(layers: usize) -> Graph {
    routed_decode_over(&(0..layers).map(|layer| vec![layer]).collect::<Vec<_>>())
}

/// One layer per entry of `layers`, each holding one routed block per weight layer it names: layer
/// position `p` runs the tables of weight layers `layers[p]`, so the tables a position pages need
/// not be the ones its number suggests, and one layer can hold two sites.
fn routed_decode_over(layers: &[Vec<usize>]) -> Graph {
    let b = Builder::for_tests();
    let mut x = b
        .slot_named(Slot::Activation, "x", TensorType::f32(vec![1, 1, WIDTH]))
        .unwrap();
    for (position, weights) in layers.iter().enumerate() {
        let _scope = b.layer_scope(position);
        for &layer in weights {
            let [router, gate_up, down] = moe_roles(layer);
            let router = b
                .constant(&router.const_name(), TensorType::f32(vec![WIDTH, EXPERTS]))
                .unwrap();
            let gate_up = b
                .constant(
                    &gate_up.const_name(),
                    TensorType::f32(vec![EXPERTS, WIDTH, 2 * INTER]),
                )
                .unwrap();
            let down = b
                .constant(
                    &down.const_name(),
                    TensorType::f32(vec![EXPERTS, INTER, WIDTH]),
                )
                .unwrap();
            let y = poot_blocks::moe::moe(
                &b,
                x,
                poot_blocks::moe::MoeTensors {
                    router_w: router,
                    w_in: gate_up,
                    w_out: down,
                },
                poot_blocks::moe::MoeDims {
                    n_experts: EXPERTS,
                    k: 2,
                    inter: INTER,
                },
            )
            .unwrap();
            x = b.binary(ElementwiseBinOp::Add, x, y).unwrap();
        }
    }
    b.finish(x).unwrap()
}

fn routed_weights(layers: usize) -> (Arc<WeightStore>, Arc<WeightMap>) {
    let (entries, views) = routed_parts(layers);
    let weights = store(
        entries
            .iter()
            .map(|(key, entry)| (key.as_str(), entry.clone()))
            .collect(),
    );
    let mapped = map(&weights, views);
    (weights, mapped)
}

/// The routed fixture's entries and the views that map them.
type RoutedParts = (Vec<(String, WeightEntry)>, Vec<(WeightId, WeightView)>);

fn routed_parts(layers: usize) -> RoutedParts {
    let mut entries = Vec::new();
    let mut views = Vec::new();
    for layer in 0..layers {
        let [router, gate_up, down] = moe_roles(layer);
        let shapes = [
            vec![WIDTH, EXPERTS],
            vec![EXPERTS, WIDTH, 2 * INTER],
            vec![EXPERTS, INTER, WIDTH],
        ];
        for (n, (id, shape)) in [router, gate_up, down].into_iter().zip(shapes).enumerate() {
            let key = id.const_name();
            entries.push((key.clone(), f32_entry(shape, (layer * 3 + n + 1) as u32)));
            views.push((id, WeightView::Stored(WeightKey::from(key.as_str()))));
        }
    }
    (entries, views)
}

fn compile_pooled(engine: &Engine<Recorder>, g: &Graph) -> StagedProgram {
    poot_graph_plan::test_support::compile_placed(
        &g.clone(),
        engine.device().target(),
        ExpertPlacement::Pooled {
            slots_per_layer: POOL,
        },
        &CompileOptions::new(poot_graph_plan::CompileLimits::STANDARD),
    )
    .expect("the routed fixture pools")
}

/// A host that logs each call into the device's own event log and answers every sync with `writes`.
struct LoggingHost {
    log: Arc<std::sync::Mutex<Vec<&'static str>>>,
    calls: Vec<(poot_graph_plan::staged::SyncId, crate::SiteIdentity)>,
    writes: crate::SyncWrites,
}

impl HostSync for LoggingHost {
    fn sync(
        &mut self,
        point: &poot_graph_plan::staged::SyncPoint,
        reads: &crate::SyncReads,
    ) -> Result<crate::SyncWrites, ExecError> {
        self.log.lock().unwrap().push("host");
        self.calls.push((point.id, reads.site().clone()));
        Ok(self.writes.clone())
    }
}

fn pooled_engine(
    layers: usize,
) -> (
    Engine<Recorder>,
    ExecutableId,
    EntryId,
    Arc<std::sync::Mutex<Vec<&'static str>>>,
) {
    let log = Arc::new(std::sync::Mutex::new(Vec::new()));
    let mut engine = Engine::new(Recorder {
        log: Some(Arc::clone(&log)),
        ..Recorder::default()
    });
    let program = compile_pooled(&engine, &routed_decode(layers));
    let (weights, mapped) = routed_weights(layers);
    let exe = engine.load_weights(weights, mapped, None).unwrap();
    let entry = engine.add_entry(exe, &program).unwrap();
    (engine, exe, entry, log)
}

fn step_x(
    engine: &mut Engine<Recorder>,
    exe: ExecutableId,
    entry: EntryId,
    host: &mut dyn HostSync,
) -> Result<(), ExecError> {
    let bytes: Vec<u8> = (0..WIDTH)
        .flat_map(|i| (i as f32 + 0.5).to_le_bytes())
        .collect();
    let mut inputs = StepInputs::new();
    inputs.push(
        SlotKey::new(Slot::Activation, Some("x")),
        &[1, 1, WIDTH],
        poot_tensor::HostView::new(DType::F32, WIDTH, &bytes).unwrap(),
    );
    engine.step(exe, entry, &inputs, host).map(|_| ())
}

/// SC-004 (hook order and count): a step of a pooled program calls the host exactly once per sync
/// point, each time after the stage before it was replayed and drained, and before the next stage
/// replays. The pool tables and maps are resident, so the step binds no input for them and that is not an
/// error.
///
/// Mutation: in `Execution::run_sync` call `host.sync` before `self.device.synchronize()`; the log shows
/// the host before the drain and this row goes red.
#[test]
fn a_pooled_step_calls_the_host_once_per_sync_point_after_its_stage_completes() {
    let (mut engine, exe, entry, log) = pooled_engine(2);
    let mut host = LoggingHost {
        log: Arc::clone(&log),
        calls: Vec::new(),
        writes: crate::SyncWrites::default(),
    };
    log.lock().unwrap().clear();
    step_x(&mut engine, exe, entry, &mut host).expect("the step runs with no resident input");
    assert_eq!(
        host.calls.iter().map(|(id, _)| id.0).collect::<Vec<_>>(),
        [0, 1],
        "one call per sync point, in order"
    );
    assert_ne!(
        host.calls[0].1, host.calls[1].1,
        "two layers' tables are two canonical sites"
    );
    let events = log.lock().unwrap().clone();
    assert_eq!(
        events,
        [
            "write",
            "replay",
            "synchronize",
            "host",
            "replay",
            "synchronize",
            "host",
            "replay",
            "synchronize"
        ],
        "each host call follows the drain of its stage and precedes the next replay"
    );
    let stats = engine.stats();
    assert_eq!(stats.syncs, 2);
    assert!(stats.sync_read_bytes > 0);
}

/// SC-004 (range): a refill whose rows run past the pool is `BindError::RowRange`, refused before any
/// byte is written, and the executable then needs a reset.
///
/// Mutation: delete the `end > pool_rows` check in `Execution::apply_sync_writes`; the write is applied
/// (the recorder accepts it) and this row goes red.
#[test]
fn a_row_write_at_the_end_of_the_pool_is_a_row_range_refusal() {
    let (mut engine, exe, entry, log) = pooled_engine(1);
    let mut host = LoggingHost {
        log,
        calls: Vec::new(),
        writes: crate::SyncWrites {
            rows: vec![crate::RowFill {
                table: 0,
                first_row: POOL,
                experts: vec![0],
            }],
            map: None,
        },
    };
    let written_before = engine.device().writes.len();
    match step_x(&mut engine, exe, entry, &mut host) {
        Err(ExecError::Bind(error)) => match *error {
            BindError::RowRange {
                first_row,
                end,
                pool_rows,
                ..
            } => assert_eq!((first_row, end, pool_rows), (POOL, POOL + 1, POOL)),
            other => panic!("expected RowRange, got {other}"),
        },
        other => panic!("expected RowRange, got {:?}", other.map(|_| ())),
    }
    assert_eq!(
        engine.device().writes.len(),
        written_before + 1,
        "only the step's own input write landed, nothing of the refused refill"
    );
    let mut quiet = LoggingHost {
        log: Arc::new(std::sync::Mutex::new(Vec::new())),
        calls: Vec::new(),
        writes: crate::SyncWrites::default(),
    };
    assert!(matches!(
        step_x(&mut engine, exe, entry, &mut quiet),
        Err(ExecError::NeedsReset(_))
    ));
}

/// A sync's writes land before the next stage replays: the log reads input, replay, drain, host,
/// row write, map write, replay, drain.
///
/// Mutation: in `Execution::replay_entry` apply the writes after the next stage's replay (defer the
/// call in `run_sync`); the rows land after the stage that reads them and this row goes red.
#[test]
fn a_syncs_writes_land_before_the_next_stage_replays() {
    let (mut engine, exe, entry, log) = pooled_engine(1);
    let mut host = LoggingHost {
        log: Arc::clone(&log),
        calls: Vec::new(),
        writes: crate::SyncWrites {
            rows: vec![crate::RowFill {
                table: 0,
                first_row: 0,
                experts: vec![3],
            }],
            map: Some(vec![-1; EXPERTS]),
        },
    };
    log.lock().unwrap().clear();
    step_x(&mut engine, exe, entry, &mut host).unwrap();
    let events = log.lock().unwrap().clone();
    assert_eq!(
        events,
        [
            "write",
            "replay",
            "synchronize",
            "host",
            "write",
            "write",
            "replay",
            "synchronize"
        ]
    );
}

/// A refill lands the stored bytes of the named expert in the named row, in the table's lane, and
/// the map lands whole.
///
/// Mutation: in `apply_sync_writes` read the source from `row * row_bytes` instead of
/// `expert * row_bytes`; the written row is expert 1's bytes and this row goes red.
#[test]
fn a_refill_writes_the_experts_stored_bytes_into_its_row() {
    let (mut engine, exe, entry, log) = pooled_engine(1);
    let mut map = vec![-1i32; EXPERTS];
    map[4] = 1;
    let mut host = LoggingHost {
        log,
        calls: Vec::new(),
        writes: crate::SyncWrites {
            rows: vec![crate::RowFill {
                table: 0,
                first_row: 1,
                experts: vec![4],
            }],
            map: Some(map.clone()),
        },
    };
    step_x(&mut engine, exe, entry, &mut host).unwrap();
    let [_, gate_up, _] = moe_roles(0);
    let (weights, _) = routed_weights(1);
    let WeightEntry::Dense(table) = weights.get(&gate_up.const_name()).unwrap() else {
        unreachable!("dense fixture")
    };
    let per_expert = WIDTH * 2 * INTER * 4;
    let want = &table.bytes().as_slice()[4 * per_expert..5 * per_expert];
    let map_bytes: Vec<u8> = map.iter().flat_map(|v| v.to_le_bytes()).collect();
    let writes = written(&engine);
    assert!(
        writes.contains(&want),
        "expert 4's stored bytes were written"
    );
    assert!(
        writes.contains(&map_bytes.as_slice()),
        "the map was written"
    );
    assert_eq!(engine.stats().pool_refill.rows_written, 1);
    assert_eq!(engine.stats().pool_refill.bytes, per_expert as u64);
}

/// The routed fixture loaded over one mapped file, and its first step's host (one refill of expert 4 into
/// row 1 and the map).
fn mapped_pooled(path: &std::path::Path) -> (Engine<Recorder>, ExecutableId, EntryId, LoggingHost) {
    let log = Arc::new(std::sync::Mutex::new(Vec::new()));
    let mut engine = Engine::new(Recorder {
        log: Some(Arc::clone(&log)),
        ..Recorder::default()
    });
    let program = compile_pooled(&engine, &routed_decode(1));
    let (entries, views) = routed_parts(1);
    let weights = mapped_store(path, &entries);
    let mapped = map(&weights, views);
    let exe = engine.load_weights(weights, mapped, None).unwrap();
    let entry = engine.add_entry(exe, &program).unwrap();
    let host = LoggingHost {
        log,
        calls: Vec::new(),
        writes: crate::SyncWrites {
            rows: vec![crate::RowFill {
                table: 0,
                first_row: 1,
                experts: vec![4],
            }],
            map: Some(vec![-1i32; EXPERTS]),
        },
    };
    (engine, exe, entry, host)
}

fn is_source_changed(error: &ExecError) -> bool {
    matches!(error, ExecError::Load(load) if matches!(**load, DeviceLoadError::SourceChanged(_)))
}

/// A refill reads the mapping at every sync, long after the load's identity check: a checkpoint file
/// modified after `add_entry` is refused at the sync as the typed `DeviceLoadError::SourceChanged`, and no row is
/// read into the device (only the step's own input was written).
///
/// Mutation: delete the `check_sources` before the fills in `Execution::apply_sync_writes`; the row is read
/// from the modified file before the check after the fills refuses it, and the writes count assert goes red.
#[test]
fn a_refill_refuses_a_file_modified_before_its_rows_are_read() {
    let path = poot_test_util::unique_temp_path("refill_modified_before.bin");
    let (mut engine, exe, entry, mut host) = mapped_pooled(&path);
    let uploads = engine.device().writes.len();
    modify_in_place(&path);
    let error = step_x(&mut engine, exe, entry, &mut host).unwrap_err();
    assert!(is_source_changed(&error), "{error:?}");
    assert_eq!(
        engine.device().writes.len(),
        uploads + 1,
        "only the step's input was written"
    );
}

/// A file modified at the moment a refill row is being read is refused as the typed
/// `DeviceLoadError::SourceChanged`, and the map that would publish the row is not written.
///
/// Mutation: delete the `check_sources` after the fills in `Execution::apply_sync_writes`; the step returns
/// `Ok` with the modified file's row and the map written, and this row goes red.
#[test]
fn a_refill_refuses_a_file_modified_while_its_rows_are_read() {
    let path = poot_test_util::unique_temp_path("refill_modified_during.bin");
    let (mut engine, exe, entry, mut host) = mapped_pooled(&path);
    let (log, modified) = (Arc::clone(&host.log), path.to_path_buf());
    engine.device_mut().before_write = Some(Box::new(move || {
        if log.lock().unwrap().contains(&"host") {
            modify_in_place(&modified);
        }
    }));
    let error = step_x(&mut engine, exe, entry, &mut host).unwrap_err();
    assert!(is_source_changed(&error), "{error:?}");
    let map_bytes: Vec<u8> = [-1i32; EXPERTS]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    assert!(
        !written(&engine).contains(&map_bytes.as_slice()),
        "the map was not published"
    );
}

/// SC-007: a site's identity is its tables' stored bytes, not its number. Two entries that run the
/// same tables in a different order report the same identities (permuted); two sites of one
/// layer report different ones; a second executable over a same-named store of another generation
/// reports none of them. Entries over one store share the pool buffers: the second entry
/// allocates none.
///
/// Mutation: in `EntryLoader::pool_table` key the identity by `pool_rows` and lane only (drop `runs`); the
/// two layers' identities coincide and this row goes red.
#[test]
fn a_site_is_identified_by_its_tables_bytes_across_entries_and_owners() {
    let log = Arc::new(std::sync::Mutex::new(Vec::new()));
    let mut engine = Engine::new(Recorder {
        log: Some(Arc::clone(&log)),
        ..Recorder::default()
    });
    let compile = |engine: &Engine<Recorder>, g: &Graph| compile_pooled(engine, g);
    let identities = |engine: &mut Engine<Recorder>, exe, entry| {
        let mut host = LoggingHost {
            log: Arc::clone(&log),
            calls: Vec::new(),
            writes: crate::SyncWrites::default(),
        };
        step_x(engine, exe, entry, &mut host).unwrap();
        host.calls
            .into_iter()
            .map(|(_, identity)| identity)
            .collect::<Vec<_>>()
    };
    let (weights, mapped) = routed_weights(2);
    let exe = engine.load_weights(weights, mapped, None).unwrap();
    let forward = compile(&engine, &routed_decode_over(&[vec![0], vec![1]]));
    let entry_a = engine.add_entry(exe, &forward).unwrap();
    let weight_allocations_after_a = weight_allocations(&engine);
    let swapped = compile(&engine, &routed_decode_over(&[vec![1], vec![0]]));
    let entry_b = engine.add_entry(exe, &swapped).unwrap();
    assert_eq!(
        weight_allocations(&engine),
        weight_allocations_after_a,
        "the second entry pages the same tables: it allocates no pool or map"
    );
    let a = identities(&mut engine, exe, entry_a);
    let b = identities(&mut engine, exe, entry_b);
    assert_ne!(a[0], a[1], "two layers' tables are two sites");
    assert_eq!(
        (b[0].clone(), b[1].clone()),
        (a[1].clone(), a[0].clone()),
        "the permuted entry reports the same sites in its own order"
    );

    // Two sites of one layer are two identities.
    let two = compile(&engine, &routed_decode_over(&[vec![0, 1]]));
    let entry_two = engine.add_entry(exe, &two).unwrap();
    let in_one_layer = identities(&mut engine, exe, entry_two);
    assert_eq!(in_one_layer.len(), 2);
    assert_ne!(in_one_layer[0], in_one_layer[1]);
    assert_eq!(in_one_layer, a, "the same tables, the same two sites");

    // A new owner of the same names: another store generation, nothing shared.
    let (other_weights, other_mapped) = routed_weights(2);
    let other = engine
        .load_weights(other_weights, other_mapped, None)
        .unwrap();
    let entry_c = engine.add_entry(other, &forward).unwrap();
    let c = identities(&mut engine, other, entry_c);
    assert_eq!(c.len(), 2);
    for (new, old) in c.iter().zip(&a) {
        assert_ne!(
            new, old,
            "a same-named weight of another owner is another site"
        );
    }
}

/// A [`Recorder`] whose `n`th host write after arming fails: a refill that dies between rows.
#[derive(Default)]
struct FailingWrites {
    inner: Recorder,
    /// Writes still allowed before the failing one; `None` is disarmed.
    until_failure: Option<usize>,
}

#[derive(Debug)]
struct WriteFault;

impl std::fmt::Display for WriteFault {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("injected write fault")
    }
}

impl std::error::Error for WriteFault {}

impl Device for FailingWrites {
    type Buffer = usize;
    type Kernel = ();
    type Recording = ();
    type Error = WriteFault;

    fn memory_topology(&self) -> poot_target::MemoryTopology {
        poot_target::MemoryTopology::unmeasured(poot_target::MemoryDomain::Host)
    }

    fn copy_mechanism(&mut self) -> CopyMechanism<'_, WriteFault> {
        CopyMechanism::Native
    }

    fn backend_name(&self) -> &'static str {
        "fake"
    }

    fn target(&self) -> poot_graph_plan::Target {
        self.inner.target()
    }
    fn memory(&self) -> Vec<(BufferRole, poot_runtime_common::MemoryCounterSnapshot)> {
        self.inner.memory()
    }
    fn allocate(
        &mut self,
        role: BufferRole,
        storage: BufferStorage,
        elems: usize,
    ) -> Result<usize, WriteFault> {
        Ok(self.inner.allocate(role, storage, elems).unwrap())
    }
    fn view(&self, buffer: &usize, storage: BufferStorage) -> Result<usize, Self::Error> {
        Ok(self.inner.view(buffer, storage).unwrap())
    }
    fn buffer_elems(&self, buffer: &usize) -> usize {
        self.inner.buffer_elems(buffer)
    }
    fn load_kernel(
        &mut self,
        _key: &str,
        _kernel: poot_codegen::CompiledKernel,
    ) -> Result<(), WriteFault> {
        Ok(())
    }
    fn begin(&mut self) -> Result<(), WriteFault> {
        Ok(())
    }
    fn dispatch(&mut self, _d: DeviceDispatch<'_, Self>) -> Result<(), WriteFault> {
        Ok(())
    }
    fn copy(&mut self, _src: &usize, _src_offset: u64, _dst: &usize) -> Result<(), WriteFault> {
        Ok(())
    }
    fn finish(&mut self) -> Result<(), WriteFault> {
        Ok(())
    }
    fn replay(&mut self, _recording: &()) -> Result<(), WriteFault> {
        Ok(())
    }
    fn write_with(
        &mut self,
        dst: &usize,
        offset: usize,
        len: usize,
        fill: &mut dyn FnMut(std::ops::Range<usize>, &mut [u8]),
    ) -> Result<(), WriteFault> {
        match &mut self.until_failure {
            Some(0) => {
                self.until_failure = None;
                return Err(WriteFault);
            }
            Some(left) => *left -= 1,
            None => {}
        }
        self.inner.write_with(dst, offset, len, fill).unwrap();
        Ok(())
    }
    fn read(&mut self, _src: &usize, _out: &mut [u8]) -> Result<(), WriteFault> {
        Ok(())
    }
    fn synchronize(&mut self) -> Result<(), WriteFault> {
        Ok(())
    }
    fn device_time(&self) -> DeviceTime {
        DeviceTime::Unknown
    }
    fn abort(&mut self) -> Result<(), WriteFault> {
        Ok(())
    }
}

struct FixedHost(crate::SyncWrites);

impl HostSync for FixedHost {
    fn sync(
        &mut self,
        _point: &poot_graph_plan::staged::SyncPoint,
        _reads: &crate::SyncReads,
    ) -> Result<crate::SyncWrites, ExecError> {
        Ok(self.0.clone())
    }
}

/// SC-006: a refill that fails after some of its row writes publishes no map, the executable
/// refuses the next step, and after a complete reset the same refill writes exactly what a fresh
/// engine writes for it.
///
/// Mutation: in `apply_sync_writes` write the map before the rows; the failed refill has already
/// published the new mapping and this row goes red.
#[test]
fn a_refill_that_fails_midway_publishes_no_map_and_needs_a_complete_reset() {
    let fill = crate::SyncWrites {
        rows: (0..POOL)
            .map(|row| crate::RowFill {
                table: 0,
                first_row: row,
                experts: vec![row + 1],
            })
            .collect(),
        map: Some(vec![-1, 0, 1, 2, -1, -1]),
    };
    let map_bytes: Vec<u8> = fill
        .map
        .as_ref()
        .unwrap()
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let load = || {
        let mut engine = Engine::new(FailingWrites::default());
        let compiled = {
            // Compile on a recorder-shaped target: the wrapper reports the recorder's.
            poot_graph_plan::test_support::compile_placed(
                &routed_decode(1),
                engine.device().target(),
                ExpertPlacement::Pooled {
                    slots_per_layer: POOL,
                },
                &CompileOptions::new(poot_graph_plan::CompileLimits::STANDARD),
            )
            .expect("the routed fixture pools")
        };
        let (weights, mapped) = routed_weights(1);
        let exe = engine.load_weights(weights, mapped, None).unwrap();
        let entry = engine.add_entry(exe, &compiled).unwrap();
        (engine, exe, entry)
    };
    let step = |engine: &mut Engine<FailingWrites>, exe, entry, host: &mut dyn HostSync| {
        let bytes: Vec<u8> = (0..WIDTH)
            .flat_map(|i| (i as f32 + 0.5).to_le_bytes())
            .collect();
        let mut inputs = StepInputs::new();
        inputs.push(
            SlotKey::new(Slot::Activation, Some("x")),
            &[1, 1, WIDTH],
            poot_tensor::HostView::new(DType::F32, WIDTH, &bytes).unwrap(),
        );
        engine.step(exe, entry, &inputs, host).map(|_| ())
    };
    let writes_of = |engine: &Engine<FailingWrites>| -> Vec<Vec<u8>> {
        engine
            .device()
            .inner
            .writes
            .iter()
            .map(|(_, bytes)| bytes.clone())
            .collect()
    };

    // The reference: a fresh engine, an unfailing refill.
    let (mut fresh, exe, entry) = load();
    let before = writes_of(&fresh).len();
    step(&mut fresh, exe, entry, &mut FixedHost(fill.clone())).unwrap();
    let reference: Vec<Vec<u8>> = writes_of(&fresh)[before..].to_vec();

    // The failing run: the step's input write, the first row, then the second row fails.
    let (mut engine, exe, entry) = load();
    engine.device_mut().until_failure = Some(2);
    let before = writes_of(&engine).len();
    let failed = step(&mut engine, exe, entry, &mut FixedHost(fill.clone()));
    assert!(
        matches!(failed, Err(ExecError::Device(_))),
        "got {failed:?}"
    );
    let landed: Vec<Vec<u8>> = writes_of(&engine)[before..].to_vec();
    assert!(
        !landed.contains(&map_bytes),
        "the map of a refill that did not complete was published"
    );
    assert!(matches!(
        step(
            &mut engine,
            exe,
            entry,
            &mut FixedHost(crate::SyncWrites::default())
        ),
        Err(ExecError::NeedsReset(_))
    ));

    // A complete reset, then the same refill, lands what a fresh engine lands.
    engine.reset_state(exe, StateScope::All).unwrap();
    let before = writes_of(&engine).len();
    step(&mut engine, exe, entry, &mut FixedHost(fill)).unwrap();
    assert_eq!(writes_of(&engine)[before..].to_vec(), reference);
}

/// A device that keeps what each buffer was last written and logs the buffer indices it frees,
/// so residency rows read an upload's bytes back through a production step output and observe
/// when an upload is released.
#[derive(Default)]
struct Resident {
    /// When set, `replay` fails: the step's transaction marks its executable `NeedsReset`, so a
    /// later `unload` retires the executable instead of dropping it.
    fail_replay: Arc<std::sync::atomic::AtomicBool>,
    /// When set, `abort` fails too: the engine cannot prove the device reusable.
    fail_abort: bool,
    roles: Vec<BufferRole>,
    contents: Vec<Vec<u8>>,
    freed: Arc<std::sync::Mutex<Vec<usize>>>,
}

#[derive(Debug)]
struct Fault(&'static str);

impl std::fmt::Display for Fault {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.0)
    }
}

impl std::error::Error for Fault {}

struct Held {
    index: usize,
    freed: Arc<std::sync::Mutex<Vec<usize>>>,
}

impl Drop for Held {
    fn drop(&mut self) {
        self.freed.lock().unwrap().push(self.index);
    }
}

impl Device for Resident {
    type Buffer = Held;
    type Kernel = ();
    type Recording = ();
    type Error = Fault;

    fn memory_topology(&self) -> poot_target::MemoryTopology {
        poot_target::MemoryTopology::unmeasured(poot_target::MemoryDomain::Host)
    }

    fn copy_mechanism(&mut self) -> CopyMechanism<'_, Fault> {
        CopyMechanism::Native
    }

    fn backend_name(&self) -> &'static str {
        "fake"
    }

    fn target(&self) -> poot_graph_plan::Target {
        poot_graph_plan::Target::Gpu {
            backend: Backend::SpirvVulkan,
            caps: poot_test_util::device_caps::wgpu_rdna3_igpu(),
        }
    }
    fn memory(&self) -> Vec<(BufferRole, poot_runtime_common::MemoryCounterSnapshot)> {
        Vec::new()
    }
    fn allocate(
        &mut self,
        role: BufferRole,
        storage: BufferStorage,
        elems: usize,
    ) -> Result<Held, Fault> {
        self.roles.push(role);
        self.contents
            .push(vec![0; elems * storage.element().byte_width()]);
        Ok(Held {
            index: self.contents.len() - 1,
            freed: Arc::clone(&self.freed),
        })
    }
    fn view(&self, buffer: &Held, _storage: BufferStorage) -> Result<Held, Fault> {
        Ok(Held {
            index: buffer.index,
            freed: Arc::clone(&self.freed),
        })
    }
    fn buffer_elems(&self, _buffer: &Held) -> usize {
        // This fake keeps no storage, so it states no bound: the length check passes every dispatch.
        usize::MAX
    }
    fn load_kernel(
        &mut self,
        _key: &str,
        _kernel: poot_codegen::CompiledKernel,
    ) -> Result<(), Fault> {
        Ok(())
    }
    fn begin(&mut self) -> Result<(), Fault> {
        Ok(())
    }
    fn dispatch(&mut self, _d: DeviceDispatch<'_, Self>) -> Result<(), Fault> {
        Ok(())
    }
    fn copy(&mut self, _src: &Held, _src_offset: u64, _dst: &Held) -> Result<(), Fault> {
        Ok(())
    }
    fn finish(&mut self) -> Result<(), Fault> {
        Ok(())
    }
    fn replay(&mut self, _recording: &()) -> Result<(), Fault> {
        if self.fail_replay.load(std::sync::atomic::Ordering::Relaxed) {
            return Err(Fault("injected replay fault"));
        }
        Ok(())
    }
    fn write_with(
        &mut self,
        dst: &Held,
        offset: usize,
        len: usize,
        fill: &mut dyn FnMut(std::ops::Range<usize>, &mut [u8]),
    ) -> Result<(), Fault> {
        assert_eq!(offset, 0, "this fake holds whole-buffer writes only");
        let mut bytes = vec![0u8; len];
        fill(0..len, &mut bytes);
        self.contents[dst.index] = bytes;
        Ok(())
    }
    fn read(&mut self, src: &Held, out: &mut [u8]) -> Result<(), Fault> {
        out.copy_from_slice(&self.contents[src.index][..out.len()]);
        Ok(())
    }
    fn synchronize(&mut self) -> Result<(), Fault> {
        Ok(())
    }
    fn device_time(&self) -> DeviceTime {
        DeviceTime::Unknown
    }
    fn abort(&mut self) -> Result<(), Fault> {
        if self.fail_abort {
            return Err(Fault("injected abort fault"));
        }
        Ok(())
    }
}

/// A log sink a row reads back.
#[derive(Clone, Default)]
struct CapturedLog(Arc<std::sync::Mutex<Vec<u8>>>);

impl std::io::Write for CapturedLog {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.0.lock().unwrap().extend_from_slice(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// POOT-1659: when the device cannot abort a failed step, the step still answers with its own error, the
/// engine is poisoned, and the abort's error is logged. The abort can be the first call to see what the
/// device did, and nothing else carries what it said. Mutation: test `self.device.abort().is_err()` in
/// `abort_after_failure` and log nothing; the log holds no abort error.
#[test]
fn a_failed_abort_is_logged_and_poisons_the_engine() {
    let mut engine = Engine::new(Resident {
        fail_abort: true,
        ..Resident::default()
    });
    let base = base_store();
    let (store, _) = adapter_store(&base, 2);
    let (exe, lora, _) = adapter(&mut engine, store);
    engine
        .device()
        .fail_replay
        .store(true, std::sync::atomic::Ordering::Relaxed);

    let log = CapturedLog::default();
    let writer = log.clone();
    let subscriber = tracing_subscriber::fmt()
        .with_ansi(false)
        .with_writer(move || writer.clone())
        .finish();
    let failed = tracing::subscriber::with_default(subscriber, || {
        engine.step(exe, lora, &StepInputs::new(), &mut NoSync)
    });

    let Err(ExecError::Device(step)) = failed else {
        panic!("the step answers with its own error");
    };
    assert_eq!(
        std::error::Error::source(&step).map(ToString::to_string),
        Some("injected replay fault".to_string())
    );
    let logged = String::from_utf8(log.0.lock().unwrap().clone()).unwrap();
    assert!(
        logged.contains("injected abort fault"),
        "the abort's error must be logged, got {logged:?}"
    );
    assert!(matches!(
        engine.step(exe, lora, &StepInputs::new(), &mut NoSync),
        Err(ExecError::Poisoned)
    ));
}

/// A graph whose output is the F32 `[N, K]` const `name` itself, so a step's output reads that
/// const's resident upload back.
fn identity_of(name: &str) -> Graph {
    let b = Builder::for_tests();
    let w = b.constant(name, TensorType::f32(vec![N, K])).unwrap();
    b.finish(w).unwrap()
}

fn compile_resident(engine: &Engine<Resident>, g: &Graph) -> StagedProgram {
    poot_graph_plan::test_support::compile_single(
        &g.clone(),
        engine.device().target(),
        &CompileOptions::new(poot_graph_plan::CompileLimits::STANDARD),
    )
    .expect("the fixture compiles")
}

fn bytes_of(entry: &WeightEntry) -> Vec<u8> {
    let WeightEntry::Dense(dense) = entry else {
        unreachable!()
    };
    dense.bytes().as_slice().to_vec()
}

/// The base store every adapter shares, and one adapter store: the base entry shared plus its own
/// `lora` entry (the same name and shape in every adapter, different bytes per `seed`).
fn base_store() -> Arc<WeightStore> {
    store(vec![("base", f32_entry(vec![N, K], 1))])
}

fn adapter_store(base: &WeightStore, seed: u32) -> (Arc<WeightStore>, Vec<u8>) {
    let lora = f32_entry(vec![N, K], seed);
    let bytes = bytes_of(&lora);
    let mut builder = WeightStore::builder();
    builder.extend_from(base).unwrap();
    builder.insert("lora", lora).unwrap();
    (Arc::new(builder.build()), bytes)
}

/// A step's output: the const the entry's graph reads back.
fn output(engine: &mut Engine<Resident>, exe: ExecutableId, entry: EntryId) -> Vec<u8> {
    engine
        .step(exe, entry, &StepInputs::new(), &mut NoSync)
        .unwrap()
        .read()
        .unwrap()
}

/// One adapter executable over `store`: an entry reading `lora` and an entry reading `base`.
fn adapter(
    engine: &mut Engine<Resident>,
    store: Arc<WeightStore>,
) -> (ExecutableId, EntryId, EntryId) {
    let mut names = ConstWeights::new(&store);
    let lora = compile_resident(engine, &names.graph(&identity_of("lora")));
    let base = compile_resident(engine, &names.graph(&identity_of("base")));
    let exe = engine
        .load_weights(Arc::clone(&store), Arc::new(names.map()), None)
        .unwrap();
    let lora = engine.add_entry(exe, &lora).unwrap();
    let base = engine.add_entry(exe, &base).unwrap();
    (exe, lora, base)
}

/// SC-007: adapter A binds, then adapter B with the same names and shapes and other bytes, then a
/// retained A entry replays. Each matches its own bytes, B never reads A's upload, and binding B
/// uploads only B's own weight (the shared base is not uploaded again).
///
/// Mutation: in `StoreGeneration::next`, return one generation for every payload (omit the
/// generation from residency identity); B's `lora` binds A's upload and this row goes red.
#[test]
fn a_second_adapter_with_the_same_names_never_reads_the_first_adapters_bytes() {
    let mut engine = Engine::new(Resident::default());
    let base = base_store();
    let base_bytes = bytes_of(base.get("base").unwrap());
    let (store_a, lora_a) = adapter_store(&base, 2);
    let (store_b, lora_b) = adapter_store(&base, 3);
    let (a, a_lora, a_base) = adapter(&mut engine, store_a);
    let after_a = weight_uploads(&engine).len();
    assert_eq!(after_a, 2, "A uploads the base and its lora");
    let (b, b_lora, b_base) = adapter(&mut engine, store_b);
    assert_eq!(
        weight_uploads(&engine).len() - after_a,
        1,
        "binding B uploads only B's lora, not the shared base"
    );

    assert_eq!(
        output(&mut engine, b, b_lora),
        lora_b,
        "B reads its own bytes"
    );
    assert_eq!(output(&mut engine, b, b_base), base_bytes);
    assert_eq!(
        output(&mut engine, a, a_lora),
        lora_a,
        "the retained A entry replays its own bytes after B bound"
    );
    assert_eq!(output(&mut engine, a, a_base), base_bytes);
}

/// The allocation indices of every weight upload, in order.
fn weight_uploads(engine: &Engine<Resident>) -> Vec<usize> {
    let roles = &engine.device().roles;
    (0..roles.len())
        .filter(|&i| roles[i] == BufferRole::Weight)
        .collect()
}

/// The weight uploads released so far (activation and state buffers are not counted).
fn freed(engine: &Engine<Resident>) -> Vec<usize> {
    let roles = &engine.device().roles;
    let mut freed = engine.device().freed.lock().unwrap().clone();
    freed.retain(|&i| roles[i] == BufferRole::Weight);
    freed.sort_unstable();
    freed
}

/// SC-008: two adapters live at once, each with two entries, over a shared base. The same-named
/// `lora` payloads are two generations and stay distinct; the base counts once; two row views of
/// one fused entry are two uploads of their own rows. Removing an entry releases no upload, and an
/// upload is released only when its last executable unloads (base after both adapters).
///
/// Mutation: in `WeightResidency::upload`, leak one extra `Arc` of each new upload
/// (`std::mem::forget(Arc::clone(&resident))`, a residency that outlives its executables); no
/// upload is ever released and the release assertions go red.
#[test]
fn shared_base_uploads_count_once_and_each_generation_stays_distinct_and_live() {
    let mut engine = Engine::new(Resident::default());
    let base = base_store();
    let (store_a, lora_a) = adapter_store(&base, 2);
    let (store_b, lora_b) = adapter_store(&base, 3);
    let (a, a_lora, _) = adapter(&mut engine, store_a);
    let (b, b_lora, b_base) = adapter(&mut engine, store_b);
    let uploads = weight_uploads(&engine);
    assert_eq!(uploads.len(), 3, "one base shared, two distinct loras");

    // Interleaved steps across both retained executables.
    for _ in 0..2 {
        assert_eq!(output(&mut engine, a, a_lora), lora_a);
        assert_eq!(output(&mut engine, b, b_lora), lora_b);
    }

    // Removing an entry releases no upload: the executable still holds its weights, and a
    // pending recording of the entry may still read them.
    engine.remove_entry(b, b_base).unwrap();
    assert_eq!(freed(&engine), Vec::<usize>::new());

    // Uploads are in bind order: A's lora, the shared base, B's lora. A's unload releases A's
    // lora only: the base is still B's.
    engine.unload(a).unwrap();
    let a_lora_upload = uploads[0];
    assert_eq!(freed(&engine), vec![a_lora_upload]);
    assert_eq!(output(&mut engine, b, b_lora), lora_b);

    // B's unload releases the rest.
    engine.unload(b).unwrap();
    assert_eq!(freed(&engine), uploads);
}

/// SC-008 (views): two ids viewing different row runs of one fused payload are two uploads, each
/// holding exactly its own rows, and a second executable over the same store shares both.
///
/// Mutation: in `WeightResidency::upload`, build `ResidencyKey::runs` with an empty byte range for
/// every run; both views collapse to the first upload and this row goes red.
#[test]
fn distinct_row_views_of_one_payload_are_distinct_uploads_shared_across_executables() {
    let fused = f32_entry(vec![2 * N, K], 4);
    let bytes = bytes_of(&fused);
    let rows = |r: Range<usize>| bytes[r.start * K * 4..r.end * K * 4].to_vec();
    let weights = store(vec![("qkv", fused)]);
    let mapped = map(
        &weights,
        vec![
            (
                id(Q),
                WeightView::RowRange {
                    key: "qkv".into(),
                    rows: 0..N,
                },
            ),
            (
                id(KR),
                WeightView::RowRange {
                    key: "qkv".into(),
                    rows: N..2 * N,
                },
            ),
        ],
    );
    let mut engine = Engine::new(Resident::default());
    let bind = |engine: &mut Engine<Resident>| {
        let exe = engine
            .load_weights(Arc::clone(&weights), Arc::clone(&mapped), None)
            .unwrap();
        let entries: Vec<EntryId> = [Q, KR]
            .into_iter()
            .map(|role| {
                let program = compile_resident(engine, &identity_of(&id(role).const_name()));
                engine.add_entry(exe, &program).unwrap()
            })
            .collect();
        (exe, entries)
    };
    let (first, entries) = bind(&mut engine);
    assert_eq!(weight_uploads(&engine).len(), 2, "one upload per row view");
    assert_eq!(output(&mut engine, first, entries[0]), rows(0..N));
    assert_eq!(output(&mut engine, first, entries[1]), rows(N..2 * N));
    let (second, entries) = bind(&mut engine);
    assert_eq!(
        weight_uploads(&engine).len(),
        2,
        "a second executable over the same payload shares both"
    );
    assert_eq!(output(&mut engine, second, entries[1]), rows(N..2 * N));
}

/// SC-009: two retained entries on distinct adapter generations over a shared base. Replacing
/// one (unload, then a new adapter of the same names and shapes) changes neither the other's
/// output nor its resources: nothing the retained adapter holds is freed, and the replacement
/// reads its own bytes.
///
/// Mutation: in `StoreGeneration::next`, return one generation for every payload (residency by
/// logical name) and, on a residency hit in `WeightResidency::upload`, overwrite the resident
/// bytes with the new binding's; the replacement and the retained entry no longer read their
/// own bytes and this row goes red.
#[test]
fn replacing_one_adapter_changes_neither_the_retained_entry_nor_its_resources() {
    let mut engine = Engine::new(Resident::default());
    let base = base_store();
    let base_bytes = bytes_of(base.get("base").unwrap());
    let (store_a, lora_a) = adapter_store(&base, 2);
    let (store_b, lora_b) = adapter_store(&base, 3);
    let (a, _, _) = adapter(&mut engine, store_a);
    let (b, b_lora, b_base) = adapter(&mut engine, store_b);
    let uploads = weight_uploads(&engine);
    assert_eq!(uploads.len(), 3);
    assert_ne!(lora_a, lora_b);

    engine.unload(a).unwrap();
    let (store_c, lora_c) = adapter_store(&base, 5);
    let (c, c_lora, c_base) = adapter(&mut engine, store_c);

    assert_eq!(
        output(&mut engine, c, c_lora),
        lora_c,
        "the replacement reads its own bytes"
    );
    assert_eq!(output(&mut engine, c, c_base), base_bytes);
    assert_eq!(
        output(&mut engine, b, b_lora),
        lora_b,
        "the retained entry is unchanged"
    );
    assert_eq!(output(&mut engine, b, b_base), base_bytes);
    let freed = freed(&engine);
    assert!(
        !freed.contains(&uploads[1]) && !freed.contains(&uploads[2]),
        "B's uploads (base {}, lora {}) stay live; freed {freed:?}",
        uploads[1],
        uploads[2]
    );
}

/// SC-008 (pending completion): an executable whose step failed holds work the device has not
/// proven complete, so `unload` defers it. Its uploads are not freed at `unload`, only when a
/// later successful `synchronize` drains the pending release; a base shared with a live
/// executable is never freed, and the drained upload's residency entry is pruned.
///
/// Mutation: in `Executables::unload`, drop the executable instead of retiring it; A's upload is
/// freed at `unload` and this row goes red. Second mutation: drop the `residency.release_unused()`
/// after `executables.release_retired()` in `Execution::complete`; the drained upload's residency entry
/// lingers and the last assertion goes red.
#[test]
fn an_unloaded_executable_with_pending_work_keeps_its_uploads_until_synchronize() {
    let mut engine = Engine::new(Resident::default());
    let base = base_store();
    let (store_a, lora_a) = adapter_store(&base, 2);
    let (store_b, lora_b) = adapter_store(&base, 3);
    let (a, a_lora, _) = adapter(&mut engine, store_a);
    let (b, b_lora, _) = adapter(&mut engine, store_b);
    let uploads = weight_uploads(&engine);
    assert_eq!(output(&mut engine, a, a_lora), lora_a);

    engine
        .device()
        .fail_replay
        .store(true, std::sync::atomic::Ordering::Relaxed);
    assert!(
        matches!(
            engine.step(a, a_lora, &StepInputs::new(), &mut NoSync),
            Err(ExecError::Device(_))
        ),
        "the injected replay fault fails the step and marks A for reset"
    );
    engine
        .device()
        .fail_replay
        .store(false, std::sync::atomic::Ordering::Relaxed);

    engine.unload(a).unwrap();
    assert_eq!(
        freed(&engine),
        Vec::<usize>::new(),
        "A's completion is not proven: nothing it holds is freed at unload"
    );
    assert_eq!(engine.residency.tracked_uploads(), 3);

    // B's successful step synchronizes the device: the pending release drains.
    assert_eq!(output(&mut engine, b, b_lora), lora_b);
    assert_eq!(
        freed(&engine),
        vec![uploads[0]],
        "A's lora is freed once synchronize proves completion; the base stays B's"
    );
    assert_eq!(
        engine.residency.tracked_uploads(),
        2,
        "the drained upload's residency entry is pruned"
    );
}

/// POOT-1731: a dense BF16 `Slot::Activation` and a BF16 carried state row bind their host bytes verbatim, while a
/// BF16 slot planned in `BufferStorage::bf16_packed()` (a weight-bytes carrier slot read only by `Cast -> F32`) is
/// refused at `step` with `BindError::Storage` naming the planned storage - never `BindError::Lane` (`"expected
/// BF16, got BF16"`), which remains the refusal for a wrong-dtype view.
///
/// Mutation: in `binder::check_input`, drop the `!lanes::lane_holds_host` check (the packed slot binds unpadded
/// bytes) or return `BindError::Lane` from it; the `BindError::Storage` assertion goes red.
#[test]
fn a_packed_slot_is_refused_by_its_planned_storage_not_its_dtype_lane() {
    use poot_graph_ir::{Outputs, OwnedSlot, StateRole};
    use poot_tensor::HostTensor;

    const PACKED_SLOT: OwnedSlot = OwnedSlot::new("packedbf16", true, |_, _| None);

    let mut engine = Engine::new(Recorder::default());
    let empty = store(vec![]);
    let exe = engine
        .load_weights(Arc::clone(&empty), map(&empty, vec![]), None)
        .unwrap();

    // 1. Dense BF16 activation slot and carried state row bind verbatim at an odd element count.
    let b_dense = Builder::for_tests();
    let x_dense = b_dense
        .slot_named(
            Slot::Activation,
            "x",
            TensorType::new(vec![3, 5], DType::BF16),
        )
        .unwrap();
    let s_dense = b_dense
        .state_input(
            "s",
            TensorType::new(vec![3, 5], DType::BF16),
            StateRole::Recurrent,
        )
        .unwrap();
    let reshaped = b_dense.reshape(x_dense, vec![3, 5]).unwrap();
    let g_dense = b_dense
        .finish(Outputs::new(reshaped).with_state(&[(s_dense, reshaped)]))
        .unwrap();
    let entry_dense = engine.add_entry(exe, &compile(&engine, &g_dense)).unwrap();

    let row1 = HostTensor::bf16(vec![5], vec![0x3f80, 0xc000, 0x4040, 0x3f00, 0x477f]);
    let writes_before_state = engine.device().writes.len();
    engine
        .write_state_range(exe, "s", 1, 0, row1.view())
        .unwrap();
    assert_eq!(engine.device().writes.len(), writes_before_state + 1);
    assert_eq!(engine.device().write_offsets[writes_before_state], 5 * 2);
    assert_eq!(
        engine.device().writes[writes_before_state].1,
        row1.view().bytes()
    );

    let dense_shape = [3usize, 5];
    let x_tensor = HostTensor::bf16(vec![3, 5], (0..15u16).map(|i| 0x3c00 + i).collect());
    let mut dense_in = StepInputs::new();
    dense_in.push(
        SlotKey::new(Slot::Activation, Some("x")),
        &dense_shape,
        x_tensor.view(),
    );
    let out = engine
        .step(exe, entry_dense, &dense_in, &mut NoSync)
        .unwrap()
        .to_host()
        .unwrap();
    assert_eq!(out.dtype(), DType::BF16);
    assert_eq!(out.shape(), &[3, 5]);

    // 2. Packed BF16 slot refuses with `BindError::Storage` naming `Bf16 (I32, bf16-packed)` and writes nothing.
    let b_packed = Builder::for_tests();
    let x_packed = b_packed
        .slot_named(
            Slot::Owned(PACKED_SLOT),
            "x",
            TensorType::new(vec![17], DType::BF16),
        )
        .unwrap();
    let widened = b_packed.cast(x_packed, DType::F32).unwrap();
    let g_packed = b_packed.finish(widened).unwrap();
    let entry_packed = engine.add_entry(exe, &compile(&engine, &g_packed)).unwrap();

    let key = SlotKey::new(Slot::Owned(PACKED_SLOT), Some("x"));
    let packed_shape = [17usize];
    let writes_before = engine.device().writes.len();
    let packed_tensor = HostTensor::bf16(vec![17], vec![0x3f80; 17]);
    let mut step_packed = StepInputs::new();
    step_packed.push(key.clone(), &packed_shape, packed_tensor.view());
    let err = engine
        .step(exe, entry_packed, &step_packed, &mut NoSync)
        .err()
        .expect("unencoded host slice must be refused for a bf16_packed slot");
    assert_eq!(
        engine.device().writes.len(),
        writes_before,
        "a refused slot bind writes nothing"
    );
    let msg = err.to_string();
    assert!(
        msg.contains("Bf16 (I32, bf16-packed)") && !msg.contains("expected BF16, got BF16"),
        "unexpected error text: {msg}"
    );
    match err {
        ExecError::Bind(b) => match *b {
            BindError::Storage {
                key: got_key,
                dtype,
                storage,
            } => {
                assert_eq!(got_key, key);
                assert_eq!(dtype, DType::BF16);
                assert_eq!(storage, BufferStorage::bf16_packed());
            }
            other => panic!("expected BindError::Storage, got {other:?}"),
        },
        other => panic!("expected ExecError::Bind, got {other}"),
    }

    // Wrong dtype on the same packed slot still yields `BindError::Lane`.
    let wrong_f32 = HostTensor::f32(vec![17], vec![1.0; 17]);
    let mut step_wrong = StepInputs::new();
    step_wrong.push(key, &packed_shape, wrong_f32.view());
    let wrong_err = engine
        .step(exe, entry_packed, &step_wrong, &mut NoSync)
        .err()
        .unwrap();
    assert!(
        matches!(
            &wrong_err,
            ExecError::Bind(b)
                if matches!(
                    &**b,
                    BindError::Lane {
                        expected: DType::BF16,
                        got: DType::F32,
                        ..
                    }
                )
        ),
        "{wrong_err}"
    );
}
