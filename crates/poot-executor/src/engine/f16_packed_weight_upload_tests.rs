use super::*;
use crate::Executor;
use crate::device::DeviceTime;
use crate::device::{CopyMechanism, DeviceDispatch, WeightUpload};
use poot_graph_ir::TensorType;
use poot_graph_ir::{Builder, MatmulPrecision};
use poot_graph_plan::CompileOptions;
use poot_quant::StoredBytes;
use poot_quant::weights::{DenseWeight, WeightEntry};
use poot_runtime_common::BufferRole;
use poot_target::Backend;
use poot_target::BufferStorage;
use poot_weights::{AttnRole, FfnRole, WeightId, WeightMap, WeightRole, WeightView};

const PROJECTION_INPUT: WeightId = WeightId::layer(0, WeightRole::Attn(AttnRole::Q));
const PROJECTION_WEIGHT: WeightId = WeightId::layer(0, WeightRole::Ffn(FfnRole::Gate));

/// Records every allocation (role, storage, native elements) and every write, by buffer index.
#[derive(Default)]
struct UploadRecorder {
    allocations: Vec<(BufferRole, BufferStorage, usize)>,
    writes: Vec<(usize, Vec<u8>)>,
    upload: WeightUpload,
    /// The device's memory is the host's RAM ([`Device::unified_memory`]).
    unified: bool,
    /// Runs once the device has the destination and before the first stored byte is read into it:
    /// the instant between a load's validation and its upload.
    before_fill: Option<Box<dyn FnMut()>>,
}

impl Device for UploadRecorder {
    type Buffer = usize;
    type Kernel = ();
    type Recording = ();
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

    fn unified_memory(&self) -> bool {
        self.unified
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
    ) -> Result<usize, std::convert::Infallible> {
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
        Ok(())
    }
    fn dispatch(&mut self, _d: DeviceDispatch<'_, Self>) -> Result<(), std::convert::Infallible> {
        Ok(())
    }
    fn copy(
        &mut self,
        _src: &usize,
        _src_offset: u64,
        _dst: &usize,
    ) -> Result<(), std::convert::Infallible> {
        Ok(())
    }
    fn finish(&mut self) -> Result<(), std::convert::Infallible> {
        Ok(())
    }
    fn replay(&mut self, _recording: &()) -> Result<(), std::convert::Infallible> {
        Ok(())
    }
    fn write_with(
        &mut self,
        dst: &usize,
        offset: usize,
        len: usize,
        fill: &mut dyn FnMut(std::ops::Range<usize>, &mut [u8]),
    ) -> Result<(), std::convert::Infallible> {
        if let Some(before_fill) = &mut self.before_fill {
            before_fill();
        }
        let mut bytes = vec![0u8; len];
        fill(offset..offset + len, &mut bytes);
        self.writes.push((*dst, bytes));
        Ok(())
    }
    fn read(&mut self, _src: &usize, _out: &mut [u8]) -> Result<(), std::convert::Infallible> {
        Ok(())
    }
    fn synchronize(&mut self) -> Result<(), std::convert::Infallible> {
        Ok(())
    }
    fn device_time(&self) -> DeviceTime {
        DeviceTime::Unknown
    }
    fn abort(&mut self) -> Result<(), std::convert::Infallible> {
        Ok(())
    }
}

/// `N * K` is odd, so the last packed word carries one element and a zero pad.
const N: usize = 5;
const K: usize = 7;

/// `matmul(x, transpose(w))` with `w` an F16 `[N, K]` const holding `w_bits`, compiled for the recorder's
/// target and added as an entry over a store holding both consts.
fn add_projection(
    engine: &mut Engine<UploadRecorder>,
    w_bits: &[u16],
) -> Result<EntryId, ExecError> {
    add_projection_declared(engine, w_bits, DType::F16, DType::F16)
}

/// [`add_projection`] where the graph declares `w` as `declared` while the store holds `w_bits` as `stored`.
fn add_projection_declared(
    engine: &mut Engine<UploadRecorder>,
    w_bits: &[u16],
    stored: DType,
    declared: DType,
) -> Result<EntryId, ExecError> {
    let store = projection_store(w_bits, stored, StoredBytes::from);
    load_projection(engine, store, declared, MatmulPrecision::Exact)
}

/// The projection's store: an f32 input and a weight of `stored` dtype holding `w_bits`, each tensor's
/// bytes owned through `own` (heap bytes, or a view of a mapped file).
fn projection_store(
    w_bits: &[u16],
    stored: DType,
    mut own: impl FnMut(Vec<u8>) -> StoredBytes,
) -> Arc<WeightStore> {
    let x_bytes: Vec<u8> = (0..4 * K).flat_map(|i| (i as f32).to_le_bytes()).collect();
    let w_bytes: Vec<u8> = w_bits.iter().flat_map(|b| b.to_le_bytes()).collect();
    let mut store = WeightStore::builder();
    for (id, dtype, shape, bytes) in [
        (PROJECTION_INPUT, DType::F32, vec![4, K], x_bytes),
        (PROJECTION_WEIGHT, stored, vec![N, K], w_bytes),
    ] {
        store
            .insert(
                id.const_name(),
                WeightEntry::Dense(DenseWeight::try_new(dtype, shape, own(bytes)).unwrap()),
            )
            .unwrap();
    }
    Arc::new(store.build())
}

/// Load the projection graph over `store` into `engine`, declaring `w` as `declared`, its products at
/// `precision`.
fn load_projection(
    engine: &mut Engine<UploadRecorder>,
    store: Arc<WeightStore>,
    declared: DType,
    precision: MatmulPrecision,
) -> Result<EntryId, ExecError> {
    let b = Builder::for_tests();
    let x = b
        .constant(&PROJECTION_INPUT.const_name(), TensorType::f32(vec![4, K]))
        .unwrap();
    let w = b
        .constant(
            &PROJECTION_WEIGHT.const_name(),
            TensorType::new(vec![N, K], declared),
        )
        .unwrap();
    let out = b.matmul(x, b.transpose(w, vec![1, 0]).unwrap()).unwrap();
    let g = b.finish(out).unwrap();
    let mut weights = WeightMap::builder(&store);
    for id in [PROJECTION_INPUT, PROJECTION_WEIGHT] {
        weights
            .map(id, WeightView::Stored(id.const_name().into()))
            .unwrap();
    }
    let weights = weights.build();
    let program = poot_graph_plan::test_support::compile_single(
        &g,
        engine.device().target(),
        &CompileOptions {
            declare_precision: true,
            ..CompileOptions::new(poot_graph_plan::CompileLimits::STANDARD)
                .with_matmul_precision(precision)
        },
    )
    .expect("the projection compiles");
    let exe = engine.load_weights(store, Arc::new(weights))?;
    engine.add_entry(exe, &program)
}

const VOCAB: usize = 11;

/// A tied language-model head over one stored tensor `t`: the embedding gathered by token and the head
/// contraction over `h`, both ids viewing `t` (so the planner keeps the embedding a device constant, an
/// untied one would be hosted), compiled under each of `precisions` in turn (every program declares the
/// precision the policy admits, so a `Narrow` head narrows) and added as an entry of one engine over one
/// store. Returns the engine's weight allocations and the bytes the store served.
fn add_tied_head(
    bits: &[u16],
    precisions: &[MatmulPrecision],
) -> Result<(Vec<(BufferStorage, usize)>, u64), ExecError> {
    let embed = WeightId::model(WeightRole::Embed);
    let head = WeightId::model(WeightRole::Head);
    let bytes: Vec<u8> = bits.iter().flat_map(|b| b.to_le_bytes()).collect();
    // A file the store maps, so its read counter sees every pass over the bytes.
    let path = poot_test_util::unique_temp_path("tied_head.bin");
    std::fs::write(&path, &bytes).unwrap();
    let mapped = StoredBytes::map(std::fs::File::open(&path).unwrap()).unwrap();
    let mut store = WeightStore::builder();
    store
        .insert(
            "t",
            WeightEntry::Dense(DenseWeight::try_new(DType::BF16, vec![VOCAB, K], mapped).unwrap()),
        )
        .unwrap();
    let store = Arc::new(store.build());
    let mut map = WeightMap::builder(&store);
    for id in [embed, head] {
        map.map(id, WeightView::Stored("t".into())).unwrap();
    }
    let map = map.build();
    let b = Builder::for_tests();
    let table = b
        .weight(
            poot_graph_ir::WeightRef::whole(embed),
            TensorType::new(vec![VOCAB, K], DType::BF16),
        )
        .unwrap();
    let tied = b
        .weight(
            poot_graph_ir::WeightRef::whole(head),
            TensorType::new(vec![VOCAB, K], DType::BF16),
        )
        .unwrap();
    let token = b
        .slot(
            poot_graph_ir::Slot::Token,
            TensorType::new(vec![4], DType::I32),
        )
        .unwrap();
    let h = b
        .cast(b.gather(table, 0, token).unwrap(), DType::F32)
        .unwrap();
    let logits = b.matmul(h, b.transpose(tied, vec![1, 0]).unwrap()).unwrap();
    let g = b.finish(logits).unwrap();
    let mut engine = Engine::new(UploadRecorder::default());
    let map = Arc::new(map);
    for &precision in precisions {
        let program = poot_graph_plan::test_support::compile_single(
            &g,
            engine.device().target(),
            &CompileOptions {
                declare_precision: true,
                ..CompileOptions::new(poot_graph_plan::CompileLimits::STANDARD)
                    .with_matmul_precision(precision)
                    .with_aliases(map.aliases())
            },
        )
        .expect("the tied head compiles");
        let exe = engine.load_weights(Arc::clone(&store), Arc::clone(&map))?;
        engine.add_entry(exe, &program)?;
    }
    let allocations = engine
        .device()
        .allocations
        .iter()
        .filter(|(role, ..)| *role == BufferRole::Weight)
        .map(|&(_, storage, elems)| (storage, elems))
        .collect();
    Ok((allocations, store.bytes_read()))
}

/// bf16 words spread over f16's normal and subnormal ranges, both signs.
fn tied_bits() -> Vec<u16> {
    (0..VOCAB * K)
        .map(|i| (0x3300 + 0x23 * i as u16) | ((i as u16 & 1) << 15))
        .collect()
}

/// POOT-1535 (design POOT-1534 section 6): a tied embedding and head are one stored tensor and every program
/// keeps it in the checkpoint's format, so the device holds one copy whatever the policy: a `Narrow` program whose
/// head narrows (declared, whatever the schedule) uploads the one packed-bf16 allocation the `Exact` program does,
/// and the two programs on one engine share it. Before, the head took the f16 lane while the embedding's gather
/// kept bf16 words, and the aliased bytes uploaded twice (0.78 GB on qwen3-4b).
///
/// Mutation: in `dense_contraction_weight_storage` return `Some(StorageKind::F16Packed)` for BF16; the head wants
/// the f16 lane of a bf16 tensor, which has no encoding, and the entry does not load.
#[test]
fn a_tied_embedding_and_head_upload_one_copy_in_the_checkpoint_format() {
    let words = (VOCAB * K).div_ceil(2);
    let one_copy = vec![(BufferStorage::bf16_packed(), words)];
    for precisions in [
        &[MatmulPrecision::Narrow][..],
        &[MatmulPrecision::Exact],
        &[MatmulPrecision::Exact, MatmulPrecision::Narrow],
    ] {
        assert_eq!(
            add_tied_head(&tied_bits(), precisions)
                .expect("the entries load")
                .0,
            one_copy,
            "{precisions:?}"
        );
    }
}

/// POOT-1535: the f16-finite bound is checked at bind, so a weight an exact program already uploaded is still
/// refused when a narrow program binds it, and one a narrow program uploads is refused by the upload's own read
/// (POOT-1618): an element past f16's range (bf16 65536) is a typed refusal, not an infinity in the head's
/// products. Mutation (resident copy): in `WeightResidency::upload`'s residency-hit branch skip the check (`&&
/// false` on its condition); the narrow program finds the resident copy, loads, and the `[Exact, Narrow]` case
/// goes red (`Ok`). Mutation (upload): drop the `finite_in_f16` test in `WeightWriter::read_stream`; the
/// `[Narrow]` case goes red.
#[test]
fn a_weight_past_f16_range_is_refused_when_a_narrow_program_binds_it_after_an_exact_one() {
    let mut bits = tied_bits();
    bits[9] = 0x4780; // +65536
    for precisions in [
        &[MatmulPrecision::Narrow][..],
        &[MatmulPrecision::Exact, MatmulPrecision::Narrow],
    ] {
        match add_tied_head(&bits, precisions) {
            Err(ExecError::Load(error)) => assert!(
                matches!(
                    *error,
                    DeviceLoadError::WeightPastF16Range {
                        index: 9,
                        bits: 0x4780,
                        ..
                    }
                ),
                "{precisions:?}: {error}"
            ),
            other => panic!("{precisions:?}: expected WeightPastF16Range, got {other:?}"),
        }
    }
    // The exact program alone computes no f16 value and loads.
    add_tied_head(&bits, &[MatmulPrecision::Exact]).expect("an exact program refuses nothing");
}

/// POOT-1618: a program that binds a weight a program before it already checked does not read it again. The tied
/// head is uploaded as the embedding (no bound) and then met as the head (bound): one read of its own for the
/// verdict, and a second narrow program, which finds the copy resident and already checked, none. Before, every
/// program that declared the bound read all of the bytes again before the residency lookup (qwen3-4b: 14.5 GB
/// scanned of an 8 GB checkpoint, each read from a disk the upload had just evicted). Mutation: in
/// `ResidentWeight::is_verified` return `false`; the second program reads the table a third time and the
/// `[Narrow, Narrow]` case goes red.
#[test]
fn a_resident_weight_is_read_once_for_every_program_that_declares_its_bound() {
    let table_bytes = (VOCAB * K * 2) as u64;
    for precisions in [
        &[MatmulPrecision::Narrow][..],
        &[MatmulPrecision::Narrow, MatmulPrecision::Narrow],
        &[MatmulPrecision::Exact, MatmulPrecision::Narrow],
    ] {
        let (_, read) = add_tied_head(&tied_bits(), precisions).expect("the entries load");
        assert_eq!(read, 2 * table_bytes, "{precisions:?}");
    }
}

/// POOT-1618: where the bound's weight is the first to reach the device, the upload's own read is the check: a
/// narrowed BF16 projection reads its bytes once (the input's and the weight's, nothing twice), and an element past
/// f16's range is refused by its index from that read. Mutation (one pass): pass `false` for `finite_in_f16` in
/// `WeightResidency::upload`; the check becomes a read of its own and the count goes red. Mutation (the refusal):
/// drop the `finite_in_f16` test in `WeightWriter::read_stream`; the refusal goes red (`Ok`).
#[test]
fn a_narrowed_weight_is_checked_by_the_read_that_uploads_it() {
    let x_len = 4 * K * 4;
    let load = |bits: &[u16]| {
        let path = poot_test_util::unique_temp_path("bound_fused.bin");
        let mut file: Vec<u8> = (0..4 * K).flat_map(|i| (i as f32).to_le_bytes()).collect();
        file.extend(bits.iter().flat_map(|b| b.to_le_bytes()));
        std::fs::write(&path, &file).unwrap();
        let mapped = StoredBytes::map(std::fs::File::open(&path).unwrap()).unwrap();
        let mut next = 0;
        let store = projection_store(bits, DType::BF16, |bytes| {
            let view = mapped.slice(next..next + bytes.len()).unwrap();
            next += bytes.len();
            view
        });
        let mut engine = Engine::new(UploadRecorder::default());
        let loaded = load_projection(
            &mut engine,
            Arc::clone(&store),
            DType::BF16,
            MatmulPrecision::Narrow,
        );
        (loaded, store.bytes_read())
    };
    let bits: Vec<u16> = (0..N * K).map(|i| 0x3c00 + 37 * i as u16 % 0x300).collect();
    let (loaded, read) = load(&bits);
    loaded.expect("a finite weight loads");
    assert_eq!(read, (x_len + bits.len() * 2) as u64, "each byte read once");
    let mut past = bits.clone();
    past[7] = 0x4780; // +65536
    match load(&past).0 {
        Err(ExecError::Load(error)) => assert!(
            matches!(
                *error,
                DeviceLoadError::WeightPastF16Range {
                    index: 7,
                    bits: 0x4780,
                    ..
                }
            ),
            "{error}"
        ),
        other => panic!("expected WeightPastF16Range, got {other:?}"),
    }
}

/// `RssFile` of this process in bytes: the file-backed pages (a mapped checkpoint's) in its page tables.
fn rss_file_bytes() -> u64 {
    let status = std::fs::read_to_string("/proc/self/status").unwrap();
    let kib: u64 = status
        .lines()
        .find_map(|line| {
            line.strip_prefix("RssFile:")?
                .split_whitespace()
                .next()?
                .parse()
                .ok()
        })
        .expect("RssFile in /proc/self/status");
    kib * 1024
}

/// A [`mapped_projection`] ready for its `add_entry`: the engine over `device`, the loaded executable, the
/// compiled program, the store (for its read counter), the file's path guard and the weight's byte length.
type MappedProjection = (
    Engine<UploadRecorder>,
    ExecutableId,
    StagedProgram,
    Arc<WeightStore>,
    poot_test_util::UniqueTempPath,
    usize,
);

/// The mapped-checkpoint projection of the next two tests: an `[4, WIDTH]` input and a `[ROWS, WIDTH]`
/// weight of 1.5s in one file, compiled and loaded on `device` but not yet uploaded, so a test measures
/// the production `add_entry` alone.
fn mapped_projection(
    device: UploadRecorder,
    name: &str,
    rows: usize,
    width: usize,
) -> MappedProjection {
    let x_len = 4 * width * 4;
    let w_len = rows * width * 4;
    let path = poot_test_util::unique_temp_path(name);
    let mut fill = vec![0u8; x_len + w_len];
    fill[x_len..]
        .as_chunks_mut::<4>()
        .0
        .iter_mut()
        .for_each(|word| word.copy_from_slice(&1.5f32.to_le_bytes()));
    {
        let file = std::fs::File::create(&path).unwrap();
        std::io::Write::write_all(&mut &file, &fill).unwrap();
        file.sync_all().unwrap();
    }
    let mapped = StoredBytes::map(std::fs::File::open(&path).unwrap()).unwrap();
    let mut store = WeightStore::builder();
    for (id, shape, range) in [
        (PROJECTION_INPUT, vec![4, width], 0..x_len),
        (PROJECTION_WEIGHT, vec![rows, width], x_len..x_len + w_len),
    ] {
        let dense = DenseWeight::try_new(DType::F32, shape, mapped.slice(range).unwrap()).unwrap();
        store
            .insert(id.const_name(), WeightEntry::Dense(dense))
            .unwrap();
    }
    let store = Arc::new(store.build());

    let b = Builder::for_tests();
    let x = b
        .constant(
            &PROJECTION_INPUT.const_name(),
            TensorType::f32(vec![4, width]),
        )
        .unwrap();
    let w = b
        .constant(
            &PROJECTION_WEIGHT.const_name(),
            TensorType::f32(vec![rows, width]),
        )
        .unwrap();
    let out = b.matmul(x, b.transpose(w, vec![1, 0]).unwrap()).unwrap();
    let g = b.finish(out).unwrap();
    let mut weights = WeightMap::builder(&store);
    for id in [PROJECTION_INPUT, PROJECTION_WEIGHT] {
        weights
            .map(id, WeightView::Stored(id.const_name().into()))
            .unwrap();
    }
    let weights = weights.build();
    let mut engine = Engine::new(device);
    let program = poot_graph_plan::test_support::compile_single(
        &g,
        engine.device().target(),
        &CompileOptions::new(poot_graph_plan::CompileLimits::STANDARD),
    )
    .expect("the projection compiles");
    let exe = engine
        .load_weights(Arc::clone(&store), Arc::new(weights))
        .unwrap();
    (engine, exe, program, store, path, w_len)
}

/// POOT-1382 / POOT-1416: a weight uploaded from a mapped checkpoint never enters the process's resident
/// set (`RssFile`) and is read from its file exactly once: the upload reads by `pread` into the device's
/// staging, not through the mapping, so the checkpoint is not counted in the host beside its device copy
/// and no release step is needed. The weight is 8 MiB; the device received every byte; the file's own
/// read counter shows each byte of the input and the weight read once.
///
/// Mutation: have `WeightWriter::read_one` copy from the mapping (`dense.bytes().as_slice()`) instead of
/// `read_at`; `RssFile` grows by the weight and this row goes red. A second pass over the bytes (a
/// separate validation read) doubles the counter and goes red on the equality.
#[test]
fn an_uploaded_mapped_weight_is_read_once_and_never_resident() {
    const ROWS: usize = 2048;
    const WIDTH: usize = 1024;
    let (mut engine, exe, program, store, _path, w_len) =
        mapped_projection(UploadRecorder::default(), "read_once.bin", ROWS, WIDTH);
    let before = rss_file_bytes();
    engine.add_entry(exe, &program).unwrap();
    let resident = rss_file_bytes().saturating_sub(before);

    assert!(
        engine
            .device()
            .writes
            .iter()
            .any(|(_, bytes)| bytes.len() >= w_len
                && bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .all(|word| *word == 1.5f32.to_le_bytes())),
        "the device received the whole weight"
    );
    assert!(
        resident < w_len as u64 / 8,
        "an uploaded {w_len}-byte weight left {resident} bytes of it resident"
    );
    assert_eq!(
        store.bytes_read(),
        (w_len + 4 * WIDTH * 4) as u64,
        "each byte of the file was read exactly once"
    );
}

/// POOT-1416 (owner Q2): on a unified-memory device the upload drops the page cache of every range it
/// staged, so the checkpoint is not resident beside its device copy; on a discrete device the cache is
/// kept for the next load. The control is the same upload on the discrete device, whose file stays
/// cached.
///
/// Mutation: pass `false` for `evict` in `WeightResidency::upload`; the unified run keeps its cache and this
/// row goes red.
#[test]
fn a_unified_memory_upload_drops_the_page_cache_it_staged() {
    const ROWS: usize = 4096;
    const WIDTH: usize = 1024;
    let cached = |unified: bool| {
        let device = UploadRecorder {
            unified,
            ..UploadRecorder::default()
        };
        let (mut engine, exe, program, _store, path, _) =
            mapped_projection(device, "evict.bin", ROWS, WIDTH);
        engine.add_entry(exe, &program).unwrap();
        poot_test_util::cached_pages(&path)
    };
    let (kept, pages) = cached(false);
    assert!(
        kept * 10 > pages * 9,
        "control: a discrete device keeps the cache ({kept} of {pages} pages)"
    );
    let (left, pages) = cached(true);
    assert!(
        left * 10 < pages,
        "a unified-memory device drops it ({left} of {pages} pages remain)"
    );
}

/// ADR-0103 amendment, boundary 2 (POOT-1099): a store whose mapped checkpoint file was truncated after
/// it was loaded is refused by `add_entry` as the typed `DeviceLoadError::SourceChanged`, before anything is
/// allocated or written, and without touching a page of the truncated file.
///
/// Mutation: ignore the `check_sources` result in `Engine::add_entry`; the entry reads the truncated
/// pages and the test process dies with `SIGBUS`.
#[test]
fn add_entry_refuses_a_store_whose_mapped_file_changed() {
    let path = poot_test_util::unique_temp_path("bind_changed.bin");
    let bits = finite_bits();
    std::fs::write(&path, vec![0u8; 4 * K * 4 + bits.len() * 2]).unwrap();
    let mapped = StoredBytes::map(std::fs::File::open(&path).unwrap()).unwrap();
    // The input is the file's head, the weight its tail.
    let mut next = 0;
    let store = projection_store(&bits, DType::F16, |bytes| {
        let view = mapped.slice(next..next + bytes.len()).unwrap();
        next += bytes.len();
        view
    });
    let mut engine = Engine::new(UploadRecorder::default());
    std::fs::OpenOptions::new()
        .write(true)
        .open(&path)
        .unwrap()
        .set_len(0)
        .unwrap();
    let error =
        load_projection(&mut engine, store, DType::F16, MatmulPrecision::Exact).unwrap_err();
    assert!(
        matches!(&error, ExecError::Load(load) if matches!(**load, DeviceLoadError::SourceChanged(_))),
        "{error:?}"
    );
    assert!(
        engine.device().allocations.is_empty() && engine.device().writes.is_empty(),
        "nothing was allocated or written"
    );
}

/// ADR-0103 amendment, boundary 2 after the reads (POOT-1300): a mapped checkpoint file modified in
/// place after the load validated it and after `add_entry`'s check before the reads, at the moment
/// the weight is being uploaded, is refused as the typed `DeviceLoadError::SourceChanged`, and no entry is
/// published. Without the check after the reads the same entry loads with the modified bytes.
///
/// Mutation: drop the `check_sources` after `load_entry` in `Engine::add_part`; `add_entry` returns
/// `Ok` and this row goes red.
#[test]
fn add_entry_refuses_a_file_modified_while_its_weight_uploads() {
    let path = poot_test_util::unique_temp_path("bind_modified_during_upload.bin");
    let bits = finite_bits();
    let file_len = 4 * K * 4 + bits.len() * 2;
    std::fs::write(&path, vec![0u8; file_len]).unwrap();
    let mapped = StoredBytes::map(std::fs::File::open(&path).unwrap()).unwrap();
    let mut next = 0;
    let store = projection_store(&bits, DType::F16, |bytes| {
        let view = mapped.slice(next..next + bytes.len()).unwrap();
        next += bytes.len();
        view
    });
    let mut engine = Engine::new(UploadRecorder::default());
    let modified = path.to_path_buf();
    engine.device_mut().before_fill = Some(Box::new(move || {
        // Same length, so only the timestamps show it; `mtime` is set explicitly (nanosecond
        // identity), so a coarse-timestamp filesystem cannot hide the write.
        std::fs::write(&modified, vec![0x5au8; file_len]).unwrap();
        std::fs::OpenOptions::new()
            .write(true)
            .open(&modified)
            .unwrap()
            .set_modified(std::time::UNIX_EPOCH + std::time::Duration::from_secs(1_000_000_000))
            .unwrap();
    }));
    let error =
        load_projection(&mut engine, store, DType::F16, MatmulPrecision::Exact).unwrap_err();
    assert!(
        matches!(&error, ExecError::Load(load) if matches!(**load, DeviceLoadError::SourceChanged(_))),
        "{error:?}"
    );
}

/// POOT-1416 (P1): a checkpoint file truncated while its weight uploads is a typed
/// `DeviceLoadError::WeightRead` (an `UnexpectedEof` from the positional read) and no entry is published: the
/// upload reads the file, not the mapping, so the missing pages are an error value and not the `SIGBUS`
/// that ends the process. The truncation happens at the instant the device has the destination and
/// before the first stored byte is read.
///
/// Mutation: read the weight through the mapping (`dense.bytes().as_slice()` in `WeightWriter::read_one`);
/// the test process dies with `SIGBUS` and this row dies with it.
#[test]
fn a_file_truncated_while_its_weight_uploads_is_a_typed_read_error() {
    let path = poot_test_util::unique_temp_path("bind_truncated_during_upload.bin");
    let bits = finite_bits();
    std::fs::write(&path, vec![0u8; 4 * K * 4 + bits.len() * 2]).unwrap();
    let mapped = StoredBytes::map(std::fs::File::open(&path).unwrap()).unwrap();
    let mut next = 0;
    let store = projection_store(&bits, DType::F16, |bytes| {
        let view = mapped.slice(next..next + bytes.len()).unwrap();
        next += bytes.len();
        view
    });
    let mut engine = Engine::new(UploadRecorder::default());
    let truncated = path.to_path_buf();
    engine.device_mut().before_fill = Some(Box::new(move || {
        std::fs::OpenOptions::new()
            .write(true)
            .open(&truncated)
            .unwrap()
            .set_len(0)
            .unwrap();
    }));
    let error =
        load_projection(&mut engine, store, DType::F16, MatmulPrecision::Exact).unwrap_err();
    assert!(
        matches!(
            &error,
            ExecError::Load(load) if matches!(
                &**load,
                DeviceLoadError::WeightRead { source: poot_quant::ReadError::Io(io), .. }
                    if io.kind() == std::io::ErrorKind::UnexpectedEof
            )
        ),
        "{error:?}"
    );
}

/// Distinct finite binary16 words, one per weight element.
fn finite_bits() -> Vec<u16> {
    (0..N * K).map(|i| 0x3c00 + 37 * i as u16).collect()
}

/// Card 1007 acceptance row 2: the F16 const is allocated as packed-F16 storage of `ceil(N * K / 2)` words and
/// written with exactly the checkpoint's bytes, zero-padded to the last word: no f32 host copy exists. No
/// weight buffer of `N * K` f32 elements is allocated either.
///
/// Mutation: in `lanes::encode_range`'s `PackedWordsFiniteF16` arm, widen each element to f32 bytes on upload;
/// the written bytes are twice as long and this row goes red.
#[test]
fn an_f16_contraction_weight_uploads_its_two_byte_words_packed() {
    let mut engine = Engine::new(UploadRecorder::default());
    let bits = finite_bits();
    add_projection(&mut engine, &bits).expect("the entry loads");
    let device = engine.device();
    let packed: Vec<usize> = device
        .allocations
        .iter()
        .enumerate()
        .filter(|(_, (_, storage, _))| *storage == BufferStorage::f16_packed())
        .map(|(index, _)| index)
        .collect();
    assert_eq!(packed.len(), 1, "allocations: {:?}", device.allocations);
    let buffer = packed[0];
    assert_eq!(
        device.allocations[buffer],
        (
            BufferRole::Weight,
            BufferStorage::f16_packed(),
            (N * K).div_ceil(2)
        )
    );
    let mut want: Vec<u8> = bits.iter().flat_map(|b| b.to_le_bytes()).collect();
    want.resize((N * K).div_ceil(2) * 4, 0);
    let written: Vec<&Vec<u8>> = device
        .writes
        .iter()
        .filter(|(dst, _)| *dst == buffer)
        .map(|(_, bytes)| bytes)
        .collect();
    assert_eq!(
        written,
        vec![&want],
        "the packed weight's upload is its stored bytes, padded"
    );
    assert!(
        !device
            .allocations
            .iter()
            .any(|&(role, storage, elems)| role == BufferRole::Weight
                && storage == BufferStorage::f32()
                && elems == N * K),
        "no f32 weight buffer of the F16 weight's size: {:?}",
        device.allocations
    );
}

/// Card 1007: a packed-F16 weight holding an infinity is refused at upload with a typed error naming the
/// weight and the element, since the generated bodies decode binary16 over its finite values only.
///
/// Mutation: drop the non-finite scan in `WeightWriter::read_stream` (scan an empty slice); the entry
/// loads and this row goes red.
#[test]
fn a_non_finite_packed_f16_weight_is_a_typed_refusal() {
    let mut engine = Engine::new(UploadRecorder::default());
    let mut bits = finite_bits();
    bits[5] = 0xfc00; // -inf
    match add_projection(&mut engine, &bits) {
        Err(ExecError::Load(error)) => match *error {
            DeviceLoadError::NonFiniteF16Weight { name, index, bits } => {
                assert_eq!(
                    (name.as_str(), index, bits),
                    (PROJECTION_WEIGHT.const_name().as_str(), 5, 0xfc00)
                );
            }
            other => panic!("expected NonFiniteF16Weight, got {other}"),
        },
        Err(other) => panic!("expected NonFiniteF16Weight, got {other}"),
        Ok(_) => panic!("a non-finite packed-F16 weight loaded"),
    }
}

/// The projection over a BF16 weight of `w_bits`, its products narrowed (on the recorder's RADV caps, whose
/// only fragment is f16: the contraction multiplies in f16).
fn add_narrow_bf16_projection(
    engine: &mut Engine<UploadRecorder>,
    w_bits: &[u16],
) -> Result<EntryId, ExecError> {
    let store = projection_store(w_bits, DType::BF16, StoredBytes::from);
    load_projection(engine, store, DType::BF16, MatmulPrecision::Narrow)
}

/// POOT-1535: a BF16 weight whose contraction multiplies in f16 is uploaded as the checkpoint holds it, once:
/// one packed-bf16 buffer of `ceil(N * K / 2)` words holding each element's bf16 bits, and no f16 copy. The
/// rounding to f16 is the contraction's staging. The same weight under `Exact` uploads the same words.
///
/// Mutation: in `dense_contraction_weight_storage` return `Some(StorageKind::F16Packed)` for BF16; the weight
/// plans an f16 lane no encoding fills and this row goes red.
#[test]
fn a_bf16_weight_of_an_f16_contraction_uploads_in_its_checkpoint_format_once() {
    // bf16 values spread over the f16 normal and subnormal ranges, both signs.
    let bits: Vec<u16> = (0..N * K)
        .map(|i| (0x3300 + 0x23 * i as u16) | ((i as u16 & 1) << 15))
        .collect();
    let mut want: Vec<u8> = bits.iter().flat_map(|b| b.to_le_bytes()).collect();
    want.resize((N * K).div_ceil(2) * 4, 0);
    for precision in [MatmulPrecision::Narrow, MatmulPrecision::Exact] {
        let mut engine = Engine::new(UploadRecorder::default());
        let store = projection_store(&bits, DType::BF16, StoredBytes::from);
        load_projection(&mut engine, store, DType::BF16, precision).expect("the entry loads");
        let device = engine.device();
        let lanes = |storage: BufferStorage| {
            device
                .allocations
                .iter()
                .enumerate()
                .filter(|(_, (role, s, _))| *role == BufferRole::Weight && *s == storage)
                .map(|(index, _)| index)
                .collect::<Vec<usize>>()
        };
        assert_eq!(
            lanes(BufferStorage::f16_packed()),
            Vec::<usize>::new(),
            "{precision:?}"
        );
        let bf16 = lanes(BufferStorage::bf16_packed());
        assert_eq!(bf16.len(), 1, "{precision:?}: {:?}", device.allocations);
        let written: Vec<&Vec<u8>> = device
            .writes
            .iter()
            .filter(|(dst, _)| *dst == bf16[0])
            .map(|(_, bytes)| bytes)
            .collect();
        assert_eq!(written, vec![&want], "{precision:?}");
    }
}

/// POOT-1458 (the ADR-0116 constant rule): a BF16 weight of an f16 contraction past f16's range (65536, the
/// first bf16 above 65504's rounding limit) is refused at bind with a typed error naming the weight, the element
/// and its bits, instead of reaching the products as an infinity. Mutation: drop the scan in
/// `WeightBinder::check_finite_in_f16` (return `Ok(())`); the entry loads and this row goes red.
#[test]
fn a_bf16_weight_past_the_f16_range_of_its_contraction_is_refused_at_bind() {
    let mut bits = vec![0x3f80u16; N * K];
    bits[9] = 0xc780; // -65536
    let mut engine = Engine::new(UploadRecorder::default());
    match add_narrow_bf16_projection(&mut engine, &bits) {
        Err(ExecError::Load(error)) => match *error {
            DeviceLoadError::WeightPastF16Range { name, index, bits } => assert_eq!(
                (name.as_str(), index, bits),
                (PROJECTION_WEIGHT.const_name().as_str(), 9, 0xc780)
            ),
            other => panic!("expected WeightPastF16Range, got {other}"),
        },
        Err(other) => panic!("expected WeightPastF16Range, got {other}"),
        Ok(_) => panic!("a bf16 weight past the f16 range loaded into the f16 lane"),
    }
}

/// Card 1008 (and Card 1007's review row): a graph that declares a stored-F16 contraction weight F32 is
/// refused at load with a typed error naming the weight and both dtypes. Neither the plan's f32 lane nor a
/// host-widened copy ever holds the weight.
///
/// Mutation: delete the `dense.dtype() != aval.dtype` check in `WeightResidency::upload`; the weight then
/// reaches `WeightBinder::writer` and fails as the untyped-by-dtype `WeightFormat`, so this row goes red.
#[test]
fn a_contraction_weight_declared_f32_but_stored_f16_is_a_typed_refusal() {
    let mut engine = Engine::new(UploadRecorder::default());
    match add_projection_declared(&mut engine, &finite_bits(), DType::F16, DType::F32) {
        Err(ExecError::Load(error)) => match *error {
            DeviceLoadError::WeightDtype {
                name,
                stored,
                declared,
            } => assert_eq!(
                (name.as_str(), stored, declared),
                (
                    PROJECTION_WEIGHT.const_name().as_str(),
                    DType::F16,
                    DType::F32
                )
            ),
            other => panic!("expected WeightDtype, got {other}"),
        },
        Err(other) => panic!("expected WeightDtype, got {other}"),
        Ok(_) => panic!("an F16-stored weight declared F32 loaded"),
    }
    assert!(
        !engine
            .device()
            .allocations
            .iter()
            .any(|&(role, storage, elems)| role == BufferRole::Weight
                && storage == BufferStorage::f32()
                && elems == N * K),
        "no f32 weight buffer was allocated for the refused weight"
    );
}

/// POOT-1066: a size-only (planning) device refuses a stored/declared dtype mismatch exactly as the
/// byte-taking one does, so a planning pass cannot admit a graph the real upload would refuse, and it
/// reads none of the store. A packed-F16 weight is sized to the words the byte-taking upload allocates.
///
/// Mutation: skip the dtype check when the device only sizes; the refused weight loads and this row goes
/// red.
#[test]
fn a_size_only_device_refuses_a_dtype_mismatch_and_sizes_a_packed_weight_like_the_byte_taking_one()
{
    let sized = || {
        Engine::new(UploadRecorder {
            upload: WeightUpload::SizeOnly,
            ..UploadRecorder::default()
        })
    };
    let mut engine = sized();
    match add_projection_declared(&mut engine, &finite_bits(), DType::F16, DType::F32) {
        Err(ExecError::Load(error)) => assert!(
            matches!(*error, DeviceLoadError::WeightDtype { .. }),
            "expected WeightDtype, got {error}"
        ),
        Err(other) => panic!("expected WeightDtype, got {other}"),
        Ok(_) => panic!("a size-only upload admitted an F16-stored weight declared F32"),
    }
    assert_eq!(engine.stats().weight_bytes_read, 0);

    let mut sized_engine = sized();
    add_projection(&mut sized_engine, &finite_bits()).expect("the size-only entry loads");
    let mut bytes_engine = Engine::new(UploadRecorder::default());
    add_projection(&mut bytes_engine, &finite_bits()).expect("the entry loads");
    assert_eq!(
        sized_engine.device().allocations,
        bytes_engine.device().allocations
    );
    assert_eq!(sized_engine.stats().weight_bytes_read, 0);
    assert!(bytes_engine.stats().weight_bytes_read > 0);
}

/// Card 1011: the plan never retypes a BF16 const, so a BF16-stored weight declared F32 is a refusal like
/// the F16 one above, not a widening on upload: a typed `WeightDtype` naming the weight and both dtypes,
/// and no f32 buffer of the weight's size is allocated or written.
///
/// Mutation: re-admit the BF16/F32 pair in `WeightResidency::upload`'s dtype check (and widen it in
/// `WeightWriter::read_stream`); the entry loads and this row goes red.
#[test]
fn a_bf16_weight_declared_f32_is_a_typed_refusal_never_widened() {
    let mut engine = Engine::new(UploadRecorder::default());
    let bits: Vec<u16> = (0..N * K).map(|i| 0x3f80 + i as u16).collect();
    match add_projection_declared(&mut engine, &bits, DType::BF16, DType::F32) {
        Err(ExecError::Load(error)) => match *error {
            DeviceLoadError::WeightDtype {
                name,
                stored,
                declared,
            } => assert_eq!(
                (name.as_str(), stored, declared),
                (
                    PROJECTION_WEIGHT.const_name().as_str(),
                    DType::BF16,
                    DType::F32
                )
            ),
            other => panic!("expected WeightDtype, got {other}"),
        },
        Err(other) => panic!("expected WeightDtype, got {other}"),
        Ok(_) => panic!("a BF16-stored weight declared F32 loaded"),
    }
    assert!(
        !engine
            .device()
            .allocations
            .iter()
            .any(|&(role, storage, elems)| role == BufferRole::Weight
                && storage == BufferStorage::f32()
                && elems == N * K),
        "no f32 weight buffer was allocated for the refused weight"
    );
}
