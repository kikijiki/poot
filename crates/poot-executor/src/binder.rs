//! The one role-keyed binder (Card 546a, Z9): matches a step's host inputs to an entry's declared
//! slots by [`SlotKey`], checks each one's shape, element count and dtype lane against the slot's
//! declared [`TensorType`] (Card 620 folded in, R-546-11), and encodes the bytes into the slot's
//! planned device lane. A check here is the contract's only gate: a test may not forge the state it
//! guards, so every row drives this function with inputs where the two sides differ.
//!
//! Weights bind here too (Card 564), through the executable's weight map: a const's name is a [`WeightId::const_name`] (or a [`PackedSourceName`] over
//! one), the id's [`WeightView`] names byte runs of store entries, and those runs - never a const
//! name - are the weight's residency identity, so two ids viewing one entry share one upload.
//! A packed expert stack ([`WeightView::ExpertStack`] over packed entries) binds one const per source role:
//! the experts' sources back to back, each padded to whole `u32` words ([`PackedWeight::slab_bytes`]) so a
//! kernel finds expert `e` at word `e * slab_words`.
//! A `<name>.chunkN` const (legalize's split of an oversized weight, [`Chunk`]) binds the rows of
//! its parent weight `<name>` that the chunks before it leave off, as a row range of the parent's
//! own spans: the parent is never read or uploaded whole. A chunk of a packed expert stack's source (legalize's
//! split of a stack over the buffer limit) is a run of whole experts, padded to the slab stride like the whole.
//! A hosted gather site (`HOSTED_ROWS`) copies the stored rows its ids name from the same resolution.

use std::collections::HashMap;
use std::ops::Range;
use std::sync::{Arc, Mutex, OnceLock};

use poot_graph_ir::{
    FragmentDtype, IndexRange, PackedSourceName, SlotKey, TensorType, ValueBound, ValueId,
    WeightRef, packed_stack_source_type,
};
use poot_quant::weights::{StoreGeneration, WeightEntry, WeightKey, WeightStore};
use poot_quant::{PackedWeightError, PayloadReadError, ReadError, SourceRole};
use poot_target::BufferStorage;
use poot_tensor::{DType, HostView};
use poot_weights::{HandleFormat, WeightId, WeightMap, WeightView};

use crate::error::{BindError, DeviceLoadError, ExecError, SourceCut, UnsupportedProgram};
use crate::hosted_residency::{HostedByteSpan, ResolvedHostedResidency};
use crate::lanes::{EncodeError, Encoding, first_non_finite_f16, first_past_f16_range};

/// A position in an entry's `locals`: the buffers the entry owns outright. Distinct from an arena slot, a weight,
/// a state buffer and a resident table, which are positions in other lists (`Loc`), and from a graph value id.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct LocalBuffer(usize);

impl LocalBuffer {
    /// Append `buffer` to `locals` and name where it landed.
    pub(crate) fn push<B>(locals: &mut Vec<B>, buffer: B) -> Self {
        locals.push(buffer);
        Self(locals.len() - 1)
    }

    /// The buffer this names in the entry's `locals`.
    pub(crate) fn of<B>(self, locals: &[B]) -> &B {
        &locals[self.0]
    }
}

/// One entry slot: the structured key a step input matches by, its declared type, and the device
/// lane the planner chose for it.
pub(crate) struct BoundSlot {
    pub key: SlotKey,
    pub aval: TensorType,
    pub storage: BufferStorage,
    /// The slot's buffer in the entry's `locals`.
    pub buffer: LocalBuffer,
    /// The range the graph declares for this slot's I32 words ([`poot_graph_ir::ValueMeta::range`]):
    /// checked at every bind, so the planner and the graph's consumers may rely on it.
    pub range: Option<IndexRange>,
}

/// Check one step input against its matched slot and return the bytes the slot's buffer takes: the
/// caller's own, which `slot.storage` holds as they are.
///
/// Shape is checked first (SC-011: a multi-dimensional mismatch that may still agree on total
/// element count, Card 620's regression), then element count independent of shape (SC-012: a flat
/// buffer whose total length disagrees even when a weaker check might only compare a shape prefix),
/// then the dtype lane (SC-006): never converts a host dtype the slot does not declare.
pub(crate) fn check_input<'a>(
    slot: &BoundSlot,
    shape: &[usize],
    view: HostView<'a>,
) -> Result<&'a [u8], BindError> {
    if shape != slot.aval.shape.as_slice() {
        return Err(BindError::Shape {
            key: slot.key.clone(),
            expected: slot.aval.shape.clone(),
            got: shape.to_vec(),
        });
    }
    let expected = slot.aval.numel();
    if view.elems() != expected {
        return Err(BindError::ElementCount {
            key: slot.key.clone(),
            expected,
            got: view.elems(),
        });
    }
    if view.dtype() != slot.aval.dtype {
        return Err(BindError::Lane {
            key: slot.key.clone(),
            expected: slot.aval.dtype,
            got: view.dtype(),
        });
    }
    if let Some(range) = slot.range {
        // The lane check above made this an I32 view: its bytes are little-endian words.
        for (index, word) in view.bytes().as_chunks::<4>().0.iter().enumerate() {
            let value = i32::from_le_bytes(*word);
            if !range.contains(value) {
                return Err(BindError::Range {
                    key: slot.key.clone(),
                    index,
                    value,
                    range,
                });
            }
        }
    }
    if !crate::lanes::lane_holds_host(view.dtype(), slot.storage) {
        return Err(BindError::Storage {
            key: slot.key.clone(),
            dtype: view.dtype(),
            storage: slot.storage,
        });
    }
    Ok(view.bytes())
}

/// One run of stored bytes: the byte range `bytes` of store entry `key` (of its source `role`, for a
/// packed entry), as inserted under store generation `generation`. A weight's spans, with its
/// planned storage, are its residency identity: what it uploads, never the const name or `WeightId`
/// that reached it.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct StoredSpan {
    pub key: WeightKey,
    pub generation: StoreGeneration,
    pub role: Option<SourceRole>,
    pub bytes: Range<usize>,
    /// The bytes are an I64 table read as I32 ([`WeightView::IndexNarrow`]): [`WeightWriter`]
    /// narrows each word ([`narrow_word`]). The map range-checked the table against this very entry when
    /// it was built.
    pub narrowed: bool,
}

/// A view of weight `name` cuts `cut` out of a planar packed source.
fn planar_cut(name: &str, cut: SourceCut) -> DeviceLoadError {
    UnsupportedProgram::PlanarSourceCut {
        name: name.to_string(),
        cut,
    }
    .into()
}

/// How a weight const's stored bytes are encoded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum StoredAs {
    /// Dense elements of this dtype, encoded into the planned lane.
    Dense(DType),
    /// One packed source's raw bytes, uploaded as `u32` words (Card 642).
    PackedSource,
    /// One source role of an expert-stacked packed table: one span per expert, each padded with zeros to
    /// `slab_bytes` (a whole number of words) before the upload, so the experts' slabs sit at fixed word strides.
    PackedStackSource { slab_bytes: usize },
}

/// What one weight const reads: its spans back to back, and how they are stored.
#[derive(Clone, Debug)]
pub(crate) struct ConstBytes {
    pub spans: Vec<StoredSpan>,
    pub stored: StoredAs,
}

impl ConstBytes {
    /// The length of the stored stream (a [`WeightWriter`]'s source), from the spans alone: a planning pass
    /// sizes an upload without reading the store.
    pub(crate) fn stored_len(&self) -> usize {
        match self.stored {
            // Every expert's run is padded to the slab stride.
            StoredAs::PackedStackSource { slab_bytes } => self.spans.len() * slab_bytes,
            StoredAs::Dense(_) | StoredAs::PackedSource => self
                .spans
                .iter()
                .map(|span| {
                    // A narrowed I64 table reads back as I32: half the bytes.
                    if span.narrowed {
                        span.bytes.len() / 2
                    } else {
                        span.bytes.len()
                    }
                })
                .sum(),
        }
    }
}

/// One word of an I64 table read as I32 ([`StoredSpan::narrowed`]). The map range-checked every word
/// when it was built, so a word outside I32 can only come from a source file modified since: it
/// saturates, never panics. The load-time upload's identity check after its reads
/// ([`WeightBinder::check_sources`]) refuses the modified source, so the saturated word is not published.
fn narrow_word(wide: i64) -> i32 {
    i32::try_from(wide).unwrap_or(if wide < 0 { i32::MIN } else { i32::MAX })
}

impl StoredSpan {
    /// The bytes this span contributes to the stored stream: a narrowed I64 table is half as long.
    fn data_len(&self) -> usize {
        if self.narrowed {
            self.bytes.len() / 2
        } else {
            self.bytes.len()
        }
    }
}

/// Why a [`WeightWriter`] could not deliver the bytes of a range: the first failure of its fills.
#[derive(Debug)]
enum WriteFault {
    /// The checkpoint file could not be read (truncated or replaced since it was mapped).
    Read(ReadError),
    /// A stored value failed its payload's content check (ADR-0103 decision 4).
    Content(PackedWeightError),
    /// Card 1007: a packed-F16 weight holds an infinity or NaN, which the generated bodies' in-register
    /// binary16 decode does not represent.
    NonFiniteF16 { index: usize, bits: u16 },
    /// POOT-1618: a BF16 weight whose graph declares it finite in f16 ([`ValueBound::FiniteIn`]) holds a value f16
    /// cannot hold, found by the read that uploads it.
    PastF16Range { index: usize, bits: u16 },
}

impl From<PayloadReadError> for WriteFault {
    fn from(error: PayloadReadError) -> Self {
        match error {
            PayloadReadError::Read(error) => Self::Read(error),
            PayloadReadError::Content(error) => Self::Content(error),
        }
    }
}

/// Reader threads one large fill splits its file read across: the host's parallelism, at most eight (past
/// that the disk, not the thread count, is the limit).
fn reader_threads() -> usize {
    static THREADS: OnceLock<usize> = OnceLock::new();
    *THREADS.get_or_init(|| {
        std::thread::available_parallelism().map_or(1, |threads| threads.get().min(8))
    })
}

/// How far past the bytes a fill reads the next fill's bytes are requested from the kernel: two fills of the
/// device's 64 MiB staging chunk. The disk then reads the next chunk while this one is copied to the device,
/// instead of idling between reads.
const READ_AHEAD: usize = 2 * poot_runtime_common::UPLOAD_CHUNK_BYTES;

/// A fill smaller than this is read on the submitting thread: the threads would cost more than they save.
const PARALLEL_READ_MIN: usize = 8 << 20;

/// One weight const on its way to the device: its spans, back to back (a stacked source's runs each
/// followed by zeros to the slab stride, so expert `e` starts at byte `e * slab_bytes`), landed in the planned
/// lane by [`lanes::encode_range`](crate::lanes::encode_range). It reads the store's byte runs by positional
/// file reads straight into the buffers a [`Device::write_with`](crate::Device::write_with) hands out, so the
/// checkpoint is neither mapped nor copied on the way: the one read of each byte also checks it (a packed
/// payload's stored values, a packed-F16 weight's finiteness). `fill` cannot return an error through
/// `write_with`, so the first failure is held and zeroes every later fill; the caller asks for it with
/// [`Self::finish`] before it publishes the buffer.
pub(crate) struct WeightWriter {
    /// The store the spans read, shared with the binder: the writer borrows nothing, so the engine builds it
    /// once per weight and keeps it across the device allocation.
    store: Arc<WeightStore>,
    spans: Vec<StoredSpan>,
    /// Each span's first byte in the stored stream.
    starts: Vec<usize>,
    encoding: Encoding,
    shape: Vec<usize>,
    /// The stored stream's length without a stack's last slab padding.
    data_len: usize,
    /// Drop each range's page cache once it is read ([`Device::unified_memory`](crate::Device::unified_memory)).
    evict: bool,
    /// Check, in the read that uploads each range, that every BF16 element is finite once rounded to f16
    /// ([`ValueBound::FiniteIn`], POOT-1618): the bound's one pass over the bytes is the upload's own read.
    finite_in_f16: bool,
    fault: Mutex<Option<WriteFault>>,
}

impl WeightWriter {
    /// The bytes the device is handed (the encoded length; what the lane holds past it is its zeros).
    pub(crate) fn len(&self) -> usize {
        crate::lanes::encoded_len(self.encoding, &self.shape, self.data_len)
    }

    /// Encoded bytes `range` into `out` (`out.len() == range.len()`): any sub-range, since every encoding
    /// is element- or row-local. Writes every byte of `out`; after a failure ([`Self::finish`]) it writes
    /// zeros and reads nothing.
    pub(crate) fn fill(&self, range: Range<usize>, out: &mut [u8]) {
        if self
            .fault
            .lock()
            .expect("a reader does not panic")
            .is_some()
        {
            out.fill(0);
            return;
        }
        crate::lanes::encode_range(
            self.encoding,
            &self.shape,
            self.data_len,
            range,
            &mut |stored, into| {
                if let Err(fault) = self.read_stream(stored, into) {
                    into.fill(0);
                    self.fault
                        .lock()
                        .expect("a reader does not panic")
                        .get_or_insert(fault);
                }
            },
            out,
        );
    }

    /// `Ok` when every fill delivered its bytes; otherwise the first failure, named for weight `name`.
    pub(crate) fn finish(&self, name: &str) -> Result<(), DeviceLoadError> {
        let fault = self.fault.lock().expect("a reader does not panic").take();
        let name = name.to_string();
        match fault {
            None => Ok(()),
            Some(WriteFault::Read(source)) => Err(DeviceLoadError::WeightRead { name, source }),
            Some(WriteFault::Content(source)) => {
                Err(DeviceLoadError::WeightContent { name, source })
            }
            Some(WriteFault::NonFiniteF16 { index, bits }) => {
                Err(DeviceLoadError::NonFiniteF16Weight { name, index, bits })
            }
            Some(WriteFault::PastF16Range { index, bits }) => {
                Err(DeviceLoadError::WeightPastF16Range { name, index, bits })
            }
        }
    }

    /// Whether the read that uploads `bytes` can check `bound` itself (`finite_in_f16` of [`WeightBinder::writer`]):
    /// a BF16 weight's f16-finite bound. Any other bound, or a bound on a stored form it does not apply to, is
    /// [`WeightBinder::check_bound`]'s, which refuses the mismatch by type.
    pub(crate) fn can_check(bytes: &ConstBytes, bound: ValueBound) -> bool {
        matches!(
            (bytes.stored, bound),
            (
                StoredAs::Dense(DType::BF16),
                ValueBound::FiniteIn(FragmentDtype::F16)
            )
        )
    }

    /// Stored-stream bytes `range` into `out`; a slab gap is zeros.
    fn read_stream(&self, range: Range<usize>, out: &mut [u8]) -> Result<(), WriteFault> {
        out.fill(0);
        let first = self
            .starts
            .partition_point(|&start| start <= range.start)
            .saturating_sub(1);
        for (span, &start) in self.spans.iter().zip(&self.starts).skip(first) {
            if start >= range.end {
                break;
            }
            let end = start + span.data_len();
            let (lo, hi) = (range.start.max(start), range.end.min(end));
            if lo >= hi {
                continue;
            }
            let into = &mut out[lo - range.start..hi - range.start];
            if span.narrowed {
                // Output word `w` of the I32 stream is stored word `w` of the I64 table.
                let (first, last) = ((lo - start) / 4, (hi - start).div_ceil(4));
                let mut wide = vec![0u8; (last - first) * 8];
                let at = span.bytes.start + first * 8;
                self.read_run(span, at..at + wide.len(), &mut wide)?;
                for (offset, byte) in (lo - start..hi - start).zip(into.iter_mut()) {
                    let (word, lane) = (offset / 4 - first, offset % 4);
                    let word = i64::from_le_bytes(wide.as_chunks::<8>().0[word]);
                    *byte = narrow_word(word).to_le_bytes()[lane];
                }
            } else {
                let at = span.bytes.start + (lo - start);
                self.read_run(span, at..at + into.len(), into)?;
                if self.encoding == Encoding::PackedWordsFiniteF16
                    && let Some((index, bits)) = first_non_finite_f16(into)
                {
                    return Err(WriteFault::NonFiniteF16 {
                        index: lo / 2 + index,
                        bits,
                    });
                }
                if self.finite_in_f16
                    && let Some((index, bits)) = first_past_f16_range(into)
                {
                    return Err(WriteFault::PastF16Range {
                        index: lo / 2 + index,
                        bits,
                    });
                }
            }
        }
        Ok(())
    }

    /// Bytes `at` of `span`'s entry (absolute within the entry's role bytes) into `out`, split across
    /// reader threads when it is large. Once every reader is done the range's page cache is dropped when the
    /// device shares its memory with the host: once for the whole range, because a reader that dropped its
    /// own part early would see the kernel's readahead, driven by its neighbour's last pages, bring the
    /// head of that part back.
    fn read_run(
        &self,
        span: &StoredSpan,
        at: Range<usize>,
        out: &mut [u8],
    ) -> Result<(), WriteFault> {
        self.prefetch(span, at.end..at.end + READ_AHEAD);
        let threads = if out.len() < PARALLEL_READ_MIN {
            1
        } else {
            reader_threads()
        };
        poot_quant::read_split(out, at.start, threads, |range, part| {
            self.read_one(span, range, part)
        })?;
        if self.evict {
            match (self.store.get(span.key.as_str()), span.role) {
                (Some(WeightEntry::Dense(dense)), None) => dense.bytes().evict(at),
                (Some(WeightEntry::Packed(payload)), Some(role)) => payload.evict(role, at),
                _ => unreachable!("a span is built from the store it reads"),
            }
        }
        Ok(())
    }

    /// Ask the kernel to read `ahead` of `span`'s entry into the page cache (clamped to the file).
    fn prefetch(&self, span: &StoredSpan, ahead: Range<usize>) {
        match (self.store.get(span.key.as_str()), span.role) {
            (Some(WeightEntry::Dense(dense)), None) => dense.bytes().prefetch(ahead),
            (Some(WeightEntry::Packed(payload)), Some(role)) => payload.prefetch(role, ahead),
            _ => unreachable!("a span is built from the store it reads"),
        }
    }

    /// One positional read of `at` of `span`'s entry into `out`, checked as its entry requires.
    fn read_one(
        &self,
        span: &StoredSpan,
        at: Range<usize>,
        out: &mut [u8],
    ) -> Result<(), WriteFault> {
        match (self.store.get(span.key.as_str()), span.role) {
            (Some(WeightEntry::Dense(dense)), None) => {
                dense.bytes().read_at(at, out).map_err(WriteFault::Read)
            }
            (Some(WeightEntry::Packed(payload)), Some(role)) => {
                Ok(payload.read_verified(role, at, out)?)
            }
            _ => unreachable!("a span is built from the store it reads"),
        }
    }
}

/// Where a `<base>.chunkN` const sits in its parent weight `base`: the parent's leading-axis rows
/// the const holds.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Chunk {
    pub base: String,
    pub rows: Range<usize>,
}

/// The [`Chunk`] of every chunk const among `consts` (`(value, weight, declared shape)`): a parent's
/// chunks tile its rows in index order, each as tall as its declared leading axis. Chunk indices
/// that are not dense from 0 are a graph no binder can place, refused by name.
pub(crate) fn chunks<'a>(
    consts: impl IntoIterator<Item = (ValueId, WeightRef, &'a [usize])>,
) -> Result<HashMap<ValueId, Chunk>, DeviceLoadError> {
    let mut by_base: HashMap<WeightRef, Vec<(usize, ValueId, usize)>> = HashMap::new();
    for (value, weight, shape) in consts {
        if let Some(index) = weight.chunk() {
            let height = shape.first().copied().unwrap_or(0);
            by_base
                .entry(weight.parent())
                .or_default()
                .push((index, value, height));
        }
    }
    let mut placed = HashMap::new();
    for (base, mut members) in by_base {
        members.sort_unstable();
        let base = base.name();
        let mut start = 0;
        for (position, (index, value, height)) in members.into_iter().enumerate() {
            if index != position {
                return Err(DeviceLoadError::Unbound {
                    value,
                    name: format!("{base}.chunk{index}: chunk {position} of {base} is missing"),
                });
            }
            let rows = start..start + height;
            start = rows.end;
            placed.insert(
                value,
                Chunk {
                    base: base.clone(),
                    rows,
                },
            );
        }
    }
    Ok(placed)
}

/// One part of a view: a whole stored entry, or a run of its leading-axis rows.
#[derive(Clone, Debug)]
enum Part {
    Whole(WeightKey),
    Rows(WeightKey, Range<usize>),
    /// The rows of an entry in the order given, one byte run per row.
    Ordered(WeightKey, Arc<[usize]>),
    /// A whole I64 index table read as I32.
    Narrowed(WeightKey),
    /// The range `cols` of axis `axis` (at least 1) of an entry: one byte run per outer index.
    Columns(WeightKey, usize, Range<usize>),
}

/// A graph name resolved to the store: the parts its view reads, in order, the format and logical
/// shape they make together, and the packed source role a [`PackedSourceName`] selected.
struct Located {
    parts: Vec<Part>,
    format: HandleFormat,
    shape: Vec<usize>,
    role: Option<SourceRole>,
    /// The expert count when the view is an [`WeightView::ExpertStack`] (`parts` is one per expert).
    experts: Option<usize>,
}

/// One logical row run of a hosted table: rows `rows` of store entry `key`.
#[derive(Clone, Debug)]
struct RowRun {
    key: WeightKey,
    rows: Range<usize>,
}

/// How the rows of a hosted table are stored.
#[derive(Clone, Copy, Debug)]
enum RowKind {
    /// A dense table `[rows, width]` of `dtype`: a row is `width` elements, landed in the slot's planned lane.
    Dense { dtype: DType, width: usize },
    /// One source role of a packed table: a row is `row_bytes` stored bytes, landed as `u32` words.
    Packed { role: SourceRole, row_bytes: usize },
}

/// Where a hosted gather's slot reads its rows (the carrier `name` of the table, one carrier per slot): the
/// view's row runs in order and how a row is stored. A packed table has one of these per source role.
#[derive(Clone, Debug)]
pub(crate) struct HostedTable {
    name: String,
    runs: Vec<RowRun>,
    rows: usize,
    kind: RowKind,
}

impl HostedTable {
    /// The `u32` words a packed carrier's slot buffer holds for `aval`'s rows, with the one zero guard word every
    /// packed source ends in; `None` for a dense table, whose buffer is sized by its planned lane.
    pub(crate) fn packed_words(&self, aval: &TensorType) -> Option<usize> {
        matches!(self.kind, RowKind::Packed { .. }).then(|| aval.numel().div_ceil(4) + 1)
    }
}

/// The rows one step gathers, in the form a device lane holds: the stored bytes, encoded.
pub(crate) type HostedBytes = Vec<u8>;

/// An executable's weights: its store and the map its graph consts bind through, each mapped weight
/// under its [`WeightId::const_name`].
pub(crate) struct WeightBinder {
    store: Arc<WeightStore>,
    map: Arc<WeightMap>,
    ids: HashMap<String, WeightId>,
}

impl WeightBinder {
    pub(crate) fn new(store: Arc<WeightStore>, map: Arc<WeightMap>) -> Self {
        let ids = map.iter().map(|(id, _, _)| (id.const_name(), id)).collect();
        Self { store, map, ids }
    }

    /// The store's mapped checkpoint files are still the files that were loaded (one `fstat` per
    /// file). `Engine::add_part` runs it on both sides of the load-time upload's reads: before, so no
    /// page of a changed file is read; after, so the bytes that upload read are the bytes the load
    /// validated. `WeightBinder::embed` and the expert refills run it around their runtime reads of the same mapping.
    pub(crate) fn check_sources(&self) -> Result<(), DeviceLoadError> {
        Ok(self.store.check_sources()?)
    }

    fn entry(
        &self,
        value: ValueId,
        name: &str,
        key: &str,
    ) -> Result<&WeightEntry, DeviceLoadError> {
        self.store.get(key).ok_or_else(|| DeviceLoadError::Unbound {
            value,
            name: name.to_string(),
        })
    }

    /// Resolve graph name `name` (of input `value`) to its view over the store. Only a mapped id
    /// binds: a name that is a store key but no const name of the map is [`DeviceLoadError::Unbound`]
    /// (SC-003).
    fn locate(&self, value: ValueId, name: &str) -> Result<Located, DeviceLoadError> {
        let unbound = || DeviceLoadError::Unbound {
            value,
            name: name.to_string(),
        };
        let (id, role) = match self.ids.get(name) {
            Some(&id) => (id, None),
            None => {
                let source = PackedSourceName::parse(name).ok_or_else(unbound)?;
                let id = *self.ids.get(source.linear_id()).ok_or_else(unbound)?;
                (id, Some(source.role()))
            }
        };
        let (Some(view), Some(handle)) = (self.map.view(id), self.map.handle(id)) else {
            return Err(unbound());
        };
        let parts = match view {
            WeightView::Stored(key) => vec![Part::Whole(key.clone())],
            WeightView::ExpertStack(keys) => keys.iter().cloned().map(Part::Whole).collect(),
            WeightView::RowRange { key, rows } => {
                vec![Part::Rows(key.clone(), rows.clone())]
            }
            WeightView::RowOrder { key, order } => {
                vec![Part::Ordered(key.clone(), Arc::clone(order))]
            }
            WeightView::IndexNarrow(key) => vec![Part::Narrowed(key.clone())],
            WeightView::BlockColumns { key, axis, cols } => {
                vec![Part::Columns(key.clone(), *axis, cols.clone())]
            }
        };
        let experts = matches!(view, WeightView::ExpertStack(_)).then_some(parts.len());
        Ok(Located {
            parts,
            format: handle.format,
            shape: handle.shape.clone(),
            role,
            experts,
        })
    }

    /// Resolve chunk const `name` (of input `value`, declared `aval`) to the rows `chunk.rows` of its
    /// parent: the parent view's parts, cut to those logical rows. Only a dense parent splits (legalize
    /// only splits a dense const), and the chunk must be as tall as its rows and as wide as the parent.
    fn locate_chunk(
        &self,
        value: ValueId,
        name: &str,
        aval: &TensorType,
        chunk: &Chunk,
    ) -> Result<Located, DeviceLoadError> {
        let parent = self.locate(value, &chunk.base)?;
        // A packed expert stack's source is `[experts, slab_bytes]`: its leading axis is the experts, one part
        // each, so a chunk is a run of whole experts.
        if let (HandleFormat::Packed(weight), Some(role), Some(experts)) =
            (parent.format, parent.role, parent.experts)
        {
            let stack = packed_stack_source_type(weight, experts, role);
            if chunk.rows.end > experts
                || aval.shape.first() != Some(&chunk.rows.len())
                || aval.shape[1..] != stack.shape[1..]
            {
                return Err(DeviceLoadError::WeightShape {
                    name: name.to_string(),
                    stored: stack.shape,
                    declared: aval.shape.clone(),
                });
            }
            return Ok(Located {
                parts: parent.parts[chunk.rows.clone()].to_vec(),
                experts: Some(chunk.rows.len()),
                ..parent
            });
        }
        let HandleFormat::Dense(_) = parent.format else {
            return Err(DeviceLoadError::UnboundPackedRole {
                value,
                name: name.to_string(),
            });
        };
        let parent_rows = parent.shape.first().copied().unwrap_or(0);
        let shape_error = || DeviceLoadError::WeightShape {
            name: name.to_string(),
            stored: parent.shape.clone(),
            declared: aval.shape.clone(),
        };
        if parent.role.is_some()
            || chunk.rows.end > parent_rows
            || aval.shape.first() != Some(&chunk.rows.len())
            || aval.shape[1..] != parent.shape[1..]
        {
            return Err(shape_error());
        }
        let mut parts = Vec::new();
        let mut held = 0;
        for part in &parent.parts {
            let (key, rows) = match part {
                Part::Rows(key, rows) => (key, rows.clone()),
                Part::Whole(key) => {
                    let total = self.entry(value, name, key.as_str())?.shape()[0];
                    (key, 0..total)
                }
                // A narrowed table is read whole: a chunk of it would split a derived buffer.
                Part::Narrowed(_) => return Err(shape_error()),
                // An ordered view is a gather of rows, not a row range.
                Part::Ordered(..) => return Err(shape_error()),
                // A column cut is a strided set of runs, not a row range.
                Part::Columns(..) => return Err(shape_error()),
            };
            let span = held..held + rows.len();
            held = span.end;
            let start = chunk.rows.start.max(span.start);
            let end = chunk.rows.end.min(span.end);
            if start < end {
                let first = rows.start + (start - span.start);
                parts.push(Part::Rows(key.clone(), first..first + (end - start)));
            }
        }
        Ok(Located {
            parts,
            format: parent.format,
            shape: aval.shape.clone(),
            role: None,
            experts: None,
        })
    }

    /// The stored bytes const `name` (input `value`, declared `aval`) binds: a dense const reads its
    /// view's elements as stored, a [`PackedSourceName`] const one source of a packed view.
    pub(crate) fn const_bytes(
        &self,
        value: ValueId,
        name: &str,
        aval: &TensorType,
        chunk: Option<&Chunk>,
    ) -> Result<ConstBytes, DeviceLoadError> {
        let located = match chunk {
            Some(chunk) => self.locate_chunk(value, name, aval, chunk)?,
            None => self.locate(value, name)?,
        };
        let wrong_role = || DeviceLoadError::UnboundPackedRole {
            value,
            name: name.to_string(),
        };
        let stored = match (located.format, located.role) {
            (HandleFormat::Dense(dtype), None) => {
                if located.shape != aval.shape {
                    return Err(DeviceLoadError::WeightShape {
                        name: name.to_string(),
                        stored: located.shape,
                        declared: aval.shape.clone(),
                    });
                }
                StoredAs::Dense(dtype)
            }
            (HandleFormat::Packed(weight), Some(role)) if weight.sources().contains(&role) => {
                match located.experts {
                    None => StoredAs::PackedSource,
                    Some(experts) => {
                        let expected = packed_stack_source_type(weight, experts, role);
                        if *aval != expected {
                            return Err(DeviceLoadError::WeightShape {
                                name: name.to_string(),
                                stored: expected.shape,
                                declared: aval.shape.clone(),
                            });
                        }
                        StoredAs::PackedStackSource {
                            slab_bytes: weight.slab_bytes(role),
                        }
                    }
                }
            }
            _ => return Err(wrong_role()),
        };
        let spans = located
            .parts
            .iter()
            .map(|part| self.spans(value, name, part, located.role))
            .collect::<Result<Vec<_>, _>>()?
            .concat();
        // A stacked source's length was checked against its padded type above; each expert's own bytes were
        // checked against the store entry by `span`.
        if stored == StoredAs::PackedSource {
            let len: usize = spans.iter().map(|span| span.bytes.len()).sum();
            if len != aval.numel() {
                return Err(DeviceLoadError::WeightShape {
                    name: name.to_string(),
                    stored: vec![len],
                    declared: aval.shape.clone(),
                });
            }
        }
        Ok(ConstBytes { spans, stored })
    }

    /// `part`'s byte runs in its entry (in source `role` of a packed one). A row run is whole stored
    /// rows: a dense row's elements, or a block format's run of `K / block_values` blocks (a planar
    /// source has no byte rows, and a map refuses a row range of one). A column range is one run per
    /// outer index: a dense entry's elements, or a block format's blocks of each row.
    fn spans(
        &self,
        value: ValueId,
        name: &str,
        part: &Part,
        role: Option<SourceRole>,
    ) -> Result<Vec<StoredSpan>, DeviceLoadError> {
        let key = match part {
            Part::Whole(key)
            | Part::Rows(key, _)
            | Part::Ordered(key, _)
            | Part::Narrowed(key)
            | Part::Columns(key, ..) => key,
        };
        let entry = self.entry(value, name, key.as_str())?;
        let (len, row_bytes) = match (entry, role) {
            (WeightEntry::Dense(dense), None) => {
                let len = dense.bytes().len();
                (len, dense.shape().first().map(|&rows| len / rows.max(1)))
            }
            (WeightEntry::Packed(payload), Some(role))
                if payload.weight().sources().contains(&role) =>
            {
                let weight = payload.weight();
                let row_bytes = (role == SourceRole::Blocks).then(|| weight.source_shape(role)[1]);
                (weight.source_bytes(role), row_bytes)
            }
            _ => {
                return Err(DeviceLoadError::UnboundPackedRole {
                    value,
                    name: name.to_string(),
                });
            }
        };
        let runs: Vec<Range<usize>> = match part {
            Part::Whole(_) | Part::Narrowed(_) => std::iter::once(0..len).collect(),
            Part::Rows(_, rows) => {
                let row_bytes = row_bytes.ok_or_else(|| planar_cut(name, SourceCut::RowRange))?;
                std::iter::once(rows.start * row_bytes..rows.end * row_bytes).collect()
            }
            Part::Ordered(_, order) => {
                let row_bytes = row_bytes.ok_or_else(|| planar_cut(name, SourceCut::RowOrder))?;
                order
                    .iter()
                    .map(|&row| row * row_bytes..(row + 1) * row_bytes)
                    .collect()
            }
            Part::Columns(_, axis, cols) => match (entry, role) {
                (WeightEntry::Dense(dense), None) => {
                    let shape = dense.shape();
                    let numel: usize = shape.iter().product::<usize>().max(1);
                    let unit = len / numel;
                    let outer: usize = shape[..*axis].iter().product();
                    let extent = shape[*axis];
                    let inner: usize = shape[*axis + 1..].iter().product::<usize>() * unit;
                    (0..outer)
                        .map(|o| {
                            let row = o * extent;
                            (row + cols.start) * inner..(row + cols.end) * inner
                        })
                        .collect()
                }
                (WeightEntry::Packed(payload), Some(SourceRole::Blocks)) => {
                    let weight = payload.weight();
                    let poot_quant::OperandStorage::Blocks(layout) =
                        weight.format().descriptor().storage
                    else {
                        return Err(planar_cut(name, SourceCut::ColumnRange));
                    };
                    let Some(row_bytes) = row_bytes else {
                        return Err(planar_cut(name, SourceCut::ColumnRange));
                    };
                    let first = cols.start / layout.values * layout.bytes;
                    let last = cols.end / layout.values * layout.bytes;
                    (0..weight.shape()[0])
                        .map(|row| row * row_bytes + first..row * row_bytes + last)
                        .collect()
                }
                _ => {
                    return Err(planar_cut(name, SourceCut::ColumnRange));
                }
            },
        };
        let generation =
            self.store
                .generation(key.as_str())
                .ok_or_else(|| DeviceLoadError::Unbound {
                    value,
                    name: name.to_string(),
                })?;
        runs.into_iter()
            .map(|bytes| {
                if bytes.end > len {
                    return Err(DeviceLoadError::WeightShape {
                        name: name.to_string(),
                        stored: vec![len],
                        declared: vec![bytes.end],
                    });
                }
                Ok(StoredSpan {
                    key: key.clone(),
                    generation,
                    role,
                    bytes,
                    narrowed: matches!(part, Part::Narrowed(_)),
                })
            })
            .collect()
    }

    /// The const `name` (stored as `bytes`) satisfies `bound`, the fact its graph declares about its words: the
    /// check that makes the declaration one the graph's consumers may rely on, as [`check_input`] is for a
    /// slot. Run before the residency lookup, so a copy another program uploaded is checked against this graph's
    /// declaration too.
    pub(crate) fn check_bound(
        &self,
        name: &str,
        bytes: &ConstBytes,
        bound: ValueBound,
    ) -> Result<(), DeviceLoadError> {
        match bound {
            ValueBound::Index(range) => self.check_range(name, bytes, range),
            ValueBound::FiniteIn(FragmentDtype::F16) => self.check_finite_in_f16(name, bytes),
            ValueBound::FiniteIn(FragmentDtype::Bf16) => Err(UnsupportedProgram::Bf16FiniteBound {
                name: name.to_string(),
            }
            .into()),
        }
    }

    /// Every element of the BF16 const `name` is finite once rounded to f16 ([`ValueBound::FiniteIn`]): the first
    /// one that is not is refused by its row-major index (POOT-1458, the ADR-0116 constant rule: a weight's range is
    /// fixed, so it is refused at bind and never scaled at run time).
    fn check_finite_in_f16(&self, name: &str, bytes: &ConstBytes) -> Result<(), DeviceLoadError> {
        let StoredAs::Dense(dtype) = bytes.stored else {
            return Err(UnsupportedProgram::BoundOnPackedSource {
                name: name.to_string(),
            }
            .into());
        };
        if dtype != DType::BF16 {
            return Err(DeviceLoadError::WeightDtype {
                name: name.to_string(),
                stored: dtype,
                declared: DType::BF16,
            });
        }
        let mut base = 0;
        for span in &bytes.spans {
            let mut stored = vec![0u8; span.bytes.len()];
            self.read_dense_span(name, span, &mut stored)?;
            if let Some((index, bits)) = first_past_f16_range(&stored) {
                return Err(DeviceLoadError::WeightPastF16Range {
                    name: name.to_string(),
                    index: base + index,
                    bits,
                });
            }
            base += stored.len() / 2;
        }
        Ok(())
    }

    /// The stored bytes of dense `span` of the const `name`, read into `out`.
    fn read_dense_span(
        &self,
        name: &str,
        span: &StoredSpan,
        out: &mut [u8],
    ) -> Result<(), DeviceLoadError> {
        match self.store.get(span.key.as_str()) {
            Some(WeightEntry::Dense(dense)) => dense
                .bytes()
                .read_at(span.bytes.clone(), out)
                .map_err(|source| DeviceLoadError::WeightRead {
                    name: name.to_string(),
                    source,
                }),
            _ => unreachable!("a dense const is built from a dense entry"),
        }
    }

    /// Every word of the I32 const `name` (stored as `bytes`) lies in `range`, the range its graph
    /// declares ([`poot_graph_ir::Builder::constant_ranged`]). The first word outside is refused by its
    /// row-major index, with the range.
    fn check_range(
        &self,
        name: &str,
        bytes: &ConstBytes,
        range: IndexRange,
    ) -> Result<(), DeviceLoadError> {
        let StoredAs::Dense(dtype) = bytes.stored else {
            return Err(UnsupportedProgram::BoundOnPackedSource {
                name: name.to_string(),
            }
            .into());
        };
        if dtype != DType::I32 {
            return Err(DeviceLoadError::WeightDtype {
                name: name.to_string(),
                stored: dtype,
                declared: DType::I32,
            });
        }
        let mut base = 0;
        for span in &bytes.spans {
            let mut stored = vec![0u8; span.bytes.len()];
            self.read_dense_span(name, span, &mut stored)?;
            // A narrowed span is an I64 table whose words the map range-checked into I32
            // ([`narrow_word`]).
            let words: Box<dyn Iterator<Item = i32> + '_> = if span.narrowed {
                Box::new(
                    stored
                        .as_chunks::<8>()
                        .0
                        .iter()
                        .map(|word| narrow_word(i64::from_le_bytes(*word))),
                )
            } else {
                Box::new(
                    stored
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|word| i32::from_le_bytes(*word)),
                )
            };
            let mut len = 0;
            for (index, value) in words.enumerate() {
                len += 1;
                if !range.contains(value) {
                    return Err(DeviceLoadError::WeightRange {
                        name: name.to_string(),
                        index: base + index,
                        value,
                        range,
                    });
                }
            }
            base += len;
        }
        Ok(())
    }

    /// The writer that lands `bytes` (a const of logical `shape`, planned in `storage`) in its device
    /// lane, a byte range at a time. A dense const with no encoding into `storage` is
    /// [`EncodeError::NoEncoding`].
    pub(crate) fn writer(
        &self,
        bytes: &ConstBytes,
        shape: &[usize],
        storage: BufferStorage,
        evict: bool,
        finite_in_f16: bool,
    ) -> Result<WeightWriter, EncodeError> {
        let encoding = match bytes.stored {
            StoredAs::Dense(dtype) => {
                crate::lanes::encoding_of(dtype, storage).ok_or(EncodeError::NoEncoding)?
            }
            // A packed source is its stored bytes as little-endian `u32` words (dquant.md D9).
            StoredAs::PackedSource | StoredAs::PackedStackSource { .. } => Encoding::PackedWords,
        };
        let mut starts = Vec::with_capacity(bytes.spans.len());
        let mut next = 0;
        for span in &bytes.spans {
            starts.push(next);
            next += match bytes.stored {
                StoredAs::PackedStackSource { slab_bytes } => slab_bytes,
                _ => span.data_len(),
            };
        }
        // A stack's last slab is padded to the stride: that padding is the allocation's zeros, not data.
        let data_len = bytes
            .spans
            .last()
            .map_or(0, |last| starts[starts.len() - 1] + last.data_len());
        Ok(WeightWriter {
            store: Arc::clone(&self.store),
            spans: bytes.spans.clone(),
            starts,
            encoding,
            shape: shape.to_vec(),
            data_len,
            evict,
            finite_in_f16,
            fault: Mutex::new(None),
        })
    }

    /// Where the hosted gather carrier named `name` (the `HOSTED_ROWS` slot `value`, declared `aval`, planned in
    /// `storage`) reads its rows: a dense table's `[rows, width]` rows as stored, or one source role of a packed
    /// table's stored rows. Nothing is decoded: the slot holds the table's own bytes (ADR-0103).
    pub(crate) fn hosted_table(
        &self,
        value: ValueId,
        name: &str,
        aval: &TensorType,
        storage: BufferStorage,
    ) -> Result<HostedTable, DeviceLoadError> {
        let located = self.locate(value, name)?;
        let shape_error = || DeviceLoadError::WeightShape {
            name: name.to_string(),
            stored: located.shape.clone(),
            declared: aval.shape.clone(),
        };
        let &[rows, width] = located.shape.as_slice() else {
            return Err(shape_error());
        };
        if width == 0 {
            return Err(shape_error());
        }
        let wrong_lane = || DeviceLoadError::WeightFormat {
            name: name.to_string(),
            stored: format!("{:?}", located.format),
            planned: storage,
        };
        let kind = match (located.format, located.role) {
            (HandleFormat::Dense(dtype), None) => {
                // The finite-F16 lane is refused: it is the one encoding that can fail on a row's data, and a
                // gather has no per-step error for it.
                if aval.dtype != dtype
                    || !aval.numel().is_multiple_of(width)
                    || !crate::lanes::encoding_of(dtype, storage).is_some_and(|encoding| {
                        encoding != crate::lanes::Encoding::PackedWordsFiniteF16
                    })
                {
                    return Err(wrong_lane());
                }
                RowKind::Dense { dtype, width }
            }
            (HandleFormat::Packed(weight), Some(role)) if weight.sources().contains(&role) => {
                let [stored_rows, row_bytes] = weight.source_shape(role);
                // The slot is `[n, row_bytes]` raw bytes in the words lane, and the role stores one row per
                // table row.
                if stored_rows != rows
                    || aval.shape.get(1) != Some(&row_bytes)
                    || aval.dtype != DType::I8
                {
                    return Err(shape_error());
                }
                RowKind::Packed { role, row_bytes }
            }
            _ => return Err(shape_error()),
        };
        let runs = located
            .parts
            .into_iter()
            .map(|part| match part {
                Part::Rows(key, rows) => Ok(RowRun { key, rows }),
                Part::Whole(key) => {
                    let rows = self.entry(value, name, key.as_str())?.shape()[0];
                    Ok(RowRun { key, rows: 0..rows })
                }
                // An index table is no table of rows, and a column cut is no row run.
                Part::Narrowed(_) | Part::Ordered(..) | Part::Columns(..) => Err(shape_error()),
            })
            .collect::<Result<Vec<_>, DeviceLoadError>>()?;
        Ok(HostedTable {
            name: name.to_string(),
            runs,
            rows,
            kind,
        })
    }

    /// Every stored byte run of `tables` in this store, for [`HostedResidency`](crate::HostedResidency)
    /// accounting, pre-population and eviction.
    pub(crate) fn hosted_spans<'a>(
        &self,
        tables: impl IntoIterator<Item = &'a HostedTable>,
    ) -> Vec<HostedByteSpan> {
        let mut spans = Vec::new();
        for table in tables {
            for run in &table.runs {
                let generation = self
                    .store
                    .generation(run.key.as_str())
                    .expect("load_weights checked every mapped key against this store");
                let (role, row_bytes) = match (self.store.get(run.key.as_str()), table.kind) {
                    (Some(WeightEntry::Dense(entry)), RowKind::Dense { .. }) => {
                        (None, entry.bytes().len() / entry.shape()[0])
                    }
                    (Some(_), RowKind::Packed { role, row_bytes }) => (Some(role), row_bytes),
                    _ => unreachable!("load_weights checked every mapped key against this store"),
                };
                spans.push(HostedByteSpan {
                    key: run.key.clone(),
                    generation,
                    role,
                    bytes: run.rows.start * row_bytes..run.rows.end * row_bytes,
                });
            }
        }
        spans
    }

    /// Pre-populate clean read-only file-backed PTEs for `span` (`HostedResidency::Resident`).
    pub(crate) fn populate_hosted_span(&self, span: &HostedByteSpan) {
        match (self.store.get(span.key.as_str()), span.role) {
            (Some(WeightEntry::Dense(entry)), None) => entry.bytes().populate(span.bytes.clone()),
            (Some(WeightEntry::Packed(payload)), Some(role)) => {
                payload.populate(role, span.bytes.clone());
            }
            _ => unreachable!("hosted_spans derived span from this store"),
        }
    }

    /// Drop the page-cache pages of `span` (`HostedResidency::Stream`, POOT-1424). Advisory; the bytes
    /// any later read returns do not change.
    pub(crate) fn evict_hosted_span(&self, span: &HostedByteSpan) {
        match (self.store.get(span.key.as_str()), span.role) {
            (Some(WeightEntry::Dense(entry)), None) => entry.bytes().evict(span.bytes.clone()),
            (Some(WeightEntry::Packed(payload)), Some(role)) => {
                payload.evict(role, span.bytes.clone());
            }
            _ => unreachable!("hosted_spans derived span from this store"),
        }
    }

    /// Check once per distinct mapped file (`StoredBytes::same_region`) that no checkpoint file read by
    /// any of `tables` changed since it was mapped (ADR-0103). Used at entry bind and as the single
    /// deduplicated pre-step `fstat` check per step in `Resident` mode.
    pub(crate) fn check_hosted_sources<'a>(
        &self,
        tables: impl IntoIterator<Item = &'a HostedTable>,
    ) -> Result<(), DeviceLoadError> {
        let mut checked: Vec<&poot_quant::StoredBytes> = Vec::new();
        for table in tables {
            for run in &table.runs {
                match (self.store.get(run.key.as_str()), table.kind) {
                    (Some(WeightEntry::Dense(entry)), RowKind::Dense { .. }) => {
                        let bytes = entry.bytes();
                        if !checked.iter().any(|seen| seen.same_region(bytes)) {
                            bytes.check_unchanged()?;
                            checked.push(bytes);
                        }
                    }
                    (Some(WeightEntry::Packed(payload)), RowKind::Packed { .. }) => {
                        for bytes in payload.stored() {
                            if !checked.iter().any(|seen| seen.same_region(bytes)) {
                                bytes.check_unchanged()?;
                                checked.push(bytes);
                            }
                        }
                    }
                    _ => unreachable!("load_weights checked every mapped key against this store"),
                }
            }
        }
        Ok(())
    }

    /// `Ok` when no file `table`'s rows are read from changed since it was mapped.
    fn check_table_sources(&self, table: &HostedTable) -> Result<(), DeviceLoadError> {
        for run in &table.runs {
            match self.store.get(run.key.as_str()) {
                Some(WeightEntry::Dense(entry)) => entry.bytes().check_unchanged()?,
                Some(WeightEntry::Packed(payload)) => payload.check_unchanged()?,
                None => unreachable!("load_weights checked every mapped key against this store"),
            }
        }
        Ok(())
    }

    /// The stored rows `ids` name of `table`, in order, in the lane `storage` the slot was planned in.
    ///
    /// An id outside the table is a typed [`BindError`] before a byte is returned, so nothing is written for a
    /// step that names a row the table lacks.
    ///
    /// In [`ResolvedHostedResidency::Stream`] mode, runs pre/post `check_table_sources`, `prefetch`
    /// (`POSIX_FADV_WILLNEED`) and positional `pread` (`read_at` / `read_verified`). In
    /// [`ResolvedHostedResidency::Resident`] mode (after the step's deduplicated pre-step
    /// [`Self::check_hosted_sources`]), copies row bytes directly from the private mapping into `stored`
    /// first and validates deferred block scales on `stored` ([`poot_quant::PackedPayload::slice_verified`]).
    pub(crate) fn gather_rows(
        &self,
        table: &HostedTable,
        ids: &[i32],
        storage: BufferStorage,
        mode: ResolvedHostedResidency,
    ) -> Result<HostedBytes, ExecError> {
        if mode == ResolvedHostedResidency::Stream {
            // ADR-0103 amendment: no page of a changed file is read, and the rows read are the validated
            // bytes only if the file did not change while they were read.
            self.check_table_sources(table)?;
        }
        let total: usize = table.runs.iter().map(|run| run.rows.len()).sum();
        debug_assert_eq!(total, table.rows);
        // Every id is checked before any row is read, and each row's place is resolved once.
        let mut located = Vec::with_capacity(ids.len());
        for &id in ids {
            // The run that holds row `id` of the table, and the row's place in that run's stored rows.
            let place = usize::try_from(id).ok().and_then(|mut row| {
                table
                    .runs
                    .iter()
                    .find_map(|run| match row.checked_sub(run.rows.len()) {
                        Some(past) => {
                            row = past;
                            None
                        }
                        None => Some((run, run.rows.start + row)),
                    })
            });
            located.push(place.ok_or_else(|| BindError::HostedRowOutOfRange {
                name: table.name.clone(),
                id,
                rows: total,
            })?);
        }
        if mode == ResolvedHostedResidency::Stream {
            // Hashed ids have no locality: ask the kernel for every row's pages at once, so the reads of a
            // cold table overlap on the disk instead of queueing one behind the other.
            for &(run, stored_row) in &located {
                match (self.store.get(run.key.as_str()), table.kind) {
                    (Some(WeightEntry::Dense(entry)), RowKind::Dense { .. }) => {
                        let row_bytes = entry.bytes().len() / entry.shape()[0];
                        entry
                            .bytes()
                            .prefetch(stored_row * row_bytes..(stored_row + 1) * row_bytes);
                    }
                    (Some(WeightEntry::Packed(payload)), RowKind::Packed { role, row_bytes }) => {
                        payload
                            .prefetch(role, stored_row * row_bytes..(stored_row + 1) * row_bytes);
                    }
                    _ => unreachable!("load_weights checked every mapped key against this store"),
                }
            }
        }
        let mut stored = Vec::new();
        for (run, stored_row) in located {
            match (self.store.get(run.key.as_str()), table.kind) {
                (Some(WeightEntry::Dense(entry)), RowKind::Dense { .. }) => {
                    let row_bytes = entry.bytes().len() / entry.shape()[0];
                    let range = stored_row * row_bytes..(stored_row + 1) * row_bytes;
                    let at = stored.len();
                    stored.resize(at + row_bytes, 0);
                    let res = match mode {
                        ResolvedHostedResidency::Stream => {
                            entry.bytes().read_at(range, &mut stored[at..])
                        }
                        ResolvedHostedResidency::Resident => {
                            entry.bytes().copy_slice(range, &mut stored[at..])
                        }
                    };
                    res.map_err(|source| DeviceLoadError::WeightRead {
                        name: table.name.clone(),
                        source,
                    })?;
                }
                (Some(WeightEntry::Packed(payload)), RowKind::Packed { role, row_bytes }) => {
                    // A deferred payload's stored values are checked on the private `stored` copy (ADR-0103
                    // amendment of 2026-10-27): a hosted row is content-checked like an uploaded one in
                    // both `Stream` (`read_verified`) and `Resident` (`slice_verified`) modes.
                    let range = stored_row * row_bytes..(stored_row + 1) * row_bytes;
                    let at = stored.len();
                    stored.resize(at + row_bytes, 0);
                    let res = match mode {
                        ResolvedHostedResidency::Stream => {
                            payload.read_verified(role, range, &mut stored[at..])
                        }
                        ResolvedHostedResidency::Resident => {
                            payload.slice_verified(role, range, &mut stored[at..])
                        }
                    };
                    res.map_err(|error| match error {
                        PayloadReadError::Read(source) => DeviceLoadError::WeightRead {
                            name: table.name.clone(),
                            source,
                        },
                        PayloadReadError::Content(source) => DeviceLoadError::WeightContent {
                            name: table.name.clone(),
                            source,
                        },
                    })?;
                }
                _ => unreachable!("load_weights checked every mapped key against this store"),
            }
        }
        let encoded = match table.kind {
            RowKind::Dense { dtype, width } => {
                crate::lanes::encode_stored(dtype, &[width], &stored, storage).map_err(|error| {
                    match error {
                        EncodeError::NoEncoding => DeviceLoadError::WeightFormat {
                            name: table.name.clone(),
                            stored: format!("{dtype:?}"),
                            planned: storage,
                        },
                        EncodeError::NonFiniteF16 { index, bits } => {
                            DeviceLoadError::NonFiniteF16Weight {
                                name: table.name.clone(),
                                index,
                                bits,
                            }
                        }
                    }
                })?
            }
            RowKind::Packed { .. } => crate::lanes::encode_words(&stored),
        };
        if mode == ResolvedHostedResidency::Stream {
            // The same check after the reads: a file modified while its rows were read is refused, not encoded.
            self.check_table_sources(table)?;
        }
        Ok(encoded)
    }
}

#[cfg(test)]
mod tests {
    use poot_quant::WeightFormat;
    use poot_quant::weights::{WeightEntry, WeightStore};
    use poot_quant::{PackedPayload, PackedWeight, SourceRole};
    use poot_weights::{MoeRole, WeightMap, WeightRole, WeightView};

    use super::*;

    /// The stored stream of a packed const: its spans back to back, a stack's runs padded to the slab stride
    /// (what [`WeightWriter`] reads, whole).
    fn stored_stream(binder: &WeightBinder, bytes: &ConstBytes) -> Vec<u8> {
        let writer = binder
            .writer(bytes, &[], BufferStorage::i32(), false, false)
            .expect("a packed source has an encoding");
        let mut out = vec![0u8; bytes.stored_len()];
        writer
            .read_stream(0..out.len(), &mut out)
            .expect("the fixture bytes read clean");
        out
    }

    /// Three Q8_0 experts of `out = 3, K = 32`: 102 bytes each (3 rows of one 34-byte block), not a whole
    /// number of `u32` words, viewed as the stack `id`.
    fn q8_stack() -> (WeightBinder, WeightId, Vec<Arc<PackedPayload>>) {
        let id = WeightId::layer(
            0,
            WeightRole::Moe(MoeRole::Stack(poot_weights::ExpertProj::Gate)),
        );
        let experts: Vec<Arc<PackedPayload>> = (0..3)
            .map(|e| {
                Arc::new(poot_quant::test_support::packed::random_payload(
                    WeightFormat::Q8_0,
                    [3, 32],
                    17 + e,
                ))
            })
            .collect();
        let mut store = WeightStore::builder();
        for (e, expert) in experts.iter().enumerate() {
            store
                .insert(format!("gate.{e}"), WeightEntry::Packed(Arc::clone(expert)))
                .unwrap();
        }
        let store = Arc::new(store.build());
        let mut map = WeightMap::builder(&store);
        map.map(
            id,
            WeightView::ExpertStack(
                (0..3)
                    .map(|e| WeightKey::from(format!("gate.{e}").as_str()))
                    .collect(),
            ),
        )
        .unwrap();
        let map = Arc::new(map.build());
        (WeightBinder::new(store, map), id, experts)
    }

    /// SC-002: a per-expert Q8_0 table with `out = 3, K = 32` (102 bytes per expert, not word-aligned) binds as
    /// one const per source role whose bytes are the experts back to back, each padded with zeros to the word
    /// stride (104 bytes), so expert `e` starts at byte `104 * e`. The padded type is the graph's declared
    /// carrier type; the declared per-expert type is refused by name. Mutation: drop the per-expert padding in
    /// [`WeightWriter::read_stream`]; the table is 306 bytes, expert 1 starts at byte 102 and every offset check goes
    /// red.
    #[test]
    fn an_unaligned_expert_table_binds_one_const_with_word_padded_slabs() {
        let (binder, id, experts) = q8_stack();
        let weight = PackedWeight::try_new(WeightFormat::Q8_0, [3, 32]).unwrap();
        let role = SourceRole::Blocks;
        assert_eq!(weight.source_bytes(role), 102);
        assert_eq!(weight.slab_bytes(role), 104);
        let name = PackedSourceName::new(&id.const_name(), role);
        let declared = packed_stack_source_type(weight, 3, role);
        let bytes = binder
            .const_bytes(ValueId::new(0), name.as_str(), &declared, None)
            .expect("the stacked source binds");
        assert_eq!(
            bytes.stored,
            StoredAs::PackedStackSource { slab_bytes: 104 }
        );
        assert_eq!(
            bytes.spans.len(),
            3,
            "one run per expert, one const per role"
        );
        let table = stored_stream(&binder, &bytes);
        assert_eq!(table.len(), 3 * 104);
        assert_eq!(bytes.stored_len(), table.len());
        for (e, expert) in experts.iter().enumerate() {
            let slab = &table[e * 104..(e + 1) * 104];
            assert_eq!(&slab[..102], expert.bytes(role), "expert {e}");
            assert_eq!(&slab[102..], [0, 0], "expert {e}'s word padding");
        }

        let per_expert = poot_graph_ir::packed_source_type(weight, role);
        assert!(matches!(
            binder.const_bytes(ValueId::new(0), name.as_str(), &per_expert, None),
            Err(DeviceLoadError::WeightShape { .. })
        ));
    }

    /// POOT-1300: a narrowed word outside I32 (only a modified source file holds one) saturates instead of
    /// panicking in the upload; the load-time upload's identity check after its reads refuses the file.
    /// Mutation: make `narrow_word` `unwrap` the conversion; the out-of-range rows go red.
    #[test]
    fn narrow_word_saturates_outside_i32() {
        assert_eq!(narrow_word(7), 7);
        assert_eq!(narrow_word(-7), -7);
        assert_eq!(narrow_word(i64::from(i32::MAX) + 1), i32::MAX);
        assert_eq!(narrow_word(i64::from(i32::MIN) - 1), i32::MIN);
        assert_eq!(narrow_word(i64::MAX), i32::MAX);
        assert_eq!(narrow_word(i64::MIN), i32::MIN);
    }

    /// POOT-1100 LP-4: a stack's writer fills any chunking of its range with the transport layout of
    /// `packed_source_words` over the slab-padded stream: each expert at its `slab_bytes` stride, the word
    /// padding between slabs zero, however the destination range is cut. Every chunk is handed pre-filled with
    /// garbage, so a gap the writer leaves unwritten shows.
    /// Mutation: drop the `out.fill(0)` that opens `WeightWriter::read_stream`; the gaps keep the garbage and
    /// this row goes red.
    #[test]
    fn a_stack_writer_fills_any_chunking_with_zero_gaps() {
        let (binder, id, experts) = q8_stack();
        let weight = PackedWeight::try_new(WeightFormat::Q8_0, [3, 32]).unwrap();
        let role = SourceRole::Blocks;
        let name = PackedSourceName::new(&id.const_name(), role);
        let declared = packed_stack_source_type(weight, 3, role);
        let bytes = binder
            .const_bytes(ValueId::new(0), name.as_str(), &declared, None)
            .expect("the stacked source binds");
        let writer = binder
            .writer(&bytes, &[], BufferStorage::i32(), false, false)
            .expect("a packed source has an encoding");
        let transport: Vec<u8> = poot_quant::packed_source_words(&stored_stream(&binder, &bytes))
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect();
        let len = writer.len();
        assert!(len <= transport.len());
        assert!(
            transport[len..].iter().all(|&b| b == 0),
            "what the writer leaves out is the allocation's zeros"
        );
        for chunk in [1usize, 3, 7, 104, 1000] {
            let mut out = vec![0xAAu8; len];
            let mut at = 0;
            while at < len {
                let n = chunk.min(len - at);
                writer.fill(at..at + n, &mut out[at..at + n]);
                at += n;
            }
            assert_eq!(out, transport[..len], "chunks of {chunk}");
        }
        for (e, expert) in experts.iter().enumerate() {
            let mut slab = vec![0xAAu8; 104];
            writer.fill(e * 104..(e + 1) * 104, &mut slab);
            assert_eq!(&slab[..102], expert.bytes(role), "expert {e}");
            assert_eq!(&slab[102..], [0, 0], "expert {e}'s word padding");
        }
    }

    /// POOT-1100: an I64 table read through `IndexNarrow` is written as the I32 table it narrows to, in any
    /// chunking, including a chunk that starts in the middle of a word (negatives and the I32 bounds included).
    /// Mutation: write the low byte of every narrowed word at lane 0 regardless of `offset % 4` (drop the `lane`
    /// index in `read_stream`); every chunking that cuts a word goes red.
    #[test]
    fn a_narrowed_index_table_is_written_as_i32_in_any_chunking() {
        let words = [0i64, 7, -3, i64::from(i32::MAX), i64::from(i32::MIN), 42];
        let raw: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let mut store = WeightStore::builder();
        store
            .insert(
                "t",
                WeightEntry::Dense(
                    poot_quant::weights::DenseWeight::try_new(DType::I64, vec![3, 2], raw.into())
                        .unwrap(),
                ),
            )
            .unwrap();
        let store = Arc::new(store.build());
        let id = WeightId::layer(0, WeightRole::Moe(MoeRole::HashTable));
        let mut map = WeightMap::builder(&store);
        map.map(id, WeightView::IndexNarrow(WeightKey::from("t")))
            .unwrap();
        let binder = WeightBinder::new(Arc::clone(&store), Arc::new(map.build()));
        let declared = TensorType::new(vec![3, 2], DType::I32);
        let bytes = binder
            .const_bytes(ValueId::new(0), &id.const_name(), &declared, None)
            .expect("the narrowed table binds");
        let writer = binder
            .writer(&bytes, &[3, 2], BufferStorage::i32(), false, false)
            .expect("an I32 table lands verbatim");
        let expected: Vec<u8> = words
            .iter()
            .flat_map(|&w| (w as i32).to_le_bytes())
            .collect();
        assert_eq!(writer.len(), expected.len());
        for chunk in [1usize, 3, 4, 5, 24] {
            let mut out = vec![0xAAu8; expected.len()];
            let mut at = 0;
            while at < out.len() {
                let n = chunk.min(out.len() - at);
                writer.fill(at..at + n, &mut out[at..at + n]);
                at += n;
            }
            assert_eq!(out, expected, "chunks of {chunk}");
        }
    }

    /// SC-004 (card 1067): a `{source}.chunkN` const of a packed expert stack (legalize's split of a table over the
    /// buffer limit) binds the run of whole experts the chunks before it leave off, padded to the slab stride like
    /// the whole table: chunk 0 of a 3-expert stack split 2 + 1 is experts 0 and 1, chunk 1 is expert 2 alone and
    /// starts at byte 0 of its own buffer. A chunk whose declared height disagrees with the experts it is
    /// placed over, or that runs past the stack, is refused by name.
    /// Mutation: in `locate_chunk` start the run one expert early (`chunk.rows.start.saturating_sub(1)`). Red:
    /// `assertion `left == right` failed: chunk 1  left: 208  right: 104` (the chunk holds two experts, not one).
    #[test]
    fn a_chunk_of_an_expert_stack_binds_its_run_of_experts() {
        let (binder, id, experts) = q8_stack();
        let weight = PackedWeight::try_new(WeightFormat::Q8_0, [3, 32]).unwrap();
        let role = SourceRole::Blocks;
        let parent = WeightRef::whole(id).with_source(role);
        let chunk_refs = [parent.with_chunk(0), parent.with_chunk(1)];
        let shape_of = |experts: usize| packed_stack_source_type(weight, experts, role);
        let declared = [shape_of(2), shape_of(1)];
        let placed = chunks(chunk_refs.iter().zip(&declared).enumerate().map(
            |(value, (weight, aval))| (ValueId::new(value as u32), *weight, aval.shape.as_slice()),
        ))
        .unwrap();
        for (index, (weight, aval)) in chunk_refs.iter().zip(&declared).enumerate() {
            let index = ValueId::new(index as u32);
            let bytes = binder
                .const_bytes(index, &weight.name(), aval, placed.get(&index))
                .expect("the chunk binds");
            assert_eq!(
                bytes.stored,
                StoredAs::PackedStackSource { slab_bytes: 104 }
            );
            let table = stored_stream(&binder, &bytes);
            let first = [0, 2][index.index()];
            assert_eq!(table.len(), aval.shape[0] * 104, "chunk {index}");
            for (offset, expert) in experts[first..first + aval.shape[0]].iter().enumerate() {
                let slab = &table[offset * 104..(offset + 1) * 104];
                assert_eq!(
                    &slab[..102],
                    expert.bytes(role),
                    "chunk {index}, expert {}",
                    first + offset
                );
                assert_eq!(&slab[102..], [0, 0]);
            }
        }

        // A chunk declared taller than the experts left past its start is refused, never clamped.
        let tall = shape_of(2);
        let past_the_end = Chunk {
            base: parent.name(),
            rows: 2..4,
        };
        assert!(matches!(
            binder.const_bytes(
                ValueId::new(0),
                &chunk_refs[1].name(),
                &tall,
                Some(&past_the_end)
            ),
            Err(DeviceLoadError::WeightShape { .. })
        ));
    }
}
