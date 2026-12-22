//! Weight uploads, shared by every executable that binds the same stored bytes.

use crate::binder::{self, StoredAs, WeightBinder};
use crate::device::{Device, WeightUpload};
use crate::engine::alloc::{allocate_native, element_count};
use crate::engine::device_error;
use crate::error::{DeviceLoadError, ExecError};
use crate::hosted_residency::HostedPopulation;
use crate::{HostMemory, LoadMemory};
use poot_graph_ir::{ValueBound, ValueId, ValueMeta};
use poot_quant::SourceRole;
use poot_quant::weights::StoreGeneration;
use poot_runtime_common::BufferRole;
use poot_target::BufferStorage;
use std::collections::HashMap;
use std::ops::Range;
use std::sync::{Arc, Mutex, Weak};

/// What one weight upload is: its stored byte runs, each named by the generation of the store
/// payload it reads (never the entry's key or the const name that reached it), and its planned
/// storage. Two ids viewing one payload share one upload (S62-9); two payloads that merely share a
/// name and shape (a replaced adapter) do not.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct ResidencyKey {
    runs: Vec<(StoreGeneration, Option<SourceRole>, Range<usize>)>,
    storage: BufferStorage,
}

/// One uploaded weight, shared by every executable that binds it. A weight is never arena-shared,
/// so `elems` is always the exact native device-element count a dispatch reading it should publish
/// (Card 547b) - for a packed source the uploaded `u32`-word count, never the logical element count
/// of the declared `TensorType`.
pub(super) struct ResidentWeight<D: Device> {
    pub(super) buffer: D::Buffer,
    pub(super) elems: usize,
    /// The bounds ([`ValueBound`]) these bytes are known to satisfy: checked once by whichever bind uploaded or
    /// first met them, never again for an executable that declares the same bound over the same bytes (the
    /// residency key names the bytes by store generation, so a replaced payload is a different weight).
    verified: Mutex<Vec<ValueBound>>,
}

impl<D: Device> ResidentWeight<D> {
    fn is_verified(&self, bound: ValueBound) -> bool {
        self.verified
            .lock()
            .expect("verdicts are not held across a panic")
            .contains(&bound)
    }

    fn record_verified(&self, bound: ValueBound) {
        let mut verified = self
            .verified
            .lock()
            .expect("verdicts are not held across a panic");
        if !verified.contains(&bound) {
            verified.push(bound);
        }
    }
}

/// One const to upload: the graph input, its name and declaration, its place in a stacked group, and
/// the lane its buffer is planned in.
#[derive(Clone, Copy)]
pub(super) struct ConstUpload<'a> {
    pub(super) value: ValueId,
    pub(super) name: &'a str,
    pub(super) meta: &'a ValueMeta,
    pub(super) chunk: Option<&'a binder::Chunk>,
    pub(super) storage: BufferStorage,
}

/// What one upload is and what its buffer holds, from where the bytes sit in the store alone: nothing is
/// read.
struct UploadShape {
    key: ResidencyKey,
    /// The lane the buffer is allocated in, and its native element count.
    storage: BufferStorage,
    elems: usize,
}

impl UploadShape {
    fn of(request: ConstUpload<'_>, bytes: &binder::ConstBytes) -> Result<Self, DeviceLoadError> {
        let key = ResidencyKey {
            runs: bytes
                .spans
                .iter()
                .map(|span| (span.generation, span.role, span.bytes.clone()))
                .collect(),
            storage: request.storage,
        };
        let packed = matches!(
            bytes.stored,
            StoredAs::PackedSource | StoredAs::PackedStackSource { .. }
        );
        // A generated kernel's packed-source argument always reads `u32` words (Card 642, dquant.md D9),
        // regardless of this value's declared I8/RawBytes logical dtype, padded by one zero word
        // (`poot_quant::packed_source_words`, the one definition of this layout).
        let (storage, elems) = if packed {
            (BufferStorage::i32(), bytes.stored_len().div_ceil(4) + 1)
        } else {
            (
                request.storage,
                element_count(request.storage, &request.meta.aval.shape)?,
            )
        };
        Ok(Self {
            key,
            storage,
            elems,
        })
    }

    /// The bytes the upload's buffer takes.
    fn bytes(&self) -> u64 {
        (self.elems.max(1) as u64).saturating_mul(self.storage.element().byte_width() as u64)
    }
}

/// The uploads a load would newly make, each counted once however many of its consts read it.
#[derive(Default)]
pub(super) struct NewUploads {
    counted: std::collections::HashSet<ResidencyKey>,
    pub(super) bytes: u64,
}

/// The engine's weight residency: which uploads are live, and what uploading them cost.
pub(super) struct WeightResidency<D: Device> {
    /// Every live weight upload, by what it uploads. Weak: an upload lives exactly as long as some
    /// executable (or a retired one the engine still holds) holds it, so a replaced adapter's weights are
    /// freed once nothing references them while a base shared with another executable stays.
    uploads: HashMap<ResidencyKey, Weak<ResidentWeight<D>>>,
    /// Bytes read from the weight store for uploads ([`crate::ExecutorStats::weight_bytes_read`]).
    bytes_read: u64,
    /// The host's resident memory at open and after the latest upload ([`crate::ExecutorStats::load_memory`]).
    load_memory: LoadMemory,
    /// Distinct hosted-table byte intervals pre-populated into `RssFile` PTEs on this engine.
    hosted_population: HostedPopulation,
}

impl<D: Device> WeightResidency<D> {
    pub(super) fn new() -> Self {
        Self {
            uploads: HashMap::new(),
            bytes_read: 0,
            load_memory: LoadMemory {
                opened: HostMemory::now(),
                uploaded: None,
            },
            hosted_population: HostedPopulation::default(),
        }
    }

    pub(super) fn hosted_population(&self) -> &HostedPopulation {
        &self.hosted_population
    }

    pub(super) fn hosted_population_mut(&mut self) -> &mut HostedPopulation {
        &mut self.hosted_population
    }

    /// Forget the uploads nothing holds any more.
    pub(super) fn release_unused(&mut self) {
        self.uploads.retain(|_, upload| upload.strong_count() > 0);
    }

    /// Read the host's resident memory now that an entry's weights are uploaded.
    pub(super) fn record_uploaded(&mut self) {
        self.load_memory.uploaded = HostMemory::now();
    }

    pub(super) fn bytes_read(&self) -> u64 {
        self.bytes_read
    }

    pub(super) fn load_memory(&self) -> LoadMemory {
        self.load_memory
    }

    /// Add to `new` the upload of the const `request` names where no executable holds it yet and `new`
    /// has not counted it: what [`Self::upload`] would allocate for it, from the same shape. No byte of
    /// the store is read.
    pub(super) fn count_new(
        &self,
        binder: &WeightBinder,
        request: ConstUpload<'_>,
        new: &mut NewUploads,
    ) -> Result<(), DeviceLoadError> {
        let bytes = binder.const_bytes(
            request.value,
            request.name,
            &request.meta.aval,
            request.chunk,
        )?;
        let shape = UploadShape::of(request, &bytes)?;
        let resident = self.uploads.get(&shape.key).and_then(Weak::upgrade);
        let size = shape.bytes();
        if resident.is_none() && new.counted.insert(shape.key) {
            new.bytes = new.bytes.saturating_add(size);
        }
        Ok(())
    }

    /// The writer for one weight upload, built once (the allocation and the write both use it) after checking
    /// the upload can land in its planned lane: nothing is read from the store and nothing is allocated yet, so a weight
    /// with no encoding is refused before it costs a buffer. A packed source is its stored bytes as `u32` words
    /// (SC-016). The bytes are checked as the write reads them ([`binder::WeightWriter::finish`]).
    fn writer(
        &mut self,
        binder: &WeightBinder,
        request: ConstUpload<'_>,
        bytes: &binder::ConstBytes,
        evict: bool,
        finite_in_f16: bool,
    ) -> Result<binder::WeightWriter, ExecError> {
        let ConstUpload {
            name,
            meta,
            storage,
            ..
        } = request;
        let writer = binder
            .writer(bytes, &meta.aval.shape, storage, evict, finite_in_f16)
            .map_err(|error| encode_error(error, bytes, name, storage))?;
        self.bytes_read += bytes.stored_len() as u64;
        Ok(writer)
    }

    /// The upload of the const `request` names on `device`, made on first use by any executable. The
    /// executable's [`WeightBinder`] resolves the const to stored byte runs; the store generations of those
    /// runs and the storage are the residency key, so two consts that read the same bytes (a tied head
    /// over the embedding) and two executables over one shared payload share one upload. A packed
    /// source never dequantizes or re-encodes: its bytes upload as the device's own `u32` words
    /// (SC-016). A weight buffer is never arena-shared, and a packed source's uploaded `u32`-word count is
    /// not a function of its declared `TensorType` (Card 547b) - so [`ResidentWeight::elems`] is always
    /// the buffer's own real native device-element count, computed once here and read back unchanged by
    /// every later dedup hit.
    pub(super) fn upload(
        &mut self,
        device: &mut D,
        binder: &WeightBinder,
        request: ConstUpload<'_>,
    ) -> Result<Arc<ResidentWeight<D>>, ExecError> {
        let ConstUpload {
            value,
            name,
            meta,
            chunk,
            storage,
        } = request;
        let bytes = binder.const_bytes(value, name, &meta.aval, chunk)?;
        let bound = meta.bound();
        let shape = UploadShape::of(request, &bytes)?;
        if let Some(resident) = self.uploads.get(&shape.key).and_then(Weak::upgrade) {
            // The bytes may be resident under another executable that declared no bound or another one, and this
            // graph's declaration is what its consumers rely on: a resident copy that has not met it is checked
            // here, and one that has is not read again.
            if let Some(bound) = bound
                && !resident.is_verified(bound)
            {
                binder.check_bound(name, &bytes, bound)?;
                resident.record_verified(bound);
            }
            return Ok(resident);
        }
        if let StoredAs::Dense(dtype) = bytes.stored {
            // The graph declares the checkpoint's dtype for the weight; any stored/declared difference is the
            // tracer's and is refused.
            if dtype != meta.aval.dtype {
                return Err(DeviceLoadError::WeightDtype {
                    name: name.to_string(),
                    stored: dtype,
                    declared: meta.aval.dtype,
                }
                .into());
            }
            if crate::lanes::encoding_of(dtype, storage).is_none() {
                return Err(DeviceLoadError::WeightFormat {
                    name: name.to_string(),
                    stored: format!("{dtype:?}"),
                    planned: storage,
                }
                .into());
            }
        }
        // The bound's one pass over the bytes is the upload's own read where the upload reads them and the bound is
        // one the writer checks; otherwise (a bound on an index table, a device that uploads sizes only) it is
        // a read of its own, so no bound goes unchecked.
        let upload = device.weight_upload();
        let fused = bound.filter(|&bound| {
            matches!(upload, WeightUpload::Bytes) && binder::WeightWriter::can_check(&bytes, bound)
        });
        if let Some(bound) = bound
            && fused.is_none()
        {
            binder.check_bound(name, &bytes, bound)?;
        }
        let writer = match upload {
            WeightUpload::Bytes => Some(self.writer(
                binder,
                request,
                &bytes,
                device.unified_memory(),
                fused.is_some(),
            )?),
            WeightUpload::SizeOnly => None,
        };
        let label = device.backend_name();
        // The shape's count is already native: a packed source's is its `u32` words (Card 642), never its
        // declared I8/RawBytes logical storage, which `BufferStorage::device_elems` refuses.
        let elems = shape.elems;
        let buffer = allocate_native(device, name, BufferRole::Weight, shape.storage, elems)?;
        if let Some(writer) = writer {
            device
                .write_with(&buffer, 0, writer.len(), &mut |range, out| {
                    writer.fill(range, out)
                })
                .map_err(device_error(label))?;
            // The upload's one read of the bytes also checked them: a refused weight is not published.
            writer.finish(name)?;
        }
        let resident = Arc::new(ResidentWeight {
            buffer,
            elems,
            verified: Mutex::new(bound.into_iter().collect()),
        });
        self.uploads.insert(shape.key, Arc::downgrade(&resident));
        Ok(resident)
    }
}

/// A weight upload's [`EncodeError`](crate::lanes::EncodeError) as the load error that names the weight.
pub(super) fn encode_error(
    error: crate::lanes::EncodeError,
    bytes: &binder::ConstBytes,
    name: &str,
    storage: BufferStorage,
) -> ExecError {
    match error {
        crate::lanes::EncodeError::NoEncoding => DeviceLoadError::WeightFormat {
            name: name.to_string(),
            stored: match bytes.stored {
                StoredAs::Dense(dtype) => format!("{dtype:?}"),
                StoredAs::PackedSource | StoredAs::PackedStackSource { .. } => {
                    unreachable!("a packed source always has an encoding")
                }
            },
            planned: storage,
        },
        crate::lanes::EncodeError::NonFiniteF16 { index, bits } => {
            DeviceLoadError::NonFiniteF16Weight {
                name: name.to_string(),
                index,
                bits,
            }
        }
    }
    .into()
}

#[cfg(test)]
mod test_probe {
    use super::WeightResidency;
    use crate::device::Device;

    impl<D: Device> WeightResidency<D> {
        /// How many uploads the residency still tracks, released or not.
        pub(in crate::engine) fn tracked_uploads(&self) -> usize {
            self.uploads.len()
        }
    }
}
