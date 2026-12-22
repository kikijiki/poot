//! Dependency-neutral ownership, layout and decoding of weight storage formats.
//!
//! Every weight storage format has one descriptor ([`WeightFormat::descriptor`]) and one
//! scalar decoder that interprets it; [`FormatDescriptor`] holds the design. Packed-weight
//! payloads preserve checkpoint-order source bytes. The crate does not parse checkpoints, define
//! graph values or derive backend transport layouts; it decodes values only when a caller asks.
//!
//! `unsafe` is denied crate-wide except in `stored/mapping.rs`, the one file mapping behind
//! [`StoredBytes`] (ADR-0103 amendment of 2026-10-09).

#[cfg(any(test, feature = "test-support"))]
mod binding;
mod blocks;
mod content;
mod decode;
pub mod families;
mod format;
mod grids;
mod planar;
#[cfg(any(test, feature = "test-support"))]
pub mod scalar;
#[cfg(not(any(test, feature = "test-support")))]
mod scalar;
mod stored;
#[cfg(any(test, feature = "test-support"))]
pub mod test_support;
#[cfg(test)]
mod tests;
pub mod weights;

use std::fmt;

use content::{BlockContentCheck, ContentCheck};
use decode::DecodeError;

pub use format::{
    Axis, BitLayout, BlockLayout, Extent, Field, FieldEncoding, FloatFormat, FormatDescriptor,
    GroupMap, HalfEmbedding, LaneOrder, Major, MinSign, OperandRole, OperandStorage, Piece,
    PlanarOperand, PlanarRole, ScaleEncoding, Segment, ValueMap, WeightFormat,
};
pub use stored::{MapError, ReadError, SliceError, SourceChanged, StoredBytes, read_split};

#[cfg(any(test, feature = "test-support"))]
pub use {
    binding::{PackedComponentRef, PackedStack, PackedStackComponentRef, packed_source_words},
    decode::scalar::ScalarError,
    format::{Digit, NonFinite},
};

/// A logical shape axis rejected by descriptor construction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LogicalAxis {
    /// The output (row) axis `out`, the first extent of `[out, K]`.
    Out,
    /// The reduction axis `K`, the second extent of `[out, K]`.
    K,
}

/// One source tensor of a [`PackedWeight`]: one GGUF buffer holding every block field, or one
/// safetensors tensor per operand role. [`PackedWeight::sources`] lists a weight's roles in the
/// descriptor's order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SourceRole {
    /// The one buffer of a block format ([`OperandStorage::Blocks`]).
    Blocks,
    /// One safetensors tensor of a planar format ([`OperandStorage::Planar`]).
    Planar(PlanarRole),
}

/// Typed failures from [`PackedWeight`] or [`PackedPayload`] construction.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PackedWeightError {
    /// A logical extent of the `[out, K]` shape is zero: a packed weight holds at least one value.
    ZeroExtent {
        /// The axis whose extent was zero.
        axis: LogicalAxis,
    },
    /// A block format's `K` is not a whole number of `block_values`-value blocks.
    PartialBlock {
        /// The block format that was requested.
        format: WeightFormat,
        /// The logical `K` that was supplied.
        k: usize,
        /// Values per block of `format`; `k` must be a multiple of it.
        block_values: usize,
    },
    /// `format` has no `Scale` operand (F32, F16, BF16): a packed weight always carries a scale.
    DenseFormat {
        /// The format that has no scale operand.
        format: WeightFormat,
    },
    /// A source's shape or byte accounting overflowed `usize`.
    Layout(DecodeError),
    /// [`PackedPayload::try_new`] was not given every source [`PackedWeight::sources`] names.
    MissingSource {
        /// The format whose source list was not satisfied.
        format: WeightFormat,
        /// The source that was not provided.
        role: SourceRole,
    },
    /// [`PackedPayload::try_new`] was given a source `format` does not name.
    UnexpectedSource {
        /// The format that was constructed.
        format: WeightFormat,
        /// The provided source that `format` does not name.
        role: SourceRole,
    },
    /// A source's byte length differs from the length the weight's shape and format require.
    SourceLengthMismatch {
        /// The format of the payload being built.
        format: WeightFormat,
        /// The source whose bytes have the wrong length.
        role: SourceRole,
        /// Byte length `PackedWeight::source_bytes` gives for `role`.
        expected: usize,
        /// Byte length of the bytes that were supplied.
        actual: usize,
    },
    /// A stored `Float`-encoded field decodes to NaN or an infinity (ADR-0101 decision 4):
    /// checked for every format, block or planar, at every stored element. GGUF's `d`/`dmin` and
    /// safetensors scales may legitimately be zero or negative; only finiteness is a fault.
    NonFiniteField {
        /// The format of the payload being built.
        format: WeightFormat,
        /// The source that holds the offending field.
        role: SourceRole,
        /// The operand whose stored field is not finite.
        operand: OperandRole,
        /// Index of the offending element within that operand's source.
        element: usize,
    },
    /// A planar nibble-packed `Codes` source with odd `K` has a nonzero high nibble in a row's last byte: the format leaves the unused half zero, so a nonzero value is a corrupt or mispacked row.
    NonZeroUnusedHighNibble {
        /// The logical row whose last byte is malformed.
        row: usize,
        /// Byte index of that byte within the whole `Codes` source.
        source_index: usize,
        /// The offending byte; its high nibble is nonzero.
        byte: u8,
    },
    /// A stored `GroupIndex` value (GPTQ act-order `g_idx[k]`) names no group: negative, or `>=`
    /// the format's group count. Checked once at construction (dquant.md 4, "kernels decode the
    /// admitted domain only"), so no decoder - the CPU oracle or a device kernel - ever reads an
    /// out-of-range group index; `poot_quant::decode::FormatDescriptor::group_of` already refused
    /// this per element for the CPU oracle, but a device kernel has no such check
    /// (`emit_group_of` trusts the admitted domain), so the fault must be caught here instead.
    GroupIndexOutOfRange {
        /// The GPTQ format whose `g_idx` was checked.
        format: WeightFormat,
        /// The reduction index whose `g_idx` entry is out of range.
        k: usize,
        /// The stored group index, negative or at or past `groups`.
        value: i64,
        /// The format's group count: valid indices are `0..groups`.
        groups: usize,
    },
    /// [`PackedPayload::gather_rows`] over a planar format: its rows are not whole byte runs of one
    /// source (a GPTQ/AWQ code tensor is K-major), so a row gather would have to repack.
    RowGatherStorage {
        /// The planar format that was asked to gather rows.
        format: WeightFormat,
    },
    /// [`PackedPayload::gather_rows`] parts that do not share one
    /// format and `K`.
    RowGatherParts {
        /// The first part, whose format and `K` every other part must match.
        first: PackedWeight,
        /// The first part that differs from `first` in format or `K`.
        other: PackedWeight,
    },
    /// [`PackedPayload::gather_rows`] named a row past the parts' stacked rows.
    RowOutOfRange {
        /// The requested row index.
        row: usize,
        /// Total rows stacked across the parts.
        rows: usize,
    },
    #[cfg(any(test, feature = "test-support"))]
    /// [`PackedStack::try_new`] was given no experts: there is no table to build.
    StackEmpty,
    #[cfg(any(test, feature = "test-support"))]
    /// [`PackedStack::try_new`] experts that do not share one format and shape: a stacked table has
    /// one descriptor, so the experts' slabs are all alike.
    StackParts {
        /// The first expert, whose format and shape every other expert must match.
        first: PackedWeight,
        /// The first expert that differs from `first`.
        other: PackedWeight,
    },
}

impl From<DecodeError> for PackedWeightError {
    fn from(error: DecodeError) -> Self {
        Self::Layout(error)
    }
}

impl fmt::Display for PackedWeightError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroExtent { axis } => write!(f, "logical {axis:?} extent must be positive"),
            Self::PartialBlock {
                format,
                k,
                block_values,
            } => write!(
                f,
                "{format:?} K={k} is not a whole number of {block_values}-value blocks"
            ),
            Self::DenseFormat { format } => {
                write!(f, "{format:?} has no Scale operand and cannot be packed")
            }
            Self::Layout(error) => write!(f, "{error}"),
            Self::MissingSource { format, role } => {
                write!(f, "{format:?} needs a {role:?} source")
            }
            Self::UnexpectedSource { format, role } => {
                write!(f, "{format:?} does not have a {role:?} source")
            }
            Self::SourceLengthMismatch {
                format,
                role,
                expected,
                actual,
            } => write!(
                f,
                "{format:?} {role:?} source length mismatch: expected {expected}, got {actual}"
            ),
            Self::NonFiniteField {
                format,
                role,
                operand,
                element,
            } => write!(
                f,
                "{format:?} {role:?} {operand:?} element {element} is not finite"
            ),
            Self::NonZeroUnusedHighNibble {
                row,
                source_index,
                byte,
            } => write!(
                f,
                "row {row} source byte {source_index} has nonzero unused high nibble: {byte:#04x}"
            ),
            Self::GroupIndexOutOfRange {
                format,
                k,
                value,
                groups,
            } => write!(
                f,
                "{format:?} g_idx[{k}] = {value} names no group (must be 0..{groups})"
            ),
            Self::RowGatherStorage { format } => write!(
                f,
                "{format:?} is planar: its rows are not byte runs of one source, so they cannot be gathered"
            ),
            Self::RowGatherParts { first, other } => write!(
                f,
                "row-gather parts must share one format and K: {first:?} vs {other:?}"
            ),
            Self::RowOutOfRange { row, rows } => {
                write!(f, "row {row} is past the parts' {rows} stacked rows")
            }
            #[cfg(any(test, feature = "test-support"))]
            Self::StackEmpty => write!(f, "an expert stack needs at least one expert, got none"),
            #[cfg(any(test, feature = "test-support"))]
            Self::StackParts { first, other } => write!(
                f,
                "expert stack parts must share one format and shape: {first:?} vs {other:?}"
            ),
        }
    }
}

impl std::error::Error for PackedWeightError {}

/// One logical `[out, K]` packed weight: which format, which shape. Every source fact - which
/// tensors it needs ([`Self::sources`]), their shapes and byte lengths ([`Self::source_shape`],
/// [`Self::source_bytes`]) - is derived from `format`'s [`FormatDescriptor`], never
/// restated here.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PackedWeight {
    format: WeightFormat,
    shape: [usize; 2],
}

impl PackedWeight {
    /// Reject a zero extent, a `K` that is not a whole number of blocks for a block format, and a
    /// dense format (no `Scale` operand). Also proves every source's shape and byte accounting fits
    /// `usize`, so [`Self::source_shape`] and [`Self::source_bytes`] are infallible afterwards.
    pub fn try_new(format: WeightFormat, shape: [usize; 2]) -> Result<Self, PackedWeightError> {
        let [out, k] = shape;
        if out == 0 {
            return Err(PackedWeightError::ZeroExtent {
                axis: LogicalAxis::Out,
            });
        }
        if k == 0 {
            return Err(PackedWeightError::ZeroExtent {
                axis: LogicalAxis::K,
            });
        }
        let descriptor = format.descriptor();
        if let OperandStorage::Blocks(layout) = descriptor.storage
            && !k.is_multiple_of(layout.values)
        {
            return Err(PackedWeightError::PartialBlock {
                format,
                k,
                block_values: layout.values,
            });
        }
        if !descriptor.has_scale() {
            return Err(PackedWeightError::DenseFormat { format });
        }

        let weight = Self { format, shape };
        for role in weight.sources() {
            weight.try_source_bytes(role)?;
        }
        Ok(weight)
    }

    /// The storage format of every value in this weight.
    pub const fn format(self) -> WeightFormat {
        self.format
    }

    /// The logical `[out, K]` shape: `out` rows of `K` values.
    pub const fn shape(self) -> [usize; 2] {
        self.shape
    }

    /// This weight's source tensors, in the descriptor's order.
    pub fn sources(self) -> Vec<SourceRole> {
        match self.format.descriptor().storage {
            OperandStorage::Blocks(_) => vec![SourceRole::Blocks],
            OperandStorage::Planar(layout) => layout
                .operands
                .iter()
                .map(|operand| SourceRole::Planar(operand.role))
                .collect(),
        }
    }

    fn try_source_shape(self, role: SourceRole) -> Result<[usize; 2], DecodeError> {
        let descriptor = self.format.descriptor();
        match role {
            SourceRole::Blocks => {
                let OperandStorage::Blocks(layout) = descriptor.storage else {
                    return Err(DecodeError::WrongStorage {
                        format: self.format,
                    });
                };
                let row_blocks = self.shape[1] / layout.values;
                let row_bytes =
                    row_blocks
                        .checked_mul(layout.bytes)
                        .ok_or(DecodeError::Overflow {
                            format: self.format,
                        })?;
                Ok([self.shape[0], row_bytes])
            }
            SourceRole::Planar(operand_role) => descriptor.source_shape(operand_role, self.shape),
        }
    }

    fn try_source_bytes(self, role: SourceRole) -> Result<usize, DecodeError> {
        let [rows, row_bytes] = self.try_source_shape(role)?;
        rows.checked_mul(row_bytes).ok_or(DecodeError::Overflow {
            format: self.format,
        })
    }

    /// The `[rows, row_bytes]` grid of `role`'s source tensor: `rows` stored rows, each
    /// `row_bytes` bytes.
    ///
    /// Panics if `role` is not one of [`Self::sources`]: [`Self::try_new`] already proved every
    /// source of this weight fits `usize`, so the only way this can fail is a role this weight does
    /// not have.
    pub fn source_shape(self, role: SourceRole) -> [usize; 2] {
        self.try_source_shape(role).unwrap_or_else(|error| {
            panic!("{role:?} is not a source of {:?}: {error}", self.format)
        })
    }

    /// `source_shape(role)`'s two extents multiplied.
    pub fn source_bytes(self, role: SourceRole) -> usize {
        let [rows, row_bytes] = self.source_shape(role);
        rows * row_bytes
    }

    /// The bytes one expert of a stacked table holds of `role`: [`Self::source_bytes`] padded up to
    /// whole `u32` words, so every expert's slab starts on a word boundary and a kernel finds expert
    /// `e`'s source at word `e * slab_words(role)`.
    pub fn slab_bytes(self, role: SourceRole) -> usize {
        self.source_bytes(role).next_multiple_of(4)
    }

    /// [`Self::slab_bytes`] in `u32` words: the per-expert stride of a stacked table's `role` source.
    pub fn slab_words(self, role: SourceRole) -> usize {
        self.slab_bytes(role) / 4
    }

    /// The most experts one stacked table of this weight holds with every source addressable: the indexed kernels
    /// reach expert `e`'s slab at word offset `e * slab_words(role)` held in the backend's index type, and the
    /// uploaded table carries one zero guard word past the last slab, so a table of `E` experts needs
    /// `E * slab_words(role) + 1 <= max_word_offset` for every [`Self::sources`] role (~16 GiB of one source on a
    /// 32-bit backend; `max_word_offset` is the backend's own bound). A larger stack is split into expert ranges,
    /// each its own table.
    pub fn max_stack_experts(self, max_word_offset: u64) -> usize {
        let addressable_data_words = max_word_offset.saturating_sub(1);
        self.sources()
            .into_iter()
            .map(|role| {
                let per_expert_words = (self.slab_words(role) as u64).max(1);
                usize::try_from(addressable_data_words / per_expert_words).unwrap_or(usize::MAX)
            })
            .min()
            .unwrap_or(0)
    }

    /// `source_bytes` summed over every [`Self::sources`]: the total authoritative byte footprint
    /// of this weight, for byte accounting and limits.
    pub fn total_source_bytes(self) -> usize {
        self.sources()
            .into_iter()
            .map(|role| self.source_bytes(role))
            .sum()
    }
}

/// One payload source: its role and its bytes. Identity is role + bytes.
#[derive(Clone, Debug, PartialEq, Eq)]
struct PayloadSource {
    role: SourceRole,
    bytes: StoredBytes,
}

/// Authoritative, immutable source storage for one packed weight.
#[derive(Debug, Clone)]
pub struct PackedPayload {
    weight: PackedWeight,
    /// One entry per [`PackedWeight::sources`] role, in that order.
    sources: Vec<PayloadSource>,
    content: Content,
}

/// Whether a payload's stored values passed the content check ([`PackedPayload::try_new`]) or are checked as
/// they are read off their file ([`PackedPayload::try_new_deferred`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Content {
    Checked,
    Deferred,
}

/// [`PackedPayload::read_verified`] refused a range.
#[derive(Debug)]
pub enum PayloadReadError {
    /// The bytes could not be read.
    Read(ReadError),
    /// The bytes were read and a stored value failed the content check.
    Content(PackedWeightError),
}

impl fmt::Display for PayloadReadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Read(error) => error.fmt(f),
            Self::Content(error) => error.fmt(f),
        }
    }
}

impl std::error::Error for PayloadReadError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Read(error) => Some(error),
            Self::Content(error) => Some(error),
        }
    }
}

impl PartialEq for PackedPayload {
    fn eq(&self, other: &Self) -> bool {
        self.weight == other.weight && self.sources == other.sources
    }
}

impl Eq for PackedPayload {}

impl PackedPayload {
    /// Bind `weight` to its source bytes, one per [`PackedWeight::sources`] role (any order,
    /// exactly those roles, each of the byte length [`PackedWeight::source_bytes`] states).
    pub fn try_new(
        weight: PackedWeight,
        sources: impl IntoIterator<Item = (SourceRole, StoredBytes)>,
    ) -> Result<Self, PackedWeightError> {
        let ordered = Self::bind_sources(weight, sources)?;
        validate_content(weight, &ordered)?;
        Ok(Self {
            weight,
            sources: ordered,
            content: Content::Checked,
        })
    }

    /// [`Self::try_new`] for sources read off a checkpoint file, where the content check must not be a
    /// pass of its own over the whole file. A block format's stored values are checked block by block as
    /// [`Self::read_verified`] reads them (the one pass that stages the weight for the device) and as
    /// [`Self::decode_row`] reads a row; nothing here touches a byte. A planar format's content check
    /// (group indices, padding nibbles) is not block-local, so it runs here, as in [`Self::try_new`].
    pub fn try_new_deferred(
        weight: PackedWeight,
        sources: impl IntoIterator<Item = (SourceRole, StoredBytes)>,
    ) -> Result<Self, PackedWeightError> {
        let ordered = Self::bind_sources(weight, sources)?;
        let content = match weight.format().descriptor().storage {
            OperandStorage::Blocks(_) => Content::Deferred,
            OperandStorage::Planar(_) => {
                validate_content(weight, &ordered)?;
                Content::Checked
            }
        };
        Ok(Self {
            weight,
            sources: ordered,
            content,
        })
    }

    /// Whether this payload's stored values are still to be checked as they are read
    /// ([`Self::try_new_deferred`]); [`Self::bytes`] of such a payload is unchecked.
    #[cfg(any(test, feature = "test-support"))]
    const fn content_pending(&self) -> bool {
        matches!(self.content, Content::Deferred)
    }

    fn bind_sources(
        weight: PackedWeight,
        sources: impl IntoIterator<Item = (SourceRole, StoredBytes)>,
    ) -> Result<Vec<PayloadSource>, PackedWeightError> {
        let mut provided: Vec<(SourceRole, StoredBytes)> = sources.into_iter().collect();
        let mut ordered = Vec::with_capacity(provided.len());
        for role in weight.sources() {
            let position = provided
                .iter()
                .position(|(source_role, _)| *source_role == role)
                .ok_or(PackedWeightError::MissingSource {
                    format: weight.format,
                    role,
                })?;
            let (_, bytes) = provided.remove(position);
            let expected = weight.source_bytes(role);
            if bytes.len() != expected {
                return Err(PackedWeightError::SourceLengthMismatch {
                    format: weight.format,
                    role,
                    expected,
                    actual: bytes.len(),
                });
            }
            ordered.push(PayloadSource { role, bytes });
        }
        if let Some((role, _)) = provided.into_iter().next() {
            return Err(PackedWeightError::UnexpectedSource {
                format: weight.format,
                role,
            });
        }

        Ok(ordered)
    }

    /// The descriptor this payload's sources were validated against.
    pub const fn weight(&self) -> PackedWeight {
        self.weight
    }

    /// `role`'s source bytes. Panics if `role` is not one of this payload's sources (see
    /// [`PackedWeight::sources`]).
    pub fn bytes(&self, role: SourceRole) -> &[u8] {
        self.source(role).bytes.as_slice()
    }

    /// Copy `range` of `role`'s source bytes into `out` by a positional file read
    /// ([`StoredBytes::read_at`]), checking the stored values of a [`Self::content_pending`] payload on the
    /// bytes just read. The check runs on whole blocks: a range that starts or ends inside a block also
    /// reads the block's missing head or tail (less than two blocks per call), so every block of the
    /// range is checked whole. Panics if `role` is not one of this payload's sources.
    pub fn read_verified(
        &self,
        role: SourceRole,
        range: std::ops::Range<usize>,
        out: &mut [u8],
    ) -> Result<(), PayloadReadError> {
        let source = &self.source(role).bytes;
        source
            .read_at(range.clone(), out)
            .map_err(PayloadReadError::Read)?;
        self.verify_copied(source, range, out, StoredBytes::read_at)
    }

    /// Copy `range` of `role`'s source bytes from the private file mapping into `out` FIRST
    /// ([`StoredBytes::copy_slice`]), and then check the stored values of a [`Self::content_pending`]
    /// payload on `out` (zero TOCTOU between block-scale validation and device staging, zero `pread` or
    /// `fadvise` syscalls). Panics if `role` is not one of this payload's sources.
    pub fn slice_verified(
        &self,
        role: SourceRole,
        range: std::ops::Range<usize>,
        out: &mut [u8],
    ) -> Result<(), PayloadReadError> {
        let source = &self.source(role).bytes;
        source
            .copy_slice(range.clone(), out)
            .map_err(PayloadReadError::Read)?;
        self.verify_copied(source, range, out, StoredBytes::copy_slice)
    }

    fn verify_copied(
        &self,
        source: &StoredBytes,
        range: std::ops::Range<usize>,
        out: &[u8],
        read_edge: impl Fn(&StoredBytes, std::ops::Range<usize>, &mut [u8]) -> Result<(), ReadError>,
    ) -> Result<(), PayloadReadError> {
        let Content::Deferred = self.content else {
            return Ok(());
        };
        let check = self.block_check().map_err(PayloadReadError::Content)?;
        let ContentCheck::Blocks(blocks) = &*check else {
            unreachable!("a deferred payload is a block format")
        };
        let block = blocks.block_bytes();
        let (first, last) = (
            range.start.next_multiple_of(block),
            range.end / block * block,
        );
        if first < last {
            self.check_blocks(blocks, first, &out[first - range.start..last - range.start])?;
        }
        // The block a range starts or ends inside is checked on its own copy: the part outside the range is
        // read beside the part already copied into `out`.
        let mut edges = Vec::with_capacity(2);
        if !range.start.is_multiple_of(block) {
            edges.push(range.start / block * block);
        }
        if !range.end.is_multiple_of(block) && edges.last() != Some(&(range.end / block * block)) {
            edges.push(range.end / block * block);
        }
        let mut copy = vec![0u8; block];
        for start in edges {
            let end = start + block;
            let (lo, hi) = (range.start.max(start), range.end.min(end));
            read_edge(source, start..lo, &mut copy[..lo - start])
                .map_err(PayloadReadError::Read)?;
            copy[lo - start..hi - start].copy_from_slice(&out[lo - range.start..hi - range.start]);
            read_edge(source, hi..end, &mut copy[hi - start..]).map_err(PayloadReadError::Read)?;
            self.check_blocks(blocks, start, &copy)?;
        }
        Ok(())
    }

    /// Drop the page-cache pages of `range` of `role`'s source bytes ([`StoredBytes::evict`]). Panics if
    /// `role` is not one of this payload's sources.
    pub fn evict(&self, role: SourceRole, range: std::ops::Range<usize>) {
        self.source(role).bytes.evict(range);
    }

    /// Ask the kernel to read `range` of `role`'s source bytes into the page cache ahead of a read of it
    /// ([`StoredBytes::prefetch`]). Panics if `role` is not one of this payload's sources.
    pub fn prefetch(&self, role: SourceRole, range: std::ops::Range<usize>) {
        self.source(role).bytes.prefetch(range);
    }

    /// Pre-populate clean read-only file-backed PTEs for `range` of `role`'s source bytes
    /// ([`StoredBytes::populate`]). Panics if `role` is not one of this payload's sources.
    pub fn populate(&self, role: SourceRole, range: std::ops::Range<usize>) {
        self.source(role).bytes.populate(range);
    }

    fn block_check(&self) -> Result<std::sync::Arc<ContentCheck>, PackedWeightError> {
        ContentCheck::of(self.weight.format()).map_err(PackedWeightError::Layout)
    }

    /// The content check of whole blocks `bytes`, which start at payload byte `offset` (a multiple of the
    /// block size).
    fn check_blocks(
        &self,
        check: &BlockContentCheck,
        offset: usize,
        bytes: &[u8],
    ) -> Result<(), PayloadReadError> {
        match check.first_non_finite(bytes, &mut ()) {
            None => Ok(()),
            Some((operand, element)) => Err(PayloadReadError::Content(
                PackedWeightError::NonFiniteField {
                    format: self.weight.format(),
                    role: SourceRole::Blocks,
                    operand,
                    element: offset / check.block_bytes() * check.values() + element,
                },
            )),
        }
    }

    /// `Ok` when no file this payload's sources are read from changed since it was mapped
    /// ([`StoredBytes::check_unchanged`]): the identity check of the bytes this payload reads, without the walk
    /// over every other weight of a store that [`crate::WeightStore::check_sources`] makes.
    pub fn check_unchanged(&self) -> Result<(), SourceChanged> {
        self.stored().try_for_each(StoredBytes::check_unchanged)
    }

    /// Every source's owner, in [`PackedWeight::sources`] order.
    pub fn stored(&self) -> impl Iterator<Item = &StoredBytes> {
        self.sources.iter().map(|source| &source.bytes)
    }

    fn source(&self, role: SourceRole) -> &PayloadSource {
        self.sources
            .iter()
            .find(|source| source.role == role)
            .unwrap_or_else(|| panic!("{role:?} is not a source of {:?}", self.weight.format()))
    }

    /// The weight [`Self::gather_rows`] yields for `rows` rows of `parts`, checked without touching a byte:
    /// the parts are block-format and share one format and `K`. The one rule the gather and a
    /// `poot_weights` map's shape-only handle both follow.
    pub fn gathered_weight(
        parts: &[&Self],
        rows: usize,
    ) -> Result<PackedWeight, PackedWeightError> {
        let Some(first) = parts.first().map(|part| part.weight) else {
            return Err(PackedWeightError::RowOutOfRange { row: 0, rows: 0 });
        };
        let format = first.format();
        if !matches!(format.descriptor().storage, OperandStorage::Blocks(_)) {
            return Err(PackedWeightError::RowGatherStorage { format });
        }
        if let Some(other) = parts
            .iter()
            .map(|part| part.weight)
            .find(|weight| weight.format() != format || weight.shape()[1] != first.shape()[1])
        {
            return Err(PackedWeightError::RowGatherParts { first, other });
        }
        PackedWeight::try_new(format, [rows, first.shape()[1]])
    }

    /// A new block-format payload whose logical rows are `rows` of `parts` stacked in order (row
    /// `r` of the stack is row `r - offset` of the part holding it): the loader's row slicing, row
    /// permutation and row concatenation (fused q|k|v slices, llama's q/k un-permute, gate||up), done
    /// on the stored blocks byte for byte, never through a decode. A row of a block format is a whole
    /// run of `K / block_values` blocks, so the gathered bytes are exactly the stored ones.
    #[cfg(any(test, feature = "test-support"))]
    pub fn gather_rows(parts: &[&Self], rows: &[usize]) -> Result<Self, PackedWeightError> {
        let Some(first) = parts.first().map(|part| part.weight) else {
            return Err(PackedWeightError::RowOutOfRange {
                row: rows.first().copied().unwrap_or(0),
                rows: 0,
            });
        };
        let weight = Self::gathered_weight(parts, rows.len())?;
        let [_, row_bytes] = first.source_shape(SourceRole::Blocks);
        let stacked: usize = parts.iter().map(|part| part.weight.shape()[0]).sum();
        let locate = |row: usize| {
            let mut local = row;
            parts
                .iter()
                .find(|part| {
                    let held = part.weight.shape()[0];
                    if local < held {
                        return true;
                    }
                    local -= held;
                    false
                })
                .map(|part| (*part, local))
                .ok_or(PackedWeightError::RowOutOfRange { row, rows: stacked })
        };
        // One part and an ascending contiguous run of rows is one contiguous byte run of the
        // part's source: a view of it, not a copy.
        let contiguous = rows.windows(2).all(|pair| pair[1] == pair[0] + 1);
        if let ([only], true, Some(&first_row)) = (parts, contiguous, rows.first())
            && first_row + rows.len() <= only.weight.shape()[0]
        {
            let start = first_row * row_bytes;
            let view = only
                .source(SourceRole::Blocks)
                .bytes
                .slice(start..start + rows.len() * row_bytes)
                .expect("the run lies within the part's rows");
            return Self::try_new(weight, [(SourceRole::Blocks, view)]);
        }
        let mut bytes = Vec::with_capacity(rows.len() * row_bytes);
        for &row in rows {
            let (part, local) = locate(row)?;
            let start = local * row_bytes;
            bytes.extend_from_slice(&part.bytes(SourceRole::Blocks)[start..start + row_bytes]);
        }
        Self::try_new(weight, [(SourceRole::Blocks, StoredBytes::from(bytes))])
    }
}

/// Content checks for every packed format (ADR-0103 decision 4): every stored value of a
/// `Float`-encoded field, block or planar, must decode finite, and (E2M1 only) an odd `K`'s packed
/// padding nibble must be zero. Positivity is not checked: GGUF `d`/`dmin` and safetensors scales may
/// legitimately be zero or negative. A scheme's own value-formula and range checks are
/// Card 541's oracle, not this content check.
fn validate_content(
    weight: PackedWeight,
    sources: &[PayloadSource],
) -> Result<(), PackedWeightError> {
    let format = weight.format();
    let descriptor = format.descriptor();
    let source_bytes = |role: SourceRole| -> &[u8] {
        sources
            .iter()
            .find(|source| source.role == role)
            .expect("PackedPayload::try_new already proved every source role is present")
            .bytes
            .as_slice()
    };
    let check = ContentCheck::of(format)?;
    match (&*check, descriptor.storage) {
        (ContentCheck::Blocks(check), _) => {
            let bytes = source_bytes(SourceRole::Blocks);
            if let Some((operand, element)) = check.first_non_finite(bytes, &mut ()) {
                return Err(PackedWeightError::NonFiniteField {
                    format,
                    role: SourceRole::Blocks,
                    operand,
                    element,
                });
            }
        }
        (ContentCheck::Planar(checks), OperandStorage::Planar(layout)) => {
            for (operand, check) in layout.operands.iter().zip(checks) {
                let role = SourceRole::Planar(operand.role);
                let bytes = source_bytes(role);
                if let Some(element) =
                    check.and_then(|check| check.first_non_finite(bytes, &mut ()))
                {
                    return Err(PackedWeightError::NonFiniteField {
                        format,
                        role,
                        operand: operand.role.operand().expect(
                            "only a float operand has a content check, and it enters the formula",
                        ),
                        element,
                    });
                }
                if operand.role == PlanarRole::GroupIndex
                    && let WeightFormat::Gptq {
                        groups: GroupMap::Indexed { groups },
                    } = format
                    && let Some((k, value)) = descriptor.first_invalid_group_index(
                        operand,
                        weight.shape(),
                        bytes,
                        groups.get(),
                    )
                {
                    return Err(PackedWeightError::GroupIndexOutOfRange {
                        format,
                        k,
                        value,
                        groups: groups.get(),
                    });
                }
            }
        }
        _ => unreachable!("a format's compiled content check follows its storage"),
    }
    validate_adjacent_k_padding(weight, sources)
}

/// When a planar format's `Codes` operand packs two K values per byte (E2M1) and `K` is odd, the last
/// byte of every row has one unused (padding) nibble that must be zero. Keyed on the descriptor's
/// own sub-byte packing operand: a fact about the storage, not a registered-cell special case.
fn validate_adjacent_k_padding(
    weight: PackedWeight,
    sources: &[PayloadSource],
) -> Result<(), PackedWeightError> {
    let descriptor = weight.format().descriptor();
    let OperandStorage::Planar(layout) = descriptor.storage else {
        return Ok(());
    };
    let Some(codes) = layout
        .operands
        .iter()
        .find(|operand| operand.role == PlanarRole::Codes)
    else {
        return Ok(());
    };
    let Some(packing) = codes.packing else {
        return Ok(());
    };
    let k = weight.shape()[1];
    if packing.values_per_word != 2 || packing.axis != Axis::K || k.is_multiple_of(2) {
        return Ok(());
    }

    let role = SourceRole::Planar(PlanarRole::Codes);
    let weight_bytes = sources
        .iter()
        .find(|source| source.role == role)
        .expect("PackedPayload::try_new already proved every source role is present")
        .bytes
        .as_slice();
    let [_, row_bytes] = weight.source_shape(role);
    for row in 0..weight.shape()[0] {
        let source_index = (row + 1) * row_bytes - 1;
        let byte = weight_bytes[source_index];
        if byte & 0xf0 != 0 {
            return Err(PackedWeightError::NonZeroUnusedHighNibble {
                row,
                source_index,
                byte,
            });
        }
    }
    Ok(())
}
