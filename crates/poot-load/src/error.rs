//! The loader's one error type, [`CheckpointLoadError`]: every refusal names the file, tensor or config field that
//! produced it.

/// Why loading a checkpoint failed: reading or mapping a file, parsing its container or config, or a tensor that cannot become a weight.
#[derive(Debug, thiserror::Error)]
pub enum CheckpointLoadError {
    /// Reading a checkpoint file or directory failed.
    #[error("io")]
    Io(#[from] std::io::Error),
    /// A checkpoint file could not be mapped (not a regular file, or the mapping failed).
    #[error("map")]
    Map(#[from] poot_quant::MapError),
    /// A mapped checkpoint file was modified in place, or replaced under the descriptor, while it was
    /// being loaded (ADR-0103 amendment): the validated bytes are no longer the file's bytes.
    #[error(transparent)]
    SourceChanged(#[from] poot_quant::SourceChanged),
    /// A JSON document (`config.json`, a safetensors header, an index) did not parse.
    #[error("json")]
    Json(#[from] serde_json::Error),
    /// A safetensors file or shard index is not the container it claims to be.
    #[error("safetensors")]
    SafeTensorsContainer(#[from] ContainerFault),
    /// One tensor's header entry or stored bytes cannot be read as the file declares them.
    #[error("tensor {tensor:?}: {reason}")]
    Tensor {
        /// The tensor's name.
        tensor: String,
        /// What is wrong with it.
        reason: TensorFault,
    },
    /// A GGUF header or tensor directory is malformed.
    #[error("gguf")]
    Gguf(#[from] GgufFault),
    /// A LoRA adapter's tensors do not form an adapter poot can apply.
    #[error("lora adapter")]
    LoraAdapter(#[from] LoraFault),
    /// A `quantization_config` block names a variant or shape poot has no decoder for.
    #[error("quantization_config")]
    QuantConfig(#[from] QuantConfigFault),
    /// A safetensors header names a dtype this loader has no `DType` for.
    #[error("unrecognized checkpoint dtype {name:?}")]
    UnknownCheckpointDtype {
        /// The dtype string as the file spells it.
        name: String,
    },
    /// A LoRA adapter factor is stored in a dtype the adapter path does not carry: only F32, F16 and BF16
    /// factors are read, as stored.
    #[error("lora adapter tensor {tensor}: dtype {dtype:?} is not F32, F16 or BF16")]
    LoraFactorDtype {
        /// The adapter tensor's name.
        tensor: String,
        /// Its stored dtype.
        dtype: poot_tensor::DType,
    },
    /// An FP8 block-wise linear has two scale tensors that could both apply, so which one is meant is ambiguous.
    #[error("{prefix}: FP8 block-wise scale is ambiguous because both {first} and {second} exist")]
    Fp8AmbiguousScale {
        /// The linear's tensor-name prefix.
        prefix: String,
        /// One scale tensor name that exists.
        first: String,
        /// The other scale tensor name that exists.
        second: String,
    },
    /// Two tensors in one checkpoint share a name.
    #[error("duplicate tensor name {name:?} {scope}")]
    DuplicateTensorName {
        /// The repeated tensor name.
        name: String,
        /// Where the repeat was found.
        scope: DuplicateScope,
    },
    /// A GGUF header lists one metadata key twice, so which value is meant is ambiguous.
    #[error("duplicate gguf metadata key {key:?}")]
    DuplicateGgufMetadataKey {
        /// The repeated key.
        key: String,
    },
    /// `general.alignment` is not a non-zero power of two (or not an integer), so the tensor data
    /// start cannot be computed.
    #[error("gguf general.alignment = {value}: must be a non-zero power of two")]
    InvalidGgufAlignment {
        /// The rejected value, as the file spells it.
        value: String,
    },
    /// A shard index names a file that is not a bare file name inside the model directory.
    #[error("shard index names {name:?}: a shard must be a plain file name in the model directory")]
    UnsafeShardName {
        /// The shard name as the index spells it.
        name: String,
    },
    /// A `quantization_config` field names a variant poot has no decoder for (a silent decode with
    /// the wrong convention is worse than a refusal): `field` is the config key, `value` what it carried.
    #[error("quant config {field} = {value}: unsupported")]
    UnsupportedQuantConfig {
        /// The `quantization_config` key.
        field: &'static str,
        /// The rejected value.
        value: String,
    },
    /// An `adapter_config.json` field asks for behaviour the adapter loader does not apply, so loading
    /// the adapter would silently ignore it.
    #[error("adapter_config.json {field}: unsupported, per-module overrides are not applied")]
    UnsupportedLoraConfig {
        /// The `adapter_config.json` key.
        field: &'static str,
    },
    /// [`crate::gguf::weight_format_of`] has no [`poot_quant::WeightFormat`] for this ggml
    /// type: a removed legacy id, or a real ggml scheme with no packed path (ADR-0103 decision 2).
    #[error("gguf tensor {tensor:?}: unsupported ggml type {ggml_type}")]
    UnsupportedGgufType {
        /// The GGUF tensor name.
        tensor: String,
        /// The ggml type id the file declares.
        ggml_type: u32,
    },
    /// A GGUF tensor of an activation-side ggml type (`Q8_1`, `Q8_K`): ggml has no weight decode for it and
    /// no model file carries it.
    #[error(
        "gguf tensor {tensor:?}: ggml type {ggml_type} ({name}) is an activation format, no weight decode in ggml"
    )]
    ActivationGgufType {
        /// The GGUF tensor name.
        tensor: String,
        /// The ggml type id the file declares.
        ggml_type: u32,
        /// ggml's name of the type.
        name: &'static str,
    },
    /// [`crate::gguf::read_gguf`] found a quantized tensor of a rank it has no owner shape for
    /// (2 for a plain weight, 3 for stacked experts).
    #[error("gguf tensor {tensor:?}: unsupported rank {rank} for a quantized tensor")]
    UnsupportedGgufTensorRank {
        /// The GGUF tensor name.
        tensor: String,
        /// The tensor's rank.
        rank: usize,
    },
    /// A GGUF tensor's bytes end before its declared shape does.
    #[error("gguf tensor data truncated: {need} bytes needed, {have} present")]
    GgufTensorTruncated {
        /// Bytes the declared shape needs.
        need: usize,
        /// Bytes the file holds from the tensor's offset.
        have: usize,
    },
    /// The shards given for a split GGUF checkpoint are not the set its metadata declares, or the
    /// directory lacks tensors the metadata counts.
    #[error("gguf split checkpoint")]
    GgufSplit(#[from] GgufSplitError),
    /// A planned job's byte range lies outside its checkpoint file (a plan bug: each reader checks its ranges
    /// against the container before planning, so this is the pipeline's own guard).
    #[error("tensor {tensor:?}: bytes {need} needed, file holds {have}")]
    TensorOutsideFile {
        /// Name of the tensor whose range is outside the file.
        tensor: String,
        /// Bytes of file the planned range requires.
        need: usize,
        /// Bytes the file holds.
        have: usize,
    },
    /// A GGUF quantized tensor's bytes were refused as a packed weight.
    #[error("gguf packed weight")]
    GgufPackedWeight(#[from] poot_quant::PackedWeightError),
    /// A GGUF dense tensor's bytes were refused as a dense weight.
    #[error("gguf dense weight")]
    GgufDenseWeight(#[from] poot_quant::weights::DenseWeightError),
    /// Two GGUF tensors resolved to one weight-store key.
    #[error("gguf weight store")]
    GgufDuplicateWeightKey(#[from] poot_quant::weights::DuplicateWeightKey),
    /// A quantized safetensors linear whose tensors do not form the packed weight its scheme
    /// describes (card 545a): a missing or mistyped part, or a shape the format cannot hold.
    #[error("quantized linear tensor {tensor}: {reason}")]
    QuantizedLinearLayout {
        /// The linear's tensor name or prefix.
        tensor: String,
        /// What is missing, mistyped or mis-shaped.
        reason: LayoutFault,
    },
    /// A `QuantScheme` config field (from the checkpoint's `quantization_config`, not any one
    /// tensor) fails its own precondition (card 545b): `field` names the config
    /// key, `value` the rejected value it carried.
    #[error("quant config {field} = {value}: invalid")]
    InvalidQuantConfig {
        /// The `quantization_config` key.
        field: &'static str,
        /// The rejected value.
        value: usize,
    },
    /// A quantized safetensors linear's bytes refused by the packed payload's content checks
    /// (lengths, finiteness, group-index range).
    #[error("quantized linear {linear}")]
    QuantizedLinearPayload {
        /// The packed weight's key (`{prefix}.weight`); `source` names the offending role.
        linear: String,
        /// The packed payload's content-check refusal.
        #[source]
        source: poot_quant::PackedWeightError,
    },
}

/// Why a set of GGUF shards is not the split checkpoint it claims to be.
#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum GgufSplitError {
    /// No shard was given.
    #[error("no shard given")]
    NoShards,
    /// The number of shards given is not the `split.count` the first shard declares.
    #[error("{given} shards given, the first declares split.count = {declared:?}")]
    Count {
        /// `split.count` of the first shard, if it has one.
        declared: Option<usize>,
        /// How many shards were given.
        given: usize,
    },
    /// A shard is not in the position its `split.no` declares.
    #[error("shard at position {position} declares split.no = {declared:?}")]
    Order {
        /// The shard's position in the set given.
        position: usize,
        /// Its `split.no`, if it has one.
        declared: Option<u64>,
    },
    /// One tensor name is listed by two shards.
    #[error("tensor {tensor:?} is listed by shards {} and {}", shards.0, shards.1)]
    DuplicateTensor {
        /// The tensor name.
        tensor: String,
        /// The two shard positions that list it.
        shards: (usize, usize),
    },
    /// The directory lists fewer tensors than `split.tensors.count` declares: shards are missing.
    #[error(
        "the shards list {found} tensors, the checkpoint declares split.tensors.count = {declared}"
    )]
    Incomplete {
        /// `split.tensors.count`.
        declared: usize,
        /// Tensors the given shards list.
        found: usize,
    },
}

/// Where a repeated tensor name was found.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DuplicateScope {
    /// Twice in one safetensors header.
    Header,
    /// In two safetensors shards.
    Shards,
    /// Twice in one GGUF tensor directory.
    GgufDirectory,
}

impl std::fmt::Display for DuplicateScope {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Header => "within one header",
            Self::Shards => "across model shards",
            Self::GgufDirectory => "within one GGUF directory",
        })
    }
}

/// Why a safetensors file or shard index is not the container it claims to be.
#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum ContainerFault {
    /// The file is shorter than the 8-byte header length prefix.
    #[error("file too small")]
    FileTooSmall,
    /// The declared header length does not fit the file.
    #[error("header length out of range")]
    HeaderLength,
    /// The shard index has no `weight_map` object.
    #[error("index has no weight_map")]
    NoWeightMap,
    /// A `weight_map` value is not a file name string.
    #[error("index weight_map shard is not a string")]
    ShardNotString,
    /// The model directory holds neither a single file nor a shard index.
    #[error("no model.safetensors or model.safetensors.index.json in model dir")]
    NoWeightFiles,
}

/// A field a safetensors header entry must carry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HeaderField {
    /// The element type.
    Dtype,
    /// The extents.
    Shape,
    /// The byte range in the data section.
    DataOffsets,
}

impl std::fmt::Display for HeaderField {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Dtype => "dtype",
            Self::Shape => "shape",
            Self::DataOffsets => "data_offsets",
        })
    }
}

/// Why one tensor cannot be read ([`CheckpointLoadError::Tensor`]).
#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum TensorFault {
    /// The header entry lacks a field.
    #[error("missing {0}")]
    MissingField(HeaderField),
    /// An extent is not a non-negative integer.
    #[error("shape[{index}] is not a non-negative integer")]
    DimNotInteger {
        /// The dimension's position.
        index: usize,
    },
    /// An extent does not fit `usize`.
    #[error("shape[{index}] does not fit usize")]
    DimTooLarge {
        /// The dimension's position.
        index: usize,
    },
    /// `data_offsets` is not a two-element array.
    #[error("data_offsets must be [start, end]")]
    OffsetsNotPair,
    /// A data offset is not a non-negative integer.
    #[error("data_offsets[{index}] not a u64")]
    OffsetNotU64 {
        /// 0 for the start, 1 for the end.
        index: usize,
    },
    /// A data offset does not fit `usize`.
    #[error("data_offsets[{index}] does not fit usize")]
    OffsetTooLarge {
        /// 0 for the start, 1 for the end.
        index: usize,
    },
    /// The byte range is reversed or ends past the data section.
    #[error("data_offsets [{start}, {end}] out of range for {data_len} data bytes")]
    OffsetsOutOfRange {
        /// The declared start.
        start: usize,
        /// The declared end.
        end: usize,
        /// Bytes the data section holds.
        data_len: usize,
    },
    /// The extents' product does not fit `usize`.
    #[error("shape element count overflows usize")]
    ElementCountOverflow,
    /// The element count times the element width does not fit `usize`.
    #[error("byte count for {dtype:?} shape {shape:?} overflows usize")]
    ByteCountOverflow {
        /// The declared dtype.
        dtype: poot_tensor::DType,
        /// The declared extents.
        shape: Vec<usize>,
    },
    /// The byte range's length is not what the dtype and shape take.
    #[error("{actual} bytes for {dtype:?} shape {shape:?}, expected {expected}")]
    ByteCountMismatch {
        /// Bytes the range holds.
        actual: usize,
        /// Bytes the dtype and shape take.
        expected: usize,
        /// The declared dtype.
        dtype: poot_tensor::DType,
        /// The declared extents.
        shape: Vec<usize>,
    },
    /// The bytes were refused as a dense weight.
    #[error(transparent)]
    Dense(poot_quant::weights::DenseWeightError),
    /// The store has no tensor of this name.
    #[error("missing tensor")]
    Missing,
    /// A dense stored tensor was expected and the entry is packed.
    #[error("expected a dense stored tensor, found a packed entry")]
    NotDense,
}

/// Why a GGUF header or tensor directory is malformed ([`CheckpointLoadError::Gguf`]).
#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum GgufFault {
    /// The file does not start with `GGUF`.
    #[error("bad magic (not a GGUF file)")]
    BadMagic,
    /// A format version other than 2 or 3.
    #[error("unsupported GGUF version {0}")]
    UnsupportedVersion(u32),
    /// The header ends in the middle of a value.
    #[error("unexpected end of file")]
    UnexpectedEnd,
    /// A read position does not fit `usize`.
    #[error("offset overflow")]
    OffsetOverflow,
    /// A string is not UTF-8.
    #[error("non-utf8 string")]
    NonUtf8String,
    /// An array of arrays.
    #[error("nested GGUF arrays are not supported")]
    NestedArray,
    /// An array length does not fit `usize`.
    #[error("array length overflows usize")]
    ArrayLengthOverflow,
    /// An array declares more elements than the remaining bytes hold.
    #[error("array length exceeds the bytes remaining")]
    ArrayPastEnd,
    /// A string length does not fit `usize`.
    #[error("string length overflows usize")]
    StringLengthOverflow,
    /// The declared tensor count does not fit `usize`.
    #[error("tensor count overflows usize")]
    TensorCountOverflow,
    /// The declared metadata KV count does not fit `usize`.
    #[error("metadata count overflows usize")]
    MetadataCountOverflow,
    /// A value type id GGUF does not define.
    #[error("unknown GGUF value type {0}")]
    UnknownValueType(u32),
    /// An array value read where a scalar is read.
    #[error("an array is read through Cursor::array or skip_array")]
    ArrayAsScalar,
    /// A stored tokenizer table has an element type its reader does not take.
    #[error("{key} has array element type {found}, expected one of {allowed:?}")]
    ArrayElementType {
        /// The metadata key.
        key: String,
        /// The declared element type id.
        found: u32,
        /// The element type ids the reader takes.
        allowed: &'static [u32],
    },
    /// A stored tokenizer table longer than any tokenizer's.
    #[error("{key} has {elements} elements, more than the {max} a tokenizer table holds")]
    StoredArrayTooLong {
        /// The metadata key.
        key: String,
        /// Elements declared.
        elements: usize,
        /// The most a table holds.
        max: usize,
    },
    /// The arrays outside the tokenizer tables declare more elements together than the cap.
    #[error("{key}: metadata arrays outside the tokenizer tables declare more than {max} elements")]
    ArrayBudget {
        /// The key that passed the cap.
        key: String,
        /// The cap.
        max: usize,
    },
    /// A tensor declares more dimensions than any model.
    #[error("tensor rank exceeds maximum (malformed GGUF)")]
    TensorRank,
    /// A tensor's element count does not fit `usize`.
    #[error("tensor element count overflows usize (malformed GGUF)")]
    ElementCountOverflow,
    /// A tensor's element count is past the cap.
    #[error("tensor element count exceeds maximum (malformed GGUF)")]
    ElementCountTooLarge,
    /// The aligned start of the data section does not fit `usize`.
    #[error("tensor data start overflows usize")]
    DataStartOverflow,
    /// The data section starts past the end of the file.
    #[error("tensor data start past end of file")]
    DataStartPastEnd,
    /// A tensor's offset does not fit `usize`.
    #[error("tensor offset overflows usize")]
    TensorOffsetOverflow,
    /// A tensor's offset from the start of the file does not fit `usize`.
    #[error("tensor data offset overflows usize")]
    TensorDataOffsetOverflow,
    /// A tensor's end does not fit `usize`.
    #[error("tensor range overflows usize")]
    TensorRangeOverflow,
    /// A dense tensor's byte length does not fit `usize`.
    #[error("{tensor}: dense byte length overflows usize")]
    DenseLengthOverflow {
        /// The tensor's name.
        tensor: String,
    },
    /// One expert's offset in a stacked tensor does not fit.
    #[error("{tensor}: expert offset overflows")]
    ExpertOffsetOverflow {
        /// The tensor's name.
        tensor: String,
    },
}

/// Why a LoRA adapter's tensors are refused ([`CheckpointLoadError::LoraAdapter`]).
#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum LoraFault {
    /// A DoRA magnitude vector: its renormalization would be silently dropped.
    #[error(
        "{key} is a DoRA magnitude-vector tensor - DoRA adapters are not supported (the magnitude renormalization would be silently dropped) - see poot_load::lora module docs"
    )]
    Dora {
        /// The tensor's name.
        key: String,
    },
    /// No `lora_A` factor at all.
    #[error(
        "no lora_A.*.weight tensors found (embedding-only or DoRA adapters are not supported - see poot_load::lora module docs)"
    )]
    NoFactors,
    /// A module with an A factor and no B factor.
    #[error("{module} has lora_A but no lora_B")]
    MissingB {
        /// The module's path.
        module: String,
    },
    /// A factor that is not a matrix.
    #[error("{module} lora_A/lora_B must be 2-D linear weights, got {a:?}/{b:?}")]
    NotMatrices {
        /// The module's path.
        module: String,
        /// The A factor's extents.
        a: Vec<usize>,
        /// The B factor's extents.
        b: Vec<usize>,
    },
    /// Factors whose rank is not the config's `r`.
    #[error("{module} lora_A shape {a:?} / lora_B shape {b:?} don't match config r={r}")]
    RankMismatch {
        /// The module's path.
        module: String,
        /// The A factor's extents.
        a: Vec<usize>,
        /// The B factor's extents.
        b: Vec<usize>,
        /// The config's rank.
        r: usize,
    },
}

/// Why a `quantization_config` block is refused ([`CheckpointLoadError::QuantConfig`]).
#[derive(Debug, thiserror::Error)]
pub enum QuantConfigFault {
    /// The block does not parse.
    #[error(transparent)]
    Parse(serde_json::Error),
    /// A GPTQ variant other than 4-bit symmetric without act-order.
    #[error(
        "unsupported GPTQ variant (bits={bits:?} desc_act={desc_act:?} sym={sym:?}); only 4-bit sym no-act-order"
    )]
    Gptq {
        /// The block's `bits`.
        bits: Option<u32>,
        /// The block's `desc_act`.
        desc_act: Option<bool>,
        /// The block's `sym`.
        sym: Option<bool>,
    },
    /// An AWQ variant other than 4-bit GEMM.
    #[error("unsupported AWQ variant (bits={bits:?} version={version:?}); only 4-bit gemm")]
    Awq {
        /// The block's `bits`.
        bits: Option<u32>,
        /// The block's `version`.
        version: Option<String>,
    },
    /// A compressed-tensors format other than float-quantized.
    #[error("unsupported compressed-tensors format {format:?}; only float-quantized (FP8)")]
    CompressedTensorsFormat {
        /// The config's `format`.
        format: Option<String>,
    },
    /// An FP8 block other than 128 by 128.
    #[error("unsupported fp8 weight_block_size {0:?}; only [128, 128]")]
    Fp8BlockSize(Option<[usize; 2]>),
    /// A `quant_method` poot has no decoder for.
    #[error(
        "unsupported quant_method {method:?} (gptq, awq, compressed-tensors, fp8, mxfp4 today)"
    )]
    Method {
        /// The config's `quant_method`.
        method: String,
    },
}

/// Why a quantized linear's tensors do not form its packed weight
/// ([`CheckpointLoadError::QuantizedLinearLayout`]).
#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum LayoutFault {
    /// A tensor the scheme needs is not there.
    #[error("missing")]
    Missing,
    /// A tensor stored in a dtype the scheme does not read.
    #[error("stored {found:?}, expected {expected:?}")]
    Dtype {
        /// The stored dtype.
        found: poot_tensor::DType,
        /// The dtypes the scheme reads.
        expected: &'static [poot_tensor::DType],
    },
    /// A tensor whose rank or extents are not the scheme's, described by its axes.
    #[error("shape {found:?}, expected {axes}")]
    Axes {
        /// The stored extents.
        found: Vec<usize>,
        /// The axes the scheme reads, such as `[K/8, out]`.
        axes: &'static str,
    },
    /// A block stack that is not rank four with one packed block on its last axis.
    #[error("shape {found:?}, expected [experts, out, K/32, {block_bytes}]")]
    BlockStack {
        /// The stored extents.
        found: Vec<usize>,
        /// The packed bytes of one block: the last axis's extent.
        block_bytes: usize,
    },
    /// A tensor whose extents are not the ones its siblings fix.
    #[error("shape {found:?}, expected {expected:?}")]
    Shape {
        /// The stored extents.
        found: Vec<usize>,
        /// The extents required.
        expected: Vec<usize>,
    },
    /// A packed extent whose unpacked size does not fit `usize`.
    #[error("{axis} extent {extent} times {factor} overflows usize")]
    ExtentOverflow {
        /// The packed axis, such as `K/8`.
        axis: &'static str,
        /// The stored extent.
        extent: usize,
        /// Values per stored element.
        factor: usize,
    },
    /// A group count of zero.
    #[error("the group count is 0")]
    NoGroups,
    /// An FP8 weight with neither scale tensor.
    #[error("F8_E4M3 weight has no .weight_scale or .weight_scale_inv sibling")]
    UnscaledFp8,
    /// The stored bytes do not hold the slice the layout names.
    #[error(transparent)]
    Slice(poot_quant::SliceError),
}
