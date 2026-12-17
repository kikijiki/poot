//! Operand precision: the declared narrowing of an op that multiplies two float operands (POOT-1430,
//! POOT-1429).
//!
//! Narrowing is part of an op's semantics. The op states it, the oracle evaluates exactly it, and every schedule
//! (fragment, scalar micro-tile, GEMV) implements it, so numerics never depend on which schedule the planner picked.
//! The `select_operand_precision` planner pass is the one writer of a non-[`OperandPrecision::Exact`] value.

use std::fmt;

use poot_tensor::DType;

pub use poot_target::FragmentDtype;

/// The lowercase name a program dump and a result line print.
const fn fragment_name(dtype: FragmentDtype) -> &'static str {
    match dtype {
        FragmentDtype::Bf16 => "bf16",
        FragmentDtype::F16 => "f16",
    }
}

/// The block quantization scheme an activation is quantized into for integer contraction.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum ActivationQuant {
    /// 32-element block: 32 round-to-nearest-even `int8` codes (`[-127, 127]`) plus binary16
    /// `(d_x, s_32, s_lo16, s_hi16)` metadata in a 16-byte-aligned planar-row `I32` buffer.
    Q8_1,
}

/// Number of `i32` words per row in the planar-row `Q8_1` activation buffer for contraction axis `k`.
///
/// `k` must be a multiple of 32. Plane 0 holds `8 * (k / 32)` words of packed signed `int8` codes
/// (4 codes per little-endian word), followed by Plane 1 holding `2 * (k / 32)` metadata words
/// (`(d_x, s_32)` and `(s_lo16, s_hi16)` as binary16 pairs), padded to a multiple of 4 words (16 bytes).
pub const fn q8_1_row_words(k: usize) -> usize {
    assert!(k.is_multiple_of(32), "q8_1_row_words requires k % 32 == 0");
    let b = k / 32;
    8 * b + (2 * b).div_ceil(4) * 4
}

/// How the two operands of a contraction or attention product are read.
///
/// Products always accumulate in f32, in `k` order; the accumulator is never narrower.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub enum OperandPrecision {
    /// Operands enter the products as the graph declares them (f32 activations, decoded weights): today's
    /// semantics.
    #[default]
    Exact,
    /// Every operand not already of the dtype is rounded to it (round to nearest even, non-saturating: an f32
    /// beyond the dtype's range becomes infinity) before the products.
    Narrow(FragmentDtype),
    /// The activation is pre-quantized into `quant` blocks (planar-row `I32`) and contracted in integer
    /// arithmetic against an integer block-quantized weight with per-sub-block float rescaling.
    QuantizedActivation(ActivationQuant),
}

impl OperandPrecision {
    /// The narrow dtype the operands are read as, `None` for [`OperandPrecision::Exact`] and
    /// [`OperandPrecision::QuantizedActivation`].
    pub const fn fragment_dtype(self) -> Option<FragmentDtype> {
        match self {
            Self::Exact | Self::QuantizedActivation(_) => None,
            Self::Narrow(dtype) => Some(dtype),
        }
    }

    /// Whether the operands enter unrounded.
    pub const fn is_exact(self) -> bool {
        matches!(self, Self::Exact)
    }

    /// The dtype a contraction's activation may be stored in under this precision besides f32 (POOT-1448): the
    /// fragment dtype of a narrowed read, whose products read the activation in that dtype anyway, so a value
    /// stored in it enters unrounded and the product is the same. `None` for an exact or quantized-activation
    /// read (`QuantizedActivation` has its own `I32` planar-row buffer, never pre-rounded BF16/F16 storage).
    pub const fn stored_activation(self) -> Option<DType> {
        match self {
            Self::Narrow(dtype) => Some(fragment_storage_dtype(dtype)),
            Self::Exact | Self::QuantizedActivation(_) => None,
        }
    }
}

/// The tensor dtype that holds values of a fragment dtype.
const fn fragment_storage_dtype(dtype: FragmentDtype) -> DType {
    match dtype {
        FragmentDtype::Bf16 => DType::BF16,
        FragmentDtype::F16 => DType::F16,
    }
}

impl fmt::Display for OperandPrecision {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Exact => f.write_str("exact"),
            Self::Narrow(dtype) => write!(f, "narrow({})", fragment_name(*dtype)),
            Self::QuantizedActivation(ActivationQuant::Q8_1) => {
                f.write_str("quantized_activation(q8_1)")
            }
        }
    }
}

/// The driver-wide policy the `select_operand_precision` planner pass reads (design 2.2): a permission to narrow
/// where the target's matrix units admit it, never an obligation.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub enum MatmulPrecision {
    /// No op narrows.
    Exact,
    /// Contractions and attention narrow where a matrix unit admits them: f16 where the unit has it, no range
    /// scale. An operand past f16's range is infinity and the step's logits are refused.
    #[default]
    Narrow,
    /// Opt-in quantized-activation integer contractions (`q8_1`): eligible integer block-quantized packed
    /// contractions quantize their activations to `Q8_1` and contract in integer arithmetic with per-sub-block
    /// float rescaling where the target and cost model admit it; all other contractions and attention follow
    /// [`Self::Narrow`].
    QuantizedActivation,
}

impl MatmulPrecision {
    /// The engine default: the tier-3 gates of the narrow policy pass on every backend (POOT-1461).
    pub const DEFAULT: Self = Self::Narrow;

    /// The lowercase name a flag, a config key and a result line use.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Exact => "exact",
            Self::Narrow => "narrow",
            Self::QuantizedActivation => "q8_1",
        }
    }

    /// Parse a flag or config value; `None` for an unknown name.
    pub fn parse(raw: &str) -> Option<Self> {
        match raw {
            "exact" => Some(Self::Exact),
            "narrow" => Some(Self::Narrow),
            "q8_1" => Some(Self::QuantizedActivation),
            _ => None,
        }
    }

    /// The precision this policy gives an op whose operands a matrix unit admits as `dtype`.
    pub const fn operand_precision(self, dtype: FragmentDtype) -> OperandPrecision {
        match self {
            Self::Exact => OperandPrecision::Exact,
            Self::Narrow | Self::QuantizedActivation => OperandPrecision::Narrow(dtype),
        }
    }
}
