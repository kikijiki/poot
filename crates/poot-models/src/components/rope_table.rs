//! RoPE cos/sin tables: the one formula behind a model's rotary constants ([`RopeSpec::computed`]) and the
//! host tables the llama.cpp factor decode and the tests build with [`rope_tables`].
//!
//! A table is `[positions, dim]` row-major with its two halves duplicated (the half-split rotary
//! decomposition: row `p`, column `i` is `cos(p * inv_freq[i % (dim / 2)])`, times the flavor's
//! attention factor). `dim` is the rotary width, which is the head dim except for partial rotary.
//!
//! The scaled flavors follow HF `transformers`' `modeling_rope_utils`. Two of them depend on a sequence
//! length that HF reads per forward call (dynamic NTK's base, LongRoPE's regime); a static table stands
//! in with its own `positions`, the largest position it can serve.

use std::hash::{Hash, Hasher};
use std::mem::discriminant;
use std::sync::{Mutex, PoisonError};

use poot_graph_ir::{ComputedConst, ConstTable, TableConst};

static INTERNED_FACTORS: Mutex<Vec<&'static [f32]>> = Mutex::new(Vec::new());

fn same_bits(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits())
}

/// The interned copy of one LongRoPE per-frequency divisor table, for a flavor that outlives its source:
/// the table already interned when one is bit for bit equal. A process interns one table per distinct
/// checkpoint config, a few hundred bytes each.
pub(crate) fn intern_factors(values: &[f32]) -> &'static [f32] {
    let mut interned = INTERNED_FACTORS
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    if let Some(found) = interned.iter().find(|t| same_bits(t, values)) {
        return found;
    }
    let leaked: &'static [f32] = Box::leak(values.to_vec().into_boxed_slice());
    interned.push(leaked);
    leaked
}

/// How a table's inverse frequencies are derived from the base. Every flavor is fully determined by
/// a checkpoint config; [`rope_tables`] also takes GGUF's per-frequency factors separately. Two flavors are
/// equal, and hash alike, when every parameter is equal bit for bit: they are then one table.
#[derive(Clone, Copy, Debug)]
pub enum RopeFlavor<'a> {
    /// `inv_freq[j] = theta^(-2j / dim)`.
    Plain,
    /// Position interpolation (HF `linear`): every inverse frequency divided by `factor`
    /// (`pos / factor * f == pos * (f / factor)`). A `factor <= 0` leaves the table plain.
    Linear {
        /// The divisor applied to every inverse frequency.
        factor: f32,
    },
    /// Dynamic NTK (HF `dynamic`): once `positions` exceeds `original`, the base grows as
    /// `theta * (factor * positions / original - (factor - 1))^(dim / (dim - 2))`.
    DynamicNtk {
        /// The scaling factor of the grown base.
        factor: f32,
        /// The position count the checkpoint was trained for; the base only grows past it.
        original: usize,
    },
    /// YaRN (HF `yarn`): a ramp over the correction-dimension range from `beta_fast`/`beta_slow`
    /// blends the unscaled and the `factor`-interpolated frequency, and an attention factor scales the
    /// table (`attention_factor`, or HF's `get_mscale(factor)` when `None`).
    Yarn {
        /// The interpolation factor of the scaled frequencies.
        factor: f32,
        /// The position count the checkpoint was trained for.
        original: usize,
        /// The fast-rotation bound that places the high end of the correction-dimension ramp.
        beta_fast: f32,
        /// The slow-rotation bound that places the low end of the correction-dimension ramp.
        beta_slow: f32,
        /// An explicit attention factor, or `None` for HF's `get_mscale(factor)`.
        attention_factor: Option<f32>,
        /// Truncate correction bounds with `floor`/`ceil` before clamping (HF default `true`).
        truncate: bool,
    },
    /// Llama 3 NTK-by-parts (HF `llama3`): short wavelengths kept, long ones divided by `factor`, the
    /// band between blended.
    Llama3 {
        /// The divisor applied to the long-wavelength frequencies.
        factor: f32,
        /// Sets the long-wavelength bound `original / low_freq_factor`: wavelengths above it are divided by `factor`.
        low_freq_factor: f32,
        /// Sets the short-wavelength bound `original / high_freq_factor`: wavelengths below it are kept.
        high_freq_factor: f32,
        /// The position count the checkpoint was trained for.
        original: usize,
    },
    /// LongRoPE (HF `longrope`, phi3): each inverse frequency divided by a per-frequency factor, the
    /// `long` regime when `positions` exceeds `original` (and `long` is present), else `short`; the
    /// table is scaled by `sqrt(1 + ln(max_positions / original) / ln(original))` when
    /// `max_positions > original`, which HF computes once from the config.
    LongRope {
        /// The position count the checkpoint was trained for; the regime switches past it.
        original: usize,
        /// The longest position the model supports, which sets the attention scale.
        max_positions: usize,
        /// Per-frequency divisors of the short regime.
        short: Option<&'a [f32]>,
        /// Per-frequency divisors of the long regime.
        long: Option<&'a [f32]>,
    },
    /// Proportional RoPE (HF `proportional`, Gemma 4's global layers): the first `rotated`
    /// frequency pairs are plain (`theta^(-2j / dim)` over the full width), every later pair has
    /// zero frequency, so those dims pass through unrotated (NoPE).
    Proportional {
        /// The number of leading frequency pairs that rotate; every later pair is NoPE.
        rotated: usize,
    },
}

impl RopeFlavor<'_> {
    /// Every parameter's bits in declaration order, a LongRoPE table's presence and length before its
    /// divisors: with the variant, the identity two flavors share exactly when they build one table.
    fn parameter_bits(&self) -> Vec<u64> {
        let float = |v: f32| u64::from(v.to_bits());
        let extent = |v: usize| v as u64;
        match *self {
            RopeFlavor::Plain => Vec::new(),
            RopeFlavor::Linear { factor } => vec![float(factor)],
            RopeFlavor::DynamicNtk { factor, original } => vec![float(factor), extent(original)],
            RopeFlavor::Yarn {
                factor,
                original,
                beta_fast,
                beta_slow,
                attention_factor,
                truncate,
            } => {
                let mut bits = vec![
                    float(factor),
                    extent(original),
                    float(beta_fast),
                    float(beta_slow),
                    u64::from(truncate),
                ];
                bits.extend(attention_factor.map(float));
                bits
            }
            RopeFlavor::Llama3 {
                factor,
                low_freq_factor,
                high_freq_factor,
                original,
            } => vec![
                float(factor),
                float(low_freq_factor),
                float(high_freq_factor),
                extent(original),
            ],
            RopeFlavor::LongRope {
                original,
                max_positions,
                short,
                long,
            } => {
                let mut bits = vec![extent(original), extent(max_positions)];
                for table in [short, long] {
                    bits.push(table.map_or(0, |t| 1 + extent(t.len())));
                    bits.extend(table.into_iter().flatten().map(|&v| float(v)));
                }
                bits
            }
            RopeFlavor::Proportional { rotated } => vec![extent(rotated)],
        }
    }
}

impl PartialEq for RopeFlavor<'_> {
    fn eq(&self, other: &Self) -> bool {
        discriminant(self) == discriminant(other) && self.parameter_bits() == other.parameter_bits()
    }
}

impl Eq for RopeFlavor<'_> {}

impl Hash for RopeFlavor<'_> {
    fn hash<H: Hasher>(&self, state: &mut H) {
        discriminant(self).hash(state);
        self.parameter_bits().hash(state);
    }
}

/// A `[positions, dim]` cos table and sin table, row-major.
#[derive(Clone, Debug, PartialEq)]
pub struct RopeTables {
    /// The cos table, `[positions, dim]` row-major.
    pub cos: Vec<f32>,
    /// The sin table, `[positions, dim]` row-major.
    pub sin: Vec<f32>,
}

/// Build the cos/sin tables. `freq_factors` are GGUF's baked per-frequency divisors
/// (`rope_freqs.weight`: llama.cpp folds llama3's rescale into the checkpoint as
/// `inv_freq[j] / factors[j]`); they apply to every flavor but YaRN and a LongRoPE flavor that has
/// factors of its own.
pub fn rope_tables(
    dim: usize,
    positions: usize,
    theta: f32,
    flavor: &RopeFlavor<'_>,
    freq_factors: Option<&[f32]>,
) -> RopeTables {
    let d = dim;
    let half = d / 2;
    let p = positions;
    let (long_short, longrope_af) = match *flavor {
        RopeFlavor::LongRope {
            original,
            max_positions,
            short,
            long,
        } => {
            let orig = original.max(1) as f32;
            let ratio = max_positions as f32 / orig;
            let af = if ratio > 1.0 {
                (1.0 + ratio.ln() / orig.ln()).sqrt()
            } else {
                1.0
            };
            let factors = if p > original.max(1) && long.is_some() {
                long
            } else {
                short
            };
            (factors, af)
        }
        _ => (None, 1.0),
    };
    let (inv_freq, attn_factor): (Vec<f32>, f32) = match *flavor {
        RopeFlavor::Yarn {
            factor,
            original,
            beta_fast,
            beta_slow,
            attention_factor,
            truncate,
        } => yarn_inv_freq(
            theta,
            d,
            YarnParams {
                factor,
                original,
                beta_fast,
                beta_slow,
                attention_factor,
                truncate,
            },
        ),
        _ => {
            let base_theta = dynamic_ntk_base(theta, flavor, p, d);
            let inv_freq = (0..half)
                .map(|j| {
                    let base = base_theta.powf(-((2 * j) as f32) / d as f32);
                    if let Some(ls) = long_short {
                        return base / ls.get(j).copied().unwrap_or(1.0);
                    }
                    if let RopeFlavor::Proportional { rotated } = *flavor
                        && j >= rotated
                    {
                        return 0.0;
                    }
                    let f = llama3_rescale(base, flavor);
                    let f = linear_rescale(f, flavor);
                    match freq_factors {
                        Some(ff) if j < ff.len() => f / ff[j],
                        _ => f,
                    }
                })
                .collect();
            (inv_freq, longrope_af)
        }
    };
    let mut cos = vec![0.0f32; p * d];
    let mut sin = vec![0.0f32; p * d];
    for pos in 0..p {
        for j in 0..half {
            let ang = pos as f32 * inv_freq[j];
            let (c, s) = (ang.cos() * attn_factor, ang.sin() * attn_factor);
            cos[pos * d + j] = c;
            cos[pos * d + half + j] = c;
            sin[pos * d + j] = s;
            sin[pos * d + half + j] = s;
        }
    }
    RopeTables { cos, sin }
}

/// Llama 3 rescale of one inverse frequency; any other flavor passes it through.
fn llama3_rescale(inv_freq: f32, flavor: &RopeFlavor<'_>) -> f32 {
    let RopeFlavor::Llama3 {
        factor,
        low_freq_factor,
        high_freq_factor,
        original,
    } = *flavor
    else {
        return inv_freq;
    };
    let old_ctx = original as f32;
    let low_wavelen = old_ctx / low_freq_factor;
    let high_wavelen = old_ctx / high_freq_factor;
    let wavelen = 2.0 * std::f32::consts::PI / inv_freq;
    if wavelen < high_wavelen {
        inv_freq
    } else if wavelen > low_wavelen {
        inv_freq / factor
    } else {
        let smooth = (old_ctx / wavelen - low_freq_factor) / (high_freq_factor - low_freq_factor);
        (1.0 - smooth) * inv_freq / factor + smooth * inv_freq
    }
}

/// Linear interpolation of one inverse frequency; any other flavor, or `factor <= 0`, passes it
/// through.
fn linear_rescale(inv_freq: f32, flavor: &RopeFlavor<'_>) -> f32 {
    match *flavor {
        RopeFlavor::Linear { factor } if factor > 0.0 => inv_freq / factor,
        _ => inv_freq,
    }
}

/// Dynamic NTK's base for a table of `seq_len` positions; any other flavor, or `seq_len` within the
/// original context, keeps `theta`.
fn dynamic_ntk_base(theta: f32, flavor: &RopeFlavor<'_>, seq_len: usize, dim: usize) -> f32 {
    let RopeFlavor::DynamicNtk { factor, original } = *flavor else {
        return theta;
    };
    let orig = original.max(1) as f32;
    let seq_len = seq_len as f32;
    if seq_len <= orig {
        return theta;
    }
    let dim = dim as f32;
    theta * ((factor * seq_len / orig) - (factor - 1.0)).powf(dim / (dim - 2.0))
}

/// YaRN's attention (temperature) factor: `attention_factor`, or HF's default `get_mscale(factor)`
/// (`1` at `factor <= 1`, else `0.1 * ln(factor) + 1`).
fn yarn_attention_factor(factor: f32, attention_factor: Option<f32>) -> f32 {
    let factor = factor.max(1e-6);
    attention_factor.unwrap_or(if factor <= 1.0 {
        1.0
    } else {
        0.1 * factor.ln() + 1.0
    })
}

struct YarnParams {
    factor: f32,
    original: usize,
    beta_fast: f32,
    beta_slow: f32,
    attention_factor: Option<f32>,
    truncate: bool,
}

/// YaRN's inverse frequencies and attention factor (HF `_compute_yarn_parameters`).
fn yarn_inv_freq(theta: f32, d: usize, yarn: YarnParams) -> (Vec<f32>, f32) {
    let half = d / 2;
    let factor = yarn.factor.max(1e-6);
    let orig = yarn.original.max(1) as f32;
    // find_correction_dim: the frequency index at which a wavelength of `num_rotations` full turns
    // over the original context falls.
    let correction_dim = |num_rotations: f32| -> f32 {
        (d as f32 * (orig / (num_rotations * 2.0 * std::f32::consts::PI)).ln()) / (2.0 * theta.ln())
    };
    let raw_low = correction_dim(yarn.beta_fast);
    let raw_high = correction_dim(yarn.beta_slow);
    let (low, high) = if yarn.truncate {
        (raw_low.floor(), raw_high.ceil())
    } else {
        (raw_low, raw_high)
    };
    let low = low.max(0.0);
    let high = high.min((d - 1) as f32);
    let (low, high) = if low == high {
        (low, high + 0.001)
    } else {
        (low, high)
    };
    let attention_factor = yarn_attention_factor(factor, yarn.attention_factor);
    let inv_freq = (0..half)
        .map(|j| {
            let pos_freq = theta.powf((2 * j) as f32 / d as f32);
            let extrap = 1.0 / pos_freq;
            let interp = 1.0 / (factor * pos_freq);
            let ramp = ((j as f32 - low) / (high - low)).clamp(0.0, 1.0);
            let extrap_factor = 1.0 - ramp;
            interp * (1.0 - extrap_factor) + extrap * extrap_factor
        })
        .collect();
    (inv_freq, attention_factor)
}

/// Which table of a RoPE pair a rotary constant materializes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RopeTable {
    /// The cosine table.
    Cos,
    /// The sine table.
    Sin,
}

/// The config facts of one RoPE table: rotary width, base and scaling. With a table and a position
/// count it is a computed constant ([`RopeSpec::computed`]).
#[derive(Clone, Copy, Debug)]
pub struct RopeSpec {
    dim: usize,
    theta: f32,
    flavor: RopeFlavor<'static>,
}

impl PartialEq for RopeSpec {
    fn eq(&self, other: &Self) -> bool {
        self.dim == other.dim
            && self.theta.to_bits() == other.theta.to_bits()
            && self.flavor == other.flavor
    }
}

impl Eq for RopeSpec {}

impl Hash for RopeSpec {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.dim.hash(state);
        self.theta.to_bits().hash(state);
        self.flavor.hash(state);
    }
}

/// Why a [`RopeSpec`] cannot be made.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum RopeSpecError {
    /// A LongRoPE factor table does not have one divisor per frequency pair.
    #[error(
        "the {regime} LongRoPE factor table has {got} entries, but the rotary width has {expected} pairs"
    )]
    FactorLength {
        /// Which table: `short` or `long`.
        regime: &'static str,
        /// The frequency pairs of the rotary width.
        expected: usize,
        /// The entries the table holds.
        got: usize,
    },
}

impl RopeSpec {
    /// The spec of `flavor` at rotary width `dim` and base `theta`, every float kept bit for bit. YaRN's
    /// attention factor is resolved here, so an unset one and its default are one table.
    pub fn new(dim: usize, theta: f32, flavor: &RopeFlavor<'_>) -> Result<Self, RopeSpecError> {
        let flavor = match *flavor {
            RopeFlavor::Plain => RopeFlavor::Plain,
            RopeFlavor::Linear { factor } => RopeFlavor::Linear { factor },
            RopeFlavor::DynamicNtk { factor, original } => {
                RopeFlavor::DynamicNtk { factor, original }
            }
            RopeFlavor::Yarn {
                factor,
                original,
                beta_fast,
                beta_slow,
                attention_factor,
                truncate,
            } => RopeFlavor::Yarn {
                factor,
                original,
                beta_fast,
                beta_slow,
                attention_factor: Some(yarn_attention_factor(factor, attention_factor)),
                truncate,
            },
            RopeFlavor::Llama3 {
                factor,
                low_freq_factor,
                high_freq_factor,
                original,
            } => RopeFlavor::Llama3 {
                factor,
                low_freq_factor,
                high_freq_factor,
                original,
            },
            RopeFlavor::Proportional { rotated } => RopeFlavor::Proportional { rotated },
            RopeFlavor::LongRope {
                original,
                max_positions,
                short,
                long,
            } => {
                let table = |regime, values: Option<&[f32]>| {
                    values
                        .map(|values| {
                            if values.len() == dim / 2 {
                                Ok(intern_factors(values))
                            } else {
                                Err(RopeSpecError::FactorLength {
                                    regime,
                                    expected: dim / 2,
                                    got: values.len(),
                                })
                            }
                        })
                        .transpose()
                };
                RopeFlavor::LongRope {
                    original,
                    max_positions,
                    short: table("short", short)?,
                    long: table("long", long)?,
                }
            }
        };
        Ok(Self { dim, theta, flavor })
    }

    /// The rotary width: the table's column count.
    pub fn dim(self) -> usize {
        self.dim
    }

    /// The base the inverse frequencies derive from.
    pub fn theta(self) -> f32 {
        self.theta
    }

    /// The graph constant of `table` over `positions` rows, shape `[positions, dim]`: `positions` is the
    /// entry's capacity, never the model's maximum context (R-562-2).
    pub fn computed(self, table: RopeTable, positions: usize) -> ComputedConst {
        ComputedConst::Table(TableConst::intern(RopeConst {
            table,
            positions,
            spec: self,
        }))
    }
}

/// One table of a RoPE pair as the graph's computed constant.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct RopeConst {
    table: RopeTable,
    positions: usize,
    spec: RopeSpec,
}

impl ConstTable for RopeConst {
    fn shape(&self) -> Vec<usize> {
        vec![self.positions, self.spec.dim]
    }

    fn values(&self) -> Vec<f32> {
        let RopeSpec { dim, theta, flavor } = self.spec;
        let tables = rope_tables(dim, self.positions, theta, &flavor, None);
        match self.table {
            RopeTable::Cos => tables.cos,
            RopeTable::Sin => tables.sin,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Card 562a SC-002: tables recorded from master's `poot-llm` `rope_tables` (commit 3cf9cdc10, before
    // the move), as f32 bit patterns, four positions each. Comparing against the moved function itself
    // would hold by construction (R-562-2).
    const PLAIN_COS: [u32; 16] = [
        0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000, 0x3f0a5140, 0x3f7ffcb9, 0x3f0a5140,
        0x3f7ffcb9, 0xbed51133, 0x3f7ff2e5, 0xbed51133, 0x3f7ff2e5, 0xbf7d7026, 0x3f7fe283,
        0xbf7d7026, 0x3f7fe283,
    ];
    const PLAIN_SIN: [u32; 16] = [
        0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x3f576aa4, 0x3c23d657, 0x3f576aa4,
        0x3c23d657, 0x3f68c7b7, 0x3ca3d43e, 0x3f68c7b7, 0x3ca3d43e, 0x3e1081c3, 0x3cf5b91f,
        0x3e1081c3, 0x3cf5b91f,
    ];
    const PARTIAL_COS: [u32; 16] = [
        0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000, 0x3f0a5140, 0x3f7ffff8, 0x3f0a5140,
        0x3f7ffff8, 0xbed51133, 0x3f7fffde, 0xbed51133, 0x3f7fffde, 0xbf7d7026, 0x3f7fffb5,
        0xbf7d7026, 0x3f7fffb5,
    ];
    const PARTIAL_SIN: [u32; 16] = [
        0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x3f576aa4, 0x3a83126e, 0x3f576aa4,
        0x3a83126e, 0x3f68c7b7, 0x3b031269, 0x3f68c7b7, 0x3b031269, 0x3e1081c3, 0x3b449b93,
        0x3e1081c3, 0x3b449b93,
    ];
    const LINEAR_COS: [u32; 16] = [
        0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000, 0x3f60a940, 0x3f7fff2e, 0x3f60a940,
        0x3f7fff2e, 0x3f0a5140, 0x3f7ffcb9, 0x3f0a5140, 0x3f7ffcb9, 0x3d90deaa, 0x3f7ff8a1,
        0x3d90deaa, 0x3f7ff8a1,
    ];
    const LINEAR_SIN: [u32; 16] = [
        0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x3ef57744, 0x3ba3d6dd, 0x3ef57744,
        0x3ba3d6dd, 0x3f576aa4, 0x3c23d657, 0x3f576aa4, 0x3c23d657, 0x3f7f5bd5, 0x3c75c033,
        0x3f7f5bd5, 0x3c75c033,
    ];
    const DYNAMIC_COS: [u32; 16] = [
        0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000, 0x3f0a5140, 0x3f7fffa3, 0x3f0a5140,
        0x3f7fffa3, 0xbed51133, 0x3f7ffe8b, 0xbed51133, 0x3f7ffe8b, 0xbf7d7026, 0x3f7ffcb9,
        0xbf7d7026, 0x3f7ffcb9,
    ];
    const DYNAMIC_SIN: [u32; 16] = [
        0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x3f576aa4, 0x3b5a73f3, 0x3f576aa4,
        0x3b5a73f3, 0x3f68c7b7, 0x3bda73a4, 0x3f68c7b7, 0x3bda73a4, 0x3e1081c3, 0x3c23d657,
        0x3e1081c3, 0x3c23d657,
    ];
    const YARN_COS: [u32; 32] = [
        0x3f8bba80, 0x3f8bba80, 0x3f8bba80, 0x3f8bba80, 0x3f8bba80, 0x3f8bba80, 0x3f8bba80,
        0x3f8bba80, 0x3f16fdc4, 0x3f8b07cc, 0x3f8bb9a0, 0x3f8bba7f, 0x3f16fdc4, 0x3f8b07cc,
        0x3f8bb9a0, 0x3f8bba7f, 0xbee8971f, 0x3f88f179, 0x3f8bb6ff, 0x3f8bba7d, 0xbee8971f,
        0x3f88f179, 0x3f8bb6ff, 0x3f8bba7d, 0xbf8a5487, 0x3f857cdd, 0x3f8bb29d, 0x3f8bba79,
        0xbf8a5487, 0x3f857cdd, 0x3f8bb29d, 0x3f8bba79,
    ];
    const YARN_SIN: [u32; 32] = [
        0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
        0x00000000, 0x3f6b27ac, 0x3ddf3176, 0x3bfa6437, 0x39e4ee63, 0x3f6b27ac, 0x3ddf3176,
        0x3bfa6437, 0x39e4ee63, 0x3f7e1c0c, 0x3e5e1403, 0x3c7a62a5, 0x3a64ee62, 0x3f7e1c0c,
        0x3e5e1403, 0x3c7a62a5, 0x3a64ee62, 0x3e1dbf77, 0x3ea52ba0, 0x3cbbc805, 0x3aabb2c8,
        0x3e1dbf77, 0x3ea52ba0, 0x3cbbc805, 0x3aabb2c8,
    ];
    const LLAMA3_COS: [u32; 24] = [
        0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000, 0x3f0a5140,
        0x3f7ff58a, 0x3f7fffff, 0x3f0a5140, 0x3f7ff58a, 0x3f7fffff, 0xbed51133, 0x3f7fd62a,
        0x3f7ffffe, 0xbed51133, 0x3f7fd62a, 0x3f7ffffe, 0xbf7d7026, 0x3f7fa1e2, 0x3f7ffffb,
        0xbf7d7026, 0x3f7fa1e2, 0x3f7ffffb,
    ];
    const LLAMA3_SIN: [u32; 24] = [
        0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x3f576aa4,
        0x3c925a8a, 0x398d3169, 0x3f576aa4, 0x3c925a8a, 0x398d3169, 0x3f68c7b7, 0x3d12548f,
        0x3a0d3169, 0x3f68c7b7, 0x3d12548f, 0x3a0d3169, 0x3e1081c3, 0x3d5b6fe4, 0x3a53ca1c,
        0x3e1081c3, 0x3d5b6fe4, 0x3a53ca1c,
    ];
    const LONGROPE_COS: [u32; 16] = [
        0x3fb504f3, 0x3fb504f3, 0x3fb504f3, 0x3fb504f3, 0x3f9edc02, 0x3fb50494, 0x3f9edc02,
        0x3fb50494, 0x3f439c3e, 0x3fb50377, 0x3f439c3e, 0x3fb50377, 0x3dcce076, 0x3fb5019d,
        0x3dcce076, 0x3fb5019d,
    ];
    const LONGROPE_SIN: [u32; 16] = [
        0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x3f2d9212, 0x3bb95d00, 0x3f2d9212,
        0x3bb95d00, 0x3f985290, 0x3c395c9f, 0x3f985290, 0x3c395c9f, 0x3fb490dd, 0x3c8b04fe,
        0x3fb490dd, 0x3c8b04fe,
    ];
    const FREQ_FACTORS_COS: [u32; 16] = [
        0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000, 0x3f0a5140, 0x3f7fffcc, 0x3f0a5140,
        0x3f7fffcc, 0xbed51133, 0x3f7fff2e, 0xbed51133, 0x3f7fff2e, 0xbf7d7026, 0x3f7ffe28,
        0xbf7d7026, 0x3f7ffe28,
    ];
    const FREQ_FACTORS_SIN: [u32; 16] = [
        0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x3f576aa4, 0x3b23d6ff, 0x3f576aa4,
        0x3b23d6ff, 0x3f68c7b7, 0x3ba3d6dd, 0x3f68c7b7, 0x3ba3d6dd, 0x3e1081c3, 0x3bf5c1f8,
        0x3e1081c3, 0x3bf5c1f8,
    ];

    /// Every element equal bit for bit, and finite (ADR-0101: NaN always fails).
    fn assert_table(label: &str, got: &[f32], want: &[u32]) {
        assert_eq!(got.len(), want.len(), "{label}: element count");
        for (i, (g, w)) in got.iter().zip(want).enumerate() {
            assert!(g.is_finite(), "{label}[{i}] = {g} is not finite");
            assert_eq!(
                g.to_bits(),
                *w,
                "{label}[{i}]: got {g} ({:#010x}), master recorded {} ({w:#010x})",
                g.to_bits(),
                f32::from_bits(*w)
            );
        }
    }

    /// The computed constant's cos and sin tables against the recorded pair, at a capacity of four.
    fn assert_computed(label: &str, spec: RopeSpec, cos: &[u32], sin: &[u32]) {
        for (table, want) in [(RopeTable::Cos, cos), (RopeTable::Sin, sin)] {
            let c = spec.computed(table, 4);
            assert_eq!(c.shape(), vec![4, spec.dim()], "{label} {table:?}: shape");
            assert_table(
                &format!("{label} {table:?}"),
                c.tensor()
                    .expect("a typed constant is exact")
                    .as_f32()
                    .expect("an F32 table"),
                want,
            );
        }
    }

    fn spec(dim: usize, theta: f32, flavor: RopeFlavor<'_>) -> RopeSpec {
        RopeSpec::new(dim, theta, &flavor).expect("a scalar flavor has a spec")
    }

    #[test]
    fn computed_plain_rope_equals_master_table() {
        let s = spec(4, 10_000.0, RopeFlavor::Plain);
        assert_computed("plain", s, &PLAIN_COS, &PLAIN_SIN);
    }

    #[test]
    fn computed_partial_rope_equals_master_table() {
        // A partial rotary table is a plain table at the rotary width (here 4 of a wider head).
        let s = spec(4, 1_000_000.0, RopeFlavor::Plain);
        assert_computed("partial", s, &PARTIAL_COS, &PARTIAL_SIN);
    }

    #[test]
    fn computed_linear_rope_equals_master_table() {
        let s = spec(4, 10_000.0, RopeFlavor::Linear { factor: 2.0 });
        assert_computed("linear", s, &LINEAR_COS, &LINEAR_SIN);
    }

    #[test]
    fn computed_dynamic_ntk_rope_equals_master_table() {
        // Four positions past an original context of two: the base grows.
        let flavor = RopeFlavor::DynamicNtk {
            factor: 2.0,
            original: 2,
        };
        assert_computed(
            "dynamic",
            spec(4, 10_000.0, flavor),
            &DYNAMIC_COS,
            &DYNAMIC_SIN,
        );
    }

    #[test]
    fn computed_yarn_rope_equals_master_table() {
        // A fractional factor (2.5) so a rounded payload (3.0) changes every interpolated frequency
        // and the attention factor.
        let flavor = RopeFlavor::Yarn {
            factor: 2.5,
            original: 2048,
            beta_fast: 32.0,
            beta_slow: 1.0,
            attention_factor: None,
            truncate: true,
        };
        assert_computed("yarn", spec(8, 10_000.0, flavor), &YARN_COS, &YARN_SIN);
    }

    #[test]
    fn computed_llama3_rope_equals_master_table() {
        // Width 6 puts one frequency in each band: high (kept), mid (blended), low (divided).
        let flavor = RopeFlavor::Llama3 {
            factor: 8.0,
            low_freq_factor: 1.0,
            high_freq_factor: 4.0,
            original: 256,
        };
        assert_computed(
            "llama3",
            spec(6, 10_000.0, flavor),
            &LLAMA3_COS,
            &LLAMA3_SIN,
        );
    }

    #[test]
    fn computed_longrope_equals_master_table() {
        // Four positions past an original context of two: the long regime, scaled by the attention
        // factor of `max_positions / original`.
        let longrope = RopeFlavor::LongRope {
            original: 2,
            max_positions: 4,
            short: Some(&[1.0, 1.25]),
            long: Some(&[2.0, 2.5]),
        };
        assert_computed(
            "longrope",
            spec(4, 10_000.0, longrope),
            &LONGROPE_COS,
            &LONGROPE_SIN,
        );
    }

    #[test]
    fn longrope_factor_tables_are_interned_and_keyed_by_content() {
        let flavor = |long: &'static [f32]| RopeFlavor::LongRope {
            original: 2,
            max_positions: 4,
            short: Some(&[1.0, 1.25]),
            long: Some(long),
        };
        let a = spec(4, 10_000.0, flavor(&[2.0, 2.5]));
        assert_eq!(a, spec(4, 10_000.0, flavor(&[2.0, 2.5])));
        assert_ne!(a, spec(4, 10_000.0, flavor(&[2.0, 2.75])));
        assert_eq!(a.flavor, flavor(&[2.0, 2.5]));
        assert_eq!(
            a.computed(RopeTable::Cos, 4),
            spec(4, 10_000.0, flavor(&[2.0, 2.5])).computed(RopeTable::Cos, 4),
            "equal specs are one constant"
        );
        assert_ne!(
            a.computed(RopeTable::Cos, 4),
            spec(4, 10_000.0, flavor(&[2.0, 2.75])).computed(RopeTable::Cos, 4)
        );
    }

    #[test]
    fn a_longrope_table_off_the_rotary_width_is_refused() {
        let longrope = RopeFlavor::LongRope {
            original: 2,
            max_positions: 4,
            short: Some(&[1.0, 1.25, 1.5]),
            long: None,
        };
        assert_eq!(
            RopeSpec::new(4, 10_000.0, &longrope),
            Err(RopeSpecError::FactorLength {
                regime: "short",
                expected: 2,
                got: 3
            })
        );
    }

    #[test]
    fn gguf_freq_factor_table_equals_master() {
        let t = rope_tables(4, 4, 10_000.0, &RopeFlavor::Plain, Some(&[1.0, 4.0]));
        assert_table("freq_factors cos", &t.cos, &FREQ_FACTORS_COS);
        assert_table("freq_factors sin", &t.sin, &FREQ_FACTORS_SIN);
    }

    #[test]
    fn computed_rope_is_sized_by_capacity() {
        // A plain table's rows do not depend on its length: a two-position entry is the first two rows
        // of the four-position recording, and nothing more.
        let s = spec(4, 10_000.0, RopeFlavor::Plain);
        let c = s.computed(RopeTable::Cos, 2);
        assert_eq!(c.shape(), vec![2, 4]);
        assert_table(
            "plain cos, capacity 2",
            c.tensor()
                .expect("a typed constant is exact")
                .as_f32()
                .expect("an F32 table"),
            &PLAIN_COS[..8],
        );
    }

    /// A flavor's identity is its parameters' bits: every parameter of every flavor separates two tables,
    /// and `-0.0` is not `0.0`. Mutation: leave `beta_slow` out of `RopeFlavor::parameter_bits`.
    #[test]
    fn every_flavor_parameter_separates_two_constants() {
        let yarn = |factor, original, beta_fast, beta_slow, af, truncate| RopeFlavor::Yarn {
            factor,
            original,
            beta_fast,
            beta_slow,
            attention_factor: Some(af),
            truncate,
        };
        let llama3 = |factor, low, high, original| RopeFlavor::Llama3 {
            factor,
            low_freq_factor: low,
            high_freq_factor: high,
            original,
        };
        let longrope = |original, max_positions, short, long| RopeFlavor::LongRope {
            original,
            max_positions,
            short,
            long,
        };
        let distinct = [
            RopeFlavor::Plain,
            RopeFlavor::Linear { factor: 0.0 },
            RopeFlavor::Linear { factor: -0.0 },
            RopeFlavor::DynamicNtk {
                factor: 2.0,
                original: 9,
            },
            RopeFlavor::DynamicNtk {
                factor: 2.0,
                original: 10,
            },
            yarn(2.0, 7, 32.0, 1.0, 1.5, true),
            yarn(3.0, 7, 32.0, 1.0, 1.5, true),
            yarn(2.0, 8, 32.0, 1.0, 1.5, true),
            yarn(2.0, 7, 31.0, 1.0, 1.5, true),
            yarn(2.0, 7, 32.0, 2.0, 1.5, true),
            yarn(2.0, 7, 32.0, 1.0, 1.25, true),
            yarn(2.0, 7, 32.0, 1.0, 1.5, false),
            llama3(8.0, 1.0, 4.0, 11),
            llama3(9.0, 1.0, 4.0, 11),
            llama3(8.0, 2.0, 4.0, 11),
            llama3(8.0, 1.0, 5.0, 11),
            llama3(8.0, 1.0, 4.0, 12),
            longrope(2, 4, None, None),
            longrope(3, 4, None, None),
            longrope(2, 5, None, None),
            longrope(2, 4, Some(&[1.0, 2.0]), None),
            longrope(2, 4, None, Some(&[1.0, 2.0])),
            RopeFlavor::Proportional { rotated: 1 },
            RopeFlavor::Proportional { rotated: 2 },
        ];
        for (i, a) in distinct.iter().enumerate() {
            for (j, b) in distinct.iter().enumerate() {
                assert_eq!(a == b, i == j, "{a:?} vs {b:?}");
            }
        }
    }

    #[test]
    fn yarn_default_attention_factor_resolves_to_the_same_table() {
        let unset = RopeFlavor::Yarn {
            factor: 2.5,
            original: 2048,
            beta_fast: 32.0,
            beta_slow: 1.0,
            attention_factor: None,
            truncate: true,
        };
        let resolved = spec(8, 10_000.0, unset).flavor;
        assert_eq!(
            resolved,
            RopeFlavor::Yarn {
                factor: 2.5,
                original: 2048,
                beta_fast: 32.0,
                beta_slow: 1.0,
                attention_factor: Some(0.1 * 2.5f32.ln() + 1.0),
                truncate: true,
            }
        );
        assert_eq!(
            rope_tables(8, 4, 10_000.0, &resolved, None),
            rope_tables(8, 4, 10_000.0, &unset, None)
        );
    }

    // The scaled flavors' helpers, against independent references (moved with the formula from
    // `poot-llm/src/checkpoint/gguf/tests/rope_tests.rs`).

    const LLAMA3: RopeFlavor<'static> = RopeFlavor::Llama3 {
        factor: 32.0,
        low_freq_factor: 1.0,
        high_freq_factor: 4.0,
        original: 8192,
    };

    #[test]
    fn llama3_rescale_passes_other_flavors_through() {
        assert_eq!(llama3_rescale(0.5, &RopeFlavor::Plain), 0.5);
        assert_eq!(
            llama3_rescale(0.5, &RopeFlavor::Linear { factor: 32.0 }),
            0.5
        );
    }

    #[test]
    fn llama3_bands() {
        use std::f32::consts::PI;
        // high frequency (short wavelength < old_ctx/high_freq_factor = 2048): untouched.
        let hi = 2.0 * PI / 1000.0;
        assert_eq!(llama3_rescale(hi, &LLAMA3), hi);
        // low frequency (long wavelength > old_ctx/low_freq_factor = 8192): divided by factor.
        let lo = 2.0 * PI / 20000.0;
        assert!((llama3_rescale(lo, &LLAMA3) - lo / 32.0).abs() < 1e-12);
        // mid band: strictly between the scaled and unscaled values.
        let mid = 2.0 * PI / 4096.0;
        let r = llama3_rescale(mid, &LLAMA3);
        assert!(
            r > mid / 32.0 && r < mid,
            "mid-band blend in (f/32, f): {r}"
        );
    }

    #[test]
    fn linear_scaling_divides_inv_freq_by_factor() {
        // HF divides the position by `factor`; dividing inv_freq instead is algebraically identical.
        let s = RopeFlavor::Linear { factor: 4.0 };
        assert!((linear_rescale(2.0, &s) - 0.5).abs() < 1e-7);
        assert!((linear_rescale(1.0, &s) - 0.25).abs() < 1e-7);
        assert_eq!(
            linear_rescale(0.5, &RopeFlavor::Linear { factor: 1.0 }),
            0.5
        );
    }

    #[test]
    fn linear_scaling_passes_other_flavors_and_nonpositive_factors_through() {
        assert_eq!(linear_rescale(0.5, &RopeFlavor::Plain), 0.5);
        assert_eq!(linear_rescale(0.5, &LLAMA3), 0.5);
        assert_eq!(
            linear_rescale(0.5, &RopeFlavor::Linear { factor: 0.0 }),
            0.5
        );
    }

    fn dynamic(factor: f32, original: usize) -> RopeFlavor<'static> {
        RopeFlavor::DynamicNtk { factor, original }
    }

    #[test]
    fn dynamic_ntk_passes_other_flavors_and_short_contexts_through() {
        assert_eq!(
            dynamic_ntk_base(10000.0, &RopeFlavor::Plain, 100_000, 64),
            10000.0
        );
        assert_eq!(dynamic_ntk_base(10000.0, &LLAMA3, 100_000, 64), 10000.0);
        let s = dynamic(4.0, 8192);
        assert_eq!(dynamic_ntk_base(10000.0, &s, 8192, 64), 10000.0);
        assert_eq!(dynamic_ntk_base(10000.0, &s, 100, 64), 10000.0);
    }

    #[test]
    fn dynamic_ntk_matches_hf_reference_formula_beyond_original_context() {
        // HF `_compute_dynamic_ntk_parameters`, reimplemented independently in f64:
        //   base' = base * ((factor * seq_len / orig) - (factor - 1)) ** (dim / (dim - 2))
        let (theta, factor, orig, dim, seq_len) =
            (10000.0f32, 4.0f32, 8192usize, 64usize, 32768usize);
        let got = dynamic_ntk_base(theta, &dynamic(factor, orig), seq_len, dim);
        let want = (theta as f64)
            * ((factor as f64 * seq_len as f64 / orig as f64) - (factor as f64 - 1.0))
                .powf(dim as f64 / (dim as f64 - 2.0));
        assert!(
            ((got as f64 - want) / want).abs() < 1e-6,
            "got={got} want={want}"
        );
        assert!(got > theta, "base must grow beyond the original context");
    }

    fn yarn(theta: f32, d: usize, factor: f32, orig: usize, af: Option<f32>) -> (Vec<f32>, f32) {
        yarn_inv_freq(
            theta,
            d,
            YarnParams {
                factor,
                original: orig,
                beta_fast: 32.0,
                beta_slow: 1.0,
                attention_factor: af,
                truncate: true,
            },
        )
    }

    #[test]
    fn yarn_attention_factor_matches_default_get_mscale_unless_explicit() {
        // HF default `get_mscale`: 1.0 when factor <= 1, else 0.1*ln(factor) + 1.0.
        let (_, af) = yarn(10000.0, 64, 1.0, 8192, None);
        assert!((af - 1.0).abs() < 1e-7);
        let (_, af) = yarn(10000.0, 64, 8.0, 8192, None);
        let want = 0.1 * 8.0f32.ln() + 1.0;
        assert!((af - want).abs() < 1e-6, "af={af} want={want}");
        let (_, af) = yarn(10000.0, 64, 8.0, 8192, Some(2.5));
        assert_eq!(af, 2.5);
    }

    #[test]
    fn yarn_degenerates_to_plain_rope_at_factor_one() {
        // At factor=1, interpolation == extrapolation for every j, so inv_freq is the unscaled base.
        let (theta, d) = (10000.0f32, 64usize);
        let (inv_freq, af) = yarn(theta, d, 1.0, 8192, None);
        assert!((af - 1.0).abs() < 1e-7);
        for (j, &f) in inv_freq.iter().enumerate() {
            let plain = theta.powf(-((2 * j) as f32) / d as f32);
            assert!(
                (f - plain).abs() < 1e-6,
                "j={j}: yarn(factor=1)={f} plain={plain}"
            );
        }
    }

    #[test]
    fn yarn_matches_hf_reference_formula() {
        // Independent f64 reimplementation of HF `_compute_yarn_parameters`'s NTK-by-parts ramp.
        let (theta, d, factor, orig) = (10000.0f32, 64usize, 8.0f32, 8192usize);
        let (got, _) = yarn(theta, d, factor, orig, None);
        let (theta64, factor64, orig64) = (theta as f64, factor as f64, orig as f64);
        let correction_dim = |num_rotations: f64| -> f64 {
            (d as f64 * (orig64 / (num_rotations * 2.0 * std::f64::consts::PI)).ln())
                / (2.0 * theta64.ln())
        };
        let low = correction_dim(32.0).floor().max(0.0);
        let high = correction_dim(1.0).ceil().min((d - 1) as f64);
        let (low, high) = if low == high {
            (low, high + 0.001)
        } else {
            (low, high)
        };
        for (j, &g) in got.iter().enumerate().take(d / 2) {
            let pos_freq = theta64.powf((2 * j) as f64 / d as f64);
            let extrap = 1.0 / pos_freq;
            let interp = 1.0 / (factor64 * pos_freq);
            let ramp = ((j as f64 - low) / (high - low)).clamp(0.0, 1.0);
            let extrap_factor = 1.0 - ramp;
            let want = interp * (1.0 - extrap_factor) + extrap * extrap_factor;
            assert!((g as f64 - want).abs() < 1e-4, "j={j}: got={g} want={want}");
        }
    }

    #[test]
    fn yarn_short_wavelength_dims_extrapolate_long_wavelength_dims_interpolate() {
        // NTK-by-parts must not rescale every dimension the same way (that would be linear scaling).
        let (theta, d, factor, orig) = (10000.0f32, 64usize, 8.0f32, 8192usize);
        let (inv_freq, _) = yarn(theta, d, factor, orig, None);
        let half = d / 2;
        assert!(
            (inv_freq[0] - 1.0).abs() < 1e-3,
            "j=0 should be (near) fully extrapolated: {}",
            inv_freq[0]
        );
        let interp_last = 1.0 / (factor * theta.powf((2 * (half - 1)) as f32 / d as f32));
        assert!(
            (inv_freq[half - 1] - interp_last).abs() < 1e-3,
            "last dim should be (near) fully interpolated: {} vs {interp_last}",
            inv_freq[half - 1]
        );
        assert!(
            inv_freq[0] > inv_freq[half - 1],
            "inv_freq must still decrease with j under YaRN, same as plain RoPE"
        );
    }

    #[test]
    fn yarn_truncate_false_skips_floor_and_ceil_matching_hf_gpt_oss() {
        let (theta, d, factor, orig) = (150_000.0f32, 64usize, 32.0f32, 4096usize);
        let (got, _) = yarn_inv_freq(
            theta,
            d,
            YarnParams {
                factor,
                original: orig,
                beta_fast: 32.0,
                beta_slow: 1.0,
                attention_factor: None,
                truncate: false,
            },
        );
        let (truncated, _) = yarn_inv_freq(
            theta,
            d,
            YarnParams {
                factor,
                original: orig,
                beta_fast: 32.0,
                beta_slow: 1.0,
                attention_factor: None,
                truncate: true,
            },
        );
        assert_ne!(
            got, truncated,
            "truncate=false must preserve fractional ramp bounds"
        );
        let (theta64, factor64, orig64) = (theta as f64, factor as f64, orig as f64);
        let correction_dim = |num_rotations: f64| -> f64 {
            (d as f64 * (orig64 / (num_rotations * 2.0 * std::f64::consts::PI)).ln())
                / (2.0 * theta64.ln())
        };
        let low = correction_dim(32.0).max(0.0);
        let high = correction_dim(1.0).min((d - 1) as f64);
        for (j, &g) in got.iter().enumerate().take(d / 2) {
            let pos_freq = theta64.powf((2 * j) as f64 / d as f64);
            let extrap = 1.0 / pos_freq;
            let interp = 1.0 / (factor64 * pos_freq);
            let ramp = ((j as f64 - low) / (high - low)).clamp(0.0, 1.0);
            let extrap_factor = 1.0 - ramp;
            let want = interp * (1.0 - extrap_factor) + extrap * extrap_factor;
            assert!((g as f64 - want).abs() < 1e-6, "j={j}: got={g} want={want}");
        }
    }

    fn longrope(max_positions: usize, long: Option<&'static [f32]>) -> RopeFlavor<'static> {
        RopeFlavor::LongRope {
            original: 8192,
            max_positions,
            short: Some(&[1.0, 1.0]),
            long,
        }
    }

    /// Column 1's angle at position 1 is that frequency's inverse frequency, so it shows which
    /// factor array the table used.
    fn longrope_inv_freq_1(positions: usize, long: Option<&'static [f32]>) -> f32 {
        let t = rope_tables(4, positions, 10_000.0, &longrope(positions, long), None);
        let af = t.cos[0];
        (t.sin[4 + 1] / af).asin()
    }

    #[test]
    fn longrope_selects_short_factors_at_or_below_the_original_context() {
        // HF's `seq_len <= original_max_position_embeddings` guard, with the table's positions as the
        // sequence length.
        let plain = 10_000.0f32.powf(-0.5);
        for positions in [2, 8192] {
            let got = longrope_inv_freq_1(positions, Some(&[2.0, 2.0]));
            assert!((got - plain).abs() < 1e-6, "{positions}: {got} vs {plain}");
        }
    }

    #[test]
    fn longrope_selects_long_factors_beyond_the_original_context_and_falls_back_to_short() {
        let plain = 10_000.0f32.powf(-0.5);
        let got = longrope_inv_freq_1(8193, Some(&[2.0, 2.0]));
        assert!(
            (got - plain / 2.0).abs() < 1e-6,
            "long: {got} vs {}",
            plain / 2.0
        );
        let got = longrope_inv_freq_1(8193, None);
        assert!(
            (got - plain).abs() < 1e-6,
            "short fallback: {got} vs {plain}"
        );
    }
}
