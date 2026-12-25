//! [`MatrixUnits`]: the matrix-multiply fragments a target's hardware exposes, one [`FragmentConfig`] per
//! operand dtype (POOT-1431, POOT-1429). A GPU runtime reports them from the device and an AIE target's are its
//! core's ([`MatrixUnits::aie`]); the planner's operand-precision pass and the fragment micro-tile read only
//! this, never a gfx code, an SM number or a device name.
//!
//! A fragment multiplies two operands of one narrow dtype and accumulates in f32. Each target has one tile
//! shape (16x16x16 on the GPUs, 4x8x8 on the AIE2p core), so it offers at most one config per dtype and
//! [`MatrixUnits`] stores them by dtype: it stays `Copy` like [`crate::DeviceCaps`] and a lookup cannot hit two
//! configs.

use crate::Queried;
use crate::aie::AieIsa;
use crate::calibration::{
    GEFORCE_MATRIX_FMA_RATE, GFX11_MATRIX_FMA_RATE, GFX942_MATRIX_FMA_RATE, SM80_MATRIX_FMA_RATE,
    SM90_MATRIX_FMA_RATE,
};

/// The AMD matrix-core instruction family `poot-codegen` lowers for an `(mcpu, wave)` pair.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum AmdTensorCore {
    /// No 16x16x16 matrix-core lowering for this target (pre-RDNA3, RDNA4 `gfx12*`, pre-CDNA3, or mismatched wave).
    None,
    /// RDNA3 / RDNA3.5 (`gfx11*`, wave32) 256-bit WMMA (`llvm.amdgcn.wmma.*.16x16x16.*`, [`LaneMap::Rdna3`]).
    Rdna3Wmma,
    /// CDNA3 (`gfx942`, wave64) MFMA (`llvm.amdgcn.mfma.f32.16x16x16{bf16.1k,f16}`, [`LaneMap::CdnaMfma`]).
    CdnaMfma,
}

impl AmdTensorCore {
    /// Classify an AMD gfx code and wavefront size into its lowered matrix-core family.
    pub fn from_gfx(gfx: &str, wave: u32) -> Self {
        let Some(suffix) = gfx.strip_prefix("gfx") else {
            return Self::None;
        };
        if suffix.starts_with("11") && wave == 32 {
            Self::Rdna3Wmma
        } else if suffix == "942" && wave == 64 {
            Self::CdnaMfma
        } else {
            Self::None
        }
    }
}

/// The operand dtype of a matrix fragment. The accumulator is f32 on every config.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum FragmentDtype {
    /// bfloat16: the f32 exponent range with 8 significand bits.
    Bf16,
    /// IEEE binary16: 11 significand bits, overflows above 65504.
    F16,
}

impl FragmentDtype {
    /// Every dtype a fragment can take, in [`MatrixUnits`] slot order.
    pub const ALL: [FragmentDtype; 2] = [FragmentDtype::Bf16, FragmentDtype::F16];

    const fn slot(self) -> usize {
        match self {
            FragmentDtype::Bf16 => 0,
            FragmentDtype::F16 => 1,
        }
    }
}

/// The `m x n x k` shape of one fragment multiply: `C[m, n] += A[m, k] * B[k, n]`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct FragmentShape {
    /// Rows of A and C.
    pub m: u32,
    /// Columns of B and C.
    pub n: u32,
    /// Columns of A and rows of B.
    pub k: u32,
}

impl FragmentShape {
    /// The tile of the GPU matrix units.
    pub const M16N16K16: FragmentShape = FragmentShape {
        m: 16,
        n: 16,
        k: 16,
    };

    /// The tile of the AIE2p core's bf16 matrix multiply (`mmul<4, 8, 8>`).
    pub const M4N8K8: FragmentShape = FragmentShape { m: 4, n: 8, k: 8 };
}

/// A hardware lane map a fragment's registers follow, documented by the vendor and verified on a device.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum LaneMap {
    /// RDNA3 / RDNA3.5 (gfx11) WMMA, wave32: lane `l` holds A row and B column `l % 16`, the two half-waves
    /// replicate, and accumulator element `i` of lane `l` is row `2 i + l / 16`, column `l % 16`
    /// (`measure/wmma_probe.hip`, hardware-verified on gfx1151).
    Rdna3,
    /// NVPTX (sm_80+) paired `mma.sync.aligned.m16n8k16.row.col` forming one 16x16x16 tile across a 32-lane
    /// warp (`group = l / 4` in `0..8`, `tid = l % 4` in `0..4`): each lane holds 2 rows (`group`, `group + 8`)
    /// by 4 columns (`2 * tid`, `2 * tid + 1`, `2 * tid + 8`, `2 * tid + 9`), with the left half (`cols 0..8`)
    /// in accumulator elements `0..4` and the right half (`cols 8..16`) in `4..8`.
    NvptxM16N8K16,
    /// CDNA3 (`gfx942`) MFMA 16x16x16, wave64 (`group = l / 16` in `0..4`, `rc = l % 16` in `0..16`): lane `l`
    /// holds 4 two-byte A values `A[rc, 4 * group + i]`, 4 two-byte B values `B[4 * group + i, rc]`, and 4 f32
    /// accumulator elements `D[4 * group + i, rc]` for `i in 0..4`.
    CdnaMfma,
}

impl LaneMap {
    /// Lanes in one matrix-fragment collective subgroup (`64` for wave64 CDNA MFMA, `32` for wave32 WMMA/MMA).
    pub const fn subgroup_lanes(self) -> u32 {
        match self {
            Self::Rdna3 | Self::NvptxM16N8K16 => 32,
            Self::CdnaMfma => 64,
        }
    }

    /// Accumulator elements each lane owns of one 16x16 fragment (`4` for 64-lane CDNA MFMA, `8` for 32-lane).
    pub const fn accumulator_elements(self) -> u32 {
        match self {
            Self::Rdna3 | Self::NvptxM16N8K16 => 8,
            Self::CdnaMfma => 4,
        }
    }
}

/// Whether a kernel can address the elements of a fragment.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum FragmentLayout {
    /// The element-to-lane map is fixed by the hardware and known: a kernel reads and writes accumulator
    /// elements in place.
    Declared(LaneMap),
    /// No map a kernel can use: the map is implementation-defined (`VK_KHR_cooperative_matrix`), or one core
    /// holds the fragment in vector registers and has no lanes (the AIE2p core). Elements go through one store
    /// of the fragment and a reload.
    Opaque,
}

impl FragmentLayout {
    /// Lanes in one GPU matrix-fragment collective subgroup (`64` for `Declared(LaneMap::CdnaMfma)`, `32` for
    /// wave32 declared and Vulkan cooperative-matrix configs).
    pub const fn subgroup_lanes(self) -> u32 {
        match self {
            Self::Declared(map) => map.subgroup_lanes(),
            Self::Opaque => 32,
        }
    }

    /// Accumulator elements each lane owns of one 16x16 GPU fragment (`4` for `Declared(LaneMap::CdnaMfma)`, `8`
    /// for 32-lane layouts).
    pub const fn accumulator_elements(self) -> u32 {
        match self {
            Self::Declared(map) => map.accumulator_elements(),
            Self::Opaque => 8,
        }
    }
}

/// The error a fragment's narrow operand rounding costs against f32 semantics: round to nearest even of one
/// operand, f32 accumulation (design section 2.4, POOT-ADR-0116 applied to GPU matrix units).
///
/// The componentwise bound is `|y_narrow - y_exact| <= c * u * sum |a||b|` with `u` the dtype's unit roundoff
/// and `c = componentwise_coefficient_milli / 1000`. It is the measured worst case on the heavy-tailed bank
/// plus a margin, deliberately below the provable `c = 1` (a bound that cannot fail catches nothing) and below
/// what a truncating conversion measures (0.96). It covers the region classes and data it was measured on.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct OperandNarrowing {
    #[cfg(any(test, feature = "test-support"))]
    /// `c` in thousandths.
    pub componentwise_coefficient_milli: u32,
    /// The largest finite magnitude the dtype holds: an f32 operand beyond it narrows to infinity and the
    /// bound is void (the conversion does not saturate).
    pub max_magnitude: f32,
}

// `max_magnitude` is a finite constant of the dtype, never NaN, so equality is reflexive.
impl Eq for OperandNarrowing {}

impl OperandNarrowing {
    /// The contract of `dtype`'s rounding. Measured on gfx1151 (bf16 c = 0.63, f16 c = 0.47, recorded 0.75
    /// with a margin; `measure/gpu_run.log`). It is a property of the round-to-nearest conversion and the f32
    /// accumulation, not of one device, so every target reporting the dtype shares it; each device's own
    /// contract row re-measures it. It bounds the operand rounding alone: what a unit's accumulation costs
    /// is that unit's numerical contract (the AIE2p's adds are faithful, not correctly rounded, and its core
    /// converts to nearest even only under the mode every poot body sets on entry).
    pub const fn of(dtype: FragmentDtype) -> Self {
        match dtype {
            FragmentDtype::Bf16 => OperandNarrowing {
                #[cfg(any(test, feature = "test-support"))]
                componentwise_coefficient_milli: 750,
                max_magnitude: f32::from_bits(0x7f7f_0000),
            },
            FragmentDtype::F16 => OperandNarrowing {
                #[cfg(any(test, feature = "test-support"))]
                componentwise_coefficient_milli: 750,
                max_magnitude: 65_504.0,
            },
        }
    }
}

/// One matrix-multiply configuration a device offers.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct FragmentConfig {
    /// The dtype of A and B.
    pub dtype: FragmentDtype,
    /// The fragment multiply's shape.
    pub shape: FragmentShape,
    /// Whether elements are addressable.
    pub layout: FragmentLayout,
    /// Lanes per fragment collective (the subgroup the fragment is held across).
    pub subgroup: u32,
    /// The most subgroups of a fragment kernel one workgroup may run: [`FragmentConfig::ANY_WAVES`] where the
    /// device's workgroup limits are the only bound, 1 where the runtime cannot make the pipeline's subgroups
    /// `subgroup` lanes wide (a workgroup of several would be one wider subgroup, which is not a fragment
    /// collective).
    pub waves: u32,
    /// What the operand rounding costs.
    pub contract: OperandNarrowing,
    /// How many times faster than the lane FMA rate the unit multiplies: the cost model's credit for a fragment
    /// multiply. `Unknown` where nobody sourced it; the model then gives the unit no speed credit (rate 1), so a
    /// fragment tiling wins by its traffic alone.
    pub fma_rate: Queried<u8>,
}

impl FragmentConfig {
    /// No bound on the subgroups of a workgroup but its size limits.
    pub const ANY_WAVES: u32 = u32::MAX;

    /// The 32-bit registers one lane holds of an A or B operand fragment, at most: gfx11 WMMA holds 16 two-byte
    /// values (8 VGPRs), CDNA3 wave64 MFMA holds 4 two-byte values (2 VGPRs) with zero cross-lane replication, and
    /// an opaque layout is bounded by `k * 2 / 4`.
    pub const fn operand_registers(&self) -> u32 {
        match self.layout {
            FragmentLayout::Declared(LaneMap::CdnaMfma) => 2,
            _ => self.shape.k * 2 / 4,
        }
    }

    /// A 16x16x16 config of `dtype` held across `subgroup` lanes, `waves` of them at most per workgroup.
    pub const fn m16n16k16(
        dtype: FragmentDtype,
        layout: FragmentLayout,
        subgroup: u32,
        waves: u32,
        fma_rate: Queried<u8>,
    ) -> Self {
        FragmentConfig {
            dtype,
            shape: FragmentShape::M16N16K16,
            layout,
            subgroup,
            waves,
            contract: OperandNarrowing::of(dtype),
            fma_rate,
        }
    }
}

/// One signed-int8 matrix-multiply configuration (`s8 x s8 -> i32`) a device offers.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct IntFragmentConfig {
    /// The fragment multiply's shape.
    pub shape: FragmentShape,
    /// Whether elements are addressable.
    pub layout: FragmentLayout,
    /// Lanes per fragment collective (the subgroup the fragment is held across).
    pub subgroup: u32,
    /// The most subgroups of a fragment kernel one workgroup may run ([`FragmentConfig::ANY_WAVES`] where
    /// the device's workgroup limits are the only bound).
    pub waves: u32,
    /// How many times faster than the lane FMA rate the unit multiplies.
    pub fma_rate: Queried<u8>,
}

/// One `VK_KHR_cooperative_matrix` configuration a Vulkan device reports (or wgpu's
/// `CooperativeMatrixProperties`, the same data), reduced to the facts [`MatrixUnits::cooperative_matrix`]
/// classifies. Runtimes build it from their API's own property type; subgroup scope is filtered by the caller.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct CooperativeMatrixConfig {
    /// Matrix-multiply dimensions.
    pub shape: FragmentShape,
    /// The A/B operand type is 16-bit float.
    pub ab_f16: bool,
    /// The accumulator/result type is 32-bit float.
    pub result_f32: bool,
}

/// The fragment dtypes a device's code generator rounds an f32 to with a conversion instruction it keeps
/// (POOT-1458): the round trip f32 -> dtype -> f32, written as
/// two casts, reaches the device as a round-to-nearest-even conversion and a widening, never folded into the
/// identity. For any other dtype a generated body rounds in integer arithmetic on the f32 bits, which every target
/// keeps.
///
/// SPIR-V has none: the driver compiler may fold the pair (RADV keeps `f32(f16(65519.0))` as `65519.0`), and it
/// has no bf16 type. AMDGPU and NVPTX lower an `fptrunc` to f16 to one RNE conversion through `llc`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct RoundingConversions {
    kept: [bool; FragmentDtype::ALL.len()],
}

impl RoundingConversions {
    /// No kept conversion: every rounding is integer arithmetic.
    pub const NONE: RoundingConversions = RoundingConversions {
        kept: [false; FragmentDtype::ALL.len()],
    };

    /// The f16 conversion, as AMDGPU (`v_cvt_f16_f32`, `v_cvt_f32_f16`) and NVPTX (`cvt.rn.f16.f32`,
    /// `cvt.f32.f16`) keep it. Neither bf16: gfx11 has no f32 -> bf16 instruction, and no device row covers the
    /// NVPTX one.
    pub const F16: RoundingConversions = RoundingConversions {
        kept: [false, true],
    };

    /// Whether rounding to `dtype` is a kept conversion.
    pub const fn keeps(self, dtype: FragmentDtype) -> bool {
        self.kept[dtype.slot()]
    }
}

/// The matrix units of a target: empty when it has none poot's codegen drives.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct MatrixUnits {
    configs: [Option<FragmentConfig>; FragmentDtype::ALL.len()],
    int8: Option<IntFragmentConfig>,
}

impl MatrixUnits {
    /// A device with no matrix unit the code generator targets.
    pub const NONE: MatrixUnits = MatrixUnits {
        configs: [None; FragmentDtype::ALL.len()],
        int8: None,
    };

    /// Whether the device has no matrix unit.
    pub fn is_empty(&self) -> bool {
        self.configs.iter().all(Option::is_none) && self.int8.is_none()
    }

    /// The config for operands of `dtype`, if the device has one.
    pub fn config(&self, dtype: FragmentDtype) -> Option<&FragmentConfig> {
        self.configs[dtype.slot()].as_ref()
    }

    /// The 16x16x16 signed-int8 matrix-multiply config (`s8 x s8 -> i32`), if the device has one.
    pub fn int8_m16n16k16(&self) -> Option<IntFragmentConfig> {
        self.int8
    }

    /// Every config, bf16 first.
    pub fn iter(&self) -> impl Iterator<Item = &FragmentConfig> {
        self.configs.iter().flatten()
    }

    /// The units of exactly `configs`. A later config of the same dtype replaces an earlier one.
    pub fn of(configs: impl IntoIterator<Item = FragmentConfig>) -> Self {
        let mut units = MatrixUnits::NONE;
        for config in configs {
            units.configs[config.dtype.slot()] = Some(config);
        }
        units
    }

    /// The matrix unit of an AIE core of `isa`: AIE2p multiplies a 4x8x8 bf16 tile into an f32 accumulator.
    /// One core holds the whole fragment (a subgroup of one lane, one per kernel) in vector registers a kernel
    /// cannot address by lane, so the layout is `Opaque`. Nobody sourced the unit's rate over the core's
    /// scalar FMA rate, so it is `Unknown`.
    pub(crate) fn aie(isa: AieIsa) -> Self {
        match isa {
            AieIsa::Aie2p => Self::of([FragmentConfig {
                dtype: FragmentDtype::Bf16,
                shape: FragmentShape::M4N8K8,
                layout: FragmentLayout::Opaque,
                subgroup: 1,
                waves: 1,
                contract: OperandNarrowing::of(FragmentDtype::Bf16),
                fma_rate: Queried::Unknown,
            }]),
        }
    }

    /// An AMD GPU by its gfx code and wavefront size:
    /// - `gfx11*` (RDNA3 / 3.5) at wave32 has WMMA 16x16x16 in bf16, f16 and int8 with [`LaneMap::Rdna3`].
    /// - `gfx942` (CDNA3, MI300X) at wave64 has MFMA 16x16x16 in bf16 and f16 with [`LaneMap::CdnaMfma`]
    ///   (CDNA3 replaced 16x16x16 int8 MFMA with 16x16x32, so `int8_m16n16k16` stays `None`).
    /// - `gfx12*` (RDNA4), older CDNA (`gfx90a`), and unrecognized or mismatched-wavefront targets report `NONE`.
    pub fn amd(gfx: &str, wave: u32) -> Self {
        match AmdTensorCore::from_gfx(gfx, wave) {
            AmdTensorCore::None => MatrixUnits::NONE,
            AmdTensorCore::Rdna3Wmma => {
                let mut units = Self::of(FragmentDtype::ALL.map(|dtype| {
                    FragmentConfig::m16n16k16(
                        dtype,
                        FragmentLayout::Declared(LaneMap::Rdna3),
                        32,
                        FragmentConfig::ANY_WAVES,
                        Queried::Known(GFX11_MATRIX_FMA_RATE),
                    )
                }));
                units.int8 = Some(IntFragmentConfig {
                    shape: FragmentShape::M16N16K16,
                    layout: FragmentLayout::Declared(LaneMap::Rdna3),
                    subgroup: 32,
                    waves: FragmentConfig::ANY_WAVES,
                    fma_rate: Queried::Known(GFX11_MATRIX_FMA_RATE.saturating_mul(2)),
                });
                units
            }
            AmdTensorCore::CdnaMfma => Self::of(FragmentDtype::ALL.map(|dtype| {
                FragmentConfig::m16n16k16(
                    dtype,
                    FragmentLayout::Declared(LaneMap::CdnaMfma),
                    64,
                    FragmentConfig::ANY_WAVES,
                    Queried::Known(GFX942_MATRIX_FMA_RATE),
                )
            })),
        }
    }

    /// An NVIDIA GPU by CUDA compute capability: sm_80 and newer have paired `mma.sync.aligned.m16n8k16`
    /// 16x16x16 fragments in bf16 and f16 across 32-lane warps with the declared [`LaneMap::NvptxM16N8K16`]
    /// register map. The unit's rate is the datasheet's Tensor Core peak over its FP32 peak, sourced for the
    /// A100 (sm_80) and the H100 (sm_90), the GeForce floor for sm_86, sm_89 and sm_120 (a capability there
    /// spans half-rate and full-rate parts) and `Unknown` for every other capability: the cost model gives such
    /// a unit no speed credit rather than another part's.
    pub fn nvidia(compute_capability: (u32, u32)) -> Self {
        if compute_capability.0 < 8 {
            return MatrixUnits::NONE;
        }
        let fma_rate = match compute_capability {
            (8, 0) => Queried::Known(SM80_MATRIX_FMA_RATE),
            (9, 0) => Queried::Known(SM90_MATRIX_FMA_RATE),
            (8, 6) | (8, 9) | (12, 0) => Queried::Known(GEFORCE_MATRIX_FMA_RATE),
            _ => Queried::Unknown,
        };
        let mut units = Self::of(FragmentDtype::ALL.map(|dtype| {
            FragmentConfig::m16n16k16(
                dtype,
                FragmentLayout::Declared(LaneMap::NvptxM16N8K16),
                32,
                FragmentConfig::ANY_WAVES,
                fma_rate,
            )
        }));
        units.int8 = Some(IntFragmentConfig {
            shape: FragmentShape::M16N16K16,
            layout: FragmentLayout::Declared(LaneMap::NvptxM16N8K16),
            subgroup: 32,
            waves: FragmentConfig::ANY_WAVES,
            fma_rate: fma_rate.known().map_or(Queried::Unknown, |rate| {
                Queried::Known(rate.saturating_mul(2))
            }),
        });
        units
    }

    /// A Vulkan device from its reported cooperative-matrix configurations: the f16-in f32-out 16x16x16
    /// config is an `Opaque` f16 fragment held across `subgroup` lanes, `waves` subgroups per workgroup at most
    /// (the runtime's: see [`FragmentConfig::waves`]). The extension reports no bf16
    /// config poot lowers (Mesa disables `VK_KHR_shader_bfloat16` on gfx11), and any other shape or type is
    /// not a config the code generator has a body for.
    pub fn cooperative_matrix(
        reported: impl IntoIterator<Item = CooperativeMatrixConfig>,
        subgroup: u32,
        waves: u32,
        fma_rate: Queried<u8>,
    ) -> Self {
        Self::of(
            reported
                .into_iter()
                .filter(|c| c.shape == FragmentShape::M16N16K16 && c.ab_f16 && c.result_f32)
                .map(|_| {
                    FragmentConfig::m16n16k16(
                        FragmentDtype::F16,
                        FragmentLayout::Opaque,
                        subgroup,
                        waves,
                        fma_rate,
                    )
                }),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dtypes(units: &MatrixUnits) -> Vec<FragmentDtype> {
        units.iter().map(|c| c.dtype).collect()
    }

    /// gfx11 (wave32) reports bf16, f16 and int8_m16n16k16 with the declared RDNA3 lane map; gfx942 (wave64)
    /// reports bf16 and f16 (no 16x16x16 int8) with the declared CDNA MFMA lane map; gfx12, pre-CDNA3 and
    /// mismatched wavefronts report none. Mutation: match `"12"` as well in `amd`; the gfx1201 row goes red.
    #[test]
    fn amd_gfx11_has_declared_bf16_and_f16_and_nothing_else_has_a_unit() {
        let units = MatrixUnits::amd("gfx1151", 32);
        assert_eq!(dtypes(&units), [FragmentDtype::Bf16, FragmentDtype::F16]);
        assert!(
            units
                .iter()
                .all(|c| c.layout == FragmentLayout::Declared(LaneMap::Rdna3)
                    && c.subgroup == 32
                    && c.operand_registers() == 8)
        );
        assert_eq!(
            units.int8_m16n16k16(),
            Some(IntFragmentConfig {
                shape: FragmentShape::M16N16K16,
                layout: FragmentLayout::Declared(LaneMap::Rdna3),
                subgroup: 32,
                waves: FragmentConfig::ANY_WAVES,
                fma_rate: Queried::Known(GFX11_MATRIX_FMA_RATE * 2),
            })
        );

        let cdna = MatrixUnits::amd("gfx942", 64);
        assert_eq!(dtypes(&cdna), [FragmentDtype::Bf16, FragmentDtype::F16]);
        assert!(cdna.iter().all(|c| {
            c.layout == FragmentLayout::Declared(LaneMap::CdnaMfma)
                && c.subgroup == 64
                && c.operand_registers() == 2
                && c.fma_rate == Queried::Known(GFX942_MATRIX_FMA_RATE)
        }));
        assert_eq!(cdna.int8_m16n16k16(), None);
        assert!(MatrixUnits::amd("gfx942", 32).is_empty());

        for (gfx, wave) in [
            ("gfx1201", 32),
            ("gfx1201", 64),
            ("gfx90a", 64),
            ("gfx908", 64),
            ("gfx900", 64),
            ("gfx9", 64),
        ] {
            let other = MatrixUnits::amd(gfx, wave);
            assert!(other.is_empty(), "{gfx} wave{wave}");
            assert_eq!(other.int8_m16n16k16(), None, "{gfx} wave{wave}");
        }
        assert!(MatrixUnits::amd("gfx1151", 64).is_empty());
        assert_eq!(MatrixUnits::amd("gfx1151", 64).int8_m16n16k16(), None);
    }

    /// Only an f16-in f32-out 16x16x16 config is a unit; it is f16, opaque. Mutation: drop the `result_f32`
    /// filter; the f16-accumulate row goes red.
    #[test]
    fn a_cooperative_matrix_list_yields_an_opaque_f16_unit_for_the_one_lowered_config() {
        let f16_f32 = CooperativeMatrixConfig {
            shape: FragmentShape::M16N16K16,
            ab_f16: true,
            result_f32: true,
        };
        let units = MatrixUnits::cooperative_matrix([f16_f32], 32, 1, Queried::Unknown);
        assert_eq!(dtypes(&units), [FragmentDtype::F16]);
        assert_eq!(units.int8_m16n16k16(), None);
        assert_eq!(
            units.config(FragmentDtype::F16).unwrap().layout,
            FragmentLayout::Opaque
        );
        assert!(units.config(FragmentDtype::Bf16).is_none());

        for other in [
            CooperativeMatrixConfig {
                result_f32: false,
                ..f16_f32
            },
            CooperativeMatrixConfig {
                ab_f16: false,
                ..f16_f32
            },
            CooperativeMatrixConfig {
                shape: FragmentShape { m: 8, n: 8, k: 8 },
                ..f16_f32
            },
        ] {
            assert!(
                MatrixUnits::cooperative_matrix([other], 32, 1, Queried::Unknown).is_empty(),
                "{other:?}"
            );
        }
        assert!(MatrixUnits::cooperative_matrix([], 32, 1, Queried::Unknown).is_empty());
    }

    /// sm_80 and newer have declared NvptxM16N8K16 bf16, f16 and int8_m16n16k16; older has none. Mutation: change
    /// the threshold to 9, or revert `MatrixUnits::nvidia` to `FragmentLayout::Opaque`.
    #[test]
    fn nvidia_sm80_and_newer_have_declared_bf16_and_f16() {
        let units = MatrixUnits::nvidia((8, 0));
        assert_eq!(dtypes(&units), [FragmentDtype::Bf16, FragmentDtype::F16]);
        assert!(units.iter().all(|c| {
            c.layout == FragmentLayout::Declared(LaneMap::NvptxM16N8K16) && c.subgroup == 32
        }));
        assert_eq!(
            units.int8_m16n16k16(),
            Some(IntFragmentConfig {
                shape: FragmentShape::M16N16K16,
                layout: FragmentLayout::Declared(LaneMap::NvptxM16N8K16),
                subgroup: 32,
                waves: FragmentConfig::ANY_WAVES,
                fma_rate: Queried::Known(SM80_MATRIX_FMA_RATE * 2),
            })
        );
        assert!(MatrixUnits::nvidia((7, 5)).is_empty());
        assert_eq!(MatrixUnits::nvidia((7, 5)).int8_m16n16k16(), None);
        assert_eq!(MatrixUnits::aie(AieIsa::Aie2p).int8_m16n16k16(), None);
    }

    /// The conversion saturates nowhere: the recorded range is the dtype's largest finite value.
    #[test]
    fn the_contract_range_is_the_dtypes_largest_finite_value() {
        assert_eq!(
            OperandNarrowing::of(FragmentDtype::F16).max_magnitude,
            65_504.0
        );
        let bf16_max = OperandNarrowing::of(FragmentDtype::Bf16).max_magnitude;
        assert!(bf16_max.is_finite() && bf16_max > 3.0e38 && bf16_max < f32::MAX);
    }
}
