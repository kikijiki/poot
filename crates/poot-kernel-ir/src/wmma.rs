//! WMMA / cooperative-matrix fragment types and the accumulator lane map.

use super::{COLLECTIVE_LANES, Ty};

ir_node! {
    /// Which input matrix a WMMA load fills (the `a` or `b` fragment), spec 025.
    #[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
    pub enum WmmaMat {
        /// The left multiplicand.
        A,
        /// The right multiplicand.
        B,
    }
}

ir_node! {
    /// What a fragment holds: an `A` or `B` operand matrix, or the f32 accumulator (`D = A * B + C`; its
    /// elements are always f32, whatever the operand dtype).
    #[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
    pub enum FragmentRole {
        /// An operand matrix fragment.
        Matrix(WmmaMat),
        /// The f32 accumulator fragment.
        Accumulator,
    }
}

ir_node! {
    /// The memory layout of a fragment tile: which of its two axes is contiguous (the stride steps the other).
    /// For an `A` tile (`m x k`) `Row` is `a[m * stride + k]`, `Col` is `a[k * stride + m]`; for a `B` tile
    /// (`k x n`) `Row` is `b[k * stride + n]`, `Col` is `b[n * stride + k]`; for an accumulator (`m x n`)
    /// `Row` is `c[m * stride + n]`, `Col` is `c[n * stride + m]`. Both layouts name the same logical tile, so a
    /// product never depends on the layout it was loaded from.
    #[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
    pub enum FragmentMajor {
        /// Rows are contiguous.
        Row,
        /// Columns are contiguous.
        Col,
    }
}

ir_node! {
    /// The declared type of a matrix-fragment local (see [`Ty::Fragment`]): its role, the operand `dtype` the
    /// multiply consumes (an accumulator carries the dtype of the operands it accumulates), the `m x n x k`
    /// tile it covers and, for an `A`/`B` operand, the memory layout it was loaded from.
    #[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
    pub struct FragmentTy {
        /// Which matrix the fragment holds.
        pub role: FragmentRole,
        /// The operand element dtype.
        pub dtype: WmmaDtype,
        /// The tile shape.
        pub shape: WmmaShape,
        /// The layout an `A`/`B` operand was loaded in: NVPTX's multiply is specialised on it (`wmma.mma`'s
        /// `.alayout`/`.blayout`), so the declared type carries it to the multiply. Always `Row` for an
        /// accumulator, whose load and store take their layout from the statement.
        pub major: FragmentMajor,
    }
}

impl FragmentTy {
    /// The declared type of a row-major `A` or `B` operand fragment.
    pub const fn matrix(which: WmmaMat, dtype: WmmaDtype, shape: WmmaShape) -> Self {
        Self::matrix_major(which, dtype, shape, FragmentMajor::Row)
    }

    /// The declared type of an `A` or `B` operand fragment loaded from a `major` tile.
    pub const fn matrix_major(
        which: WmmaMat,
        dtype: WmmaDtype,
        shape: WmmaShape,
        major: FragmentMajor,
    ) -> Self {
        FragmentTy {
            role: FragmentRole::Matrix(which),
            dtype,
            shape,
            major,
        }
    }

    /// The declared type of the accumulator fragment for `dtype` operands.
    pub const fn accumulator(dtype: WmmaDtype, shape: WmmaShape) -> Self {
        FragmentTy {
            role: FragmentRole::Accumulator,
            dtype,
            shape,
            major: FragmentMajor::Row,
        }
    }
}

/// The declared element map of an accumulator fragment on a target whose accumulator layout is public
/// (AMDGCN gfx11, wave32): lane `l` holds [`ACCUMULATOR_ELEMENTS_PER_LANE`] f32 elements, and element `i` is
/// the tile's row `2 i + l / 16`, column `l % 16`. [`Statement::WmmaElemRead`](crate::Statement::WmmaElemRead) and [`Statement::WmmaElemWrite`](crate::Statement::WmmaElemWrite)
/// address a fragment by this `(lane, element)` pair; targets whose fragment layout is opaque (SPIR-V
/// cooperative matrix, NVPTX `wmma`) refuse them and go through an LDS store and reload instead.
pub mod accumulator_map {
    use super::COLLECTIVE_LANES;

    /// Accumulator elements one lane holds (a 16x16 tile over a 32-lane collective).
    pub const ELEMENTS_PER_LANE: u32 = 8;
    /// Lanes that share a row set: lanes `l` and `l + 16` hold the even and the odd rows.
    pub const LANES_PER_ROW_SET: u32 = COLLECTIVE_LANES / 2;

    /// The `(row, column)` of element `element` of lane `lane`'s accumulator registers.
    pub const fn position(lane: u32, element: u32) -> (u32, u32) {
        (
            2 * element + lane / LANES_PER_ROW_SET,
            lane % LANES_PER_ROW_SET,
        )
    }
}

impl From<FragmentTy> for Ty {
    fn from(fragment: FragmentTy) -> Ty {
        Ty::Fragment(fragment)
    }
}

ir_node! {
    /// The WMMA/cooperative-matrix operand element dtype (card 154, target-neutral per card 530). Fragment
    /// packing follows the operand type, not the `CodegenTarget`: `F16` lowers on every implemented target
    /// (NVPTX and AMDGCN WMMA, SPIR-V cooperative matrix); `Bf16` lowers only on NVPTX/AMDGCN (RADV has no
    /// `VK_KHR_shader_bfloat16`, so SPIR-V refuses it). A dtype a target cannot lower is a typed
    /// `EmitError::Unsupported`, never a silently wrong fragment layout (see
    /// `poot_codegen::emit`'s `wmma_check_target`).
    #[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
    pub enum WmmaDtype {
        /// bfloat16 operands.
        Bf16,
        /// IEEE binary16 operands.
        F16,
    }
}

ir_node! {
    /// The `m x n x k` tile shape a matrix-fragment op operates over (card 530). Every target implemented
    /// today only lowers 16x16x16 (`M16N16K16`); the field exists so a future shape needs no new op, only a
    /// new codegen arm and a typed refusal for targets that lack it.
    #[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
    pub struct WmmaShape {
        /// Rows of the output tile.
        pub m: u16,
        /// Columns of the output tile.
        pub n: u16,
        /// The reduction extent.
        pub k: u16,
    }
}

impl WmmaShape {
    /// The 16x16x16 tile, the only shape every target lowers.
    pub const M16N16K16: WmmaShape = WmmaShape {
        m: 16,
        n: 16,
        k: 16,
    };
}
