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

    /// The logical `(rows, columns)` of the tile the fragment holds: `m x k` for A, `k x n` for B and `m x n`
    /// for the accumulator.
    pub const fn extents(&self) -> (u32, u32) {
        let (m, n, k) = (
            self.shape.m as u32,
            self.shape.n as u32,
            self.shape.k as u32,
        );
        match self.role {
            FragmentRole::Matrix(WmmaMat::A) => (m, k),
            FragmentRole::Matrix(WmmaMat::B) => (k, n),
            FragmentRole::Accumulator => (m, n),
        }
    }
}

/// The declared element map of an accumulator fragment on a target whose accumulator layout is public
/// (AMDGCN gfx11, wave32): lane `l` holds [`accumulator_map::ELEMENTS_PER_LANE`] f32 elements, and element `i` is
/// the tile's row `2 i + l / 16`, column `l % 16`. [`Statement::WmmaElemRead`](crate::Statement::WmmaElemRead) and [`Statement::WmmaElemWrite`](crate::Statement::WmmaElemWrite)
/// address a fragment by this `(lane, element)` pair; targets whose fragment layout is opaque (SPIR-V
/// cooperative matrix, NVPTX `wmma`) refuse them and go through an LDS store and reload instead.
pub mod accumulator_map {
    use super::{COLLECTIVE_LANES, WmmaShape};

    /// The one tile the map describes. No other shape's accumulator has addressable elements.
    pub const SHAPE: WmmaShape = WmmaShape::M16N16K16;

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
        /// bfloat16 operands (f32 accumulator).
        Bf16,
        /// IEEE binary16 operands (f32 accumulator).
        F16,
        /// Signed 8-bit integer operands (i32 accumulator).
        S8,
    }
}

impl WmmaDtype {
    /// The scalar accumulator element type for operands of `self`.
    pub const fn accumulator_ty(self) -> Ty {
        match self {
            WmmaDtype::Bf16 | WmmaDtype::F16 => Ty::F32,
            WmmaDtype::S8 => Ty::I32,
        }
    }
}

ir_node! {
    /// The `m x n x k` tile shape a matrix-fragment op operates over (card 530): `C[m, n] += A[m, k] * B[k, n]`.
    /// A target lowers only the shapes its matrix unit has and refuses every other one with a typed error, so
    /// a new unit needs no new op, only a new shape, its [`FragmentHolder`] and a codegen arm.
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
    /// The 16x16x16 tile of the GPU matrix units.
    pub const M16N16K16: WmmaShape = WmmaShape {
        m: 16,
        n: 16,
        k: 16,
    };

    /// The tile of the AIE2p core's bf16 matrix multiply (`mmul<4, 8, 8>`): `A[4, 8] * B[8, 8]`.
    pub const M4N8K8: WmmaShape = WmmaShape { m: 4, n: 8, k: 8 };

    /// Who holds a fragment of this shape and executes the ops over it; `None` for a shape no matrix unit
    /// has, which [`Body::verify`](crate::Body::verify) refuses.
    pub fn holder(self) -> Option<FragmentHolder> {
        if self == WmmaShape::M16N16K16 {
            Some(FragmentHolder::Subgroup)
        } else if self == WmmaShape::M4N8K8 {
            Some(FragmentHolder::Core)
        } else {
            None
        }
    }
}

/// Who holds one matrix fragment, which fixes what executes a `Wmma*` statement over it.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub enum FragmentHolder {
    /// The [`COLLECTIVE_LANES`] lanes of one subgroup: the fragment is spread over them, and every lane executes
    /// each of its ops together or none does.
    Subgroup,
    /// One core of a target with no SPMD lanes: the core holds the whole fragment and executes each of its ops
    /// alone, so there is no participation to keep uniform. A body with such a fragment is one thread.
    Core,
}
