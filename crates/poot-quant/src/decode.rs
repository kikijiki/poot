//! Where a [`FormatDescriptor`]'s operands are stored: the planar source shapes and the act-order group-index
//! check, with no per-format code. The scalar decoder over the same layout is test support (`scalar`).

use std::fmt;

use crate::format::{
    Axis, Extent, FormatDescriptor, GroupMap, Major, OperandRole, OperandStorage, PlanarLayout,
    PlanarOperand, PlanarRole, WeightFormat,
};

#[cfg(any(test, feature = "test-support"))]
pub(crate) mod scalar;

/// Why a format's layout or content refused.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DecodeError {
    /// The operation needs the other storage shape (blocks versus planar tensors).
    WrongStorage {
        /// The format that was asked for the wrong storage shape.
        format: WeightFormat,
    },
    /// A planar operand the format needs was not supplied.
    MissingOperand {
        /// The format that needs the operand.
        format: WeightFormat,
        /// The role of the operand that was not supplied.
        role: PlanarRole,
    },
    /// Deriving a planar operand's extent overflowed `usize`.
    Overflow {
        /// The format whose operand extent overflowed.
        format: WeightFormat,
    },
    /// A `Float` field whose stored bits the content check cannot locate as whole bytes.
    UnsupportedFloatField {
        /// The format that owns the field.
        format: WeightFormat,
        /// The operand whose `Float` field cannot be located as whole bytes.
        role: OperandRole,
    },
}

impl fmt::Display for DecodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::WrongStorage { format } => {
                write!(f, "{format:?} does not have this storage shape")
            }
            Self::MissingOperand { format, role } => {
                write!(f, "{format:?} needs a {role:?} operand")
            }
            Self::Overflow { format } => {
                write!(f, "{format:?} operand extent overflows usize")
            }
            Self::UnsupportedFloatField { format, role } => write!(
                f,
                "{format:?} {role:?} is a float the content check cannot locate as whole bytes"
            ),
        }
    }
}

impl std::error::Error for DecodeError {}

/// `width` (at most 32) bits at bit offset `bit` of a little-endian byte stream.
fn read_bits(bytes: &[u8], bit: usize, width: u32) -> u32 {
    let first = bit / 8;
    let last = (bit + width as usize).div_ceil(8);
    let window = bytes[first..last]
        .iter()
        .rev()
        .fold(0u64, |window, &byte| (window << 8) | u64::from(byte));
    ((window >> (bit % 8)) & ((1u64 << width) - 1)) as u32
}

impl FormatDescriptor {
    fn planar(&self) -> Result<PlanarLayout, DecodeError> {
        match self.storage {
            OperandStorage::Planar(layout) => Ok(layout),
            OperandStorage::Blocks(_) => Err(DecodeError::WrongStorage {
                format: self.format,
            }),
        }
    }

    /// The first stored `GroupIndex` value (GPTQ act-order `g_idx`) that names no group - negative,
    /// or `>= groups` - as `(k, value)`, or `None` if every stored value is in range. `operand` must
    /// be the format's own `GroupIndex` operand (`PlanarRole::GroupIndex`, act-order GPTQ's only
    /// one); `groups` is the caller's own `GroupMap::Indexed` count. Checked once at construction
    /// (`PackedPayload::try_new`), so no decoder - the CPU oracle's `group_of` or a device kernel's
    /// `emit_group_of` - ever reads an out-of-range group index (dquant.md 4, "kernels decode the
    /// admitted domain only": a device kernel has no such check of its own to fail closed with).
    pub(crate) fn first_invalid_group_index(
        &self,
        operand: &PlanarOperand,
        shape: [usize; 2],
        bytes: &[u8],
        groups: usize,
    ) -> Option<(usize, i64)> {
        let [rows, columns] = self.stored_shape(operand, shape).ok()?;
        for row in 0..rows {
            for column in 0..columns {
                let bit = (row * columns + column) * operand.element_bytes() * 8;
                let bits = read_bits(bytes, bit, operand.bits);
                let value = i64::from(bits as i32);
                if value < 0 || value >= groups as i64 {
                    return Some((row * columns + column, value));
                }
            }
        }
        None
    }

    /// The `[rows, row_bytes]` grid of the `role` planar operand's source tensor for a logical
    /// `[out, K]` shape: `rows` stored rows, each `row_bytes` bytes. The one place a byte extent is
    /// derived from the stored element grid ([`Self::stored_shape`]) and the element width
    /// ([`PlanarOperand::element_bytes`]); every source-shape or source-byte fact a caller needs
    /// comes from here, never restated.
    pub fn source_shape(
        &self,
        role: PlanarRole,
        shape: [usize; 2],
    ) -> Result<[usize; 2], DecodeError> {
        let operand = self.planar_operand(role)?;
        let [rows, columns] = self.stored_shape(&operand, shape)?;
        let row_bytes =
            columns
                .checked_mul(operand.element_bytes())
                .ok_or(DecodeError::Overflow {
                    format: self.format,
                })?;
        Ok([rows, row_bytes])
    }

    /// The planar operand with this role.
    pub fn planar_operand(&self, role: PlanarRole) -> Result<PlanarOperand, DecodeError> {
        self.planar()?
            .operands
            .iter()
            .copied()
            .find(|operand| operand.role == role)
            .ok_or(DecodeError::MissingOperand {
                format: self.format,
                role,
            })
    }

    /// The number of quantization groups along K.
    fn groups(&self, k: usize) -> usize {
        match self.format {
            WeightFormat::Gptq {
                groups: GroupMap::Contiguous { size },
            }
            | WeightFormat::Awq { group_size: size } => k.div_ceil(size.get()),
            WeightFormat::Gptq {
                groups: GroupMap::Indexed { groups },
            } => groups.get(),
            _ => unreachable!("descriptor tests: only GPTQ and AWQ have Extent::Group"),
        }
    }

    /// The `[rows, columns]` of the stored (packed) grid, in storage order.
    fn stored_shape(
        &self,
        operand: &PlanarOperand,
        shape: [usize; 2],
    ) -> Result<[usize; 2], DecodeError> {
        let mut grid = [0; 2];
        for axis in 0..2 {
            grid[axis] = match operand.grid[axis] {
                Extent::Values(values) => shape[axis].div_ceil(values),
                Extent::Whole => 1,
                Extent::Group => self.groups(shape[1]),
            };
        }
        if let Some(packing) = operand.packing {
            let axis = axis_index(packing.axis);
            grid[axis] = grid[axis].div_ceil(packing.values_per_word);
        }
        Ok(match operand.major {
            Major::OutMajor => grid,
            Major::KMajor => [grid[1], grid[0]],
        })
    }
}

const fn axis_index(axis: Axis) -> usize {
    match axis {
        Axis::Out => 0,
        Axis::K => 1,
    }
}
