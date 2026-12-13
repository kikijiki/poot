//! The scalar decoder: it interprets a [`FormatDescriptor`] and holds no per-format code. Block and planar storage
//! differ only in where an operand's bits are; both feed the same value formula ([`Formula::evaluate`], see
//! [`crate::FormatDescriptor`]). It is test support, the reference the kernels' own decode is checked against: no production
//! path decodes a packed value on the host.

use std::fmt;

use super::{DecodeError, axis_index, read_bits};
use crate::content::ContentCheck;
use crate::families::{float, integer};
use crate::format::{
    Extent, FieldEncoding, FormatDescriptor, GroupMap, Major, MinSign, OperandRole, OperandStorage,
    PlanarOperand, PlanarRole, ValueMap, WeightFormat,
};
use crate::scalar::{float_to_f32, half_step_to_f32, signed_power_of_two_to_f32};
use crate::{PackedPayload, PackedWeightError, PayloadReadError, SourceRole};

/// Why the scalar decoder refused.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ScalarError {
    /// The format's own layout refused: wrong storage shape, a missing operand or an overflowing extent.
    Layout(DecodeError),
    /// A block slice has the wrong length.
    BlockLength {
        /// The format whose block was handed in.
        format: WeightFormat,
        /// Byte length one block of `format` occupies.
        expected: usize,
        /// Length of the slice that was supplied.
        actual: usize,
    },
    /// An in-block element index is outside the block.
    ElementIndex {
        /// The format whose block was indexed.
        format: WeightFormat,
        /// The requested in-block element index.
        index: usize,
        /// Values per block; valid indices are `0..values`.
        values: usize,
    },
    /// Source bytes do not hold the requested values in whole blocks.
    RowLength {
        /// The format whose row was being decoded.
        format: WeightFormat,
        /// Length of the source byte run.
        bytes: usize,
        /// Number of values the caller asked to decode from it.
        values: usize,
    },
    /// A logical coordinate is outside the `[out, K]` shape.
    Coordinate {
        /// The format of the weight that was addressed.
        format: WeightFormat,
        /// The requested logical `[row, column]` coordinate.
        coordinate: [usize; 2],
        /// The weight's logical `[out, K]` shape.
        shape: [usize; 2],
    },
    /// A row decode's output slice does not hold exactly one logical row of `K` values.
    RowOutput {
        /// The format of the weight whose row was being decoded.
        format: WeightFormat,
        /// The row length `K`: the number of values the output must hold.
        k: usize,
        /// Length of the output slice that was supplied.
        len: usize,
    },
    /// The descriptor has no operand for a term its value formula reads (a block layout without `Codes`, a
    /// lattice with signs and no `Signs` field).
    MissingTerm {
        /// The format whose descriptor lacks the operand.
        format: WeightFormat,
        /// The formula operand the descriptor does not state.
        role: OperandRole,
    },
    /// A planar operand's source has the wrong byte length for the shape.
    OperandLength {
        /// The format that owns the operand.
        format: WeightFormat,
        /// The role of the operand whose source is the wrong size.
        role: PlanarRole,
        /// Byte length the operand's shape and encoding require.
        expected: usize,
        /// Byte length of the source that was supplied.
        actual: usize,
    },
    /// A GPTQ `g_idx` entry names no group.
    GroupIndex {
        /// The GPTQ format whose `g_idx` was read.
        format: WeightFormat,
        /// The reduction index whose `g_idx` entry is out of range.
        k: usize,
        /// The stored group index: negative, or at or past the format's group count.
        group: i64,
    },
    /// A stored `Float` field of a payload whose content check is deferred
    /// ([`crate::PackedPayload::try_new_deferred`]) is NaN or an infinity, found as its row was read.
    NonFiniteStored {
        /// The format that owns the field.
        format: WeightFormat,
        /// The operand whose stored field is not finite.
        role: OperandRole,
        /// The flat K index of the first element it is the value of.
        element: usize,
    },
    /// A stored operand is NaN (E8M0 `0xff`, E4M3FN `0x7f`, a NaN float).
    NotANumber {
        /// The format that owns the operand.
        format: WeightFormat,
        /// The operand whose stored value is NaN.
        role: OperandRole,
    },
}

impl fmt::Display for ScalarError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Layout(layout) => layout.fmt(f),
            Self::BlockLength {
                format,
                expected,
                actual,
            } => write!(
                f,
                "{format:?} block is {expected} bytes, got a slice of {actual}"
            ),
            Self::ElementIndex {
                format,
                index,
                values,
            } => write!(
                f,
                "{format:?} element index {index} is outside a block of {values} values"
            ),
            Self::RowLength {
                format,
                bytes,
                values,
            } => write!(
                f,
                "{format:?}: {bytes} source bytes do not hold {values} values in whole blocks"
            ),
            Self::Coordinate {
                format,
                coordinate,
                shape,
            } => write!(
                f,
                "{format:?} coordinate {coordinate:?} is outside shape {shape:?}"
            ),
            Self::RowOutput { format, k, len } => write!(
                f,
                "{format:?}: a row decode needs an output of K = {k} values, got {len}"
            ),
            Self::MissingTerm { format, role } => {
                write!(
                    f,
                    "{format:?} states no {role:?} operand for its value formula"
                )
            }
            Self::OperandLength {
                format,
                role,
                expected,
                actual,
            } => write!(
                f,
                "{format:?} {role:?} operand is {expected} bytes for this shape, got {actual}"
            ),
            Self::GroupIndex { format, k, group } => {
                write!(f, "{format:?} g_idx[{k}] = {group} names no group")
            }
            Self::NonFiniteStored {
                format,
                role,
                element,
            } => write!(
                f,
                "{format:?} stores a non-finite {role:?} at element {element}"
            ),
            Self::NotANumber { format, role } => {
                write!(f, "{format:?} stores a NaN {role:?} operand")
            }
        }
    }
}

impl std::error::Error for ScalarError {}

impl From<DecodeError> for ScalarError {
    fn from(error: DecodeError) -> Self {
        Self::Layout(error)
    }
}

/// Raw operand bits with the encoding that reads them.
#[derive(Clone, Copy)]
struct Raw {
    bits: u32,
    width: u32,
    encoding: FieldEncoding,
}

impl Raw {
    fn integer(self) -> i64 {
        match self.encoding {
            FieldEncoding::Unsigned { offset } => i64::from(self.bits) + i64::from(offset),
            FieldEncoding::Signed => {
                let unused = 32 - self.width;
                i64::from(((self.bits << unused) as i32) >> unused)
            }
            FieldEncoding::Float(_)
            | FieldEncoding::HalfStep { .. }
            | FieldEncoding::SignedPowerOfTwo { .. } => {
                unreachable!("descriptor tests: integer operands are ints")
            }
        }
    }

    fn number(self) -> f32 {
        match self.encoding {
            FieldEncoding::Float(format) => float_to_f32(format, self.bits),
            FieldEncoding::HalfStep { exponent } => half_step_to_f32(self.bits, exponent),
            FieldEncoding::SignedPowerOfTwo { exponent } => {
                signed_power_of_two_to_f32(self.bits, exponent)
            }
            FieldEncoding::Unsigned { .. } | FieldEncoding::Signed => self.integer() as f32,
        }
    }
}

/// The operands of one element's value formula, read.
struct Terms {
    /// `Scale * SubScale`.
    scale: Option<f32>,
    /// `Min * SubMin`.
    min: Option<f32>,
    /// `Shift`.
    shift: Option<f32>,
    /// The raw code.
    code: Raw,
}

/// The value formula of [`crate::FormatDescriptor`], evaluated over an operand reader.
struct Formula<'d> {
    descriptor: &'d FormatDescriptor,
}

impl Formula<'_> {
    /// Read the scale and min products and the raw code.
    fn parts(
        &self,
        operand: &mut impl FnMut(OperandRole) -> Result<Option<Raw>, ScalarError>,
    ) -> Result<Terms, ScalarError> {
        let format = self.descriptor.format;
        let mut number = |role| -> Result<Option<f32>, ScalarError> {
            let Some(raw) = operand(role)? else {
                return Ok(None);
            };
            let value = raw.number();
            if value.is_nan() {
                return Err(ScalarError::NotANumber { format, role });
            }
            Ok(Some(value))
        };
        let scale = product(number(OperandRole::Scale)?, number(OperandRole::SubScale)?);
        let min = product(number(OperandRole::Min)?, number(OperandRole::SubMin)?);
        let shift = number(OperandRole::Shift)?;
        let code = operand(OperandRole::Codes)?.ok_or(ScalarError::MissingTerm {
            format,
            role: OperandRole::Codes,
        })?;
        Ok(Terms {
            scale,
            min,
            shift,
            code,
        })
    }

    /// The value at in-block element `element`, which only a [`ValueMap::Lattice`] reads (its
    /// lane and sign bit are positions in the block); planar formats have no such map and pass 0.
    fn evaluate(
        &self,
        element: usize,
        mut operand: impl FnMut(OperandRole) -> Result<Option<Raw>, ScalarError>,
    ) -> Result<f32, ScalarError> {
        let Terms {
            scale,
            min,
            shift,
            code,
        } = self.parts(&mut operand)?;
        let value = match self.descriptor.value {
            ValueMap::Integer => {
                let zero = operand(OperandRole::Zero)?.map_or(0, Raw::integer);
                integer::value(code.integer(), zero)
            }
            ValueMap::Lattice(lattice) => {
                let signs = match lattice.signs {
                    Some(_) => {
                        operand(OperandRole::Signs)?
                            .ok_or(ScalarError::MissingTerm {
                                format: self.descriptor.format,
                                role: OperandRole::Signs,
                            })?
                            .bits
                    }
                    None => 0,
                };
                lattice.value(code.bits, element, signs)
            }
            ValueMap::Float => {
                let number = code.number();
                if !float::is_value(number) {
                    return Err(ScalarError::NotANumber {
                        format: self.descriptor.format,
                        role: OperandRole::Codes,
                    });
                }
                number
            }
        };
        let shifted = shift.map_or(value, |shift| value + shift);
        let scaled = scale.map_or(shifted, |scale| scale * shifted);
        Ok(match (min, self.descriptor.min_sign) {
            (Some(min), Some(MinSign::Add)) => scaled + min,
            (Some(min), Some(MinSign::Subtract)) => scaled - min,
            _ => scaled,
        })
    }
}

/// `lhs * rhs` in that order when both are present.
fn product(lhs: Option<f32>, rhs: Option<f32>) -> Option<f32> {
    match (lhs, rhs) {
        (Some(lhs), Some(rhs)) => Some(lhs * rhs),
        (lhs, None) => lhs,
        (None, rhs) => rhs,
    }
}

impl FormatDescriptor {
    /// The byte length of the `role` source tensor for a logical `[out, K]` shape.
    pub fn planar_operand_bytes(
        &self,
        shape: [usize; 2],
        role: PlanarRole,
    ) -> Result<usize, ScalarError> {
        let [rows, row_bytes] = self.source_shape(role, shape)?;
        Ok(rows.checked_mul(row_bytes).ok_or(DecodeError::Overflow {
            format: self.format,
        })?)
    }

    /// Decode logical coordinate `[o, k]` of a planar weight of `shape` from its source tensors.
    /// Every operand the format has must be in `sources` with its exact byte length.
    pub fn decode_planar_value(
        &self,
        shape: [usize; 2],
        sources: &[(PlanarRole, &[u8])],
        coordinate: [usize; 2],
    ) -> Result<f32, ScalarError> {
        let layout = self.planar()?;
        if coordinate[0] >= shape[0] || coordinate[1] >= shape[1] {
            return Err(ScalarError::Coordinate {
                format: self.format,
                coordinate,
                shape,
            });
        }
        for operand in layout.operands {
            let expected = self.planar_operand_bytes(shape, operand.role)?;
            let actual = self.source(sources, operand.role)?.len();
            if actual != expected {
                return Err(ScalarError::OperandLength {
                    format: self.format,
                    role: operand.role,
                    expected,
                    actual,
                });
            }
        }
        Formula { descriptor: self }.evaluate(0, |role| {
            layout
                .operands
                .iter()
                .find(|operand| operand.role.operand() == Some(role))
                .map(|operand| self.read_planar(operand, shape, sources, coordinate))
                .transpose()
        })
    }

    /// Decode logical row `row` of a planar weight into `out` (`K` values), bit for bit what
    /// [`Self::decode_planar_value`] gives per element, with the source checks done once per row
    /// instead of once per value.
    pub fn decode_planar_row(
        &self,
        shape: [usize; 2],
        sources: &[(PlanarRole, &[u8])],
        row: usize,
        out: &mut [f32],
    ) -> Result<(), ScalarError> {
        let layout = self.planar()?;
        if row >= shape[0] {
            return Err(ScalarError::Coordinate {
                format: self.format,
                coordinate: [row, 0],
                shape,
            });
        }
        for operand in layout.operands {
            let expected = self.planar_operand_bytes(shape, operand.role)?;
            let actual = self.source(sources, operand.role)?.len();
            if actual != expected {
                return Err(ScalarError::OperandLength {
                    format: self.format,
                    role: operand.role,
                    expected,
                    actual,
                });
            }
        }
        for (column, value) in out.iter_mut().enumerate().take(shape[1]) {
            *value = Formula { descriptor: self }.evaluate(0, |role| {
                layout
                    .operands
                    .iter()
                    .find(|operand| operand.role.operand() == Some(role))
                    .map(|operand| self.read_planar(operand, shape, sources, [row, column]))
                    .transpose()
            })?;
        }
        Ok(())
    }

    fn source<'s>(
        &self,
        sources: &[(PlanarRole, &'s [u8])],
        role: PlanarRole,
    ) -> Result<&'s [u8], ScalarError> {
        sources
            .iter()
            .find(|(source, _)| *source == role)
            .map(|(_, bytes)| *bytes)
            .ok_or(
                DecodeError::MissingOperand {
                    format: self.format,
                    role,
                }
                .into(),
            )
    }

    fn read_planar(
        &self,
        operand: &PlanarOperand,
        shape: [usize; 2],
        sources: &[(PlanarRole, &[u8])],
        [o, k]: [usize; 2],
    ) -> Result<Raw, ScalarError> {
        let mut element = [0; 2];
        for (axis, coordinate) in [(0, o), (1, k)] {
            element[axis] = match operand.grid[axis] {
                Extent::Values(values) => coordinate / values,
                Extent::Whole => 0,
                Extent::Group => self.group_of(shape, sources, k)?,
            };
        }
        let mut lane = 0;
        if let Some(packing) = operand.packing {
            let axis = axis_index(packing.axis);
            let value = element[axis] % packing.values_per_word;
            element[axis] /= packing.values_per_word;
            lane = packing.lanes.lane(value);
        }
        let [_, columns] = self.stored_shape(operand, shape)?;
        let [row, column] = match operand.major {
            Major::OutMajor => element,
            Major::KMajor => [element[1], element[0]],
        };
        let bit =
            (row * columns + column) * operand.element_bytes() * 8 + lane * operand.bits as usize;
        Ok(Raw {
            bits: read_bits(self.source(sources, operand.role)?, bit, operand.bits),
            width: operand.bits,
            encoding: operand.encoding,
        })
    }

    /// The quantization group of K index `k`.
    fn group_of(
        &self,
        shape: [usize; 2],
        sources: &[(PlanarRole, &[u8])],
        k: usize,
    ) -> Result<usize, ScalarError> {
        match self.format {
            WeightFormat::Gptq {
                groups: GroupMap::Indexed { groups },
            } => {
                let operand = self.planar_operand(PlanarRole::GroupIndex)?;
                let group = self
                    .read_planar(&operand, shape, sources, [0, k])?
                    .integer();
                usize::try_from(group)
                    .ok()
                    .filter(|&group| group < groups.get())
                    .ok_or(ScalarError::GroupIndex {
                        format: self.format,
                        k,
                        group,
                    })
            }
            WeightFormat::Gptq {
                groups: GroupMap::Contiguous { size },
            }
            | WeightFormat::Awq { group_size: size } => Ok(k / size),
            _ => unreachable!("descriptor tests: only GPTQ and AWQ have Extent::Group"),
        }
    }
}

impl PackedPayload {
    /// Decode logical row `row` (all `K` values) into `out` through the one scalar decoder,
    /// without materializing a dense weight: one [`decode::FormatDescriptor::decode_blocks`] over
    /// the row's blocks for a block format, [`decode::FormatDescriptor::decode_planar_row`] (the
    /// per-value planar decode with its source checks done once per row) for a planar one. `O(K)`
    /// per row, so a whole weight decodes in `O(out * K)`. This is the CPU oracle's only packed
    /// read (`poot-eval`'s `decode_packed_row`); the executor copies stored rows and never decodes one.
    pub fn decode_row(&self, row: usize, out: &mut [f32]) -> Result<(), ScalarError> {
        let shape = self.weight.shape;
        if row >= shape[0] {
            return Err(ScalarError::Coordinate {
                format: self.weight.format,
                coordinate: [row, 0],
                shape,
            });
        }
        if out.len() != shape[1] {
            return Err(ScalarError::RowOutput {
                format: self.weight.format,
                k: shape[1],
                len: out.len(),
            });
        }
        let descriptor = self.weight.format.descriptor();
        match descriptor.storage {
            OperandStorage::Blocks(_) => {
                let [_, row_bytes] = self.weight.source_shape(SourceRole::Blocks);
                let start = row * row_bytes;
                let bytes =
                    &self.source(SourceRole::Blocks).bytes.as_slice()[start..start + row_bytes];
                if self.content_pending() {
                    let check = self.block_check().map_err(|_| DecodeError::Overflow {
                        format: self.weight.format,
                    })?;
                    if let ContentCheck::Blocks(blocks) = &*check
                        && let Err(PayloadReadError::Content(PackedWeightError::NonFiniteField {
                            operand,
                            element,
                            ..
                        })) = self.check_blocks(blocks, start, bytes)
                    {
                        return Err(ScalarError::NonFiniteStored {
                            format: self.weight.format,
                            role: operand,
                            element,
                        });
                    }
                }
                descriptor.decode_blocks(bytes, out)
            }
            OperandStorage::Planar(_) => {
                let sources: Vec<(PlanarRole, &[u8])> = self
                    .sources
                    .iter()
                    .map(|source| {
                        let SourceRole::Planar(role) = source.role else {
                            unreachable!("a planar payload holds only Planar sources")
                        };
                        (role, source.bytes.as_slice())
                    })
                    .collect();
                descriptor.decode_planar_row(shape, &sources, row, out)?;
                Ok(())
            }
        }
    }
}

// Card 638: a bare `#[cfg(test)] impl` outside a test tree is a
// pattern the gate rejects; a genuine test oracle belongs inside a `mod tests`. Inherent impls
// resolve by crate regardless of which module declares them, so plan.rs, blocks/tests.rs and tests.rs
// keep calling `descriptor.decode_block_value(...)` with no call-site change.
#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::{BlockLayout, Field};

    /// A block field's raw bits for element `index`: its pieces concatenated low bits first.
    fn read_field(field: &Field, block: &[u8], index: u32) -> Raw {
        let mut bits = 0u32;
        let mut width = 0;
        for piece in field.pieces {
            let value = read_bits(block, piece.layout.bit(index) as usize, piece.width);
            bits |= value << width;
            width += piece.width;
        }
        Raw {
            bits,
            width,
            encoding: field.encoding,
        }
    }

    impl FormatDescriptor {
        fn blocks(&self) -> Result<BlockLayout, ScalarError> {
            match self.storage {
                OperandStorage::Blocks(layout) => Ok(layout),
                OperandStorage::Planar(_) => Err(ScalarError::Layout(DecodeError::WrongStorage {
                    format: self.format,
                })),
            }
        }

        /// Decode element `index` of one block: the reference interpreter the compiled
        /// plan (`test_support::plan`) is tested against.
        pub(crate) fn decode_block_value(
            &self,
            block: &[u8],
            index: usize,
        ) -> Result<f32, ScalarError> {
            let layout = self.blocks()?;
            if block.len() != layout.bytes {
                return Err(ScalarError::BlockLength {
                    format: self.format,
                    expected: layout.bytes,
                    actual: block.len(),
                });
            }
            if index >= layout.values {
                return Err(ScalarError::ElementIndex {
                    format: self.format,
                    index,
                    values: layout.values,
                });
            }
            Formula { descriptor: self }.evaluate(index, |role| {
                Ok(layout
                    .field(role)
                    .map(|field| read_field(&field.field, block, index as u32)))
            })
        }
    }
}
