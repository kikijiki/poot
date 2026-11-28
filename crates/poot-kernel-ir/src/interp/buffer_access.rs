//! Building a [`Buffer`] from values and reading it back: test support. A runtime hands the interpreter nothing; the
//! rows that check a kernel's meaning do.

use poot_tensor::float::{round_to_bf16, round_to_f16};

use super::{Buffer, Scalar};
use crate::Ty;

/// A buffer read back as another element type than it holds.
#[derive(Clone, Debug, PartialEq, thiserror::Error)]
pub enum ElementTypeError {
    /// Read back as `f32`.
    #[error("expected an f32 buffer, found {0:?} elements")]
    NotF32(Ty),
    /// Read back as two-byte floats.
    #[error("expected an f16 or bf16 buffer, found {0:?} elements")]
    NotHalf(Ty),
    /// Read back as `u32`.
    #[error("expected a u32 buffer, found {0:?} elements")]
    NotU32(Ty),
    /// Read back as `i32`.
    #[error("expected an i32 buffer, found {0:?} elements")]
    NotI32(Ty),
}

impl Buffer {
    pub(super) fn new(elem: Ty, data: Vec<Scalar>) -> Self {
        let reads = vec![std::cell::Cell::new(0); data.len()];
        Buffer { elem, data, reads }
    }

    /// A buffer of `f32` elements holding `values`.
    pub fn from_f32s(values: &[f32]) -> Self {
        Buffer::new(Ty::F32, values.iter().map(|&v| Scalar::F32(v)).collect())
    }

    /// A buffer of `u32` elements holding `values`.
    pub fn from_u32s(values: &[u32]) -> Self {
        Buffer::new(Ty::U32, values.iter().map(|&v| Scalar::U32(v)).collect())
    }

    /// A buffer of `i32` elements holding `values`.
    pub fn from_i32s(values: &[i32]) -> Self {
        Buffer::new(Ty::I32, values.iter().map(|&v| Scalar::I32(v)).collect())
    }

    /// A buffer of two-byte float elements, `elem` being `Ty::F16` or `Ty::BF16`, holding `values` rounded to
    /// that format (a value read from such storage is already representable, so it is kept exactly).
    ///
    /// # Panics
    ///
    /// When `elem` is not a two-byte float.
    pub fn from_halves(elem: Ty, values: &[f32]) -> Self {
        let scalar = match elem {
            Ty::F16 => |v: f32| Scalar::F16(round_to_f16(v)),
            Ty::BF16 => |v: f32| Scalar::BF16(round_to_bf16(v)),
            other => panic!("{other:?} is not a two-byte float"),
        };
        Buffer::new(elem, values.iter().map(|&v| scalar(v)).collect())
    }
    /// How many times the runs since the buffer was built read each element, in element order. A vector load
    /// counts once per element it covers; an atomic or a store does not count.
    pub fn read_counts(&self) -> Vec<u32> {
        self.reads.iter().map(std::cell::Cell::get).collect()
    }

    /// The values of an f16 or bf16 buffer, or [`ElementTypeError::NotHalf`] for any other element type.
    pub fn to_halves(&self) -> Result<Vec<f32>, ElementTypeError> {
        self.data
            .iter()
            .map(|v| match v {
                Scalar::F16(v) | Scalar::BF16(v) => Ok(*v),
                _ => Err(ElementTypeError::NotHalf(self.elem.clone())),
            })
            .collect()
    }

    /// The elements of a `u32` buffer, or [`ElementTypeError::NotU32`] for any other element type.
    pub fn to_u32s(&self) -> Result<Vec<u32>, ElementTypeError> {
        self.data
            .iter()
            .map(|v| match v {
                Scalar::U32(v) => Ok(*v),
                _ => Err(ElementTypeError::NotU32(self.elem.clone())),
            })
            .collect()
    }

    /// The elements of an `i32` buffer, or [`ElementTypeError::NotI32`] for any other element type.
    pub fn to_i32s(&self) -> Result<Vec<i32>, ElementTypeError> {
        self.data
            .iter()
            .map(|v| match v {
                Scalar::I32(v) => Ok(*v),
                _ => Err(ElementTypeError::NotI32(self.elem.clone())),
            })
            .collect()
    }

    /// The elements of an `f32` buffer, or [`ElementTypeError::NotF32`] for any other element type.
    pub fn to_f32s(&self) -> Result<Vec<f32>, ElementTypeError> {
        self.data
            .iter()
            .map(|v| match v {
                Scalar::F32(v) => Ok(*v),
                _ => Err(ElementTypeError::NotF32(self.elem.clone())),
            })
            .collect()
    }
}
