//! Where a value lives, and the constants the compiler computes.

use super::{DType, HostTensor, Slot, TableConst};
use crate::error::ShapeError;

/// How a value is stored. `Const` = a weight/table bound at graph close; `Computed` = a constant whose
/// contents the compiler computes from its own definition, so no checkpoint or binder supplies it;
/// `Slot` = a per-token-varying input routed through a stable device buffer; `Device` = an intermediate;
/// `State` = a persistent buffer carried across decode steps (the KV cache), fed in and overwritten by
/// its paired `state_out` (see [`Graph::state`](crate::Graph::state)).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub enum Storage {
    /// An intermediate living in a device buffer the planner assigns.
    Device,
    /// A weight or table bound at graph close, uploaded once.
    Const,
    /// A constant the compiler materializes from its own definition; nothing binds it.
    Computed(ComputedConst),
    /// A per-step input routed through a stable device buffer.
    Slot(Slot),
    /// A persistent buffer carried across steps and overwritten by its paired `state_out`.
    State,
}

impl Storage {
    /// Whether the buffer holds a weight's stored bytes in the lane its readers' storage plan chose: a
    /// `Const` uploaded once, or a slot of a role that says so ([`OwnedSlot::new`](crate::OwnedSlot::new)): a resident expert pool a
    /// host refills row by row from the same stored bytes, or the rows a host gathers from an embedding table
    /// too large for one device buffer and encodes in the storage the plan chose. Lane decisions made for a
    /// weight (a packed BF16 table, a packed contraction source) apply to all of them.
    pub fn holds_weight_bytes(self) -> bool {
        match self {
            Storage::Const => true,
            Storage::Slot(Slot::Owned(role)) => role.holds_weight_bytes,
            _ => false,
        }
    }
}

/// A constant the compiler computes, not a checkpoint binder. The `fold_iota` transform turns a nullary
/// [`crate::OpKind::Iota`] into one of these, so the planner never lowers an iota kernel and no name is
/// bound: a binder materializes the value from this payload exactly like a slot from its [`Slot`].
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub enum ComputedConst {
    /// The range `[0, 1, .., len)`, shape `[len]`, in `dtype` (F32 or I32; an I32 range is exact for every
    /// `len` a graph shape can hold, an F32 one only below 2^24).
    Iota {
        /// The number of elements.
        len: usize,
        /// The element dtype, F32 or I32.
        dtype: DType,
    },
    /// A table the block that binds it defines ([`crate::ConstTable`]), F32.
    Table(TableConst),
}

impl ComputedConst {
    /// The dtype the graph declares for the value this constant materializes into.
    pub fn dtype(self) -> DType {
        match self {
            ComputedConst::Iota { dtype, .. } => dtype,
            ComputedConst::Table(_) => DType::F32,
        }
    }

    /// Whether `[0, 1, .., len)` is exact in `dtype`: the one rule an iota's typing and its materialization
    /// share. An I32 range holds every length that fits an `i32`; an F32 one only lengths up to 2^24.
    ///
    /// # Errors
    ///
    /// [`ShapeError::IotaRange`] for any other length, or a dtype that is neither F32 nor I32.
    pub(crate) fn check_iota(len: usize, dtype: DType) -> Result<(), ShapeError> {
        let exact = match dtype {
            DType::F32 => len <= 1 << f32::MANTISSA_DIGITS,
            DType::I32 => i32::try_from(len).is_ok(),
            _ => false,
        };
        if exact {
            Ok(())
        } else {
            Err(ShapeError::IotaRange { len, dtype })
        }
    }

    /// The exact constant as a host tensor of [`Self::dtype`] and [`Self::shape`]: the one materialization
    /// every binder and oracle shares.
    ///
    /// # Errors
    ///
    /// [`ShapeError::IotaRange`] for an `Iota` that has no exact range in its dtype. A caller can build such
    /// a payload by hand; a traced graph cannot hold one, because typing applies the same rule.
    pub fn tensor(self) -> Result<HostTensor, ShapeError> {
        Ok(match self {
            ComputedConst::Iota { len, dtype } => {
                Self::check_iota(len, dtype)?;
                match dtype {
                    DType::I32 => HostTensor::i32(vec![len], (0..).take(len).collect()),
                    _ => HostTensor::f32(self.shape(), self.values_f32()),
                }
            }
            ComputedConst::Table(_) => HostTensor::f32(self.shape(), self.values_f32()),
        })
    }

    /// The elements of an F32 constant, in row-major order.
    ///
    /// `len` is bounded by the graph shape it materializes into (the `as f32` cast of an iota never
    /// loses an integer below 2^24, the F32 iota's checked bound).
    fn values_f32(self) -> Vec<f32> {
        match self {
            ComputedConst::Iota { len, .. } => (0..len).map(|i| i as f32).collect(),
            ComputedConst::Table(table) => table.values(),
        }
    }

    /// The rank of [`Self::shape`].
    pub(crate) fn rank(self) -> usize {
        match self {
            ComputedConst::Iota { .. } => 1,
            ComputedConst::Table(table) => table.shape().len(),
        }
    }

    /// The shape of the value this constant materializes into.
    pub fn shape(self) -> Vec<usize> {
        match self {
            ComputedConst::Iota { len, .. } => vec![len],
            ComputedConst::Table(table) => table.shape(),
        }
    }
}
