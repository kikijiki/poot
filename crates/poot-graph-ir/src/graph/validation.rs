//! Boundary ids, exports and the validation packet.

use super::{
    DType, Graph, GraphValidationError, Slot, SlotKey, ValueId, ValueMeta, ValueTable, Witness,
};

/// Stable model-adapter key for one bounded validation witness.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ValidationId(pub u32);

/// Names one value a graph hands to something outside it (a later stage of a split program). The
/// name is stable across every pass that renumbers or merges values; the value it resolves to is
/// [`Graph::exports`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct BoundaryId(pub ValueId);

impl BoundaryId {
    /// The [`SlotKey`] a consuming stage binds this boundary under: [`Slot::Activation`] tagged with
    /// the boundary, so it never collides with the stage's own activation input.
    pub fn slot_key(self) -> SlotKey {
        SlotKey::new(
            Slot::Activation,
            Some(&format!("boundary.{}", self.0.index())),
        )
    }
}

/// One exported value: a liveness root the passes keep alive and remap, beside the primary output.
/// Several exports may resolve to one value (CSE merges them); each keeps its own id.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Export {
    /// The name the consuming side resolves the value by.
    pub id: BoundaryId,
    /// The exported value.
    pub value: ValueId,
}

/// The most bytes one validation packet may occupy: the budget the packet layout is checked against.
#[cfg_attr(
    not(any(test, feature = "test-support")),
    expect(
        unreachable_pub,
        reason = "re-exported at the crate root only under test-support"
    )
)]
pub const MAX_VALIDATION_PACKET_BYTES: usize = 4096;

/// Where one validation witness sits in the packet a program returns: its lanes are the f32 words
/// `first_lane..first_lane + lane_count`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ValidationPacketEntry {
    /// The witness's stable key.
    pub id: ValidationId,
    /// The witness's published name.
    pub name: String,
    /// Index of the witness's first lane in the packet.
    pub first_lane: usize,
    /// Number of f32 lanes the witness occupies.
    pub lane_count: usize,
}

/// The layout of one validation packet: every witness's lanes, in declaration order, laid end to end.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ValidationPacketLayout {
    /// One entry per witness, in lane order.
    pub entries: Vec<ValidationPacketEntry>,
    /// Total f32 lanes of the packet.
    pub lane_count: usize,
}

/// A validation witness lane that held anything but a signed zero when a program ran: a witness reads zero
/// when every check passed.
#[derive(Clone, Debug, thiserror::Error, PartialEq, Eq)]
#[error("validation {name} ({id:?}) lane {lane} failed with f32 bits 0x{observed_bits:08x}")]
pub struct ExecutionValidationFailure {
    /// The failing witness's stable key.
    pub id: ValidationId,
    /// The failing witness's published name.
    pub name: String,
    /// The lane of the witness that failed.
    pub lane: usize,
    /// The f32 bit pattern the lane held.
    pub observed_bits: u32,
}

/// Why a returned validation packet is not a clean pass.
#[derive(Clone, Debug, thiserror::Error, PartialEq, Eq)]
pub enum ValidationPacketError {
    /// The packet's lane count differs from the layout's.
    #[error("validation packet has {actual} lanes; expected {expected}")]
    Length {
        /// Lanes the layout declares.
        expected: usize,
        /// Lanes the packet held.
        actual: usize,
    },
    /// A witness lane failed.
    #[error(transparent)]
    Failure(#[from] ExecutionValidationFailure),
}

impl ValidationPacketLayout {
    /// Checked packet layout of a graph's validation declarations. A graph with no witnesses has the
    /// empty layout.
    pub fn for_graph(graph: &Graph) -> Self {
        Self::for_outputs(&graph.values, graph.witnesses())
            .expect("a Graph's witnesses were checked when it was built")
    }

    pub(super) fn for_outputs<'g>(
        values: &ValueTable<ValueMeta>,
        validations: impl Iterator<Item = Witness<'g>>,
    ) -> Result<Self, GraphValidationError> {
        let mut entries = Vec::new();
        let mut lane_count = 0usize;
        for validation in validations {
            let aval = values.get(validation.value).ok_or(
                GraphValidationError::ValidationValueOutOfRange {
                    value: validation.value,
                    value_count: values.len(),
                },
            )?;
            if aval.aval.dtype != DType::F32 {
                return Err(GraphValidationError::ValidationDtype {
                    id: validation.id,
                    value: validation.value,
                    actual: aval.aval.dtype,
                });
            }
            let lanes = aval
                .aval
                .shape
                .iter()
                .try_fold(1usize, |lanes, &extent| lanes.checked_mul(extent))
                .ok_or_else(|| GraphValidationError::ValidationShapeOverflow {
                    id: validation.id,
                    value: validation.value,
                    shape: aval.aval.shape.clone(),
                })?;
            if lanes == 0 {
                return Err(GraphValidationError::EmptyValidationValue {
                    id: validation.id,
                    value: validation.value,
                });
            }
            let first_lane = lane_count;
            lane_count = lane_count
                .checked_add(lanes)
                .ok_or(GraphValidationError::ValidationPacketLaneOverflow)?;
            entries.push(ValidationPacketEntry {
                id: validation.id,
                name: validation.name.to_owned(),
                first_lane,
                lane_count: lanes,
            });
        }
        let byte_len = lane_count
            .checked_mul(std::mem::size_of::<f32>())
            .ok_or(GraphValidationError::ValidationPacketByteOverflow)?;
        if byte_len > MAX_VALIDATION_PACKET_BYTES {
            return Err(GraphValidationError::ValidationPacketTooLarge {
                byte_len,
                max_bytes: MAX_VALIDATION_PACKET_BYTES,
            });
        }
        Ok(Self {
            entries,
            lane_count,
        })
    }

    /// Check the f32 bit patterns of a returned packet against this layout. Fails on a lane-count mismatch or on the first failing witness lane.
    pub fn validate_f32_bits(&self, bits: &[u32]) -> Result<(), ValidationPacketError> {
        if bits.len() != self.lane_count {
            return Err(ValidationPacketError::Length {
                expected: self.lane_count,
                actual: bits.len(),
            });
        }
        for entry in &self.entries {
            for lane in 0..entry.lane_count {
                let observed_bits = bits[entry.first_lane + lane];
                if observed_bits & 0x7fff_ffff != 0 {
                    return Err(ExecutionValidationFailure {
                        id: entry.id,
                        name: entry.name.clone(),
                        lane,
                        observed_bits,
                    }
                    .into());
                }
            }
        }
        Ok(())
    }
}
