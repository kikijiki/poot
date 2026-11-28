//! No-copy bindings of packed payloads, and the packed expert stack: test support. Fixtures and the CPU oracle bind a
//! payload's sources by reference; production copies stored bytes through the weight binder.

use std::sync::Arc;

use crate::decode::scalar::ScalarError;
use crate::{PackedPayload, PackedWeight, PackedWeightError, SourceRole};

/// A no-copy runtime binding for one component of an immutable packed payload.
///
/// Cloning this value clones only the outer [`Arc<PackedPayload>`]. The source byte owners stay
/// private to the payload and are exposed only as borrowed slices.
#[derive(Clone, Debug)]
pub struct PackedComponentRef {
    owner: Arc<PackedPayload>,
    role: SourceRole,
}

impl PackedComponentRef {
    /// Bind `role` of `owner`. The role is not checked here: [`Self::bytes`] panics if it is not one of the payload's sources.
    pub fn new(owner: Arc<PackedPayload>, role: SourceRole) -> Self {
        Self { owner, role }
    }

    /// The source of the payload this binding names.
    pub const fn role(&self) -> SourceRole {
        self.role
    }

    /// The payload this binding keeps alive.
    pub fn owner(&self) -> &Arc<PackedPayload> {
        &self.owner
    }

    /// The descriptor of the whole payload, not only of this component.
    pub fn weight(&self) -> PackedWeight {
        self.owner.weight()
    }

    /// This component's source bytes, borrowed from the payload.
    pub fn bytes(&self) -> &[u8] {
        self.owner.bytes(self.role)
    }

    /// Whether both bindings share one payload allocation (pointer identity, not byte equality).
    pub fn same_owner(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.owner, &other.owner)
    }
}

/// The experts of one routed projection as one table: `experts` packed weights of one format and shape,
/// held as their own payloads and read together as a stacked `[experts, out, K]` weight. A stacked
/// table is never one payload: each expert keeps its own source bytes (ADR-0109), and the device
/// upload lays them back to back at [`PackedWeight::slab_bytes`] strides.
///
/// Key convention: the GGUF loader stores a rank-3 expert tensor `key` as one entry per expert named
/// `{key}.{expert}`, and a stack's `poot_weights::WeightView::ExpertStack` lists those keys in expert order. Test
/// fixtures that name a stack `S` hold its experts as `S.0`, `S.1`, .. (`poot-graph-ir`'s
/// `test_support::const_weights::ConstWeights` and `weight_map_oracle::expert_owners` read that spelling).
#[derive(Clone, Debug)]
pub struct PackedStack {
    weight: PackedWeight,
    owners: Vec<Arc<PackedPayload>>,
}

impl PackedStack {
    /// Stack `owners` in order: refused when empty or when the experts differ in format or shape.
    pub fn try_new(owners: Vec<Arc<PackedPayload>>) -> Result<Self, PackedWeightError> {
        let first = owners.first().ok_or(PackedWeightError::StackEmpty)?.weight;
        if let Some(other) = owners
            .iter()
            .map(|owner| owner.weight)
            .find(|&w| w != first)
        {
            return Err(PackedWeightError::StackParts { first, other });
        }
        Ok(Self {
            weight: first,
            owners,
        })
    }

    /// The one descriptor every expert shares.
    pub const fn weight(&self) -> PackedWeight {
        self.weight
    }

    /// Number of experts in the table: the leading extent of the stacked `[experts, out, K]` weight.
    pub fn experts(&self) -> usize {
        self.owners.len()
    }

    /// Expert `expert`'s own payload. Panics when `expert >= experts()`.
    pub fn owner(&self, expert: usize) -> &Arc<PackedPayload> {
        &self.owners[expert]
    }

    /// Decode logical row `row` of expert `expert` into `out` ([`PackedPayload::decode_row`]).
    pub fn decode_row(
        &self,
        expert: usize,
        row: usize,
        out: &mut [f32],
    ) -> Result<(), ScalarError> {
        self.owners[expert].decode_row(row, out)
    }
}

impl PartialEq for PackedStack {
    fn eq(&self, other: &Self) -> bool {
        self.owners.len() == other.owners.len()
            && self
                .owners
                .iter()
                .zip(&other.owners)
                .all(|(a, b)| Arc::ptr_eq(a, b) || a == b)
    }
}

impl Eq for PackedStack {}

/// A no-copy runtime binding for one source role of a [`PackedStack`] (the stacked counterpart of
/// [`PackedComponentRef`]): cloning clones only the outer [`Arc`].
#[derive(Clone, Debug)]
pub struct PackedStackComponentRef {
    stack: Arc<PackedStack>,
    role: SourceRole,
}

impl PackedStackComponentRef {
    /// Bind `role` of `stack`. The role is not checked here.
    pub fn new(stack: Arc<PackedStack>, role: SourceRole) -> Self {
        Self { stack, role }
    }

    /// The source role of every expert that this binding names.
    pub const fn role(&self) -> SourceRole {
        self.role
    }

    /// The stack this binding keeps alive.
    pub fn stack(&self) -> &Arc<PackedStack> {
        &self.stack
    }

    /// The one descriptor every expert of the stack shares.
    pub fn weight(&self) -> PackedWeight {
        self.stack.weight()
    }

    /// Whether both bindings share one stack allocation (pointer identity, not content equality).
    pub fn same_owner(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.stack, &other.stack)
    }
}

impl PartialEq for PackedStackComponentRef {
    fn eq(&self, other: &Self) -> bool {
        self.role == other.role && self.same_owner(other)
    }
}

impl Eq for PackedStackComponentRef {}

/// The device transport of one packed source's bytes (dquant.md D9): its native bytes, unchanged,
/// as zero-filled little-endian `u32` words plus one zero guard word, so a generated kernel's
/// two-word bit read (`poot_kernelgen`'s `emit_read_bits`) never reads past the buffer. The one
/// definition every executor's const bind uploads (card 642); no backend re-lays out or re-encodes
/// the bytes (ADR-0101 decision 5). It takes the bytes, not a [`PackedComponentRef`]: a mapped
/// weight's source is the stored runs its view reads (whole block rows of a fused entry, or several
/// entries back to back, Card 564), which need not be one payload's whole source. A second copy of
/// this function anywhere else is the bug Card 546a review found and fixed.
pub fn packed_source_words(bytes: &[u8]) -> Vec<u32> {
    let mut words = Vec::with_capacity(bytes.len().div_ceil(4) + 1);
    words.extend(bytes.chunks(4).map(|chunk| {
        let mut word = [0u8; 4];
        word[..chunk.len()].copy_from_slice(chunk);
        u32::from_le_bytes(word)
    }));
    words.push(0);
    words
}

impl PartialEq for PackedComponentRef {
    fn eq(&self, other: &Self) -> bool {
        self.role == other.role && self.same_owner(other)
    }
}

impl Eq for PackedComponentRef {}
