//! Slots, slot keys and their admitted types.

use super::{DType, TensorType, fmt};

/// An input declared at a type its slot role does not admit.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[error("{role:?}{} is {actual}, but its role needs {expected}", tag.as_deref().map(|tag| format!(".{tag}")).unwrap_or_default())]
pub struct SlotTypeError {
    /// The slot role.
    pub role: Slot,
    /// The occurrence tag, if the input is a named occurrence of the role.
    pub tag: Option<String>,
    /// The type the role admits, in words.
    pub expected: &'static str,
    /// The type the input was declared with.
    pub actual: TensorType,
}

/// Runtime inputs (per-token slots: `Token` and `Pos` are scalars). The
/// attention mask is not a slot: it is an in-graph computation over `Pos` and an iota.
/// `Activation` is an explicitly named standalone boundary, not a model-engine slot.
///
/// The roles a model tracer declares and an engine binds from the step's inputs are variants here. A role
/// only a pass or a runtime feature declares is its owner's [`OwnedSlot`], carried as [`Slot::Owned`]: the IR
/// registers none of them.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub enum Slot {
    /// The current step's token id, a scalar per token row.
    Token,
    /// A caller-supplied dense activation for a standalone graph boundary. Unlike [`Slot::Token`], it is not a
    /// token id and has no model-engine binding convention. Declare it with [`crate::builder::Builder::slot_named`]
    /// and bind it by value id or name through a caller-owned contract, such as the driver-adjacent resident E4M3
    /// linear handoff.
    Activation,
    /// The current step's position id, a scalar per token row; the attention mask is computed from it in-graph.
    Pos,
    /// Card 152 / spec 267: one atomically-bound temporal/height/width position tuple for sectioned multimodal RoPE.
    /// Shape `[3,N]` for the `N = rows * tokens` positions of a step (`[3,L]` for prefill, `[3,B]` for statically
    /// batched decode), axis-major in the order temporal, height, width. One packed kind keeps a binder from updating only a subset of the axes;
    /// model tracers split it with Slice/Reshape before `rope_sectioned`. Per-prompt/per-step data, never a `Const`.
    MropePosition,
    #[cfg(any(test, feature = "test-support"))]
    /// Paged-KV read map `[rows, cap]` (i32): row `r`'s logical key position `t` -> the flat physical slot in the
    /// block pool holding its K/V. Attention reads the pool through it in place ([`crate::KeyLayout::Paged`]);
    /// a consumer that is not that attention gathers the logical view by it ([`crate::ops::paged_view`]).
    /// Declare it with [`crate::builder::Builder::slot`] / [`crate::builder::Builder::slot_named`]
    /// using [`Slot::SlotMap`], whose range `[0, pool_slots)` is a checked bind fact: the kernel's
    /// unchecked pool read stands on it. Per-step-varying, so a Slot.
    SlotMap,
    /// A forward write map `[N]` (i32) of an in-place row write ([`crate::OpKind::ScatterUpdate`]): for each
    /// of the step's `N` new rows, the pool slot it is written to, or `-1` for a row that writes nothing. One
    /// thread owns one source row, so two rows naming one slot would race; the kind is bound only as a
    /// [`crate::ForwardSlotMap`], whose constructor refuses a repeated or out-of-pool slot. Declare it with
    /// [`crate::builder::Builder::slot_named_ranged`] over `[-1, pool_slots)`; several occurrences (a KV pool's
    /// and a recurrent pool's) are told apart by tag.
    WriteMap,
    /// A role its owner defines ([`OwnedSlot`]): a pass or runtime feature that declares the input and the
    /// binder that fills it, neither of which the tracers see.
    Owned(OwnedSlot),
}

impl fmt::Debug for Slot {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Slot::Token => f.write_str("Token"),
            Slot::Activation => f.write_str("Activation"),
            Slot::Pos => f.write_str("Pos"),
            Slot::MropePosition => f.write_str("MropePosition"),
            #[cfg(any(test, feature = "test-support"))]
            Slot::SlotMap => f.write_str("SlotMap"),
            Slot::WriteMap => f.write_str("WriteMap"),
            Slot::Owned(role) => fmt::Debug::fmt(role, f),
        }
    }
}

/// A slot role defined by the pass or runtime feature that declares its inputs, not by the IR: the owner
/// states it once as a `const`, names every input of it through [`Slot::Owned`], and is the only code that
/// builds or reads its keys. What the IR needs of a role is the three facts here: its wire label, whether its
/// buffer holds a weight's stored bytes, and the one type rule [`SlotKey::admits`] checks every declaration
/// against.
///
/// Two roles are the same role when their labels are; an owner's label is unique to it.
#[derive(Clone, Copy)]
pub struct OwnedSlot {
    label: &'static str,
    pub(super) holds_weight_bytes: bool,
    admits: fn(&TensorType, Option<&str>) -> Option<&'static str>,
}

impl OwnedSlot {
    /// A role labelled `label` (its key fragment: lowercase, unique to the owner). `admits` returns what the
    /// role needs, in words, when `aval` (declared under the occurrence tag, if any) is not a type it admits,
    /// and `None` when it is. `holds_weight_bytes` says whether its buffer holds a weight's stored bytes in the
    /// lane its readers' storage plan chose ([`Storage::holds_weight_bytes`](crate::Storage::holds_weight_bytes)).
    pub const fn new(
        label: &'static str,
        holds_weight_bytes: bool,
        admits: fn(&TensorType, Option<&str>) -> Option<&'static str>,
    ) -> Self {
        OwnedSlot {
            label,
            holds_weight_bytes,
            admits,
        }
    }

    /// A role whose inputs are I32 tensors and hold no weight bytes: a per-step index or table.
    pub const fn i32_tensor(label: &'static str) -> Self {
        fn admits(aval: &TensorType, _tag: Option<&str>) -> Option<&'static str> {
            (aval.dtype != DType::I32).then_some("an I32 tensor")
        }
        Self::new(label, false, admits)
    }

    /// The role's key fragment: the one spelling every [`Storage::Slot`](crate::Storage::Slot) input name is built from.
    pub const fn label(&self) -> &'static str {
        self.label
    }
}

impl PartialEq for OwnedSlot {
    fn eq(&self, other: &Self) -> bool {
        self.label == other.label
    }
}

impl Eq for OwnedSlot {}

impl std::hash::Hash for OwnedSlot {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.label.hash(state);
    }
}

impl fmt::Debug for OwnedSlot {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.label)
    }
}

impl Slot {
    /// This variant's key fragment: the one spelling every [`Storage::Slot`](crate::Storage::Slot) input name
    /// ([`SlotKey`]) is built from, hand-written per variant rather than taken from `Debug`
    /// (R466-013). A renamed variant changes this match, and only this match, never a bound
    /// buffer's key silently drifting with whatever a derive emits.
    pub(crate) const fn key_label(&self) -> &'static str {
        match self {
            Slot::Token => "token",
            Slot::Activation => "activation",
            Slot::Pos => "pos",
            Slot::MropePosition => "mropeposition",
            #[cfg(any(test, feature = "test-support"))]
            Slot::SlotMap => "slotmap",
            Slot::WriteMap => "writemap",
            Slot::Owned(role) => role.label,
        }
    }
}

/// The structured identity of one [`Storage::Slot`](crate::Storage::Slot) input: its typed [`Slot`] role, and - when
/// [`crate::builder::Builder::slot_named`] disambiguates a same-kind occurrence (spec 266's
/// per-layer expert pool table, spec 149's named activation) - the caller's opaque tag.
///
/// Built once, from typed data, at the point [`crate::builder::Builder`] declares the input
/// (R466-013): never re-derived from `Debug`-formatting the role, and never recovered later by
/// parsing the wire name ([`ValueMeta::name`](crate::ValueMeta::name)) back apart - that name is [`SlotKey`]'s
/// [`fmt::Display`] output for the binders that still read it, a one-way spelling, not a second
/// source of truth. Equality compares typed fields only (`Slot`'s own derived equality, and the tag
/// as an opaque string nothing here parses further).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct SlotKey {
    role: Slot,
    tag: Option<String>,
}

impl SlotKey {
    /// A key for `role`, with `tag` set for a [`crate::builder::Builder::slot_named`] occurrence.
    pub fn new(role: Slot, tag: Option<&str>) -> Self {
        SlotKey {
            role,
            tag: tag.map(str::to_string),
        }
    }

    /// The slot role this key identifies (Card 546a, Z9): the executor binder's primary key, read
    /// without parsing [`SlotKey`]'s [`fmt::Display`] wire spelling back apart.
    pub fn role(&self) -> Slot {
        self.role
    }

    /// The occurrence tag of a [`crate::builder::Builder::slot_named`] input, if it has one.
    pub fn tag(&self) -> Option<&str> {
        self.tag.as_deref()
    }

    /// Whether an input of this key may be declared at `aval`: the one rule the builder declares a slot by
    /// and [`Graph::validate`] checks it against. A role names the dtype its binder fills (and, for the
    /// position tuple, its leading axis), so a graph that declares another cannot be bound.
    pub fn admits(&self, aval: &TensorType) -> Result<(), SlotTypeError> {
        let expected: Option<&'static str> = match self.role {
            #[cfg(any(test, feature = "test-support"))]
            Slot::SlotMap => (aval.dtype != DType::I32).then_some("an I32 tensor"),
            Slot::Token | Slot::Pos | Slot::WriteMap => {
                (aval.dtype != DType::I32).then_some("an I32 tensor")
            }
            Slot::MropePosition => {
                (aval.dtype != DType::I32 || aval.shape.len() != 2 || aval.shape[0] != 3)
                    .then_some("an I32 tensor of shape [3, N]")
            }
            // A standalone boundary: it carries whatever an earlier stage exported (a float activation, an
            // I32 selector, the I8 carriers of a packed weight).
            Slot::Activation => None,
            Slot::Owned(role) => (role.admits)(aval, self.tag.as_deref()),
        };
        match expected {
            None => Ok(()),
            Some(expected) => Err(SlotTypeError {
                role: self.role,
                tag: self.tag.clone(),
                expected,
                actual: aval.clone(),
            }),
        }
    }
}

impl fmt::Display for SlotKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.role.key_label())?;
        if let Some(tag) = &self.tag {
            write!(f, ".{tag}")?;
        }
        Ok(())
    }
}
