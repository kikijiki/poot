//! What the graph records about a value, an equation and an output.

use super::{
    BoundaryId, Cow, IndexRange, LayerIndex, OpKind, Scalar, Slot, SlotKey, SlotTypeError,
    StateRole, Storage, TensorType, ValidationId, ValueBound, ValueId, WeightRef,
};

/// An operand: an SSA value reference or an inline literal (the jaxpr `Atom`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Atom {
    /// A value of the graph, by id.
    Value(ValueId),
    /// An inline scalar literal, broadcast as a rank-0 value.
    Lit(Scalar),
}

/// What identifies a value to the code that binds or finds it: one typed fact, so no name ever sits beside the
/// key or weight reference it would be derived from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Identity {
    /// Nothing: an intermediate, or a constant the compiler computes.
    Anonymous,
    /// A name the declarer chose: the lookup key of a constant that is no mapped weight, a carried state
    /// buffer's key, a label.
    Named(String),
    /// A mapped weight, or one source component or row chunk of it. Its spelling ([`WeightRef::name`]) is
    /// derived from the reference, never stored beside it.
    Weight(WeightRef),
    /// A slot input. Its wire spelling ([`SlotKey`]'s `Display`) is derived from the key.
    Slot(SlotKey),
}

/// Why [`ValueMeta::rename`] refused.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[error("a {kind} value has a typed identity; only a named or anonymous value is renamed")]
pub struct RenameError {
    /// What the value's identity is.
    pub kind: &'static str,
}

/// What a graph records about one SSA value: its abstract type, how it is stored, and the
/// construction-time facts (identity, state role, declared range) binders and passes read.
#[derive(Clone, Debug)]
pub struct ValueMeta {
    /// The value's shape and dtype, computed host-side at construction.
    pub aval: TensorType,
    /// How the value is stored.
    pub storage: Storage,
    /// Who the value is, set once at construction: the weight a [`Storage::Const`] input holds
    /// ([`crate::builder::Builder::weight`], [`ValueMeta::weight_const`]), the key of a [`Storage::Slot`] input
    /// ([`crate::builder::Builder::slot`], `slot_named`), or a name. Every spelling is
    /// derived from it ([`ValueMeta::name`]); a `Slot` value a caller assembled directly instead of through
    /// `Builder` (a malformed-graph test fixture) has only a name.
    pub(super) identity: Identity,
    /// A [`Storage::State`] input's declared [`StateRole`], set once at construction
    /// ([`ValueMeta::new_state`], [`crate::builder::Builder::state_input`]) and read by
    /// [`Graph::state_pairs`](crate::Graph::state_pairs)/[`Graph::state_role`](crate::Graph::state_role). `None` for every other storage;
    /// [`Graph::validate`] checks both directions (a `State` value with no role, and any other value
    /// with one).
    pub(crate) state_role: Option<StateRole>,
    /// The bound a [`Storage::Slot`] or [`Storage::Const`] input declares for its words: an I32 range, set at
    /// construction ([`crate::builder::Builder::slot_ranged`], [`crate::builder::Builder::constant_ranged`]), or the
    /// finiteness of a weight in a fragment dtype, declared by the pass that narrows its reader
    /// ([`GraphEdit::declare_bound`](crate::GraphEdit::declare_bound)). The binder checks it against the bound words, so [`crate::value_ranges`] and the
    /// readers may treat it as a fact. `None` for every other value.
    pub(crate) bound: Option<ValueBound>,
}

impl ValueMeta {
    /// This value declaring `range` for its I32 words.
    pub(crate) fn with_range(mut self, range: Option<IndexRange>) -> Self {
        self.bound = range.map(ValueBound::Index);
        self
    }

    /// This value as a carried state buffer of `role`.
    pub(crate) fn with_state_role(mut self, role: StateRole) -> Self {
        self.state_role = Some(role);
        self
    }

    /// A value with `identity`, no state role and no declared range.
    pub(crate) fn with_identity(aval: TensorType, storage: Storage, identity: Identity) -> Self {
        ValueMeta {
            aval,
            storage,
            identity,
            state_role: None,
            bound: None,
        }
    }

    /// A `ValueMeta` with no structured slot key and no state role: every storage but a
    /// `Builder`-constructed `Slot` or `State`. Test fixtures across the workspace that build a `Graph` by
    /// hand (bypassing `Builder`) call this instead of a struct literal.
    pub fn new(aval: TensorType, storage: Storage, name: Option<String>) -> Self {
        debug_assert!(
            storage != Storage::State,
            "ValueMeta::new: a Storage::State value must carry a StateRole - use ValueMeta::new_state"
        );
        Self::with_identity(
            aval,
            storage,
            name.map_or(Identity::Anonymous, Identity::Named),
        )
    }

    /// The input binder a consuming stage declares for the exported value `id`: a keyed
    /// [`Slot::Activation`] ([`BoundaryId::slot_key`]), named by that key's wire spelling like every
    /// other keyed slot.
    pub fn boundary_input(aval: TensorType, id: BoundaryId) -> Self {
        Self::with_identity(
            aval,
            Storage::Slot(Slot::Activation),
            Identity::Slot(id.slot_key()),
        )
    }

    /// [`Self::boundary_input`] carrying an [`IndexRange`] proven on the uncut graph.
    pub fn boundary_input_ranged(
        aval: TensorType,
        id: BoundaryId,
        range: Option<IndexRange>,
    ) -> Self {
        Self::boundary_input(aval, id).with_range(range)
    }

    /// A slot input keyed `key` and declared at `aval`: for a pass that turns a computed value into an input.
    ///
    /// # Errors
    ///
    /// [`SlotTypeError`] when `aval` is not a type the key's role admits.
    pub fn slot_input(aval: TensorType, key: SlotKey) -> Result<Self, SlotTypeError> {
        key.admits(&aval)?;
        Ok(Self::with_identity(
            aval,
            Storage::Slot(key.role()),
            Identity::Slot(key),
        ))
    }

    /// A `Storage::State` input's `ValueMeta`, carrying its declared `role`. The only constructor
    /// that can produce a `State` meta (R-644-1): [`Graph::validate`] rejects a `Storage::State`
    /// value built any other way (it would carry no role).
    #[cfg(any(test, feature = "test-support"))]
    pub fn new_state(aval: TensorType, name: Option<String>, role: StateRole) -> Self {
        Self::with_identity(
            aval,
            Storage::State,
            name.map_or(Identity::Anonymous, Identity::Named),
        )
        .with_state_role(role)
    }

    /// This constant as the part `weight` of a mapped weight: its name is the reference's spelling
    /// ([`WeightRef::name`]). The constructor of every carrier and chunk constant a pass stages.
    #[must_use]
    pub fn weight_const(aval: TensorType, weight: WeightRef) -> Self {
        Self::with_identity(aval, Storage::Const, Identity::Weight(weight))
    }

    /// A weight constant a pass rewrote into the computation of its value (the decode of its packed
    /// owner): no longer an input, so it keeps no name and no weight reference.
    pub fn decode_in_place(&mut self) {
        self.storage = Storage::Device;
        self.identity = Identity::Anonymous;
    }

    /// The value's name: the lookup key of a constant (a mapped weight spells [`WeightRef::name`]), a carried
    /// state buffer's key, the wire spelling of a slot, a label otherwise. Derived from the identity, so it can
    /// never disagree with the weight reference or slot key it spells.
    pub fn name(&self) -> Option<Cow<'_, str>> {
        match &self.identity {
            Identity::Anonymous => None,
            Identity::Named(name) => Some(Cow::Borrowed(name)),
            Identity::Weight(weight) => Some(Cow::Owned(weight.name())),
            Identity::Slot(key) => Some(Cow::Owned(key.to_string())),
        }
    }

    /// Name this value `name`: for a value whose identity is a name or none (a constant that is no mapped
    /// weight, a carried state buffer).
    ///
    /// # Errors
    ///
    /// [`RenameError`] for a mapped weight or a keyed slot, whose spelling follows from what it is.
    pub fn rename(&mut self, name: impl Into<String>) -> Result<(), RenameError> {
        match self.identity {
            Identity::Anonymous | Identity::Named(_) => {
                self.identity = Identity::Named(name.into());
                Ok(())
            }
            Identity::Weight(_) => Err(RenameError { kind: "weight" }),
            Identity::Slot(_) => Err(RenameError { kind: "slot" }),
        }
    }

    /// Forget this value's name, for a fixture that shows a consumer does not depend on one.
    ///
    /// # Errors
    ///
    /// [`RenameError`] for a mapped weight or a keyed slot, whose identity is not a name.
    #[cfg(any(test, feature = "test-support"))]
    pub fn clear_name(&mut self) -> Result<(), RenameError> {
        match self.identity {
            Identity::Anonymous | Identity::Named(_) => {
                self.identity = Identity::Anonymous;
                Ok(())
            }
            Identity::Weight(_) => Err(RenameError { kind: "weight" }),
            Identity::Slot(_) => Err(RenameError { kind: "slot" }),
        }
    }

    /// Replace this value's identity with the plain name `name`: for a fixture that must give an oracle a spelling
    /// a typed identity has none for (the oracle of a split packed carrier reads its role and stack off a name).
    #[cfg(any(test, feature = "test-support"))]
    pub fn spell_as(&mut self, name: impl Into<String>) {
        self.identity = Identity::Named(name.into());
    }

    /// Make this constant the mapped weight `weight`, so its spelling is the reference's.
    #[cfg(any(test, feature = "test-support"))]
    pub fn bind_weight(&mut self, weight: WeightRef) {
        self.identity = Identity::Weight(weight);
    }

    /// The mapped weight this constant holds, if it is one.
    pub fn weight(&self) -> Option<WeightRef> {
        match self.identity {
            Identity::Weight(weight) => Some(weight),
            _ => None,
        }
    }

    /// The bound this input declares for its words, if any. The binders check it at bind.
    pub fn bound(&self) -> Option<ValueBound> {
        self.bound
    }

    /// The range this input declares for its I32 words, if any. The binders check it at bind;
    /// [`crate::value_ranges`] reads it as proven.
    pub fn range(&self) -> Option<IndexRange> {
        match self.bound {
            Some(ValueBound::Index(range)) => Some(range),
            _ => None,
        }
    }

    /// The structured [`SlotKey`] of a [`Storage::Slot`] input built through [`crate::builder::Builder`]
    /// (Card 546a, Z9): the executor binder's primary key. `None` for every other storage and for a
    /// `Slot` value a caller assembled directly instead of through `Builder` (see the field doc).
    pub fn slot_key(&self) -> Option<&SlotKey> {
        match &self.identity {
            Identity::Slot(key) => Some(key),
            _ => None,
        }
    }
}

/// The structured identity of one graph input binder: which role it fills, as typed data
/// (R466-013, R479-005). `Const`/`State` carry their caller-given name (Keep-list section 1:
/// typed constant names are kept); `Slot` carries the [`ValueMeta::key`] [`Builder`] stored at
/// construction. Two inputs compare equal here iff they fill the identical role - never by
/// `ValueId` (allocator order, coincidentally reused across independently built graphs) and never
/// by `Debug`-formatting or parsing the role back out of a string.
///
/// [`Builder`]: crate::builder::Builder
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum InputKey {
    Const(String),
    State(String),
    Slot(SlotKey),
}

/// One SSA instruction: `out = op(inputs)`. Multi-output ops are reserved (single output for now).
#[derive(Clone, Debug)]
pub struct Eqn {
    /// The operation this equation applies.
    pub op: OpKind,
    /// The operands, in the operation's operand order.
    pub inputs: Vec<Atom>,
    /// The value this equation defines.
    pub out: ValueId,
    /// The decoder layer that emitted this equation, set by [`crate::Builder::layer_scope`] for
    /// every equation emitted inside the scope. `None` outside a scope, and `None` for an equation
    /// a transform synthesized with a fresh `out` (the source equation's own `out` keeps its tag).
    pub layer: Option<LayerIndex>,
}

/// What one entry of a graph's output list publishes.
///
/// A graph has one output list, private to [`Graph`](crate::Graph), and every observable or carried value is an
/// entry of it: the primary result, the validation witnesses, the values handed to other stages, and
/// the next value of each carried-state buffer. There is no second encoding to keep in step.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum OutputKind {
    /// The primary output (the next-token logits). Exactly one per graph.
    Result,
    /// A bounded F32 validation witness, checked before the result or state is published. The value
    /// remains an ordinary F32 graph value.
    Witness {
        /// The witness's stable key.
        id: ValidationId,
        /// The witness's published name.
        name: String,
    },
    /// A value handed to another stage of a split program, named by `BoundaryId`.
    Export(BoundaryId),
    /// The value a [`Storage::State`] input is overwritten with at the end of the step (the jax
    /// `donate_argnums` / XLA `input_output_aliases` contract).
    StateNext {
        /// The `State` input this value overwrites.
        input: ValueId,
    },
}

/// One entry of a graph's output list: what it publishes, and the value it publishes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct GraphOutput {
    /// What the entry publishes.
    pub(crate) kind: OutputKind,
    /// The published value.
    pub(crate) value: ValueId,
}

/// One validation witness, borrowed from the output list it is declared in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Witness<'g> {
    /// The witness's stable key.
    pub id: ValidationId,
    /// The witness's published name.
    pub name: &'g str,
    /// The F32 value the witness checks.
    pub value: ValueId,
}
