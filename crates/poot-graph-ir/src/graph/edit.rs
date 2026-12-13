//! Drafting and committing graph edits, and the interface a rewrite conserves.

use super::{
    BoundaryId, ComputedConst, DType, Eqn, Export, Graph, GraphOutput, GraphValidationError,
    Identity, OutputKind, Slot, SlotKey, SlotTypeError, Storage, TensorType, ValidationId,
    ValueBound, ValueId, ValueMeta, ValueTable,
};

/// Why an edit was refused. The graph the edit was opened from is untouched; no refused draft
/// becomes a [`Graph`].
#[derive(Clone, Debug, thiserror::Error, PartialEq, Eq)]
pub enum EditError {
    /// The draft is not a well-formed graph: a dangling operand, an operand or output type that
    /// disagrees with its operation's inference, a malformed binding or state table, ...
    #[error("the edit leaves an invalid graph: {0}")]
    Invalid(#[from] GraphValidationError),
    /// The edit changed the type of the primary result: a rewrite preserves what the graph computes.
    #[error("the edit changes the result type from {before} to {after}")]
    ResultRetyped {
        /// The result type of the graph the edit was opened from.
        before: TensorType,
        /// The result type of the draft.
        after: TensorType,
    },
    /// The edit lost a validation witness: a graph that publishes fewer checks than the one it
    /// replaces would run unverified.
    #[error("the edit drops validation witness {id:?} ({name:?})")]
    WitnessDropped {
        /// The dropped witness's key.
        id: ValidationId,
        /// The dropped witness's name.
        name: String,
    },
    /// The edit declares a witness the graph it was opened from does not carry.
    #[error("the edit adds validation witness {id:?} ({name:?})")]
    WitnessAdded {
        /// The added witness's key.
        id: ValidationId,
        /// The added witness's name.
        name: String,
    },
    /// The edit names a witness as added that is not a new witness of the draft: absent from it, or
    /// already carried by the graph it was opened from.
    #[error("witness {id:?} is named as added but is not a new witness of the edit")]
    WitnessNotAdded {
        /// The witness the edit named as added.
        id: ValidationId,
    },
    /// The edit lost an export: a later stage would wait for a value no stage produces.
    #[error("the edit drops export {id:?}")]
    ExportDropped {
        /// The dropped export's boundary id.
        id: BoundaryId,
    },
    /// The edit lost a carried-state pair: the buffer would stop being carried across steps.
    #[error("the edit drops the carried-state pair of input {input}")]
    StateDropped {
        /// The `State` input that lost its pair.
        input: ValueId,
    },
    /// [`GraphEdit::rebind_const_as_slot`] was asked to rebind a value that is not a named `Const` input.
    #[error("value {value} cannot be rebound as a slot: {reason}")]
    NotRebindable {
        /// The value that was asked to become a slot.
        value: ValueId,
        /// What it lacks.
        reason: &'static str,
    },
    /// [`GraphEdit::declare_bound`] was asked to bound a value that is not a `Const`, or one that declares a different
    /// bound already (`declared`): a const is an index table or a weight, never both.
    #[error("value {value} cannot declare another bound (declared: {declared:?})")]
    BoundConflict {
        /// The value that was asked to declare a bound.
        value: ValueId,
        /// The bound it declares already; `None` when it is no `Const`.
        declared: Option<ValueBound>,
    },
    /// [`GraphEdit::declare_slot`] was asked for a second input of one kind and tag, which a per-name binder
    /// could not tell apart.
    #[error("duplicate tag {tag:?} for slot {slot:?}")]
    DuplicateSlotTag {
        /// The slot kind.
        slot: Slot,
        /// The repeated tag.
        tag: String,
    },
    /// [`GraphEdit::declare_slot`] was asked for an input at a type its role does not admit.
    #[error(transparent)]
    SlotType(#[from] SlotTypeError),
    /// A piece of a split claims a witness the split graph does not carry.
    #[error("witness {id:?} is not a witness of the split graph")]
    WitnessNotClaimable {
        /// The witness the piece claimed.
        id: ValidationId,
    },
}

/// The interface of the graph an edit was opened from: what a rewrite must preserve.
#[derive(Clone, Debug)]
pub(super) struct Interface {
    pub(super) result: TensorType,
    pub(super) witnesses: Vec<(ValidationId, String)>,
    pub(super) exports: Vec<BoundaryId>,
    pub(super) state_inputs: Vec<ValueId>,
}

/// A draft of a graph under edit: the one way to change a [`Graph`].
///
/// A draft reads like the graph it holds (it derefs to [`Graph`]) and is changed through the typed
/// operations below. It is never executed or planned: [`GraphEdit::commit`] checks the whole draft
/// and either returns the new [`Graph`] or a typed [`EditError`] naming what is wrong.
///
/// A draft opened from a graph ([`Graph::edit`]) is a rewrite: it must preserve that graph's
/// interface. The result keeps its type, every witness and export stays declared, and every carried
/// state pair stays carried; losing a witness is [`EditError::WitnessDropped`]. A new draft
/// ([`GraphEdit::new`], and the one a [`Builder`](crate::Builder) fills) has no such baseline. A
/// graph split into pieces accounts its witnesses through a [`WitnessLedger`] instead.
///
/// ```compile_fail,E0616
/// use poot_graph_ir::{Builder, TensorType};
///
/// let b = Builder::new();
/// let out = b.constant("out", TensorType::f32([1])).unwrap();
/// let graph = b.finish(out).unwrap();
/// let edit = graph.edit();
/// let _ = edit.draft;
/// ```
///
/// ```compile_fail,E0624
/// use poot_graph_ir::GraphEdit;
///
/// let mut edit = GraphEdit::new();
/// let _ = edit.values_mut();
/// ```
///
/// ```compile_fail,E0624
/// use poot_graph_ir::GraphEdit;
///
/// let mut edit = GraphEdit::new();
/// let _ = edit.eqns_mut();
/// ```
#[derive(Clone, Debug)]
pub struct GraphEdit {
    pub(super) draft: Graph,
    pub(super) interface: Option<Interface>,
}

impl std::ops::Deref for GraphEdit {
    type Target = Graph;

    fn deref(&self) -> &Graph {
        &self.draft
    }
}

impl Default for GraphEdit {
    fn default() -> Self {
        Self::new()
    }
}

impl GraphEdit {
    /// An empty draft with no baseline: no values, no equations and no result yet.
    pub fn new() -> Self {
        GraphEdit {
            draft: Graph {
                values: ValueTable::new(),
                inputs: Vec::new(),
                consts: Vec::new(),
                slots: Vec::new(),
                eqns: Vec::new(),
                outputs: Vec::new(),
            },
            interface: None,
        }
    }

    /// The draft's value table, to push new values or retype existing ones.
    pub(crate) fn values_mut(&mut self) -> &mut ValueTable<ValueMeta> {
        &mut self.draft.values
    }

    /// The draft's equation list, in SSA order.
    pub(crate) fn eqns_mut(&mut self) -> &mut Vec<Eqn> {
        &mut self.draft.eqns
    }

    /// The draft's input binder list, in declaration order.
    pub(crate) fn inputs_mut(&mut self) -> &mut Vec<ValueId> {
        &mut self.draft.inputs
    }

    /// The draft's constant binder list, the subset of the inputs that are weights or tables.
    pub(crate) fn consts_mut(&mut self) -> &mut Vec<ValueId> {
        &mut self.draft.consts
    }

    /// The draft's slot binder list, each input with its [`Slot`] kind.
    pub(crate) fn slots_mut(&mut self) -> &mut Vec<(ValueId, Slot)> {
        &mut self.draft.slots
    }

    /// Reserve room for `additional` output declarations (result, witnesses, exports, state pairs).
    pub(crate) fn try_reserve_outputs(
        &mut self,
        additional: usize,
    ) -> Result<(), std::collections::TryReserveError> {
        self.draft.outputs.try_reserve(additional)
    }

    /// Declare a new local or intermediate value in the draft and return its id.
    pub fn push_value(&mut self, meta: ValueMeta) -> ValueId {
        self.draft.values.push(meta)
    }

    /// Declare a new constant (or carried-state) input value, registering it in `values`, `inputs` and `consts`.
    pub fn push_const_input(&mut self, meta: ValueMeta) -> ValueId {
        let id = self.draft.values.push(meta);
        self.draft.inputs.push(id);
        self.draft.consts.push(id);
        id
    }

    /// Register `ids` (already present in the value table) as constant inputs in `inputs` and `consts`.
    pub fn register_const_inputs(&mut self, ids: &[ValueId]) {
        self.draft.inputs.extend_from_slice(ids);
        self.draft.consts.extend_from_slice(ids);
    }

    /// Promote `value` to a [`ComputedConst`] input, registering it in `inputs` and `consts`.
    pub fn make_computed_const(&mut self, value: ValueId, constant: ComputedConst) {
        self.draft.values[value].storage = Storage::Computed(constant);
        self.draft.inputs.push(value);
        self.draft.consts.push(value);
    }

    /// Replace a computed value `value` with a slot input of `(aval, key)`, registering it in `inputs` and `slots`.
    ///
    /// # Errors
    ///
    /// [`EditError::SlotType`] when `aval` is not a type `key` admits.
    pub fn replace_value_with_slot(
        &mut self,
        value: ValueId,
        aval: TensorType,
        key: SlotKey,
    ) -> Result<(), EditError> {
        let slot = key.role();
        self.draft.values[value] = ValueMeta::slot_input(aval, key)?;
        self.draft.inputs.push(value);
        self.draft.slots.push((value, slot));
        Ok(())
    }

    /// Retain only the input binders for which `keep` holds across `inputs`, `consts` and `slots`.
    pub fn retain_inputs(&mut self, mut keep: impl FnMut(ValueId) -> bool) {
        let kept: std::collections::HashSet<ValueId> = self
            .draft
            .inputs
            .iter()
            .copied()
            .filter(|&id| keep(id))
            .collect();
        self.draft.inputs.retain(|id| kept.contains(id));
        self.draft.consts.retain(|id| kept.contains(id));
        self.draft.slots.retain(|(id, _)| kept.contains(id));
    }

    /// Retype `value` to `aval`.
    pub fn retype_value(&mut self, value: ValueId, aval: TensorType) {
        self.draft.values[value].aval = aval;
    }

    /// Set the element dtype of `value` to `dtype`, preserving its shape.
    pub fn set_value_dtype(&mut self, value: ValueId, dtype: DType) {
        self.draft.values[value].aval.dtype = dtype;
    }

    /// Mark `value` for in-place packed decode (`ValueMeta::decode_in_place`).
    pub fn decode_value_in_place(&mut self, value: ValueId) {
        self.draft.values[value].decode_in_place();
    }

    /// Roll back tentative values appended past `len`.
    pub fn truncate_values(&mut self, len: usize) {
        self.draft.values.truncate(len);
    }

    /// Replace the draft's equation sequence in SSA order.
    pub fn set_eqns(&mut self, eqns: Vec<Eqn>) {
        self.draft.eqns = eqns;
    }

    /// Take the draft's current equation sequence, leaving it empty while a pass rebuilds it.
    pub fn take_eqns(&mut self) -> Vec<Eqn> {
        std::mem::take(&mut self.draft.eqns)
    }

    /// Append `eqn` to the draft's equation sequence.
    pub fn push_eqn(&mut self, eqn: Eqn) {
        self.draft.eqns.push(eqn);
    }

    /// Insert `eqn` at `index` in the draft's equation sequence.
    pub fn insert_eqn(&mut self, index: usize, eqn: Eqn) {
        self.draft.eqns.insert(index, eqn);
    }

    /// Borrow the equation at `index` mutably.
    pub fn eqn_mut(&mut self, index: usize) -> &mut Eqn {
        &mut self.draft.eqns[index]
    }

    /// Mutate every equation of the draft in SSA order.
    pub fn for_each_eqn_mut(&mut self, mut f: impl FnMut(&mut Eqn)) {
        for eqn in &mut self.draft.eqns {
            f(eqn);
        }
    }

    /// Replace both the value table and the equation sequence of the draft.
    pub fn replace_values_and_eqns(&mut self, values: ValueTable<ValueMeta>, eqns: Vec<Eqn>) {
        self.draft.values = values;
        self.draft.eqns = eqns;
    }

    /// Populate all value, binder and equation tables of a freshly split or unrolled stage piece.
    pub fn set_piece_tables(
        &mut self,
        values: ValueTable<ValueMeta>,
        inputs: Vec<ValueId>,
        consts: Vec<ValueId>,
        slots: Vec<(ValueId, Slot)>,
        eqns: Vec<Eqn>,
    ) {
        self.draft.values = values;
        self.draft.inputs = inputs;
        self.draft.consts = consts;
        self.draft.slots = slots;
        self.draft.eqns = eqns;
    }

    /// Declare the primary result, replacing the previous one.
    pub fn set_result(&mut self, value: ValueId) {
        match self
            .draft
            .outputs
            .iter_mut()
            .find(|output| output.kind == OutputKind::Result)
        {
            Some(output) => output.value = value,
            None => self.draft.outputs.insert(
                0,
                GraphOutput {
                    kind: OutputKind::Result,
                    value,
                },
            ),
        }
    }

    /// Declare a validation witness after the ones already declared.
    pub fn push_witness(&mut self, id: ValidationId, name: impl Into<String>, value: ValueId) {
        let at = self
            .draft
            .outputs
            .iter()
            .rposition(|output| {
                matches!(output.kind, OutputKind::Result | OutputKind::Witness { .. })
            })
            .map_or(0, |last| last + 1);
        self.draft.outputs.insert(
            at,
            GraphOutput {
                kind: OutputKind::Witness {
                    id,
                    name: name.into(),
                },
                value,
            },
        );
    }

    /// Declare an export after the ones already declared.
    pub fn push_export(&mut self, export: Export) {
        let at = self
            .draft
            .outputs
            .iter()
            .rposition(|output| !matches!(output.kind, OutputKind::StateNext { .. }))
            .map_or(0, |last| last + 1);
        self.draft.outputs.insert(
            at,
            GraphOutput {
                kind: OutputKind::Export(export.id),
                value: export.value,
            },
        );
    }

    /// Declare a carried-state pair after the ones already declared.
    pub fn push_state(&mut self, input: ValueId, output: ValueId) {
        self.draft.outputs.push(GraphOutput {
            kind: OutputKind::StateNext { input },
            value: output,
        });
    }

    /// Retarget the next value of the state pair of `input`. Returns whether `input` is carried.
    pub fn set_state_next(&mut self, input: ValueId, value: ValueId) -> bool {
        match self
            .draft
            .outputs
            .iter_mut()
            .find(|output| output.kind == (OutputKind::StateNext { input }))
        {
            Some(output) => {
                output.value = value;
                true
            }
            None => false,
        }
    }

    /// Retarget every output value (result, witnesses, exports and state next values) through
    /// `remap`. The declarations themselves keep their identity and order.
    pub fn remap_results(&mut self, mut remap: impl FnMut(ValueId) -> ValueId) {
        for output in &mut self.draft.outputs {
            output.value = remap(output.value);
        }
    }

    /// Remove the carried-state pairs the predicate rejects (`(input, output)`), keeping the
    /// survivors in declaration order. A rewrite that drops a pair is refused at
    /// [`GraphEdit::commit`].
    pub fn retain_state(&mut self, mut keep: impl FnMut(ValueId, ValueId) -> bool) {
        self.draft.outputs.retain(|output| match output.kind {
            OutputKind::StateNext { input } => keep(input, output.value),
            _ => true,
        });
    }

    /// Remove every export. A rewrite that drops one is refused at [`GraphEdit::commit`].
    #[cfg(any(test, feature = "test-support"))]
    pub fn clear_exports(&mut self) {
        self.draft
            .outputs
            .retain(|output| !matches!(output.kind, OutputKind::Export(_)));
    }

    /// Turn the named `Const` input `value` into a slot of `role` declared at `aval`: the value keeps its id and
    /// its identity is the key tagged with the const's own name, which is returned. The const's name is
    /// therefore still how the table is found in the weight map; only its role in the graph changes. For a
    /// pass that replaces a weight by a resident buffer a host fills from it (the expert pool).
    ///
    /// # Errors
    ///
    /// [`EditError::NotRebindable`] when `value` is not a named `Const` input, and [`EditError::SlotType`] when
    /// `aval` is not a type `role` admits.
    pub fn rebind_const_as_slot(
        &mut self,
        value: ValueId,
        role: Slot,
        aval: TensorType,
    ) -> Result<SlotKey, EditError> {
        let not_rebindable = |reason| EditError::NotRebindable { value, reason };
        let meta = self
            .draft
            .values
            .get_mut(value)
            .ok_or_else(|| not_rebindable("it is not a value of the graph"))?;
        if meta.storage != Storage::Const {
            return Err(not_rebindable("it is not a const"));
        }
        let tag = meta
            .name()
            .ok_or_else(|| not_rebindable("a const input carries its name"))?
            .into_owned();
        let key = SlotKey::new(role, Some(&tag));
        key.admits(&aval)?;
        meta.aval = aval;
        meta.storage = Storage::Slot(role);
        // The slot is filled by the key's tag, no longer the weight constant.
        meta.identity = Identity::Slot(key.clone());
        self.draft.consts.retain(|&c| c != value);
        self.draft.slots.push((value, role));
        Ok(key)
    }

    /// Declare `bound` on the `Const` `value`: a fact about its words the binder checks at bind before it looks up
    /// the resident copy, so a weight another program uploaded is checked against this graph's reader. Declaring
    /// the bound it already has is a no-op.
    ///
    /// # Errors
    ///
    /// [`EditError::BoundConflict`] when `value` is not a `Const` or already declares a different bound: a const is
    /// an index table or a weight, never both.
    pub fn declare_bound(&mut self, value: ValueId, bound: ValueBound) -> Result<(), EditError> {
        let meta = self
            .draft
            .values
            .get_mut(value)
            .filter(|meta| meta.storage == Storage::Const)
            .ok_or(EditError::BoundConflict {
                value,
                declared: None,
            })?;
        match meta.bound {
            Some(declared) if declared != bound => Err(EditError::BoundConflict {
                value,
                declared: Some(declared),
            }),
            _ => {
                meta.bound = Some(bound);
                Ok(())
            }
        }
    }

    /// Declare a new keyed `slot` input of type `aval`, tagged `tag` like
    /// [`crate::builder::Builder::slot_named`], and return its value. For a transform that rewrites a
    /// finished graph and so has no builder: the key is built here, from typed data.
    ///
    /// # Errors
    ///
    /// [`EditError::DuplicateSlotTag`] when a slot of this kind and tag is already declared, and
    /// [`EditError::SlotType`] when `aval` is not a type the slot's role admits.
    pub fn declare_slot(
        &mut self,
        slot: Slot,
        tag: &str,
        aval: TensorType,
    ) -> Result<ValueId, EditError> {
        let key = SlotKey::new(slot, Some(tag));
        key.admits(&aval)?;
        let name = key.to_string();
        if self
            .draft
            .values
            .iter()
            .any(|v| v.storage == Storage::Slot(slot) && v.name().as_deref() == Some(name.as_str()))
        {
            return Err(EditError::DuplicateSlotTag {
                slot,
                tag: tag.to_string(),
            });
        }
        let id = self.draft.values.push(ValueMeta::with_identity(
            aval,
            Storage::Slot(slot),
            Identity::Slot(key),
        ));
        self.draft.inputs.push(id);
        self.draft.slots.push((id, slot));
        Ok(id)
    }

    /// Check the whole draft and return it as a [`Graph`].
    ///
    /// # Errors
    ///
    /// [`EditError::Invalid`] when the draft is not well formed; for a rewrite, the typed
    /// conservation error ([`EditError::WitnessDropped`], [`EditError::ResultRetyped`], ...) when it
    /// loses part of the interface of the graph it was opened from.
    pub fn commit(self) -> Result<Graph, EditError> {
        self.commit_adding_witnesses(&[])
    }

    /// [`GraphEdit::commit`] for a rewrite that declares witnesses of its own (a pass that publishes a
    /// failure of its own making, such as the expert pool's row guard): each id in `added` must be a
    /// witness the draft carries and the graph it was opened from did not. Every other witness is still
    /// conserved, and an added witness not named here is still [`EditError::WitnessAdded`].
    pub fn commit_adding_witnesses(self, added: &[ValidationId]) -> Result<Graph, EditError> {
        self.draft.check()?;
        if let Some(interface) = &self.interface {
            self.draft.conserves(interface, added)?;
        }
        Ok(self.draft)
    }

    /// [`GraphEdit::commit`] for one piece of a split: the piece may carry fewer witnesses than the
    /// graph the split started from, and must claim each one it carries from `ledger`. The piece
    /// still has to be well formed.
    pub fn commit_piece(self, ledger: &mut WitnessLedger) -> Result<Graph, EditError> {
        self.draft.check()?;
        ledger.claim(&self.draft)?;
        Ok(self.draft)
    }
}

impl Graph {
    /// Whether `self`, a rewrite of the graph `interface` describes, still publishes all of it.
    fn conserves(&self, interface: &Interface, added: &[ValidationId]) -> Result<(), EditError> {
        let after = self.aval(self.result());
        if *after != interface.result {
            return Err(EditError::ResultRetyped {
                before: interface.result.clone(),
                after: after.clone(),
            });
        }
        for (id, name) in &interface.witnesses {
            if !self.witnesses().any(|witness| witness.id == *id) {
                return Err(EditError::WitnessDropped {
                    id: *id,
                    name: name.clone(),
                });
            }
        }
        for id in added {
            if !self.witnesses().any(|witness| witness.id == *id)
                || interface.witnesses.iter().any(|(known, _)| known == id)
            {
                return Err(EditError::WitnessNotAdded { id: *id });
            }
        }
        for witness in self.witnesses() {
            if !interface.witnesses.iter().any(|(id, _)| *id == witness.id)
                && !added.contains(&witness.id)
            {
                return Err(EditError::WitnessAdded {
                    id: witness.id,
                    name: witness.name.to_owned(),
                });
            }
        }
        for id in &interface.exports {
            if !self.exports().any(|export| export.id == *id) {
                return Err(EditError::ExportDropped { id: *id });
            }
        }
        for input in &interface.state_inputs {
            if !self.state().any(|(state_input, _)| state_input == *input) {
                return Err(EditError::StateDropped { input: *input });
            }
        }
        Ok(())
    }
}

/// The accounting of a graph's witnesses across the pieces it is split into.
///
/// A split gives each piece only the witnesses it defines, so no piece conserves the whole set and
/// [`GraphEdit::commit`] cannot be the check. The ledger is: every piece [claims](Self::claim) what
/// it carries, and [`WitnessLedger::finish`] fails closed when some witness of the split graph was
/// claimed by no piece, so a split cannot silently shed a check.
#[derive(Debug)]
pub struct WitnessLedger {
    /// The witnesses no piece has claimed yet.
    pending: Vec<(ValidationId, String)>,
    /// Every witness the split graph carried.
    known: Vec<ValidationId>,
}

impl WitnessLedger {
    /// A ledger holding every witness of `graph`, none claimed yet.
    pub fn of(graph: &Graph) -> Self {
        WitnessLedger {
            pending: graph
                .witnesses()
                .map(|witness| (witness.id, witness.name.to_owned()))
                .collect(),
            known: graph.witnesses().map(|witness| witness.id).collect(),
        }
    }

    /// Record that `piece` carries its witnesses. A witness may be carried by several pieces (a
    /// check whose value a later stage reads runs in each), but never one the split graph lacks.
    fn claim(&mut self, piece: &Graph) -> Result<(), EditError> {
        for witness in piece.witnesses() {
            if !self.known.contains(&witness.id) {
                return Err(EditError::WitnessNotClaimable { id: witness.id });
            }
            self.pending.retain(|(id, _)| *id != witness.id);
        }
        Ok(())
    }

    /// Succeed when every witness the ledger was opened with was claimed by some piece.
    pub fn finish(self) -> Result<(), EditError> {
        match self.pending.into_iter().next() {
            Some((id, name)) => Err(EditError::WitnessDropped { id, name }),
            None => Ok(()),
        }
    }
}

#[cfg(any(test, feature = "test-support"))]
impl GraphEdit {
    /// Declare a new slot input value, registering it in `values`, `inputs` and `slots`.
    pub fn push_slot_input(&mut self, slot: Slot, meta: ValueMeta) -> ValueId {
        let id = self.draft.values.push(meta);
        self.draft.inputs.push(id);
        self.draft.slots.push((id, slot));
        id
    }

    /// Remove and return the equation at `index`.
    pub fn remove_eqn(&mut self, index: usize) -> Eqn {
        self.draft.eqns.remove(index)
    }

    /// Truncate the draft's equation sequence to `len` equations.
    pub fn truncate_eqns(&mut self, len: usize) {
        self.draft.eqns.truncate(len);
    }

    /// Copy the value, binder and equation tables of `source` into this draft.
    pub fn copy_tables_from(&mut self, source: &Graph) {
        self.draft.values = source.values().clone();
        self.draft.inputs = source.inputs().to_vec();
        self.draft.consts = source.consts().to_vec();
        self.draft.slots = source.slots().to_vec();
        self.draft.eqns = source.eqns().to_vec();
    }

    /// Override the display spelling of `value` (`ValueMeta::spell_as`).
    pub fn spell_value_as(&mut self, value: ValueId, name: impl Into<String>) {
        self.draft.values[value].spell_as(name);
    }

    /// Mutate one value's metadata directly (for negative tests verifying `Graph::check` and `EditError`).
    pub fn value_meta_mut(&mut self, value: ValueId) -> &mut ValueMeta {
        &mut self.draft.values[value]
    }

    /// Mutate every value's metadata in place (for negative tests verifying `Graph::check` and `EditError`).
    pub fn for_each_value_mut(&mut self, mut f: impl FnMut(ValueId, &mut ValueMeta)) {
        for (index, meta) in self.draft.values.iter_mut().enumerate() {
            let id = ValueId::from_index(index).expect("value table index fits in ValueId");
            f(id, meta);
        }
    }

    /// Drop the witnesses the predicate rejects, keeping the survivors in declaration order. A
    /// rewrite that drops a witness is refused at [`GraphEdit::commit`]; a split accounts the
    /// dropped ones through a [`WitnessLedger`].
    pub fn retain_witnesses(&mut self, mut keep: impl FnMut(super::Witness<'_>) -> bool) {
        self.draft.outputs.retain(|output| match &output.kind {
            OutputKind::Witness { id, name } => keep(super::Witness {
                id: *id,
                name,
                value: output.value,
            }),
            _ => true,
        });
    }
}
