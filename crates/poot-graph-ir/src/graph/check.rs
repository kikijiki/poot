//! The well-formedness check every committed graph passes.

use super::{
    Atom, Eqn, Export, Graph, GraphValidationError, HashSet, OpKind, Operands, OutputKind,
    StateRole, Storage, TensorType, ValidationPacketLayout, ValueId, ValueTable, Witness,
};

impl Graph {
    /// Check basic SSA and binding-table well-formedness. Cheap structural check.
    pub(super) fn check(&self) -> Result<(), GraphValidationError> {
        let result = self
            .outputs
            .iter()
            .filter(|o| o.kind == OutputKind::Result)
            .count();
        if result == 0 {
            return Err(GraphValidationError::MissingResult);
        }
        if result > 1 {
            return Err(GraphValidationError::MultipleResults);
        }
        let output = self.result();
        let n = self.values.len();
        if !self.values.contains(output) {
            return Err(GraphValidationError::OutputNotDefined { value: output });
        }
        let validations: Vec<Witness<'_>> = self.witnesses().collect();
        let exports: Vec<Export> = self.exports().collect();
        let state: Vec<(ValueId, ValueId)> = self.state().collect();
        let mut validation_ids = HashSet::with_capacity(validations.len());
        let mut validation_names = HashSet::with_capacity(validations.len());
        for validation in &validations {
            if !self.values.contains(validation.value) {
                return Err(GraphValidationError::ValidationValueOutOfRange {
                    value: validation.value,
                    value_count: n,
                });
            }
            if !validation_ids.insert(validation.id) {
                return Err(GraphValidationError::DuplicateValidationId { id: validation.id });
            }
            if validation.name.is_empty() {
                return Err(GraphValidationError::EmptyValidationName { id: validation.id });
            }
            if !validation_names.insert(validation.name) {
                return Err(GraphValidationError::DuplicateValidationName {
                    name: validation.name.to_owned(),
                });
            }
        }
        // The packet layout checks each validation value's F32 dtype, static shape, and payload bound.
        ValidationPacketLayout::for_outputs(&self.values, validations.iter().copied())?;
        for &(state_input, state_output) in &state {
            if !self.values.contains(state_input) || !self.values.contains(state_output) {
                return Err(GraphValidationError::StatePairOutOfRange {
                    state_input,
                    state_output,
                    value_count: n,
                });
            }
        }
        let mut export_ids = HashSet::with_capacity(exports.len());
        for export in &exports {
            if !self.values.contains(export.value) {
                return Err(GraphValidationError::ExportValueOutOfRange {
                    id: export.id,
                    value: export.value,
                    value_count: n,
                });
            }
            if !export_ids.insert(export.id) {
                return Err(GraphValidationError::DuplicateExportId { id: export.id });
            }
        }
        // Input binders are defined up front. Binding tables are an executor-facing contract, so validate them before
        // equation inspection can follow malformed metadata.
        let mut input_bindings = ValueTable::filled(n, false);
        for &id in &self.inputs {
            if !self.values.contains(id) {
                return Err(GraphValidationError::InputOutOfRange {
                    value: id,
                    value_count: n,
                });
            }
            if input_bindings[id] {
                return Err(GraphValidationError::DuplicateInput { value: id });
            }
            if self.values[id].storage == Storage::Device {
                return Err(GraphValidationError::DeviceInput { value: id });
            }
            input_bindings[id] = true;
        }

        let mut const_bindings = ValueTable::filled(n, false);
        for &id in &self.consts {
            if !self.values.contains(id) {
                return Err(GraphValidationError::ConstOutOfRange {
                    value: id,
                    value_count: n,
                });
            }
            if const_bindings[id] {
                return Err(GraphValidationError::DuplicateConst { value: id });
            }
            if !input_bindings[id] {
                return Err(GraphValidationError::ConstNotInput { value: id });
            }
            if !matches!(
                self.values[id].storage,
                Storage::Const | Storage::Computed(_) | Storage::State
            ) {
                return Err(GraphValidationError::ConstStorageMismatch {
                    value: id,
                    storage: self.values[id].storage,
                });
            }
            const_bindings[id] = true;
        }

        let mut slot_bindings = ValueTable::filled(n, false);
        for &(id, slot) in &self.slots {
            if !self.values.contains(id) {
                return Err(GraphValidationError::SlotOutOfRange {
                    value: id,
                    value_count: n,
                });
            }
            if slot_bindings[id] {
                return Err(GraphValidationError::DuplicateSlot { value: id });
            }
            if !input_bindings[id] {
                return Err(GraphValidationError::SlotNotInput { value: id });
            }
            if self.values[id].storage != Storage::Slot(slot) {
                return Err(GraphValidationError::SlotStorageMismatch {
                    value: id,
                    table_slot: slot,
                    storage: self.values[id].storage,
                });
            }
            slot_bindings[id] = true;
        }

        // A declared type is the type of what binds it: a computed constant materializes its payload, and a
        // slot is filled by the binder its role names.
        for (id, meta) in self.values.iter_enumerated() {
            match (meta.storage, meta.slot_key()) {
                (Storage::Computed(computed), _) => {
                    let materialized = TensorType::new(computed.shape(), computed.dtype());
                    if meta.aval != materialized {
                        return Err(GraphValidationError::ComputedTypeMismatch {
                            value: id,
                            declared: meta.aval.clone(),
                            computed: materialized,
                        });
                    }
                }
                (Storage::Slot(_), Some(key)) => {
                    key.admits(&meta.aval)
                        .map_err(|source| GraphValidationError::SlotType { value: id, source })?;
                }
                (Storage::Slot(slot), None) => {
                    return Err(GraphValidationError::SlotWithoutKey { value: id, slot });
                }
                _ => {}
            }
        }

        for &id in &self.inputs {
            match self.values[id].storage {
                Storage::Const | Storage::Computed(_) | Storage::State if !const_bindings[id] => {
                    return Err(GraphValidationError::MissingConstBinding {
                        value: id,
                        storage: self.values[id].storage,
                    });
                }
                Storage::Slot(slot) if !slot_bindings[id] => {
                    return Err(GraphValidationError::MissingSlotBinding { value: id, slot });
                }
                Storage::Device => unreachable!("Device inputs reject above"),
                Storage::Const | Storage::Computed(_) | Storage::State | Storage::Slot(_) => {}
            }
        }

        // Every `Storage::State` value carries a `StateRole`, and no other value does (R-644-1): checked over
        // every value, not just the pairs in `self.state`, so an orphaned state binder (rejected below by
        // `StateInputNotInput`) still gets a role check first, in id order.
        for (id, meta) in self.values.iter_enumerated() {
            match (meta.storage, meta.state_role) {
                (Storage::State, None) => {
                    return Err(GraphValidationError::MissingStateRole { value: id });
                }
                (
                    Storage::State,
                    Some(StateRole::Positional { axis } | StateRole::Blocked { axis, .. }),
                ) => {
                    let rank = meta.aval.rank();
                    if usize::from(axis) >= rank {
                        return Err(GraphValidationError::StateRoleAxis {
                            value: id,
                            axis,
                            rank,
                        });
                    }
                }
                (
                    Storage::State,
                    Some(
                        StateRole::Recurrent
                        | StateRole::Handoff
                        | StateRole::Sampler
                        | StateRole::BlockTable,
                    ),
                ) => {}
                (_, Some(_)) => {
                    return Err(GraphValidationError::UnexpectedStateRole {
                        value: id,
                        storage: meta.storage,
                    });
                }
                (_, None) => {}
            }
        }

        // Only a constant is a mapped weight: a reference on any other value would name a weight the
        // value does not hold.
        for (id, meta) in self.values.iter_enumerated() {
            if meta.weight().is_some() && meta.storage != Storage::Const {
                return Err(GraphValidationError::UnexpectedWeightRef {
                    value: id,
                    storage: meta.storage,
                });
            }
        }

        // State metadata is an executor-facing table like inputs, consts, and slots. Validate every property
        // independent of equation production before walking equations, so malformed state declarations take
        // deterministic precedence over unrelated equation defects.
        let mut state_destinations = ValueTable::filled(n, false);
        for &(state_input, state_output) in &state {
            if state_destinations[state_input] {
                return Err(GraphValidationError::DuplicateStateDestination { value: state_input });
            }
            state_destinations[state_input] = true;
            if self.values[state_input].storage != Storage::State {
                return Err(GraphValidationError::StateInputStorageMismatch {
                    value: state_input,
                    storage: self.values[state_input].storage,
                });
            }
            if !input_bindings[state_input] {
                return Err(GraphValidationError::StateInputNotInput { value: state_input });
            }
            if self.values[state_input].aval != self.values[state_output].aval {
                return Err(GraphValidationError::StateTypeMismatch {
                    state_input,
                    state_output,
                    input_type: self.values[state_input].aval.clone(),
                    output_type: self.values[state_output].aval.clone(),
                });
            }
        }

        // Result definedness is table metadata: a root needs an input binder or a producing equation. Check it before
        // semantic equation inspection so a missing producer takes precedence over unrelated equation defects. The
        // producer table is indexed by equation outputs, so their ids are range-checked first; a validator must return
        // a clean error on a malformed `eqn.out` (e.g. from a buggy transform pass), never panic. The walk below
        // still proves SSA order.
        let mut bound_or_produced = input_bindings.clone();
        for (i, eqn) in self.eqns.iter().enumerate() {
            if !self.values.contains(eqn.out) {
                return Err(GraphValidationError::EquationOutputOutOfRange {
                    equation: i,
                    operation: eqn.op.name(),
                    value: eqn.out,
                    value_count: n,
                });
            }
            bound_or_produced[eqn.out] = true;
        }
        if !bound_or_produced[output] {
            return Err(GraphValidationError::OutputNotDefined { value: output });
        }
        for validation in &validations {
            if !bound_or_produced[validation.value] {
                return Err(GraphValidationError::ValidationOutputNotDefined {
                    id: validation.id,
                    value: validation.value,
                });
            }
        }
        for export in &exports {
            if !bound_or_produced[export.value] {
                return Err(GraphValidationError::ExportNotDefined {
                    id: export.id,
                    value: export.value,
                });
            }
        }
        for &(_, state_output) in &state {
            if !bound_or_produced[state_output] {
                return Err(GraphValidationError::StateOutputNotDefined {
                    value: state_output,
                });
            }
        }

        let mut defined = input_bindings;
        for (i, eqn) in self.eqns.iter().enumerate() {
            let mut in_types = Vec::with_capacity(eqn.inputs.len());
            for op in &eqn.inputs {
                match op {
                    Atom::Value(v) => {
                        if !self.values.contains(*v) || !defined[*v] {
                            return Err(GraphValidationError::EquationOperandNotDefined {
                                equation: i,
                                value: *v,
                            });
                        }
                        in_types.push(self.values[*v].aval.clone());
                    }
                    Atom::Lit(s) => in_types.push(s.ty()),
                }
            }
            if defined[eqn.out] {
                return Err(GraphValidationError::EquationOutputRedefined {
                    equation: i,
                    operation: eqn.op.name(),
                    value: eqn.out,
                });
            }
            let is_literal = |index: usize| matches!(eqn.inputs.get(index), Some(Atom::Lit(_)));
            let inferred = eqn
                .op
                .infer(Operands::new(&in_types, &is_literal))
                .map_err(|source| GraphValidationError::EquationInference {
                    equation: i,
                    operation: eqn.op.name(),
                    source,
                })?;
            let stored = &self.values[eqn.out].aval;
            if inferred != *stored {
                return Err(GraphValidationError::EquationOutputTypeMismatch {
                    equation: i,
                    operation: eqn.op.name(),
                    stored: stored.clone(),
                    inferred,
                });
            }
            defined[eqn.out] = true;
        }
        self.check_side_outputs()?;
        self.check_layer_order()?;
        Ok(())
    }

    /// POOT-1456, POOT-1756: every side output of a multi-output producer ([`OpKind::FusedRow`] or
    /// [`OpKind::SiblingContraction`]) is named by exactly one [`OpKind::SideOutput`] of its declared type, and every
    /// projection names one. Runs after the equation walk, so every operand is defined and every producer's inference
    /// holds.
    fn check_side_outputs(&self) -> Result<(), GraphValidationError> {
        use crate::error::SideOutputReason;
        use crate::op::sibling_output_types;
        let mut region_at: ValueTable<Option<usize>> = ValueTable::filled(self.values.len(), None);
        let mut projected: Vec<Vec<bool>> = vec![Vec::new(); self.eqns.len()];
        let operand_types = |eqn: &Eqn| -> Vec<TensorType> {
            eqn.inputs
                .iter()
                .map(|operand| match operand {
                    Atom::Value(v) => self.values[*v].aval.clone(),
                    Atom::Lit(s) => s.ty(),
                })
                .collect()
        };
        for (i, eqn) in self.eqns.iter().enumerate() {
            let fail = |reason| GraphValidationError::SideOutputPairing {
                equation: i,
                operation: eqn.op.name(),
                reason,
            };
            match &eqn.op {
                OpKind::FusedRow(region) => {
                    region_at[eqn.out] = Some(i);
                    projected[i] = vec![false; region.side_outputs.len()];
                }
                OpKind::SiblingContraction { output, .. } => {
                    region_at[eqn.out] = Some(i);
                    projected[i] = vec![false; output.side_output_count()];
                }
                OpKind::StableRank(attrs) if attrs.side_output_count() > 0 => {
                    region_at[eqn.out] = Some(i);
                    projected[i] = vec![false; attrs.side_output_count()];
                }
                OpKind::Scan(attrs) if attrs.side_output_count() > 0 => {
                    region_at[eqn.out] = Some(i);
                    projected[i] = vec![false; attrs.side_output_count()];
                }
                OpKind::SideOutput { index, ty } => {
                    let producer = match eqn.inputs.as_slice() {
                        [Atom::Value(v)] => region_at[*v],
                        _ => None,
                    }
                    .ok_or_else(|| fail(SideOutputReason::NotARegionResult))?;
                    let types = match &self.eqns[producer].op {
                        OpKind::FusedRow(region) => {
                            region.side_output_types(&operand_types(&self.eqns[producer]))
                        }
                        OpKind::SiblingContraction {
                            kind,
                            prologue,
                            output,
                            precision,
                        } => sibling_output_types(
                            &operand_types(&self.eqns[producer]),
                            kind,
                            prologue.as_deref(),
                            output,
                            precision,
                        )
                        .map(|mut outs| {
                            if outs.is_empty() {
                                outs
                            } else {
                                outs.drain(..1);
                                outs
                            }
                        }),
                        OpKind::StableRank(attrs) => {
                            attrs.side_output_types(&operand_types(&self.eqns[producer]))
                        }
                        OpKind::Scan(attrs) => {
                            attrs.side_output_types(&operand_types(&self.eqns[producer]))
                        }
                        _ => return Err(fail(SideOutputReason::NotARegionResult)),
                    }
                    .map_err(|source| {
                        GraphValidationError::EquationInference {
                            equation: producer,
                            operation: self.eqns[producer].op.name(),
                            source,
                        }
                    })?;
                    let local = types.get(*index).ok_or_else(|| {
                        fail(SideOutputReason::NoSuchSideOutput {
                            index: *index,
                            sides: types.len(),
                        })
                    })?;
                    if local != ty {
                        return Err(fail(SideOutputReason::TypeMismatch {
                            index: *index,
                            declared: ty.clone(),
                            local: local.clone(),
                        }));
                    }
                    if std::mem::replace(&mut projected[producer][*index], true) {
                        return Err(fail(SideOutputReason::ProjectedTwice { index: *index }));
                    }
                }
                _ => {}
            }
        }
        for (i, sides) in projected.iter().enumerate() {
            if let Some(index) = sides.iter().position(|&named| !named) {
                return Err(GraphValidationError::SideOutputPairing {
                    equation: i,
                    operation: self.eqns[i].op.name(),
                    reason: SideOutputReason::NotProjected { index },
                });
            }
        }
        Ok(())
    }
}
