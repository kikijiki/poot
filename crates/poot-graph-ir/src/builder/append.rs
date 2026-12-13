//! The staged append: a graph fragment checked as a whole against one builder generation, then published or not at
//! all. It is test support: fixtures and the decomposition oracle stage packed constants and compiler-only ops with
//! it, and no tracer does.

use std::collections::HashMap;
use std::rc::Rc;

use super::{
    Builder, BuilderBrand, Traced, checked_growth, clone_operand_types, eqn_record_bytes,
    infer_equation, plus, price_equation, reserve, times, value_record_bytes,
};
use crate::budget::{AllocationSite, Charge, HeldCharge};
use crate::error::{BuilderCollection, BuilderError};
use crate::graph::{
    Atom, Eqn, Graph, Identity, LayerIndex, Storage, ValueId, ValueMeta, ValueTable,
};
use crate::op::OpKind;
use crate::types::TensorType;
use crate::weight_ref::WeightRef;

/// The storage a staged append asks the budget for: [`AllocationSite::Staged`] names which.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StagedSite {
    /// The type table an append plan snapshots from its builder.
    PlanSnapshot,
    /// A value staged in an append plan.
    StagedValue,
    /// A name staged in an append plan.
    StagedName,
    /// An equation (operands and attributes) staged in an append plan.
    StagedEquation,
    /// The operand-type clone staged inference reads.
    StagedInference,
    /// The tables a preflight keeps (defined flags, staged names) while it validates a fragment.
    PreflightTables,
}

/// A named graph storage class used in transactional append diagnostics.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BuilderValueNamespace {
    /// Input binders (`Const`, `State` and `Slot` values) by name.
    Input,
    /// Constants staged by name.
    Constant,
    /// Slot inputs by name.
    Slot,
    /// The result value of an equation.
    EquationResult,
    /// Any value carrying a name, regardless of how it was introduced.
    NamedValue,
}

/// Why a staged append, or a composition over one, was refused. A refused request changes nothing.
#[derive(Clone, Debug, thiserror::Error, PartialEq, Eq)]
pub enum AppendError {
    /// An append plan was committed to a builder other than the one that created it.
    #[error("append plan belongs to a different Builder")]
    ForeignBuilder,
    /// A name must not be empty.
    #[error("{namespace:?} name must not be empty")]
    EmptyName {
        /// The kind of name that was empty.
        namespace: BuilderValueNamespace,
    },
    /// A name is already taken in a namespace that shares it.
    #[error("name {name:?} requested for {requested:?} collides with existing {existing:?}")]
    NameCollision {
        /// The colliding name.
        name: String,
        /// The namespace the name was requested for.
        requested: BuilderValueNamespace,
        /// The namespace that already holds the name.
        existing: BuilderValueNamespace,
    },
    /// A staged input was declared with `Device` storage, which an input binder cannot have.
    #[error("staged input {name:?} has Device storage")]
    DeviceInput {
        /// The staged input's name.
        name: String,
    },
    /// A staged equation result has a storage other than `Device`.
    #[error("staged equation result {value} has non-Device storage {storage:?}")]
    EquationResultStorage {
        /// The staged result value.
        value: ValueId,
        /// The storage it was declared with.
        storage: Storage,
    },
    /// A staged equation reads a value before the equation that defines it.
    #[error("staged equation {equation} ({operation}) uses {value} before its definition")]
    OperandNotDefined {
        /// The index of the staged equation within the plan.
        equation: usize,
        /// The name of the equation's operation.
        operation: String,
        /// The operand used too early.
        value: ValueId,
    },
    /// A staged equation defines a value that already has a definition.
    #[error("staged equation {equation} ({operation}) redefines {value}")]
    ValueRedefined {
        /// The index of the staged equation within the plan.
        equation: usize,
        /// The name of the equation's operation.
        operation: String,
        /// The value defined twice.
        value: ValueId,
    },
    /// A staged equation's stored result type differs from the type inferred from its operands.
    #[error("staged equation {equation} ({operation}) stores {stored}, inferred {inferred}")]
    OutputTypeMismatch {
        /// The index of the staged equation within the plan.
        equation: usize,
        /// The name of the equation's operation.
        operation: String,
        /// The type the result was staged with.
        stored: TensorType,
        /// The type inference computed.
        inferred: TensorType,
    },
    /// A staged `Device` value has no equation that defines it.
    #[error("staged Device value {value} has no equation definition")]
    MissingDefinition {
        /// The undefined value.
        value: ValueId,
    },
    /// The declared append result is not a value this plan produced.
    #[error("append result {value} is not one produced staged value")]
    InvalidResult {
        /// The declared value.
        value: ValueId,
    },
    /// The plan finished without declaring a result.
    #[error("append plan does not declare a result")]
    MissingResult,
    /// A second result was declared on a plan that already has one.
    #[error("append plan already declares result {value}")]
    ResultAlreadyDeclared {
        /// The result declared first.
        value: ValueId,
    },
    /// The builder changed after the plan was created, so the plan's snapshot no longer matches it.
    #[error("append plan is stale: expected generation {expected}, actual {actual}")]
    StalePlan {
        /// The builder generation the plan was created at.
        expected: u64,
        /// The builder's current generation.
        actual: u64,
    },
    /// The plan was already committed and cannot be committed again.
    #[error("append plan has already been committed")]
    ConsumedPlan,
    /// An exact I32 input's shape has an element count that overflows `usize`.
    #[error("exact I32 input {name:?} shape {shape:?} overflows its element count")]
    ElementCountOverflow {
        /// The input's name.
        name: String,
        /// The declared shape.
        shape: Vec<usize>,
    },
    /// An operand has a type other than the one the composition requires.
    #[error("operand {value} has type {actual}, expected {expected}")]
    OperandType {
        /// The operand.
        value: ValueId,
        /// The required type.
        expected: TensorType,
        /// The operand's type.
        actual: TensorType,
    },
}

/// `Err` of an append refusal, as the one error the tracer path returns.
fn refuse<T>(why: AppendError) -> Result<T, BuilderError> {
    Err(why.into())
}

/// Checked accounting for a prepared transactional append.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct BuilderAppendAccounting {
    /// Values (input binders and equation results) the plan staged.
    pub(crate) staged_values: usize,
    /// Equations the plan staged.
    pub(crate) staged_equations: usize,
    /// Packed weight rows the plan's constants carry; checked against the packed-row limit before the append commits.
    pub(crate) packed_rows: usize,
    /// Bytes of staged names whose length was checked and charged.
    pub(crate) checked_name_bytes: usize,
}

/// A complete graph fragment staged against one builder generation.
///
/// Values and equations are private so callers cannot bypass checked id allocation or inference. Construct a
/// fragment with [`BuilderAppendPlan::input`], [`BuilderAppendPlan::input_result`],
/// [`BuilderAppendPlan::equation`], and [`BuilderAppendPlan::declare_result`].
///
/// A plan charges the builder's budget for the type snapshot it took and for everything it stages, and
/// gives the charge back when it is dropped without committing.
#[derive(Debug)]
pub struct BuilderAppendPlan {
    brand: BuilderBrand,
    generation: u64,
    base_value_count: usize,
    base_types: ValueTable<TensorType>,
    pub(super) values: Vec<ValueMeta>,
    pub(super) equations: Vec<Eqn>,
    pub(super) result: Option<DeclaredAppendResult>,
    packed_rows: usize,
    pub(super) checked_name_bytes: usize,
    /// The builder's layer tag when the plan was created. A plan stages its equations after the
    /// caller may have left the scope, so the tag is snapshotted here (see [`Builder::append_plan`]).
    layer: Option<LayerIndex>,
    /// Everything this plan charged the builder's budget for.
    held: HeldCharge,
    /// The part of `held` that is the type snapshot: it dies with the plan even when the staged
    /// storage becomes the graph's.
    snapshot: Charge,
}

#[derive(Clone, Copy, Debug)]
pub(super) enum DeclaredAppendResult {
    StagedInput(ValueId),
    EquationOutput(ValueId),
}

impl DeclaredAppendResult {
    pub(super) fn value(self) -> ValueId {
        match self {
            Self::StagedInput(value) => value,
            Self::EquationOutput(value) => value,
        }
    }
}

impl BuilderAppendPlan {
    pub(super) fn next_value_id(&self) -> Result<ValueId, BuilderError> {
        self.staged_id(self.values.len())
    }

    /// The id the staged value at `offset` takes when this plan commits.
    fn staged_id(&self, offset: usize) -> Result<ValueId, BuilderError> {
        self.base_value_count
            .checked_add(offset)
            .and_then(ValueId::from_index)
            .ok_or(BuilderError::SizeOverflow {
                collection: BuilderCollection::Values,
                current: self.base_value_count,
                additional: offset,
            })
    }

    /// The handle of a value this plan staged.
    pub(super) fn handle(&self, id: ValueId) -> Traced {
        Traced {
            id,
            brand: self.brand,
        }
    }

    fn add_name_bytes(&mut self, name: &str) -> Result<(), BuilderError> {
        self.checked_name_bytes =
            self.checked_name_bytes
                .checked_add(name.len())
                .ok_or(BuilderError::SizeOverflow {
                    collection: BuilderCollection::NameBytes,
                    current: self.checked_name_bytes,
                    additional: name.len(),
                })?;
        Ok(())
    }

    /// Reserve `want` for this plan, or refuse it and keep every earlier holding.
    fn charge(&mut self, want: Charge, site: AllocationSite) -> Result<(), BuilderError> {
        self.held.reserve(want, site)?;
        Ok(())
    }

    /// Stage a named input binder for use by later equations. Use [`Self::input_result`] when the plan-owned input
    /// is the append result. Device values must be created by [`Self::equation`].
    pub fn input(
        &mut self,
        name: impl Into<String>,
        aval: TensorType,
        storage: Storage,
    ) -> Result<Traced, BuilderError> {
        let name = name.into();
        if storage == Storage::Device {
            return refuse(AppendError::DeviceInput { name });
        }
        debug_assert!(
            storage != Storage::State,
            "BuilderAppendPlan::input: no append-plan caller stages a State input; \
             Builder::state_input builds one directly"
        );
        let id = self.next_value_id()?;
        let record = value_record_bytes(
            self.held.meter(),
            AllocationSite::Staged(StagedSite::StagedValue),
            aval.shape.len(),
            0,
        )?;
        let name_bytes = name.len() as u64;
        // A refusal at any step gives the earlier steps back: a refused input leaves the plan's
        // holdings as they were.
        let mut taken = Charge::default();
        let staged = (|| {
            let want = Charge {
                values: 1,
                owned: record,
                ..Charge::default()
            };
            self.charge(want, AllocationSite::Staged(StagedSite::StagedValue))?;
            taken = taken.checked_add(want).unwrap_or(taken);
            let want = Charge::owned(name_bytes);
            self.charge(want, AllocationSite::Staged(StagedSite::StagedName))?;
            taken = taken.checked_add(want).unwrap_or(taken);
            reserve(1, BuilderCollection::Values, |n| self.values.try_reserve(n))?;
            self.add_name_bytes(&name)
        })();
        if let Err(error) = staged {
            self.held.release(taken);
            return Err(error);
        }
        // This generic staging method knows only the already-formatted name; a `Slot` staged here (rather
        // than through `Builder::slot`/`slot_named`, which build the typed `SlotKey` up front) is a name alone.
        self.values.push(ValueMeta::with_identity(
            aval,
            storage,
            Identity::Named(name),
        ));
        Ok(self.handle(id))
    }

    /// Stage the constant `weight` names, carrying its [`WeightRef`] ([`Builder::weight`] for an append
    /// plan): a packed carrier a fixture stages as already bound.
    pub fn weight_input(
        &mut self,
        weight: WeightRef,
        aval: TensorType,
    ) -> Result<Traced, BuilderError> {
        let handle = self.input(weight.name(), aval, Storage::Const)?;
        self.values
            .last_mut()
            .expect("input staged the value just now")
            .bind_weight(weight);
        Ok(handle)
    }

    /// Atomically stage a named non-Device input binder and declare that plan-owned input as the result.
    pub fn input_result(
        &mut self,
        name: impl Into<String>,
        aval: TensorType,
        storage: Storage,
    ) -> Result<Traced, BuilderError> {
        if let Some(result) = self.result {
            return refuse(AppendError::ResultAlreadyDeclared {
                value: result.value(),
            });
        }
        let result = self.input(name, aval, storage)?;
        self.result = Some(DeclaredAppendResult::StagedInput(result.id));
        Ok(result)
    }

    /// Stage one inferred Device equation result.
    ///
    /// This accepts any [`OpKind`], composites included ([`OpKind::class`]), so an oracle or planner test
    /// can stage a composite directly. A tracer must not use it for a composite: tracers state primitives
    /// and `ops::` compositions, and `compile`'s passes form the composites. The guard is the corpus check
    /// `every_corpus_trace_is_primitive_before_compile` (`poot-graph-plan`'s plan-summary test).
    pub fn equation(&mut self, op: OpKind, operands: Vec<Atom>) -> Result<Traced, BuilderError> {
        self.equation_named(op, operands, None)
    }

    /// Stage one inferred Device equation result with an optional diagnostic name. Like
    /// [`Self::equation`], it accepts composites for tests; a tracer must not stage one.
    pub fn equation_named(
        &mut self,
        op: OpKind,
        operands: Vec<Atom>,
        name: Option<String>,
    ) -> Result<Traced, BuilderError> {
        let equation = self.equations.len();
        let price = price_equation(
            self.held.meter(),
            AllocationSite::Staged(StagedSite::StagedEquation),
            &op,
            &operands,
            |value| self.type_of(value),
        )
        .map_err(|refusal| refusal.into_error(equation, op.name()))?;
        let id = self.next_value_id()?;
        let site = AllocationSite::Staged(StagedSite::StagedEquation);
        let record = eqn_record_bytes(self.held.meter(), site, &op, operands.len())?;
        let out_bound = times(
            self.held.meter(),
            AllocationSite::Staged(StagedSite::StagedInference),
            price.rank_bound,
            std::mem::size_of::<usize>(),
        )?;
        let value_record = value_record_bytes(self.held.meter(), site, 0, 0)?;
        let name_bytes = name.as_ref().map_or(0, |name| name.len()) as u64;

        // Everything this call charges, in the order it is reserved; a refusal at any step gives the
        // earlier steps back, so a refused equation leaves the plan's holdings as they were.
        let mut taken = Charge::default();
        let result = (|| {
            let want = Charge {
                values: 1,
                eqns: 1,
                literal: price.literal,
                owned: plus(self.held.meter(), site, record, value_record)?,
            };
            self.charge(want, site)?;
            taken = taken.checked_add(want).unwrap_or(taken);
            if name_bytes > 0 {
                let want = Charge::owned(name_bytes);
                self.charge(want, AllocationSite::Staged(StagedSite::StagedName))?;
                taken = taken.checked_add(want).unwrap_or(taken);
            }
            let scratch = Charge::owned(plus(
                self.held.meter(),
                AllocationSite::Staged(StagedSite::StagedInference),
                price.scratch,
                out_bound,
            )?);
            self.charge(scratch, AllocationSite::Staged(StagedSite::StagedInference))?;
            taken = taken.checked_add(scratch).unwrap_or(taken);
            let in_types =
                clone_operand_types(&op, &operands, equation, |value| self.type_of(value))?;
            let aval = infer_equation(&op, &operands, &in_types, equation)?;
            drop(in_types);
            // Settle the inference scratch: the operand clones are gone and the output keeps its
            // actual shape list, not the bound.
            let actual = times(
                self.held.meter(),
                AllocationSite::InferenceResult,
                aval.shape.len(),
                std::mem::size_of::<usize>(),
            )?;
            let settled = price
                .scratch
                .saturating_add(out_bound.saturating_sub(actual));
            self.held.release(Charge::owned(settled));
            taken.owned = taken.owned.saturating_sub(settled);
            if actual > out_bound {
                let extra = Charge::owned(actual - out_bound);
                self.charge(extra, AllocationSite::InferenceResult)?;
                taken = taken.checked_add(extra).unwrap_or(taken);
            }
            self.add_name_bytes(name.as_deref().unwrap_or(""))?;
            reserve(1, BuilderCollection::Values, |n| self.values.try_reserve(n))?;
            reserve(1, BuilderCollection::Equations, |n| {
                self.equations.try_reserve(n)
            })?;
            Ok(aval)
        })();
        let aval = match result {
            Ok(aval) => aval,
            Err(error) => {
                self.held.release(taken);
                return Err(error);
            }
        };
        self.values.push(ValueMeta::with_identity(
            aval,
            Storage::Device,
            name.map_or(Identity::Anonymous, Identity::Named),
        ));
        self.equations.push(Eqn {
            op,
            inputs: operands,
            out: id,
            layer: self.layer,
        });
        Ok(self.handle(id))
    }

    /// Declare a staged equation output as the result. Input results must be staged and declared together with
    /// [`Self::input_result`]; preflight enforces this because a handle names a value, not how it was staged.
    ///
    /// A handle another builder minted is [`AppendError::ForeignBuilder`]: this is the transactional
    /// path, where the typed error replaces the tracer's panic.
    pub fn declare_result(&mut self, result: Traced) -> Result<(), BuilderError> {
        if result.brand != self.brand {
            return refuse(AppendError::ForeignBuilder);
        }
        if let Some(value) = self.result {
            return refuse(AppendError::ResultAlreadyDeclared {
                value: value.value(),
            });
        }
        self.result = Some(DeclaredAppendResult::EquationOutput(result.id));
        Ok(())
    }

    /// The type of `value`: a value the base graph already held, or one this plan staged. `None` when the id is in neither.
    pub fn type_of(&self, value: ValueId) -> Option<&TensorType> {
        match value.index().checked_sub(self.base_value_count) {
            None => self.base_types.get(value),
            Some(offset) => self.values.get(offset).map(|meta| &meta.aval),
        }
    }
}

/// A fully checked append. Neither `Clone` nor reusable.
#[derive(Debug)]
pub struct PreparedBuilderAppend {
    brand: BuilderBrand,
    generation: u64,
    base_value_count: usize,
    accounting: BuilderAppendAccounting,
    staged_inputs: usize,
    staged_constants: usize,
    staged_slots: usize,
    pub(super) result: PreparedAppendResult,
    pub(super) plan: Option<BuilderAppendPlan>,
}

#[cfg(test)]
impl PreparedBuilderAppend {
    /// The checked counts this append staged, as validated by `prepare`.
    pub(crate) fn accounting(&self) -> BuilderAppendAccounting {
        self.accounting
    }
}

#[derive(Debug)]
pub(super) enum PreparedAppendResult {
    StagedInput(ValueId),
    EquationOutput(ValueId),
}

impl PreparedAppendResult {
    pub(super) fn value(&self) -> ValueId {
        match *self {
            Self::StagedInput(value) => value,
            Self::EquationOutput(value) => value,
        }
    }
}

fn staged_namespace(
    plan: &BuilderAppendPlan,
    value: ValueId,
    meta: &ValueMeta,
) -> BuilderValueNamespace {
    match meta.storage {
        Storage::Const | Storage::Computed(_) | Storage::State => BuilderValueNamespace::Constant,
        Storage::Slot(_) => BuilderValueNamespace::Slot,
        Storage::Device if plan.equations.iter().any(|eqn| eqn.out == value) => {
            BuilderValueNamespace::EquationResult
        }
        Storage::Device => BuilderValueNamespace::NamedValue,
    }
}

fn live_name_namespace(g: &Graph, name: &str) -> Option<BuilderValueNamespace> {
    let (value, _) = g
        .values()
        .iter_enumerated()
        .find(|(_, meta)| meta.name().as_deref() == Some(name))?;
    if g.consts().contains(&value) {
        Some(BuilderValueNamespace::Constant)
    } else if g.slots().iter().any(|&(id, _)| id == value) {
        Some(BuilderValueNamespace::Slot)
    } else if g.eqns().iter().any(|eqn| eqn.out == value) {
        Some(BuilderValueNamespace::EquationResult)
    } else if g.inputs().contains(&value) {
        Some(BuilderValueNamespace::Input)
    } else {
        Some(BuilderValueNamespace::NamedValue)
    }
}

fn validate_append_result(
    plan: &BuilderAppendPlan,
    live_value_count: usize,
    defined: &[bool],
) -> Result<PreparedAppendResult, BuilderError> {
    let declared = plan.result.ok_or(AppendError::MissingResult)?;
    let value = declared.value();
    let Some(offset) = value.index().checked_sub(live_value_count) else {
        return refuse(AppendError::InvalidResult { value });
    };
    let Some(meta) = plan.values.get(offset) else {
        return refuse(AppendError::InvalidResult { value });
    };
    if !defined.get(offset).copied().unwrap_or(false) {
        return refuse(AppendError::InvalidResult { value });
    }
    match (declared, meta.storage) {
        (DeclaredAppendResult::EquationOutput(_), Storage::Device) => {
            Ok(PreparedAppendResult::EquationOutput(value))
        }
        (
            DeclaredAppendResult::StagedInput(_),
            Storage::Const | Storage::Computed(_) | Storage::Slot(_) | Storage::State,
        ) => Ok(PreparedAppendResult::StagedInput(value)),
        _ => refuse(AppendError::InvalidResult { value }),
    }
}

impl Builder {
    /// Start a staged append against the builder's current immutable generation.
    ///
    /// The plan snapshots every value type of the builder; the snapshot is charged against the budget
    /// before it is cloned and given back when the plan is dropped or committed.
    pub fn append_plan(&self, packed_rows: usize) -> Result<BuilderAppendPlan, BuilderError> {
        let g = self.g.borrow();
        let site = AllocationSite::Staged(StagedSite::PlanSnapshot);
        let mut snapshot = times(
            &self.meter,
            site,
            g.values().len(),
            std::mem::size_of::<TensorType>(),
        )?;
        for meta in g.values().iter() {
            snapshot = plus(
                &self.meter,
                site,
                snapshot,
                times(
                    &self.meter,
                    site,
                    meta.aval.shape.len(),
                    std::mem::size_of::<usize>(),
                )?,
            )?;
        }
        let mut held = HeldCharge::new(Rc::clone(&self.meter));
        let snapshot_charge = Charge::owned(snapshot);
        held.reserve(snapshot_charge, site)?;
        let mut base_types = Vec::new();
        reserve(g.values().len(), BuilderCollection::Values, |n| {
            base_types.try_reserve_exact(n)
        })?;
        for meta in g.values().iter() {
            let mut shape = Vec::new();
            reserve(meta.aval.shape.len(), BuilderCollection::Values, |n| {
                shape.try_reserve_exact(n)
            })?;
            shape.extend_from_slice(&meta.aval.shape);
            base_types.push(TensorType {
                shape,
                dtype: meta.aval.dtype,
            });
        }
        Ok(BuilderAppendPlan {
            brand: self.brand,
            generation: self.generation.get(),
            base_value_count: g.values().len(),
            base_types: base_types.into_iter().collect(),
            values: Vec::new(),
            equations: Vec::new(),
            result: None,
            packed_rows,
            checked_name_bytes: 0,
            layer: self.layer.get(),
            held,
            snapshot: snapshot_charge,
        })
    }

    /// Validate an entire staged fragment without changing the live graph.
    pub fn preflight_append(
        &self,
        plan: BuilderAppendPlan,
    ) -> Result<PreparedBuilderAppend, BuilderError> {
        if plan.brand != self.brand {
            return refuse(AppendError::ForeignBuilder);
        }
        let g = self.g.borrow();
        let actual_generation = self.generation.get();
        if plan.generation != actual_generation || plan.base_value_count != g.values().len() {
            return refuse(AppendError::StalePlan {
                expected: plan.generation,
                actual: actual_generation,
            });
        }

        checked_growth(
            BuilderCollection::Values,
            g.values().len(),
            plan.values.len(),
        )?;
        checked_growth(
            BuilderCollection::Equations,
            g.eqns().len(),
            plan.equations.len(),
        )?;

        // The tables this validation keeps: a defined flag per staged value and a name map entry per
        // staged name. Transient: given back when the validation ends.
        let mut tables = HeldCharge::new(Rc::clone(&self.meter));
        let table_bytes = plus(
            &self.meter,
            AllocationSite::Staged(StagedSite::PreflightTables),
            times(
                &self.meter,
                AllocationSite::Staged(StagedSite::PreflightTables),
                plan.values.len(),
                std::mem::size_of::<bool>(),
            )?,
            times(
                &self.meter,
                AllocationSite::Staged(StagedSite::PreflightTables),
                plan.values.len(),
                std::mem::size_of::<(&str, BuilderValueNamespace)>() + std::mem::size_of::<u64>(),
            )?,
        )?;
        tables.reserve(
            Charge::owned(table_bytes),
            AllocationSite::Staged(StagedSite::PreflightTables),
        )?;

        let mut staged_inputs = 0usize;
        let mut staged_constants = 0usize;
        let mut staged_slots = 0usize;
        let mut staged_names: HashMap<std::borrow::Cow<str>, BuilderValueNamespace> =
            HashMap::new();
        reserve(plan.values.len(), BuilderCollection::NameBytes, |n| {
            staged_names.try_reserve(n)
        })?;
        for (offset, meta) in plan.values.iter().enumerate() {
            let value = plan.staged_id(offset)?;
            let namespace = staged_namespace(&plan, value, meta);
            if meta.storage != Storage::Device {
                staged_inputs = staged_inputs
                    .checked_add(1)
                    .ok_or(BuilderError::SizeOverflow {
                        collection: BuilderCollection::Inputs,
                        current: staged_inputs,
                        additional: 1,
                    })?;
                match meta.storage {
                    Storage::Const | Storage::Computed(_) | Storage::State => {
                        staged_constants =
                            checked_growth(BuilderCollection::Constants, staged_constants, 1)?;
                    }
                    Storage::Slot(_) => {
                        staged_slots = checked_growth(BuilderCollection::Slots, staged_slots, 1)?;
                    }
                    Storage::Device => {}
                }
            }
            if let Some(name) = meta.name() {
                if name.is_empty() {
                    return refuse(AppendError::EmptyName { namespace });
                }
                if let Some(existing) = staged_names.insert(name.clone(), namespace) {
                    return refuse(AppendError::NameCollision {
                        name: name.to_string(),
                        requested: namespace,
                        existing,
                    });
                }
                if let Some(existing) = live_name_namespace(&g, &name) {
                    return refuse(AppendError::NameCollision {
                        name: name.to_string(),
                        requested: namespace,
                        existing,
                    });
                }
            }
        }
        checked_growth(BuilderCollection::Inputs, g.inputs().len(), staged_inputs)?;
        checked_growth(
            BuilderCollection::Constants,
            g.consts().len(),
            staged_constants,
        )?;
        checked_growth(BuilderCollection::Slots, g.slots().len(), staged_slots)?;

        let total_values = g.values().len() + plan.values.len();
        let live_values = g.values().len();
        let mut defined: Vec<bool> = Vec::new();
        reserve(plan.values.len(), BuilderCollection::Values, |n| {
            defined.try_reserve_exact(n)
        })?;
        defined.extend(
            plan.values
                .iter()
                .map(|meta| meta.storage != Storage::Device),
        );
        for (equation, eqn) in plan.equations.iter().enumerate() {
            let operation = eqn.op.name();
            for operand in &eqn.inputs {
                let Atom::Value(value) = operand else {
                    continue;
                };
                if g.values().contains(*value) {
                    continue;
                }
                if value.index() >= total_values {
                    return Err(BuilderError::InvalidOperand {
                        equation,
                        operation,
                        value: *value,
                    });
                }
                if !defined[value.index() - live_values] {
                    return refuse(AppendError::OperandNotDefined {
                        equation,
                        operation,
                        value: *value,
                    });
                }
            }
            let mut scratch = HeldCharge::new(Rc::clone(&self.meter));
            let staged_type = |value: ValueId| {
                if g.values().contains(value) {
                    g.values().get(value).map(|meta| &meta.aval)
                } else {
                    value
                        .index()
                        .checked_sub(live_values)
                        .and_then(|offset| plan.values.get(offset))
                        .map(|meta| &meta.aval)
                }
            };
            let price = price_equation(
                &self.meter,
                AllocationSite::Staged(StagedSite::StagedInference),
                &eqn.op,
                &eqn.inputs,
                staged_type,
            )
            .map_err(|refusal| refusal.into_error(equation, operation.clone()))?;
            if eqn.out.index() < live_values || eqn.out.index() >= total_values {
                return Err(BuilderError::InvalidOperand {
                    equation,
                    operation,
                    value: eqn.out,
                });
            }
            let output_offset = eqn.out.index() - live_values;
            if defined[output_offset] {
                return refuse(AppendError::ValueRedefined {
                    equation,
                    operation,
                    value: eqn.out,
                });
            }
            let output = &plan.values[output_offset];
            if output.storage != Storage::Device {
                return refuse(AppendError::EquationResultStorage {
                    value: eqn.out,
                    storage: output.storage,
                });
            }
            scratch.reserve(
                Charge::owned(price.scratch),
                AllocationSite::Staged(StagedSite::StagedInference),
            )?;
            let in_types = clone_operand_types(&eqn.op, &eqn.inputs, equation, staged_type)?;
            let inferred = infer_equation(&eqn.op, &eqn.inputs, &in_types, equation)?;
            if inferred != output.aval {
                return refuse(AppendError::OutputTypeMismatch {
                    equation,
                    operation,
                    stored: output.aval.clone(),
                    inferred,
                });
            }
            defined[output_offset] = true;
        }
        for (offset, meta) in plan.values.iter().enumerate() {
            if meta.storage == Storage::Device && !defined[offset] {
                return refuse(AppendError::MissingDefinition {
                    value: plan.staged_id(offset)?,
                });
            }
        }
        let result = validate_append_result(&plan, g.values().len(), &defined)?;

        let accounting = BuilderAppendAccounting {
            staged_values: plan.values.len(),
            staged_equations: plan.equations.len(),
            packed_rows: plan.packed_rows,
            checked_name_bytes: plan.checked_name_bytes,
        };
        Ok(PreparedBuilderAppend {
            brand: plan.brand,
            generation: actual_generation,
            base_value_count: g.values().len(),
            accounting,
            staged_inputs,
            staged_constants,
            staged_slots,
            result,
            plan: Some(plan),
        })
    }

    /// Reserve all live collections and publish a preflighted fragment as one generation. The result is
    /// the handle of the value the plan declared as its result.
    ///
    /// The plan's staged storage was charged when it was staged; it becomes the graph's, and only the
    /// type snapshot is given back. A refused commit changes neither the graph nor the generation, and
    /// the plan keeps every charge it holds.
    pub fn commit_append(
        &self,
        prepared: &mut PreparedBuilderAppend,
    ) -> Result<Traced, BuilderError> {
        if prepared.brand != self.brand {
            return refuse(AppendError::ForeignBuilder);
        }
        if prepared.plan.is_none() {
            return refuse(AppendError::ConsumedPlan);
        }
        let actual_generation = self.generation.get();
        if prepared.generation != actual_generation {
            return refuse(AppendError::StalePlan {
                expected: prepared.generation,
                actual: actual_generation,
            });
        }
        let next_generation = actual_generation
            .checked_add(1)
            .ok_or(BuilderError::GenerationOverflow)?;
        let mut g = self.g.borrow_mut();
        // The value ids of the whole fragment fit before any of it is appended.
        if let Some(last) = prepared.accounting.staged_values.checked_sub(1)
            && g.values()
                .len()
                .checked_add(last)
                .and_then(ValueId::from_index)
                .is_none()
        {
            return Err(BuilderError::SizeOverflow {
                collection: BuilderCollection::Values,
                current: g.values().len(),
                additional: prepared.accounting.staged_values,
            });
        }
        if prepared.base_value_count != g.values().len() {
            return refuse(AppendError::StalePlan {
                expected: prepared.generation,
                actual: actual_generation,
            });
        }
        self.reserve_collection(
            prepared.accounting.staged_values,
            BuilderCollection::Values,
            |n| g.values_mut().try_reserve(n),
        )?;
        self.reserve_collection(prepared.staged_inputs, BuilderCollection::Inputs, |n| {
            g.inputs_mut().try_reserve(n)
        })?;
        self.reserve_collection(
            prepared.staged_constants,
            BuilderCollection::Constants,
            |n| g.consts_mut().try_reserve(n),
        )?;
        self.reserve_collection(prepared.staged_slots, BuilderCollection::Slots, |n| {
            g.slots_mut().try_reserve(n)
        })?;
        self.reserve_collection(
            prepared.accounting.staged_equations,
            BuilderCollection::Equations,
            |n| g.eqns_mut().try_reserve(n),
        )?;

        // Presence was checked before reservation; keep the invariant typed if this code is rearranged, and leave the
        // plan reusable when an earlier reservation fails.
        let plan = prepared.plan.take().ok_or(AppendError::ConsumedPlan)?;
        let result = prepared.result.value();
        let BuilderAppendPlan {
            values,
            equations,
            mut held,
            snapshot,
            ..
        } = plan;
        for meta in values {
            let storage = meta.storage;
            let id = g.values_mut().push(meta);
            match storage {
                Storage::Const | Storage::Computed(_) | Storage::State => {
                    g.inputs_mut().push(id);
                    g.consts_mut().push(id);
                }
                Storage::Slot(slot) => {
                    g.inputs_mut().push(id);
                    g.slots_mut().push((id, slot));
                }
                Storage::Device => {}
            }
        }
        g.eqns_mut().extend(equations);
        // The snapshot dies with the plan; the staged values and equations are the graph's now.
        held.release(snapshot);
        held.keep();
        self.generation.set(next_generation);
        Ok(self.handle(result))
    }
}
