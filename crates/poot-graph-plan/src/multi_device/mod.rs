//! Card 360: what the multi-device planner knows about devices (planner half).
//!
//! A device is a caller-assigned [`DeviceId`] with a compile target and usable bytes
//! ([`topology`]), and each memory domain must fit what it holds ([`accounting`]). The values that cross
//! devices within a step are [`crate::staged::Transfer`]s, which `compile_staged` derives from the stage cut
//! and the captured coordinator in `poot-executor` runs, each over its route. Which pairs of devices copy
//! values to one another is stated by the target set ([`crate::staged::TargetSet::peers`]); between any
//! other pair a value goes through host memory, which a staged handoff may and a stage cut of a model may
//! not. The state that outlives a step is placed once per executable ([`residency`]), and two devices
//! exchange its rows as their memory topologies allow ([`exchange`]).

pub mod accounting;
pub mod exchange;
pub mod residency;
pub mod topology;

pub use accounting::{
    AccountingError, AdmittedDevice, ByteCategories, CapacityUnknown, admit_capacity,
};
pub use exchange::{
    ReaderOrdering, Route, RouteCost, SharedCost, StateExchange, UnknownCost, state_exchange,
};
pub use residency::{
    Allocation, ExchangeReason, Handoff, Home, HomeId, HomeMismatch, ResidencyPlan,
    ResidencyPlanError, SharedExchange, StateForm, StateHomes, StoredState, plan_residency,
};
pub use topology::{DeviceId, DeviceSpec, DomainKey, TopologyError, validate_distinct_devices};

#[cfg(test)]
pub(crate) mod tests;
