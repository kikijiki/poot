//! Card 360: what the multi-device planner knows about devices (planner half).
//!
//! A device is a caller-assigned [`DeviceId`] with a compile target and usable bytes
//! ([`topology`]), and each memory domain must fit what it holds ([`accounting`]). The values that cross
//! devices within a step are [`crate::staged::Transfer`]s, which `compile_staged` derives from the stage cut
//! and the captured coordinator in `poot-executor` runs. Whether two devices can carry a transfer at all is
//! one property of the target set ([`crate::staged::TargetSet::with_peer_copies`]), which only a group
//! of devices with collectives states. The state that outlives a step is placed once per executable
//! ([`residency`]), and two devices exchange its rows as their memory topologies allow ([`exchange`]).

pub mod accounting;
pub mod exchange;
pub mod residency;
pub mod topology;

pub use accounting::{AccountingError, AdmittedDevice, ByteCategories, admit_capacity};
pub use exchange::{ReaderOrdering, Route, RouteCost, StateExchange, UnknownCost, state_exchange};
pub use residency::{
    Allocation, ExchangeReason, Handoff, Home, HomeId, ResidencyPlan, ResidencyPlanError,
    StateHomes, StoredState, plan_residency,
};
pub use topology::{DeviceId, DeviceSpec, DomainKey, TopologyError, validate_distinct_devices};

#[cfg(test)]
pub(crate) mod tests;
