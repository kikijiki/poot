//! Step 1 of [`super::compile_staged`]: which device each stage runs on and, when the stages sit on
//! distinct devices, what that placement costs: whether the devices can carry the values that cross
//! them, and the bytes each device must fit.
//!
//! Everything here is host-only planning. A placement the target set cannot carry is refused before a
//! stage is compiled, so no device is touched.

use crate::refusal::RefusalDtypes;
use std::collections::{BTreeMap, HashMap, HashSet};

use poot_graph_ir::{Atom, ComputedConst, Graph, Storage, TensorType, ValueId};

use super::{
    DeviceId, DevicePlacement, Partition, StageId, StagedCompileError, TargetSet, Transfer,
};
use crate::multi_device::accounting::value_bytes;
use crate::multi_device::{AdmittedDevice, ByteCategories, DomainKey, admit_capacity};
use crate::passes::BoundaryDescriptor;
use crate::predicates::GraphTables;
use crate::{Capability, Program, Refusal, Target};

/// What the partition asked for that this slice cannot do.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnsupportedPartition {
    /// Experts paged through a pool on stages that sit on distinct devices: a sync point reads one
    /// device's ids and writes that device's pool.
    PooledAcrossDevices,
    /// A hosted gather whose ids the device computes on stages that sit on distinct devices, or on a
    /// tensor-parallel group: the sync reads one device's ids and writes that device's rows.
    HostedIndexAcrossDevices,
    /// A planned residency on a pipeline or a tensor-parallel placement, whose stages each hold only their
    /// own layers' states or their own rank's share of them: the plan gives each device the whole of every
    /// state.
    PlannedResidencyOverDividedState,
}

/// The device and target one stage runs on.
#[derive(Clone, Copy)]
pub(super) struct StagePlacement {
    pub(super) device: DeviceId,
    pub(super) target: Target,
}

/// One entry per stage, in stage order, and the layer cuts between them (none for a single stage).
pub(crate) struct Placement {
    pub(super) stages: Vec<StagePlacement>,
    pub(super) after_layers: Vec<usize>,
}

impl Placement {
    /// Stage `i` on `devices[i]`, each with its target in `targets`.
    pub(crate) fn on(
        targets: &TargetSet,
        devices: Vec<DeviceId>,
        after_layers: Vec<usize>,
    ) -> Result<Self, StagedCompileError> {
        let stages = devices
            .into_iter()
            .map(|device| {
                targets
                    .devices()
                    .iter()
                    .find(|(id, _)| *id == device)
                    .map(|(_, target)| StagePlacement {
                        device,
                        target: *target,
                    })
                    .ok_or(StagedCompileError::UnknownDevice(device))
            })
            .collect::<Result<_, _>>()?;
        Ok(Self {
            stages,
            after_layers,
        })
    }

    /// Stage a pool's sync cuts add to a single-device program run on that device: pad the placement to
    /// `count` stages with the last one's device and target. A pipeline across devices never pools
    /// (`compile_staged` refuses it), so every stage shares one placement.
    pub(super) fn extend_to(&mut self, count: usize) {
        if let Some(&last) = self.stages.last() {
            self.stages.resize(count.max(self.stages.len()), last);
        }
    }

    /// Whether the stages name more than one distinct device.
    pub(super) fn spans_devices(&self) -> bool {
        self.stages
            .iter()
            .any(|stage| stage.device != self.stages[0].device)
    }

    /// Each distinct device once, in first-use order, with its target.
    fn distinct_devices(&self) -> Vec<&StagePlacement> {
        let mut seen = HashSet::new();
        self.stages
            .iter()
            .filter(|stage| seen.insert(stage.device))
            .collect()
    }
}

pub(super) fn resolve(
    targets: &TargetSet,
    partition: &Partition,
) -> Result<Placement, StagedCompileError> {
    let (devices, after_layers) = match &partition.devices {
        DevicePlacement::Single(device) => (vec![*device], Vec::new()),
        // One entry per rank: the stages of a tensor-parallel program are placed after the sharding
        // pass has said which rank each one is.
        DevicePlacement::Tensor { devices, .. } => (devices.clone(), Vec::new()),
        DevicePlacement::Pipeline {
            after_layers,
            devices,
        } => {
            let stages = after_layers.len() + 1;
            if devices.len() != stages {
                return Err(StagedCompileError::DeviceCount {
                    cuts: after_layers.len(),
                    stages,
                    devices: devices.len(),
                });
            }
            (devices.clone(), after_layers.clone())
        }
    };
    Placement::on(targets, devices, after_layers)
}

/// The values that cross devices, refused with [`Capability::PeerCopy`] when the devices of `targets`
/// carry none. The refusal names the first boundary value that crosses. It depends on which devices a
/// value crosses, not on how many bytes, so it comes before any stage is compiled. The cuts of a
/// tensor-parallel program are the collectives lowered to exchanges, so its refusal is the same one.
pub(super) fn admit_peer_copies(
    adapted: &Graph,
    boundaries: &[BoundaryDescriptor],
    placement: &Placement,
    targets: &TargetSet,
) -> Result<(), StagedCompileError> {
    if targets.peer_copies() {
        return Ok(());
    }
    let device_of = |stage: usize| placement.stages[stage].device;
    let Some(boundary) = boundaries.iter().find(|boundary| {
        boundary
            .consuming_stages
            .iter()
            .any(|&consumer| device_of(consumer) != device_of(boundary.producing_stage))
    }) else {
        return Ok(());
    };
    let eqn = adapted
        .eqns()
        .iter()
        .find(|eqn| eqn.out == boundary.id.0)
        .expect("a boundary value is an equation result of the uncut graph");
    Err(StagedCompileError::Refused(Box::new(Refusal {
        eqn: eqn.out,
        op: eqn.op.clone(),
        dtypes: RefusalDtypes::of(GraphTables::from(adapted), eqn),
        target: placement.stages[boundary.producing_stage].target.id(),
        missing: Capability::PeerCopy,
    })))
}

/// The named constants `g`'s equations read, with their types, in first-read order.
fn read_weights(g: &Graph) -> Vec<(String, TensorType)> {
    let read: HashSet<ValueId> = g
        .eqns()
        .iter()
        .flat_map(|eqn| &eqn.inputs)
        .filter_map(|operand| match operand {
            Atom::Value(value) => Some(*value),
            Atom::Lit(_) => None,
        })
        .collect();
    g.consts()
        .iter()
        .copied()
        .filter(|value| read.contains(value))
        .filter_map(|value| {
            let meta = g.meta(value);
            match (&meta.storage, meta.name()) {
                (Storage::Const, Some(name)) => Some((name.into_owned(), meta.aval.clone())),
                _ => None,
            }
        })
        .collect()
}

/// A weight is one store key, and every device that reads it holds the same tensor: two stages that bind
/// one key to tensors of different types are refused.
///
/// The stage graphs are read, not the compiled programs: `legalize` renames an oversized constant to
/// `{name}.chunk{n}`, so keys read back from a program are not the store's.
pub(super) fn check_shared_weights(stage_graphs: &[&Graph]) -> Result<(), StagedCompileError> {
    let mut bound: HashMap<String, TensorType> = HashMap::new();
    for graph in stage_graphs {
        for (key, aval) in read_weights(graph) {
            match bound.get(&key) {
                Some(first) if *first != aval => {
                    return Err(StagedCompileError::WeightTypeConflict {
                        key,
                        first: Box::new(first.clone()),
                        second: Box::new(aval),
                    });
                }
                Some(_) => {}
                None => {
                    bound.insert(key, aval);
                }
            }
        }
    }
    Ok(())
}

/// What two stages on one device share one buffer of: a store key, or a computed constant's payload. A
/// constant with no key is local to its stage, so it is never merged with another stage's.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum SharedBuffer {
    Key(String),
    Computed(ComputedConst),
    Local(StageId, ValueId),
}

/// The bytes each distinct device holds for `stages` and the transfers between them: unique weights and
/// computed constants (a store key a device's stages share is one buffer), carried state, every stage's
/// retained arena, the stage inputs that are not boundary values, and the boundary buffers a transfer
/// delivers.
pub(super) fn device_footprints(
    stages: &[(StageId, DeviceId, Program)],
    transfers: &[Transfer],
    links: &[super::Link],
) -> BTreeMap<DeviceId, ByteCategories> {
    let mut usage: BTreeMap<DeviceId, ByteCategories> = BTreeMap::new();
    let mut shared: HashSet<(DeviceId, SharedBuffer)> = HashSet::new();
    for (stage, device, program) in stages {
        let graph = program.graph();
        let boundary_inputs: HashSet<ValueId> = links
            .iter()
            .map(|link| (link.id, link.to))
            .chain(transfers.iter().map(|transfer| (transfer.id, transfer.to)))
            .filter(|(_, to)| to == stage)
            .filter_map(|(id, _)| program.boundary_input(id))
            .collect();
        let mut categories = usage.get(device).copied().unwrap_or_default();
        for &input in graph.inputs() {
            let meta = graph.meta(input);
            let bytes = value_bytes(
                &meta.aval,
                program.storage().storage(input).buffer_storage(),
            );
            match meta.storage {
                Storage::Const => {
                    let key = match meta.name() {
                        Some(name) => SharedBuffer::Key(name.into_owned()),
                        None => SharedBuffer::Local(*stage, input),
                    };
                    if shared.insert((*device, key)) {
                        categories.dense_constants =
                            categories.dense_constants.saturating_add(bytes);
                    }
                }
                Storage::Computed(computed) => {
                    if shared.insert((*device, SharedBuffer::Computed(computed))) {
                        categories.dense_constants =
                            categories.dense_constants.saturating_add(bytes);
                    }
                }
                Storage::State => categories.state = categories.state.saturating_add(bytes),
                Storage::Slot(_) | Storage::Device => {
                    if !boundary_inputs.contains(&input) {
                        categories.activations = categories.activations.saturating_add(bytes);
                    }
                }
            }
        }
        usage.insert(*device, categories);
    }
    // One arena per device: its stages run in turn and share the buffers of values that are dead between them.
    let mut arenas: BTreeMap<DeviceId, Vec<&crate::BufferPlan>> = BTreeMap::new();
    for (_, device, program) in stages {
        arenas
            .entry(*device)
            .or_default()
            .push(program.buffer_plan());
    }
    for (device, plans) in arenas {
        let categories = usage.entry(device).or_default();
        categories.activations = categories
            .activations
            .saturating_add(crate::EntryArena::plan(plans).bytes() as u64);
    }
    for transfer in transfers {
        let (_, device, _) = &stages[transfer.to.0 as usize];
        let categories = usage.entry(*device).or_default();
        categories.communication = categories.communication.saturating_add(transfer.bytes);
    }
    usage
}

/// The memory domain of a device of a program that spans several.
fn domain_of(targets: &TargetSet, device: DeviceId) -> DomainKey {
    targets
        .domain_key(device)
        .expect("a placement names devices of the target set")
}

/// What each memory domain holds of `per_device`: the sum over its devices, each of which allocates its own
/// buffers, the weights two devices of one memory both read included.
pub(super) fn domain_footprints(
    targets: &TargetSet,
    per_device: &BTreeMap<DeviceId, ByteCategories>,
) -> BTreeMap<DomainKey, ByteCategories> {
    let mut domains: BTreeMap<DomainKey, ByteCategories> = BTreeMap::new();
    for (device, categories) in per_device {
        domains
            .entry(domain_of(targets, *device))
            .or_default()
            .absorb(categories);
    }
    domains
}

/// Admit each memory domain's footprint against its capacity, and each device's own against its budget
/// ([`admit_capacity`]). A device with no known budget is refused: an unknown budget is never an unlimited one.
pub(super) fn admit_domains(
    targets: &TargetSet,
    placement: &Placement,
    domains: &BTreeMap<DomainKey, ByteCategories>,
    per_device: &BTreeMap<DeviceId, ByteCategories>,
) -> Result<(), StagedCompileError> {
    let admitted: BTreeMap<DeviceId, AdmittedDevice> = placement
        .distinct_devices()
        .into_iter()
        .map(|stage| {
            AdmittedDevice::of(targets, stage.device, &stage.target)
                .map(|admitted| (stage.device, admitted))
                .ok_or(StagedCompileError::UnknownBudget(stage.device))
        })
        .collect::<Result<_, _>>()?;
    admit_capacity(&admitted, domains, per_device).map_err(StagedCompileError::Capacity)
}

#[cfg(test)]
mod tests;
