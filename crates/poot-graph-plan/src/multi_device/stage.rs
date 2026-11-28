//! Stage boundaries: ADR-0099 S2's boundary-to-communication builder.
//!
//! A stage split (ADR-0099 S2, `split_stages`) hands over one
//! [`BoundaryDescriptor`] per value that crosses a stage cut, plus one graph per stage. This module
//! turns those descriptors and a device placement (one device per stage) into Card 360
//! [`CommunicationRow`]s and the opaque compute-node ids the rows depend on. It never reads a
//! tensor, a dtype, or a model name: every size comes from the descriptor, every device from the
//! placement.
//!
//! Plan-node ids are a pure function of the placement and the descriptor order, so the same split
//! and placement always produce the same ids (what a replay contract's cache identity needs):
//! stage `s` is [`PlanNodeId`]`(`s`)`, and row `j` is [`PlanNodeId`]`(`stage count + j`)`.

use poot_graph_ir::{BoundaryId, RedOp};

use super::communication::{CommunicationPlan, CommunicationRow, PlanNodeId};
use super::topology::DeviceId;
use crate::CollectiveKind;
use crate::passes::BoundaryDescriptor;

/// The plan shape of one stage split: an opaque compute node per stage, in stage order, the boundary
/// transfer rows, and which boundary hop each transfer row carries.
///
/// Each stage node is the id the stage's compute is ordered by; the rows order the transfers between
/// those nodes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct StagePlan {
    pub stage_nodes: Vec<PlanNodeId>,
    pub communication: CommunicationPlan,
    /// One entry per transfer row, in row order: the boundary value the row carries and the stage pair
    /// it joins.
    pub transfers: Vec<StageTransfer>,
}

/// One boundary hop that crosses devices and the [`PlanNodeId`] of the row that carries it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct StageTransfer {
    pub boundary: BoundaryId,
    pub producing_stage: usize,
    pub consuming_stage: usize,
    pub row: PlanNodeId,
}

/// Typed failure of `plan_stage_communication`.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum StagePlanError {
    /// A stage has no device in the placement.
    #[error("stage {stage} has no device in a placement of {count}")]
    StageUnplaced {
        /// The stage index.
        stage: usize,
        /// How many devices the placement has.
        count: usize,
    },
    /// The plan needs more nodes than a `u32` plan node id can number.
    #[error("the stage plan needs {nodes} plan nodes, more than u32::MAX can carry")]
    PlanNodeIdOverflow {
        /// The node count the plan needs.
        nodes: usize,
    },
}

/// Build one transfer row per boundary hop from `boundaries` under `stage_devices`.
///
/// `stage_devices[stage]` is that stage's device. A hop whose two stages sit on the same device is
/// local and builds no row. Every other hop becomes one [`CollectiveKind::PointToPoint`] row with
/// `byte_len` carried from the descriptor, the producing stage as its `producers` entry, and the
/// consuming stage as its `consumers` entry. A linear pipeline split gives one consumer per boundary
/// value, so it gives one row per boundary value; a value read by two later stages builds one row
/// per hop, because a `PointToPoint` row has exactly `[from, to]` participants.
pub(crate) fn plan_stage_communication(
    boundaries: &[BoundaryDescriptor],
    stage_devices: &[DeviceId],
) -> Result<StagePlan, StagePlanError> {
    let mut stage_nodes = Vec::with_capacity(stage_devices.len());
    for stage in 0..stage_devices.len() {
        stage_nodes.push(plan_node_id(stage)?);
    }

    let mut rows = Vec::new();
    let mut transfers = Vec::new();
    for boundary in boundaries {
        let from = device_of(stage_devices, boundary.producing_stage)?;
        for &consumer in &boundary.consuming_stages {
            let to = device_of(stage_devices, consumer)?;
            if from == to {
                continue;
            }
            let row = plan_node_id(stage_devices.len() + rows.len())?;
            rows.push(CommunicationRow {
                id: row,
                kind: CollectiveKind::PointToPoint,
                op: RedOp::Sum,
                participants: vec![from, to],
                byte_len: boundary.byte_len,
                temp_bytes: 0,
                producers: vec![stage_nodes[boundary.producing_stage]],
                consumers: vec![stage_nodes[consumer]],
                #[cfg(any(test, feature = "test-support"))]
                route_counts: Vec::new(),
            });
            transfers.push(StageTransfer {
                boundary: boundary.id,
                producing_stage: boundary.producing_stage,
                consuming_stage: consumer,
                row,
            });
        }
    }

    Ok(StagePlan {
        stage_nodes,
        communication: CommunicationPlan { rows },
        transfers,
    })
}

fn plan_node_id(index: usize) -> Result<PlanNodeId, StagePlanError> {
    u32::try_from(index)
        .map(PlanNodeId)
        .map_err(|_| StagePlanError::PlanNodeIdOverflow {
            nodes: index.saturating_add(1),
        })
}

fn device_of(stage_devices: &[DeviceId], stage: usize) -> Result<DeviceId, StagePlanError> {
    stage_devices
        .get(stage)
        .copied()
        .ok_or(StagePlanError::StageUnplaced {
            stage,
            count: stage_devices.len(),
        })
}
