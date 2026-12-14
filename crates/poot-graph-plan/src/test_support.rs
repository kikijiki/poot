//! Planner and GPU-target fixtures with no production caller, for the planner, executor and device tests
//! across the workspace (card 671: dead under the strict dead-pub rule, a test reference is never a use).
//!
//! ADR-0113: test-only predicates (the old `is_tiled_gemm`) had no production caller at all (production
//! routes through this crate's private `_in` twins) and were deleted. `per_eqn_plans_outside_compile`
//! reads this crate's private state (a crate-private thread-local counter) and stays beside it (ADR-0113
//! point 2).

use std::sync::Arc;

use poot_graph_ir::{Graph, MatmulPrecision};
use poot_target::{Backend, DeviceCaps};

use crate::compile::{package, run_passes};
use crate::multi_device::ResidencyPlan;
use crate::multi_device::topology::DeviceId;
use crate::planner::{OutputBuffer, plan_eqn_compiled};
use crate::staged::{
    DevicePlacement, ExpertPlacement, Partition, StagedCompileError, StagedProgram, TargetSet,
    compile_staged,
};
use crate::{
    CompileError, CompileOptions, NpuHandle, Plan, PlanError, Refusal, Target, compute_views,
};

/// What a target refuses of one graph, each equation asked on its own ([`every_refusal`]).
#[derive(Clone, Debug)]
pub struct EveryRefusal {
    /// The graph [`crate::compile`]'s passes hand the planner.
    pub graph: Graph,
    /// The equations the planner refuses, in program order.
    pub planning: Vec<Refusal>,
    /// The equations that plan and fit no region of their own, in program order; only a target whose artifacts
    /// are regions has any. A refused equation of `planning` is in no region.
    pub packaging: Vec<Refusal>,
}

/// Every equation of `g` that `target` refuses, after the passes of [`crate::compile`]. A compile stops at the
/// first refusal, which hides every other one; this plans each equation of the graph the planner receives on its
/// own, and then asks the packaging of each planned one. A matmul the AIE matrix unit refuses and that cannot stay
/// exact is listed with the planner's refusal of it. Only those two are asked: the compile's whole-program checks
/// (KV head strides, operand layouts, the state commit, value storage) are not, so an empty listing does not prove
/// the graph compiles.
///
/// # Errors
///
/// A failure of the passes or of planning that is not a refusal of one equation.
pub fn every_refusal(
    g: &Graph,
    target: &Target,
    options: &CompileOptions,
) -> Result<EveryRefusal, CompileError> {
    let graph = run_passes(g, target, options, None, true)?.outcome.graph;
    let npu = options.npu.as_ref().map(NpuHandle::lowering);
    let limits = options.limits.body();
    let views = compute_views(&graph, target);
    let mut planning = Vec::new();
    let mut plans = Vec::with_capacity(graph.eqns().len());
    for eqn in graph.eqns() {
        match plan_eqn_compiled(
            &graph,
            eqn,
            target,
            &views,
            &limits,
            npu,
            OutputBuffer::Fresh,
        ) {
            Ok(planned) => plans.push(planned.plan),
            Err(PlanError::Refused(refusal)) => {
                planning.push(*refusal);
                // No dispatch: the refused equation joins no region.
                plans.push(Plan::Graph);
            }
            Err(error) => return Err(error.into()),
        }
    }
    let mut packaging = Vec::new();
    package::group(&graph, &plans, target, npu, &mut |error| match error {
        PlanError::Refused(refusal) => {
            packaging.push(*refusal);
            Ok(())
        }
        error => Err(error.into()),
    })?;
    Ok(EveryRefusal {
        graph,
        planning,
        packaging,
    })
}

/// Kernel-body limits no fixture comes near, for a test that plans a kernel and is not about the limit.
pub fn roomy_body_limits() -> poot_kernelgen::BodyLimits {
    poot_kernelgen::BodyLimits {
        max_instructions: std::num::NonZeroUsize::new(1 << 22).unwrap(),
        max_locals: std::num::NonZeroUsize::new(1 << 18).unwrap(),
    }
}

// --- GPU-target accessors for tests --------------------------------------------------------------------------
//
// A test that builds a `Target::Gpu` fixture reads its backend and capabilities directly: it knows which arm
// it constructed. Production consumers match the enum, and the planner refuses a GPU-only lowering on an AIE
// target with `Capability::GpuOnly`; a test that reads these off an AIE target has a bug, so these panic.

/// The GPU capabilities of the GPU target fixture `target`.
pub fn gpu_caps(target: &Target) -> DeviceCaps {
    match target {
        Target::Gpu { caps, .. } => *caps,
        Target::Npu(_) => {
            panic!("{target:?} is an NPU target: it has no GPU DeviceCaps")
        }
    }
}

/// The GPU capabilities of the GPU target fixture `target`, for a test that shrinks one limit.
pub fn gpu_caps_mut(target: &mut Target) -> &mut DeviceCaps {
    match target {
        Target::Gpu { caps, .. } => caps,
        Target::Npu(_) => {
            panic!("an NPU target has no GPU DeviceCaps")
        }
    }
}

/// The GPU backend of the GPU target fixture `target`.
pub fn gpu_backend(target: &Target) -> Backend {
    match target {
        Target::Gpu { backend, .. } => *backend,
        Target::Npu(_) => {
            panic!("{target:?} is an NPU target: it has no GPU backend")
        }
    }
}

// --- The staged pipeline ----------------------------------------------------------------------------------
//
// The one place a test assembles a `compile_staged` call on a single device: the executor contract rows, the
// device lanes and the planner's own tests all compile through these, so none of them restates the partition.
// It sits here, not in `poot-executor-parity`, because the executor's and this crate's tests rank below that
// crate. A test that places a graph on several devices calls `compile_staged` with its own partition.

/// `g` through the staged pipeline on `target` alone (device 0), every expert table resident.
pub fn compile_single(
    g: &Graph,
    target: Target,
    options: &CompileOptions,
) -> Result<StagedProgram, StagedCompileError> {
    compile_placed(g, target, ExpertPlacement::AllResident, options)
}

/// [`compile_single`] with the expert tables placed by `experts`.
pub fn compile_placed(
    g: &Graph,
    target: Target,
    experts: ExpertPlacement,
    options: &CompileOptions,
) -> Result<StagedProgram, StagedCompileError> {
    let targets = TargetSet::single(DeviceId(0), target);
    compile_on(g, &targets, DeviceId(0), experts, options)
}

/// `g` through the staged pipeline on the one device `device` of `targets`.
pub fn compile_on(
    g: &Graph,
    targets: &TargetSet,
    device: DeviceId,
    experts: ExpertPlacement,
    options: &CompileOptions,
) -> Result<StagedProgram, StagedCompileError> {
    compile_one_device(g, targets, device, experts, None, options)
}

/// `g` through the staged pipeline on the one device `device` of `targets`, every expert table resident, under
/// the planned `residency` of the devices that each hold its states; `None` is the device's own choice.
pub fn compile_homed(
    g: &Graph,
    targets: &TargetSet,
    device: DeviceId,
    residency: Option<Arc<ResidencyPlan>>,
    options: &CompileOptions,
) -> Result<StagedProgram, StagedCompileError> {
    let experts = ExpertPlacement::AllResident;
    compile_one_device(g, targets, device, experts, residency, options)
}

/// The one partition a single-device helper states.
fn compile_one_device(
    g: &Graph,
    targets: &TargetSet,
    device: DeviceId,
    experts: ExpertPlacement,
    residency: Option<Arc<ResidencyPlan>>,
    options: &CompileOptions,
) -> Result<StagedProgram, StagedCompileError> {
    let partition = Partition {
        experts,
        devices: DevicePlacement::Single(device),
        residency,
    };
    compile_staged(g, targets, &partition, options)
}

/// The graph `compile` hands the planner for `g` on the GPU target `backend` with `caps`: the one preparation
/// pipeline every target runs under `policy`, for tests that assert on the prepared graph.
pub fn compiled_graph(
    g: &Graph,
    backend: Backend,
    caps: &DeviceCaps,
    policy: MatmulPrecision,
) -> Result<Graph, crate::CompileError> {
    let target = Target::Gpu {
        backend,
        caps: *caps,
    };
    let options =
        crate::CompileOptions::new(crate::CompileLimits::STANDARD).with_matmul_precision(policy);
    Ok(crate::compile(g, &target, &options)?.graph().clone())
}

/// How a [`FakeCompiledRegisters`] answers a probe.
pub type FakeVerdict = Box<
    dyn Fn(&crate::RegisterProbe) -> Result<crate::RegisterVerdict, crate::FeedbackError>
        + Send
        + Sync,
>;

/// A compiler for tests: it reports `verdict(probe)` for every probe and counts the probes it was asked.
pub struct FakeCompiledRegisters {
    /// The identity it reports.
    pub compiler: poot_target::KernelCompiler,
    /// The verdict of a probe.
    pub verdict: FakeVerdict,
    /// How many probes it compiled.
    pub compiles: std::sync::atomic::AtomicUsize,
}

impl std::fmt::Debug for FakeCompiledRegisters {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FakeCompiledRegisters")
            .field("compiler", &self.compiler)
            .finish_non_exhaustive()
    }
}

/// A fake has no emitter: what it is given for a probe is the probe's body.
impl crate::ProbeLowering for FakeCompiledRegisters {
    fn lowering(&self, probe: &crate::RegisterProbe) -> Result<String, crate::FeedbackError> {
        Ok(probe.digest().to_hex().to_string())
    }
}

impl crate::CompiledRegisters for FakeCompiledRegisters {
    fn compiler(&self) -> poot_target::KernelCompiler {
        self.compiler
    }

    fn compile(
        &self,
        probe: &crate::RegisterProbe,
    ) -> Result<crate::RegisterVerdict, crate::FeedbackError> {
        self.compiles
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        (self.verdict)(probe)
    }
}
