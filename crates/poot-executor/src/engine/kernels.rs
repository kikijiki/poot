//! The kernels an engine loaded on its device, how it compiles them, and what its device brings to a compile.

use crate::device::{CopyKernel, CopyMechanism, Device, LaunchKind};
use crate::engine::device_error;
use crate::error::{DeviceLoadError, ExecError, TargetMismatch};
use crate::shared_kernels::{SharedKernels, SharedKernelsMismatch};
use poot_codegen::CompiledKernel;
use poot_graph_plan::{CompileLimits, Program, Region, RegisterFeedback, Target};
use poot_kernel_ir::Body;
use poot_target::TargetId;
use std::collections::HashMap;
use std::num::NonZeroU64;

/// The engine's kernel table: every kernel it loaded, found again by what it was compiled from, and the
/// compiler state that produces them.
pub(super) struct KernelTable<D: Device> {
    /// The loaded kernels; a step names one by its index.
    loaded: Vec<D::Kernel>,
    /// Keyed by the compiled `Body`'s own content fingerprint (`KernelCache::kernel_id`, Card 656), never
    /// the planner's display `key` string: two equations can share a display key while compiling to
    /// different bodies (SC-024), and a string-keyed fast path here would alias the second one onto
    /// the first's kernel before ever reaching `cache`'s own content-keyed lookup below.
    index: HashMap<poot_codegen::KernelId, usize>,
    /// The regions this table loaded, by the identity the device's [`crate::RegionLoader`] gave each artifact,
    /// mapping to its loaded kernel index. Each dispatch still takes the [`LaunchKind`] `compile_region` built
    /// for its own region, because two regions (for example, two step widths of a chunked contraction) can
    /// share one linked artifact while carrying different host chunk-loop metadata. Empty for a device that
    /// runs per-equation kernels.
    regions: HashMap<String, usize>,
    cache: Option<poot_codegen::KernelCache>,
    /// The register feedback built for each artifact limit a compile asked under ([`Self::register_feedback`]): one
    /// per limit for the engine's life, so the verdicts a feedback keeps in memory (a cache with no directory) are
    /// asked once, not once per compile.
    register_feedback: std::sync::Mutex<Vec<(NonZeroU64, RegisterFeedback)>>,
    /// The facts of the device a planning engine plans for ([`crate::Engine::planning_for`]): its recording
    /// device has no compiler, so the real device's facts stand in. `None` for an engine over a real device.
    planned_facts: Option<poot_graph_plan::DeviceFacts>,
    /// Artifacts shared with the other engines of one planning pass; `None` for an executing engine,
    /// which keeps no artifact bytes beyond the kernel it loads.
    shared: Option<SharedKernels>,
    /// Kernels resolved through `cache` ([`crate::ExecutorStats::kernels_resolved`]).
    resolved: u64,
    /// Whether the device already holds its state-copy kernel ([`CopyMechanism::Kernel`]); always false
    /// for a device that copies natively.
    pub(super) copy_kernel_loaded: bool,
}

impl<D: Device> KernelTable<D> {
    /// An empty table for a device of `target`.
    pub(super) fn new(target: TargetId) -> Self {
        Self {
            loaded: Vec::new(),
            index: HashMap::new(),
            regions: HashMap::new(),
            // A target whose artifacts are not compiled kernel bodies (an Intel NPU's vendor graphs) has no
            // kernel cache; a per-equation kernel asked of such an engine is a typed `DeviceLoadError`.
            cache: poot_codegen::CodegenTarget::try_from(target)
                .ok()
                .map(poot_codegen::KernelCache::open),
            register_feedback: std::sync::Mutex::new(Vec::new()),
            planned_facts: None,
            shared: None,
            resolved: 0,
            copy_kernel_loaded: false,
        }
    }

    /// Resolve kernels through `kernels`, shared with the other engines built over it.
    pub(super) fn share(
        &mut self,
        kernels: SharedKernels,
        engine: TargetId,
    ) -> Result<(), SharedKernelsMismatch> {
        // The table holds byte artifacts; an AIE kernel is a linked artifact that never enters it.
        if let TargetId::Aie(_) = engine {
            return Err(SharedKernelsMismatch::LinkedArtifacts { engine });
        }
        if kernels.target() != engine {
            return Err(SharedKernelsMismatch::Target {
                table: kernels.target(),
                engine,
            });
        }
        self.shared = Some(kernels);
        Ok(())
    }

    /// The loaded kernels, indexed as [`Self::kernel`] and [`Self::region_kernel`] number them.
    pub(super) fn loaded(&self) -> &[D::Kernel] {
        &self.loaded
    }

    /// Kernels this table resolved, once per distinct kernel.
    pub(super) fn resolved(&self) -> u64 {
        self.resolved
    }

    /// Artifacts this engine's kernel cache (register-probe lowers included) built by running the compiler.
    pub(super) fn artifact_builds(&self) -> Option<u64> {
        self.cache.as_ref().map(poot_codegen::KernelCache::builds)
    }

    /// Whether this engine has an enabled on-disk kernel artifact cache.
    pub(super) fn artifact_cache_enabled(&self) -> bool {
        self.cache
            .as_ref()
            .is_some_and(|cache| cache.dir().is_some())
    }

    /// The planner's compile feedback from this engine's device, if its compiler can be asked (POOT-1505): the engine
    /// lowers each probe through its own kernel cache, the device compiles the kernel and reports its registers.
    fn register_feedback(
        &self,
        device: &D,
        max_artifact_bytes: NonZeroU64,
    ) -> Option<RegisterFeedback> {
        let mut built = self
            .register_feedback
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some((_, feedback)) = built.iter().find(|(limit, _)| *limit == max_artifact_bytes) {
            return Some(feedback.clone());
        }
        let registers = device.kernel_registers()?;
        let kernels = self.cache.clone()?;
        let feedback =
            crate::kernel_registers::register_feedback(registers, kernels, max_artifact_bytes);
        built.push((max_artifact_bytes, feedback.clone()));
        Some(feedback)
    }

    /// Plan for a device whose compile facts are `facts` in place of this table's own device.
    pub(super) fn plan_for(&mut self, facts: poot_graph_plan::DeviceFacts) {
        self.planned_facts = Some(facts);
    }

    /// What `device` brings to a compile under `limits` ([`crate::Executor::device_options`]).
    pub(super) fn facts(&self, device: &D, limits: CompileLimits) -> poot_graph_plan::DeviceFacts {
        if let Some(facts) = &self.planned_facts {
            return facts.clone();
        }
        poot_graph_plan::DeviceFacts {
            npu: device.region_loader().map(|loader| loader.lowering()),
            register_feedback: self.register_feedback(device, limits.max_artifact_bytes),
        }
    }

    /// `body` compiled for `target`, resolved through the kernel cache (the shared table when
    /// the engine has one). `key` names it in a refusal.
    fn compile(
        &mut self,
        target: TargetId,
        key: &str,
        body: &Body,
        max_artifact_bytes: NonZeroU64,
    ) -> Result<CompiledKernel, ExecError> {
        let cache = kernel_cache_of(&self.cache, target)?;
        let id = cache.kernel_id(body);
        let resolve = || cache.load_or_compile(body, max_artifact_bytes);
        let codegen_error = |source| DeviceLoadError::Codegen {
            key: key.to_string(),
            source,
        };
        let artifact = match &self.shared {
            Some(shared) => {
                let (artifact, resolved) = shared
                    .get_or_resolve(id, max_artifact_bytes, resolve)
                    .map_err(codegen_error)?;
                self.resolved += u64::from(resolved);
                artifact
            }
            None => {
                self.resolved += 1;
                resolve().map_err(codegen_error)?
            }
        };
        Ok(
            poot_codegen::kernel_handle(body, &artifact).map_err(|source| {
                DeviceLoadError::KernelArtifact {
                    key: key.to_string(),
                    source,
                }
            })?,
        )
    }

    /// Give a device that copies with a kernel ([`CopyMechanism::Kernel`]) its [`CopyKernel`], compiled for
    /// its target like any plan kernel, the first time an executable is loaded on it; a device that copies
    /// natively is left alone. Every `copy` the engine records is after a load, so the kernel is there.
    pub(super) fn ensure_copy_kernel(&mut self, device: &mut D) -> Result<(), ExecError> {
        if self.copy_kernel_loaded || matches!(device.copy_mechanism(), CopyMechanism::Native) {
            return Ok(());
        }
        let target = device.target();
        let Target::Gpu { .. } = target else {
            return Err(DeviceLoadError::from(TargetMismatch::NoThreadGrid {
                device: Box::new(target),
            })
            .into());
        };
        let compiled = self.compile(
            target.id(),
            "state_copy",
            CopyKernel::body(),
            poot_graph_plan::CompileLimits::STANDARD.max_artifact_bytes,
        )?;
        let label = device.backend_name();
        if let CopyMechanism::Kernel(mut sink) = device.copy_mechanism() {
            sink.load(CopyKernel::new(compiled))
                .map_err(device_error(label))?;
        }
        self.copy_kernel_loaded = true;
        Ok(())
    }

    /// Kernel index for `body`, compiling it for this device's target on first use (Card 656: the full
    /// verified `Body` is the cache's identity, not a display key - `index` itself keys on
    /// `KernelCache::kernel_id(body)`'s content fingerprint, so two equations sharing a planner `key`
    /// string but compiling to different bodies never collide here, before `cache`'s own
    /// content-keyed lookup ever runs). `key` is used only as the device's debug label.
    pub(super) fn kernel(
        &mut self,
        device: &mut D,
        key: &str,
        body: &Body,
        max_artifact_bytes: NonZeroU64,
    ) -> Result<usize, ExecError> {
        let target = device.target().id();
        let id = kernel_cache_of(&self.cache, target)?.kernel_id(body);
        if let Some(&index) = self.index.get(&id) {
            return Ok(index);
        }
        let compiled = self.compile(target, key, body, max_artifact_bytes)?;
        let label = device.backend_name();
        let kernel = device
            .load_kernel(key, compiled)
            .map_err(device_error(label))?;
        self.loaded.push(kernel);
        let index = self.loaded.len() - 1;
        self.index.insert(id, index);
        Ok(index)
    }

    /// Kernel index and launch for `region` of `program`, compiled by the device's [`crate::RegionLoader`] and loaded
    /// on first use. Every refusal is a typed [`DeviceLoadError`] naming the region; nothing is loaded on any of
    /// them.
    pub(super) fn region_kernel(
        &mut self,
        device: &mut D,
        program: &Program,
        region: &Region,
        max_artifact_bytes: NonZeroU64,
    ) -> Result<(usize, LaunchKind), ExecError> {
        let members = region.members();
        let key = format!("region[{}..{}]", members.start, members.end);
        let target = device.target();
        let loader = device.region_loader().ok_or_else(|| {
            DeviceLoadError::from(TargetMismatch::NoRegionLoader {
                device: Box::new(target),
            })
        })?;
        let compiled = loader
            .compile_region(program, region, max_artifact_bytes)
            .map_err(|source| DeviceLoadError::Region {
                key: key.clone(),
                source,
            })?;
        if let Some(&index) = self.regions.get(&compiled.identity) {
            return Ok((index, compiled.launch));
        }
        let label = device.backend_name();
        let kernel = device
            .load_kernel(&key, compiled.kernel)
            .map_err(device_error(label))?;
        self.resolved += 1;
        self.loaded.push(kernel);
        let index = self.loaded.len() - 1;
        self.regions.insert(compiled.identity, index);
        Ok((index, compiled.launch))
    }
}

/// The cache of compiled kernel bodies, for a target whose kernels are bodies.
fn kernel_cache_of(
    cache: &Option<poot_codegen::KernelCache>,
    target: TargetId,
) -> Result<&poot_codegen::KernelCache, DeviceLoadError> {
    cache
        .as_ref()
        .ok_or(DeviceLoadError::NoKernelBodies { target })
}
