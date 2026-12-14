use super::*;
use crate::device::DeviceTime;
use crate::device::{CopyKernel, CopyMechanism, DeviceDispatch};
use poot_codegen::ArtifactTooLarge;
use poot_runtime_common::BufferRole;
use poot_target::Backend;
use poot_target::{BufferStorage, TargetId};
use std::num::NonZeroU64;

/// The engine's kernel table asked for `body`, as a stage load asks it.
fn kernel<D: Device>(
    engine: &mut Engine<D>,
    key: &str,
    body: &poot_kernel_ir::Body,
    max_artifact_bytes: NonZeroU64,
) -> Result<usize, ExecError> {
    engine
        .kernels
        .kernel(engine.execution.device_mut(), key, body, max_artifact_bytes)
}

/// The engine's kernel table asked for its state-copy kernel, as a stage load asks it.
fn ensure_copy_kernel<D: Device>(engine: &mut Engine<D>) -> Result<(), ExecError> {
    engine
        .kernels
        .ensure_copy_kernel(engine.execution.device_mut())
}

struct NoopDevice;

impl Device for NoopDevice {
    type Buffer = ();
    type Kernel = String;
    type Recording = ();
    type Error = std::convert::Infallible;

    fn memory_topology(&self) -> poot_target::MemoryTopology {
        poot_target::MemoryTopology::unmeasured(poot_target::MemoryDomain::Host)
    }

    fn copy_mechanism(&mut self) -> CopyMechanism<'_, std::convert::Infallible> {
        CopyMechanism::Native
    }

    fn backend_name(&self) -> &'static str {
        "fake"
    }

    fn target(&self) -> poot_graph_plan::Target {
        poot_graph_plan::Target::Gpu {
            backend: Backend::SpirvVulkan,
            caps: poot_test_util::device_caps::wgpu_rdna3_igpu(),
        }
    }
    fn memory(&self) -> Vec<(BufferRole, poot_runtime_common::MemoryCounterSnapshot)> {
        Vec::new()
    }
    fn allocate(
        &mut self,
        _role: BufferRole,
        _storage: BufferStorage,
        _elems: usize,
    ) -> Result<(), std::convert::Infallible> {
        Ok(())
    }
    fn view(&self, _buffer: &(), _storage: BufferStorage) -> Result<(), Self::Error> {
        // This fake keeps no storage: a view is the same nothing.
        Ok(())
    }
    fn buffer_elems(&self, _buffer: &()) -> usize {
        // This fake keeps no storage, so it states no bound: the length check passes every dispatch.
        usize::MAX
    }
    fn load_kernel(
        &mut self,
        key: &str,
        _kernel: poot_codegen::CompiledKernel,
    ) -> Result<String, std::convert::Infallible> {
        Ok(key.to_string())
    }
    fn begin(&mut self) -> Result<(), std::convert::Infallible> {
        Ok(())
    }
    fn dispatch(&mut self, _d: DeviceDispatch<'_, Self>) -> Result<(), std::convert::Infallible> {
        Ok(())
    }
    fn copy(
        &mut self,
        _src: &(),
        _src_offset: u64,
        _dst: &(),
    ) -> Result<(), std::convert::Infallible> {
        Ok(())
    }
    fn finish(&mut self) -> Result<(), std::convert::Infallible> {
        Ok(())
    }
    fn replay(&mut self, _recording: &()) -> Result<(), std::convert::Infallible> {
        Ok(())
    }
    fn write_with(
        &mut self,
        _dst: &(),
        _offset: usize,
        _len: usize,
        _fill: &mut dyn FnMut(std::ops::Range<usize>, &mut [u8]),
    ) -> Result<(), std::convert::Infallible> {
        Ok(())
    }
    fn read(&mut self, _src: &(), _out: &mut [u8]) -> Result<(), std::convert::Infallible> {
        Ok(())
    }
    fn synchronize(&mut self) -> Result<(), std::convert::Infallible> {
        Ok(())
    }
    fn device_time(&self) -> DeviceTime {
        DeviceTime::Unknown
    }
    fn abort(&mut self) -> Result<(), std::convert::Infallible> {
        Ok(())
    }
}

/// A device with no native buffer copy: it records the copy kernel the engine hands it.
struct KernelCopyDevice {
    offered: Vec<(TargetId, [u32; 3])>,
}

/// Where [`KernelCopyDevice`] records the kernels it is offered.
struct OfferLog<'a>(&'a mut Vec<(TargetId, [u32; 3])>);

impl crate::CopyKernelSink<std::convert::Infallible> for OfferLog<'_> {
    fn load(&mut self, kernel: CopyKernel) -> Result<(), std::convert::Infallible> {
        self.0.push((kernel.kernel().target(), kernel.workgroup()));
        Ok(())
    }
}

impl Device for KernelCopyDevice {
    type Buffer = ();
    type Kernel = String;
    type Recording = ();
    type Error = std::convert::Infallible;

    fn memory_topology(&self) -> poot_target::MemoryTopology {
        poot_target::MemoryTopology::unmeasured(poot_target::MemoryDomain::Host)
    }

    fn copy_mechanism(&mut self) -> CopyMechanism<'_, std::convert::Infallible> {
        CopyMechanism::Kernel(Box::new(OfferLog(&mut self.offered)))
    }
    fn backend_name(&self) -> &'static str {
        "fake"
    }

    fn target(&self) -> poot_graph_plan::Target {
        NoopDevice.target()
    }
    fn memory(&self) -> Vec<(BufferRole, poot_runtime_common::MemoryCounterSnapshot)> {
        Vec::new()
    }
    fn allocate(
        &mut self,
        _role: BufferRole,
        _storage: BufferStorage,
        _elems: usize,
    ) -> Result<(), std::convert::Infallible> {
        Ok(())
    }
    fn view(&self, _buffer: &(), _storage: BufferStorage) -> Result<(), Self::Error> {
        // This fake keeps no storage: a view is the same nothing.
        Ok(())
    }
    fn buffer_elems(&self, _buffer: &()) -> usize {
        usize::MAX
    }
    fn load_kernel(
        &mut self,
        key: &str,
        _kernel: poot_codegen::CompiledKernel,
    ) -> Result<String, std::convert::Infallible> {
        Ok(key.to_string())
    }
    fn begin(&mut self) -> Result<(), std::convert::Infallible> {
        Ok(())
    }
    fn dispatch(&mut self, _d: DeviceDispatch<'_, Self>) -> Result<(), std::convert::Infallible> {
        Ok(())
    }
    fn copy(
        &mut self,
        _src: &(),
        _src_offset: u64,
        _dst: &(),
    ) -> Result<(), std::convert::Infallible> {
        Ok(())
    }
    fn finish(&mut self) -> Result<(), std::convert::Infallible> {
        Ok(())
    }
    fn replay(&mut self, _recording: &()) -> Result<(), std::convert::Infallible> {
        Ok(())
    }
    fn write_with(
        &mut self,
        _dst: &(),
        _offset: usize,
        _len: usize,
        _fill: &mut dyn FnMut(std::ops::Range<usize>, &mut [u8]),
    ) -> Result<(), std::convert::Infallible> {
        Ok(())
    }
    fn read(&mut self, _src: &(), _out: &mut [u8]) -> Result<(), std::convert::Infallible> {
        Ok(())
    }
    fn synchronize(&mut self) -> Result<(), std::convert::Infallible> {
        Ok(())
    }
    fn device_time(&self) -> DeviceTime {
        DeviceTime::Unknown
    }
    fn abort(&mut self) -> Result<(), std::convert::Infallible> {
        Ok(())
    }
}

/// POOT-1235: a device that copies with a kernel is handed the engine's `copy_words` kernel, compiled for
/// its target, once however many executables load. Mutation: drop the `copy_kernel_loaded` guard in
/// `ensure_copy_kernel`; the second call offers it again and the count goes to 2.
#[test]
fn the_engine_offers_a_kernel_copy_device_its_copy_kernel_once() {
    let mut engine = Engine::new(KernelCopyDevice {
        offered: Vec::new(),
    });
    ensure_copy_kernel(&mut engine).unwrap();
    ensure_copy_kernel(&mut engine).unwrap();
    assert_eq!(
        engine.device().offered,
        [(
            TargetId::Gpu(Backend::SpirvVulkan),
            CopyKernel::body().workgroup_size
        )]
    );
}

/// POOT-1235: a device with a native buffer copy is never offered a kernel, nor does the engine compile
/// one for it. Mutation: make `ensure_copy_kernel` ignore `CopyMechanism::Native`; the engine compiles
/// and marks the kernel loaded for the native device, so `copy_kernel_loaded` is set and the row goes red.
#[test]
fn a_native_copy_device_is_never_offered_a_copy_kernel() {
    let mut engine = Engine::new(NoopDevice);
    ensure_copy_kernel(&mut engine).unwrap();
    assert!(!engine.kernels.copy_kernel_loaded);
}

/// SC-024: two equations whose planner-given display key happens to collide but whose compiled
/// bodies differ must never alias onto the same device kernel, in either insertion order.
/// Mutation (run by hand): revert `KernelTable`'s `index` key from `KernelCache::kernel_id(body)`
/// back to the display `key: &str`; the second body's `kernel()` call returns the
/// first body's index instead of compiling its own, and the row goes red.
#[test]
fn colliding_display_keys_with_different_bodies_never_alias_in_either_order() {
    let reduce_body = |cols| {
        let limits = poot_kernelgen::BodyLimits {
            max_instructions: std::num::NonZeroUsize::new(1 << 16).unwrap(),
            max_locals: std::num::NonZeroUsize::new(1 << 12).unwrap(),
        };
        poot_kernelgen::generate(
            &poot_kernelgen::KernelRequest::Row(poot_kernelgen::RowSpec::ReduceLast {
                dt: poot_kernel_ir::Ty::F32,
                op: poot_kernel_ir::BinOp::Add,
                input: poot_kernelgen::ViewOperand {
                    shape: vec![1, cols],
                    layout: poot_kernelgen::Layout::contiguous(&[1, cols]),
                },
                cols,
                init_bits: 0.0f32.to_bits(),
                numel: 1,
                workgroup: poot_kernelgen::Workgroup::Narrow,
            }),
            &poot_target::DeviceCaps::ptx_default(),
            &limits,
        )
        .unwrap()
        .body
    };
    let body_a = reduce_body(4);
    let body_b = reduce_body(8);
    assert_ne!(
        format!("{body_a:?}"),
        format!("{body_b:?}"),
        "fixture bodies must actually differ"
    );

    let mut engine = Engine::new(NoopDevice);
    let index_a = kernel(
        &mut engine,
        "shared_key",
        &body_a,
        poot_graph_plan::CompileLimits::STANDARD.max_artifact_bytes,
    )
    .unwrap();
    let index_b = kernel(
        &mut engine,
        "shared_key",
        &body_b,
        poot_graph_plan::CompileLimits::STANDARD.max_artifact_bytes,
    )
    .unwrap();
    assert_ne!(
        index_a, index_b,
        "two different bodies sharing a display key must not alias (a-then-b)"
    );

    let mut engine = Engine::new(NoopDevice);
    let index_b2 = kernel(
        &mut engine,
        "shared_key",
        &body_b,
        poot_graph_plan::CompileLimits::STANDARD.max_artifact_bytes,
    )
    .unwrap();
    let index_a2 = kernel(
        &mut engine,
        "shared_key",
        &body_a,
        poot_graph_plan::CompileLimits::STANDARD.max_artifact_bytes,
    )
    .unwrap();
    assert_ne!(
        index_a2, index_b2,
        "two different bodies sharing a display key must not alias (b-then-a)"
    );

    let index_a_again = kernel(
        &mut engine,
        "shared_key",
        &body_a,
        poot_graph_plan::CompileLimits::STANDARD.max_artifact_bytes,
    )
    .unwrap();
    assert_eq!(
        index_a_again, index_a2,
        "the same body content must still hit the cache"
    );
}

/// POOT-1068: a table bound to another backend than the engine's is refused, not shared.
/// Mutation: drop the backend comparison in `with_shared_kernels`; the engine accepts it and this row
/// goes red.
#[test]
fn a_shared_table_bound_to_another_backend_is_refused() {
    let engine = Engine::new(NoopDevice);
    let table = SharedKernels::new(TargetId::Gpu(Backend::Nvptx));
    let Err(mismatch) = engine.with_shared_kernels(table) else {
        panic!("a table for another backend must be refused");
    };
    assert_eq!(
        mismatch,
        SharedKernelsMismatch::Target {
            table: TargetId::Gpu(Backend::Nvptx),
            engine: TargetId::Gpu(Backend::SpirvVulkan),
        }
    );
}

/// POOT-1068: the artifact limit holds on a hit of the shared table too: an artifact one engine
/// resolved under a generous limit is refused to an engine whose program allows less, exactly as a
/// kernel-cache hit would be. Mutation: skip the length check on a hit in `get_or_resolve`; the second
/// engine loads the oversize artifact and this row goes red.
#[test]
fn a_shared_hit_is_checked_against_the_callers_artifact_limit() {
    let limits = poot_kernelgen::BodyLimits {
        max_instructions: std::num::NonZeroUsize::new(1 << 16).unwrap(),
        max_locals: std::num::NonZeroUsize::new(1 << 12).unwrap(),
    };
    let body = poot_kernelgen::generate(
        &poot_kernelgen::KernelRequest::Row(poot_kernelgen::RowSpec::ReduceLast {
            dt: poot_kernel_ir::Ty::F32,
            op: poot_kernel_ir::BinOp::Add,
            input: poot_kernelgen::ViewOperand {
                shape: vec![1, 4],
                layout: poot_kernelgen::Layout::contiguous(&[1, 4]),
            },
            cols: 4,
            init_bits: 0.0f32.to_bits(),
            numel: 1,
            workgroup: poot_kernelgen::Workgroup::Narrow,
        }),
        &poot_target::DeviceCaps::ptx_default(),
        &limits,
    )
    .unwrap()
    .body;
    let table = SharedKernels::new(TargetId::Gpu(Backend::SpirvVulkan));
    let mut first = Engine::new(NoopDevice)
        .with_shared_kernels(table.clone())
        .unwrap();
    kernel(
        &mut first,
        "limit",
        &body,
        poot_graph_plan::CompileLimits::STANDARD.max_artifact_bytes,
    )
    .unwrap();
    assert_eq!(first.kernels.resolved(), 1);
    let mut second = Engine::new(NoopDevice).with_shared_kernels(table).unwrap();
    let tiny = NonZeroU64::new(1).unwrap();
    let ExecError::Load(load) = kernel(&mut second, "limit", &body, tiny).unwrap_err() else {
        panic!("expected a load error");
    };
    assert!(
        matches!(
            *load,
            DeviceLoadError::Codegen {
                source: poot_codegen::CodegenError::ArtifactTooLarge(ArtifactTooLarge {
                    limit: 1,
                    ..
                }),
                ..
            }
        ),
        "{load:?}"
    );
    assert_eq!(second.kernels.resolved(), 0, "the hit resolved nothing");
}
