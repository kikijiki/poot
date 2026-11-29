use super::*;
use crate::device::DeviceTime;
use crate::device::{CopyMechanism, DeviceDispatch};
use crate::engine::alloc::allocate_native;
use poot_runtime_common::BufferRole;
use poot_target::Backend;
use poot_target::BufferStorage;

/// Records every `elems` a call actually reached `Device::allocate` with (never recomputes one).
#[derive(Default)]
struct RecordingDevice {
    seen_elems: Vec<usize>,
}

impl Device for RecordingDevice {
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
        elems: usize,
    ) -> Result<(), std::convert::Infallible> {
        self.seen_elems.push(elems);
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

/// Review F3: `BufferPlan::slots()` hands out a packed slot's already native device-element count
/// (e.g. 4 `u32` words for 8 packed BF16 logical elements) - `load_entry`'s arena loop must pass
/// that straight to `Device::allocate`, never back through `Self::allocate`'s own
/// `BufferStorage::device_elems` conversion, which would halve it again. Mutation: call
/// `allocate(device, role, storage, elems)` here instead of `allocate_native` (as
/// `load_entry` did before this fix) - `RecordingDevice` then observes `2`, not the slot's own `4`,
/// and the row goes red.
#[test]
fn arena_slot_native_elems_reach_device_allocate_unconverted() {
    let mut engine = Engine::new(RecordingDevice::default());
    let packed = BufferStorage::bf16_packed();
    let slot_native_elems = 4usize;

    allocate_native(
        engine.execution.device_mut(),
        "slot",
        BufferRole::Activation,
        packed,
        slot_native_elems,
    )
    .unwrap();

    assert_eq!(
        engine.device().seen_elems,
        vec![slot_native_elems],
        "a packed arena slot's own native element count must reach Device::allocate unconverted, \
         not BufferStorage::device_elems applied to it a second time"
    );
}
