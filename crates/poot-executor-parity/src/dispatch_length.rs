//! POOT-1205: the engine refuses a dispatch whose asserted length exceeds the buffer bound to it, before
//! any device sees the dispatch, on whichever real `Device` the caller opens.
//!
//! The fixture is the arena program (`a + b` reduced, then added to a reduced `c`; four dispatches, the first
//! writing a 64-element activation: a free Reshape alias separates `a + b` from the reduction so `v1` stays
//! its own 64-element arena buffer). [`ShortActivations`] wraps the caller's device and
//! allocates every multi-element activation buffer one element short of what the plan asks (an untyped arena
//! slot one word short), as a device whose allocation disagrees with the plan would; the length a dispatch then
//! asserts for it is one element more than its buffer holds. The device is real, so its `buffer_elems` reports the real (short)
//! capacity, and the wrapper counts the dispatches that reach the device.

use std::cell::Cell;
use std::ops::Range;
use std::rc::Rc;
use std::sync::Arc;

use poot_codegen::CompiledKernel;
use poot_executor::{
    Arg, Device, DeviceDispatch, DeviceTime, DispatchError, Engine, ExecError, Executor, NoSync,
    StepInputs, WeightUpload,
};
use poot_graph_ir::test_support::const_weights::ConstWeights;
use poot_graph_ir::{Builder, TensorType};
use poot_graph_ir::{ElementwiseBinOp, RedOp};
use poot_graph_plan::{CompileOptions, Target};
use poot_quant::StoredBytes;
use poot_quant::weights::{DenseWeight, WeightEntry, WeightStore};
use poot_runtime_common::{BufferRole, MemoryCounterSnapshot};
use poot_target::BufferStorage;
use poot_tensor::DType;

const K: usize = 64;

/// A device that allocates each activation buffer one element short, and counts the dispatches it is
/// handed.
struct ShortActivations<D> {
    inner: D,
    dispatches: Rc<Cell<usize>>,
}

impl<D: Device> Device for ShortActivations<D> {
    type Buffer = D::Buffer;
    type Kernel = D::Kernel;
    type Recording = D::Recording;
    type Error = D::Error;

    fn memory_topology(&self) -> poot_target::MemoryTopology {
        self.inner.memory_topology()
    }

    fn copy_mechanism(&mut self) -> poot_executor::CopyMechanism<'_, Self::Error> {
        self.inner.copy_mechanism()
    }
    fn backend_name(&self) -> &'static str {
        self.inner.backend_name()
    }

    fn target(&self) -> Target {
        self.inner.target()
    }
    fn weight_upload(&self) -> WeightUpload {
        self.inner.weight_upload()
    }
    fn memory(&self) -> Vec<(BufferRole, MemoryCounterSnapshot)> {
        self.inner.memory()
    }
    fn free_memory_bytes(&self) -> Option<u64> {
        self.inner.free_memory_bytes()
    }
    fn allocate(
        &mut self,
        role: BufferRole,
        storage: BufferStorage,
        elems: usize,
    ) -> Result<Self::Buffer, Self::Error> {
        // One element short: an untyped arena slot (POOT-1450) is counted in bytes, and its values' views are
        // whole words of it, so it is one word short. A one-element buffer stays whole: a zero-byte allocation
        // is a driver error, not the short buffer under test.
        let unit = if storage == BufferStorage::untyped() {
            BufferStorage::UNTYPED_ALIGN
        } else {
            1
        };
        let short = if role == BufferRole::Activation && elems > unit {
            elems - unit
        } else {
            elems
        };
        self.inner.allocate(role, storage, short)
    }
    fn view(
        &self,
        buffer: &Self::Buffer,
        storage: BufferStorage,
    ) -> Result<Self::Buffer, Self::Error> {
        self.inner.view(buffer, storage)
    }
    fn buffer_elems(&self, buffer: &Self::Buffer) -> usize {
        self.inner.buffer_elems(buffer)
    }
    fn load_kernel(
        &mut self,
        key: &str,
        kernel: CompiledKernel,
    ) -> Result<Self::Kernel, Self::Error> {
        self.inner.load_kernel(key, kernel)
    }
    fn begin(&mut self) -> Result<(), Self::Error> {
        self.inner.begin()
    }
    fn dispatch(&mut self, d: DeviceDispatch<'_, Self>) -> Result<(), Self::Error> {
        self.dispatches.set(self.dispatches.get() + 1);
        let inputs: Vec<Arg<'_, D>> = d
            .inputs
            .iter()
            .map(|arg| Arg {
                buffer: arg.buffer,
                offset: arg.offset,
                elems: arg.elems,
            })
            .collect();
        self.inner.dispatch(DeviceDispatch {
            kernel: d.kernel,
            inputs: &inputs,
            output: Arg {
                buffer: d.output.buffer,
                offset: d.output.offset,
                elems: d.output.elems,
            },
            launch: d.launch,
            work: d.work,
        })
    }
    fn copy(
        &mut self,
        src: &Self::Buffer,
        src_offset: u64,
        dst: &Self::Buffer,
    ) -> Result<(), Self::Error> {
        self.inner.copy(src, src_offset, dst)
    }
    fn finish(&mut self) -> Result<Self::Recording, Self::Error> {
        self.inner.finish()
    }
    fn begin_step(&mut self) -> Result<(), Self::Error> {
        self.inner.begin_step()
    }
    fn replay(&mut self, recording: &Self::Recording) -> Result<(), Self::Error> {
        self.inner.replay(recording)
    }
    fn write_with(
        &mut self,
        dst: &Self::Buffer,
        offset: usize,
        len: usize,
        fill: &mut dyn FnMut(Range<usize>, &mut [u8]),
    ) -> Result<(), Self::Error> {
        self.inner.write_with(dst, offset, len, fill)
    }
    fn read(&mut self, src: &Self::Buffer, out: &mut [u8]) -> Result<(), Self::Error> {
        self.inner.read(src, out)
    }
    fn synchronize(&mut self) -> Result<(), Self::Error> {
        self.inner.synchronize()
    }
    fn device_time(&self) -> DeviceTime {
        self.inner.device_time()
    }
    fn blocked_time(&self) -> Option<std::time::Duration> {
        self.inner.blocked_time()
    }
    fn measures_device_time(&self) -> bool {
        self.inner.measures_device_time()
    }
    fn abort(&mut self) -> Result<(), Self::Error> {
        self.inner.abort()
    }
    fn classify_fault(&self, error: &Self::Error) -> Option<(String, u32)> {
        self.inner.classify_fault(error)
    }
}

/// The fixture as a named graph with its weight store.
fn fixture() -> (
    poot_graph_ir::Graph,
    Arc<WeightStore>,
    Arc<poot_weights::WeightMap>,
) {
    let b = Builder::for_tests();
    let ta = b.constant("a", TensorType::f32(vec![K])).unwrap();
    let tb = b.constant("b", TensorType::f32(vec![K])).unwrap();
    let v1 = b.binary(ElementwiseBinOp::Add, ta, tb).unwrap();
    let v1_r = b.reshape(v1, vec![1, K]).unwrap();
    let s1 = b
        .reshape(b.reduce(RedOp::Sum, v1_r, 1, false).unwrap(), vec![])
        .unwrap();
    let tc = b.constant("c", TensorType::f32(vec![1])).unwrap();
    let s2 = b.reduce(RedOp::Sum, tc, 0, false).unwrap();
    let out = b.binary(ElementwiseBinOp::Add, s1, s2).unwrap();
    let graph = b.finish(out).unwrap();

    let mut wb = WeightStore::builder();
    for (name, n) in [("a", K), ("b", K), ("c", 1)] {
        let bytes: Vec<u8> = (0..n).flat_map(|_| 1.0f32.to_le_bytes()).collect();
        wb.insert(
            name,
            WeightEntry::Dense(
                DenseWeight::try_new(DType::F32, vec![n], StoredBytes::from(bytes)).unwrap(),
            ),
        )
        .unwrap();
    }
    let store = Arc::new(wb.build());
    let mut names = ConstWeights::new(&store);
    let named = names.graph(&graph);
    let map = Arc::new(names.map());
    (named, store, map)
}

/// Drive the fixture through `Engine::step` on `device` with every activation buffer one element short:
/// the step is refused with [`DispatchError::ArgExceedsBuffer`] naming a length exactly one beyond its
/// buffer, and the device was handed no dispatch.
pub fn over_length_dispatch_is_refused<D: Device + 'static>(device: D) {
    let (graph, store, map) = fixture();
    let dispatches = Rc::new(Cell::new(0));
    let device = ShortActivations {
        inner: device,
        dispatches: Rc::clone(&dispatches),
    };
    let target = device.target();
    let program = poot_graph_plan::test_support::compile_single(
        &graph,
        target,
        &CompileOptions::new(poot_graph_plan::CompileLimits::STANDARD)
            .with_matmul_precision(poot_graph_ir::MatmulPrecision::Exact),
    )
    .expect("the fixture compiles");
    let mut engine = Engine::new(device);
    let exe = engine.load_weights(store, map, None).unwrap();
    let entry = engine.add_entry(exe, &program).unwrap();

    let error = engine
        .step(exe, entry, &StepInputs::new(), &mut NoSync)
        .err()
        .expect("a length beyond its buffer must be refused");

    let ExecError::Dispatch(refusal) = error else {
        panic!("expected the shared dispatch error, got {error:?}");
    };
    let DispatchError::ArgExceedsBuffer {
        elems, capacity, ..
    } = *refusal;
    assert_eq!(
        elems,
        capacity + 1,
        "the asserted length is one element beyond the buffer bound to it"
    );
    assert_eq!(
        dispatches.get(),
        0,
        "the device must never be handed a refused dispatch"
    );
}
