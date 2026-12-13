//! POOT-1276: one coordinator over devices of two types.
//!
//! The two fake devices are two types ([`Fake<A>`] and [`Fake<B>`]), keep real bytes in real
//! allocations and run every dispatch through the kernel-IR reference interpreter, so an output equals
//! one device's only when every value really reached the stage that reads it. An allocation counts its
//! frees. A shared one also keeps what a device without coherent memory would need: a write is visible
//! to the other device only after the writer's recording published it and the reader's acquired it, and
//! a replay that reads anything else fails.

use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap};
use std::marker::PhantomData;
use std::num::NonZeroUsize;
use std::rc::Rc;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use poot_codegen::CompiledKernel;
use poot_executor::{
    Collectives, Coordinator, CoordinatorDevice, CoordinatorError, Device, DeviceDispatch,
    DeviceTime, DmaBuf, Engine, EntryId, ExecError, ExecutableId, Executor, HomeError, LaunchKind,
    NativeCounters, NoSync, Peering, RouteRefusal, ShareError, SharedMemory, StepInputs,
    SupportBound,
};
use poot_graph_ir::ops::{AttentionKeys, MaskedAttention, attention_live, causal_mask_from_pos};
use poot_graph_ir::{
    Builder, ElementwiseBinOp, ForwardSlotMap, Graph, IndexRange, Outputs, Scalar, Slot, SlotKey,
    StateRole, TensorType,
};
use poot_graph_plan::handoff::{HandoffCapacity, HandoffIndex, compile_handoff};
use poot_graph_plan::multi_device::{
    AccountingError, Allocation, DomainKey, HomeMismatch, ResidencyPlan, Route, plan_residency,
};
use poot_graph_plan::{
    CompileLimits, CompileOptions, Plan, Target, multi_device::topology::DeviceId,
    staged::DevicePlacement, staged::ExpertPlacement, staged::Partition, staged::StagedProgram,
    staged::TargetSet, staged::compile_staged, test_support::compile_homed,
};
use poot_kernel_ir::Body;
use poot_kernel_ir::test_support::dispatch::{BoundBytes, run_over_bytes};
use poot_quant::StoredBytes;
use poot_quant::weights::{DenseWeight, WeightEntry, WeightStore};
use poot_runtime_common::{AllocGuard, BufferRole, MemoryCounterSnapshot, MemoryCounters};
use poot_target::{
    Backend, BufferStorage, DeviceCaps, MemoryDomain, MemoryTopology, Queried, ShareMechanism,
    ShareMechanisms,
};
use poot_tensor::{DType, HostView};
use poot_weights::WeightMap;

const A: DeviceId = DeviceId(0);
const B: DeviceId = DeviceId(1);
const GIB: u64 = 1 << 30;

const DMA_BUF: &[ShareMechanism] = &[ShareMechanism::DmaBuf];

// ---------------------------------------------------------------------------------------------
// What the devices of one test share.
// ---------------------------------------------------------------------------------------------

/// One recorded operation as a row reads it back: which allocation it touched, and how.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Touch {
    Acquire(usize),
    Read(usize),
    Write(usize),
    Publish(usize),
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum Event {
    /// Device `.0` published a recording: what it does, in order.
    Recorded(usize, Vec<Touch>),
    /// A recording of device `.0` dropped.
    RecordingDropped(usize),
    /// Allocation `.0` was freed.
    Freed(usize),
    /// A recording of device `.0` was replayed.
    Replayed(usize),
    /// Device `.0` was waited for.
    Synchronized(usize),
}

#[derive(Default)]
struct Log {
    events: Mutex<Vec<Event>>,
    allocations: Mutex<usize>,
    host_live: std::sync::atomic::AtomicU64,
    /// The device whose next wait also sleeps, and for how long.
    slow_wait: Mutex<Option<(usize, Duration)>>,
    /// The device whose next wait reports a kernel fault.
    faulty_wait: Mutex<Option<usize>>,
}

impl Log {
    fn push(&self, event: Event) {
        self.events.lock().unwrap().push(event);
    }

    fn events(&self) -> Vec<Event> {
        self.events.lock().unwrap().clone()
    }

    fn allocations(&self) -> usize {
        *self.allocations.lock().unwrap()
    }
}

thread_local! {
    /// Every kernel body of the programs a test compiled, by kernel key: the executor hands a device
    /// compiled artifacts, which the interpreter cannot run.
    static BODIES: RefCell<HashMap<String, Body>> = RefCell::default();
}

fn record_bodies(program: &StagedProgram) {
    for (_, _, stage) in program.stages() {
        for (_, plan) in stage.planned() {
            if let Plan::Dispatches(dispatches) = plan {
                for dispatch in dispatches.iter() {
                    BODIES.with(|bodies| {
                        bodies
                            .borrow_mut()
                            .entry(dispatch.key().to_string())
                            .or_insert_with(|| dispatch.body().clone());
                    });
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Memory.
// ---------------------------------------------------------------------------------------------

/// Who has seen what of a shared allocation.
#[derive(Default)]
struct Visibility {
    shared: bool,
    /// The publishes so far; a host write counts as one.
    version: u64,
    /// The device that wrote since it last published.
    unpublished: Option<usize>,
    /// The version each device last acquired or published.
    seen: BTreeMap<usize, u64>,
}

struct Region {
    id: usize,
    bytes: Mutex<Vec<u8>>,
    visibility: Mutex<Visibility>,
    host_bytes: u64,
    log: Arc<Log>,
    _charge: AllocGuard,
}

impl Drop for Region {
    fn drop(&mut self) {
        self.log
            .host_live
            .fetch_sub(self.host_bytes, std::sync::atomic::Ordering::Relaxed);
        self.log.push(Event::Freed(self.id));
    }
}

/// A device's handle on an allocation: its own, or one it imported. It owns the handle either way.
struct Alloc {
    memory: Arc<Region>,
    elems: usize,
}

impl Alloc {
    fn region(&self) -> &Region {
        &self.memory
    }
}

type Buf = Rc<Alloc>;

enum Recorded {
    Dispatch {
        body: Body,
        /// Each bound buffer and its element count, in parameter order, output last.
        args: Vec<(Buf, usize)>,
        workgroups: [u32; 3],
    },
    /// A copy of all of the destination from the source, from the byte offset.
    Copy(Buf, usize, Buf),
    PeerCopy {
        src: Buf,
        dst: Buf,
        bytes: usize,
    },
    Acquire(Buf),
    Publish(Buf),
}

impl Recorded {
    fn touches(&self) -> Vec<Touch> {
        let id = |buf: &Buf| buf.region().id;
        match self {
            Recorded::Dispatch { args, .. } => {
                let (output, inputs) = args.split_last().expect("a dispatch writes an output");
                inputs
                    .iter()
                    .map(|(buf, _)| Touch::Read(id(buf)))
                    .chain([Touch::Write(id(&output.0))])
                    .collect()
            }
            Recorded::Copy(src, _, dst) | Recorded::PeerCopy { src, dst, .. } => {
                vec![Touch::Read(id(src)), Touch::Write(id(dst))]
            }
            Recorded::Acquire(buf) => vec![Touch::Acquire(id(buf))],
            Recorded::Publish(buf) => vec![Touch::Publish(id(buf))],
        }
    }
}

struct Recording {
    device: usize,
    ops: Vec<Recorded>,
    log: Arc<Log>,
}

impl Drop for Recording {
    fn drop(&mut self) {
        self.log.push(Event::RecordingDropped(self.device));
    }
}

// ---------------------------------------------------------------------------------------------
// The devices.
// ---------------------------------------------------------------------------------------------

/// What one fake type is called.
trait Kind: 'static {
    const NAME: &'static str;
}

struct KindA;
struct KindB;

impl Kind for KindA {
    const NAME: &'static str = "fake-a";
}

impl Kind for KindB {
    const NAME: &'static str = "fake-b";
}

/// What a test states of one device.
#[derive(Clone, Copy)]
struct Spec {
    target: Target,
    topology: MemoryTopology,
    free: Option<u64>,
    host_free: Option<u64>,
    support_bound: SupportBound,
    tracks_host_pool: bool,
    unified_floor: bool,
}

struct Fake<K: Kind> {
    index: usize,
    spec: Spec,
    log: Arc<Log>,
    memory: MemoryCounters,
    open: Option<Vec<Recorded>>,
    kind: PhantomData<K>,
}

#[derive(Debug, thiserror::Error)]
#[error("{0}")]
struct Fault(String);

/// What a fake's wait reports for a kernel assert, which `classify_fault` recognizes.
const KERNEL_FAULT: &str = "a kernel assert fired";

fn nvidia(budget: u64) -> Target {
    Target::Gpu {
        backend: Backend::Nvptx,
        caps: DeviceCaps {
            memory_budget_bytes: Some(budget),
            ..DeviceCaps::ptx_default()
        },
    }
}

/// A SPIR-V target, which stores a camping KV cache one position past its declared capacity.
fn spirv() -> Target {
    let mut caps = poot_test_util::device_caps::default_caps_for(Backend::SpirvVulkan);
    caps.memory_budget_bytes = Some(GIB);
    Target::Gpu {
        backend: Backend::SpirvVulkan,
        caps,
    }
}

fn topology(
    domain: MemoryDomain,
    export: &'static [ShareMechanism],
    import: &'static [ShareMechanism],
) -> MemoryTopology {
    MemoryTopology {
        domain,
        share: ShareMechanisms { export, import },
        staging: Queried::Unknown,
        visibility_ns: Queried::Unknown,
        completion_wait_ns: Queried::Unknown,
        host_memory_bytes: Queried::Known(1 << 40),
        pci_address: Queried::Unknown,
    }
}

impl Spec {
    /// An NVIDIA-like device of ample memory in `domain`, sharing nothing.
    fn ample(domain: MemoryDomain) -> Self {
        Spec {
            target: nvidia(GIB),
            topology: topology(domain, &[], &[]),
            free: Some(1 << 40),
            host_free: Some(1 << 40),
            support_bound: SupportBound::default(),
            tracks_host_pool: false,
            unified_floor: false,
        }
    }

    fn shares(
        mut self,
        export: &'static [ShareMechanism],
        import: &'static [ShareMechanism],
    ) -> Self {
        self.topology.share = ShareMechanisms { export, import };
        self
    }
}

/// Two devices of memory of their own: every exchange between them is staged through the host.
fn apart() -> [Spec; 2] {
    [Spec::ample(MemoryDomain::Local); 2]
}

/// Two devices of the host's memory, A exporting a dma-buf of its allocation and B importing it.
fn sharing() -> [Spec; 2] {
    [
        Spec::ample(MemoryDomain::Host).shares(DMA_BUF, &[]),
        Spec::ample(MemoryDomain::Host).shares(&[], DMA_BUF),
    ]
}

fn fake<K: Kind>(log: &Arc<Log>, index: usize, spec: Spec) -> Fake<K> {
    Fake {
        index,
        spec,
        log: Arc::clone(log),
        memory: MemoryCounters::new(),
        open: None,
        kind: PhantomData,
    }
}

/// Device 0 of type A and device 1 of type B under one coordinator.
fn coordinator(log: &Arc<Log>, specs: [Spec; 2]) -> Coordinator {
    Coordinator::new(vec![
        CoordinatorDevice::new(A, fake::<KindA>(log, 0, specs[0])),
        CoordinatorDevice::new(B, fake::<KindB>(log, 1, specs[1])),
    ])
    .expect("two distinct devices")
}

impl<K: Kind> Fake<K> {
    fn new_region(&mut self, role: BufferRole, bytes: usize) -> Arc<Region> {
        let mut allocations = self.log.allocations.lock().unwrap();
        *allocations += 1;
        let host_bytes = if self.spec.topology.domain == MemoryDomain::Host {
            let b = bytes as u64;
            self.log
                .host_live
                .fetch_add(b, std::sync::atomic::Ordering::Relaxed);
            b
        } else {
            0
        };
        Arc::new(Region {
            id: *allocations,
            bytes: Mutex::new(vec![0; bytes]),
            visibility: Mutex::default(),
            host_bytes,
            log: Arc::clone(&self.log),
            _charge: self.memory.record_alloc(role, bytes as u64),
        })
    }

    fn record(&mut self, op: Recorded) {
        self.open
            .as_mut()
            .expect("an operation inside a recording")
            .push(op);
    }

    /// Whether this device may read `buf` now: a shared allocation's latest writes are visible to it.
    fn check_read(&self, buf: &Buf) -> Result<(), Fault> {
        let region = buf.region();
        let visibility = region.visibility.lock().unwrap();
        if !visibility.shared {
            return Ok(());
        }
        match visibility.unpublished {
            Some(writer) if writer == self.index => Ok(()),
            Some(writer) => Err(Fault(format!(
                "device {} reads allocation {} bytes device {writer} wrote and never published",
                self.index, region.id
            ))),
            None if visibility.seen.get(&self.index) == Some(&visibility.version) => Ok(()),
            None => Err(Fault(format!(
                "device {} reads allocation {} without having acquired what was last published",
                self.index, region.id
            ))),
        }
    }

    fn wrote(&self, buf: &Buf) {
        let mut visibility = buf.region().visibility.lock().unwrap();
        if visibility.shared {
            visibility.unpublished = Some(self.index);
        }
    }

    fn execute(&self, op: &Recorded) -> Result<(), Fault> {
        match op {
            Recorded::Dispatch {
                body,
                args,
                workgroups,
            } => {
                let (output, inputs) = args.split_last().expect("a dispatch writes an output");
                for (buf, _) in inputs {
                    self.check_read(buf)?;
                }
                let bound: Vec<BoundBytes> = args
                    .iter()
                    .map(|(buf, elems)| BoundBytes {
                        bytes: buf.region().bytes.lock().unwrap().clone(),
                        elems: *elems,
                    })
                    .collect();
                let written = run_over_bytes(body, *workgroups, &bound).map_err(Fault)?;
                // Only the output changes; the inputs come back as they were read.
                let bytes = written.last().expect("the output");
                output.0.region().bytes.lock().unwrap()[..bytes.len()].copy_from_slice(bytes);
                self.wrote(&output.0);
            }
            Recorded::Copy(src, offset, dst) => {
                self.check_read(src)?;
                let len = dst.region().bytes.lock().unwrap().len();
                let bytes = src.region().bytes.lock().unwrap()[*offset..*offset + len].to_vec();
                dst.region().bytes.lock().unwrap().copy_from_slice(&bytes);
                self.wrote(dst);
            }
            Recorded::PeerCopy { src, dst, bytes } => {
                let moved = src.region().bytes.lock().unwrap()[..*bytes].to_vec();
                dst.region().bytes.lock().unwrap()[..*bytes].copy_from_slice(&moved);
            }
            Recorded::Acquire(buf) => {
                let mut visibility = buf.region().visibility.lock().unwrap();
                let version = visibility.version;
                visibility.seen.insert(self.index, version);
            }
            Recorded::Publish(buf) => {
                let mut visibility = buf.region().visibility.lock().unwrap();
                if visibility.unpublished == Some(self.index) {
                    visibility.unpublished = None;
                    visibility.version += 1;
                    let version = visibility.version;
                    visibility.seen.insert(self.index, version);
                }
            }
        }
        Ok(())
    }
}

impl<K: Kind> Device for Fake<K> {
    type Buffer = Buf;
    type Kernel = Body;
    type Recording = Recording;
    type Error = Fault;

    fn backend_name(&self) -> &'static str {
        K::NAME
    }

    fn target(&self) -> Target {
        self.spec.target
    }

    fn peering() -> Option<Peering<Self>> {
        Some(Peering::collectives())
    }

    fn memory_topology(&self) -> MemoryTopology {
        self.spec.topology
    }

    fn memory(&self) -> Vec<(BufferRole, MemoryCounterSnapshot)> {
        self.memory.snapshot_all()
    }

    fn free_memory_bytes(&self) -> Option<u64> {
        if self.spec.unified_floor {
            self.host_free_memory_bytes()
                .map(|avail| avail.saturating_sub(8 << 30))
        } else {
            self.spec.free
        }
    }

    fn host_free_memory_bytes(&self) -> Option<u64> {
        if self.spec.tracks_host_pool {
            let live = self
                .log
                .host_live
                .load(std::sync::atomic::Ordering::Relaxed);
            self.spec.host_free.map(|pool| pool.saturating_sub(live))
        } else {
            self.spec.host_free
        }
    }

    fn export(
        &mut self,
        buffer: &Buf,
        mechanism: ShareMechanism,
    ) -> Result<SharedMemory, ShareError> {
        let declared = self.spec.topology.share.export.contains(&mechanism);
        if !declared {
            return Err(ShareError::Unsupported(mechanism));
        }
        buffer.region().visibility.lock().unwrap().shared = true;
        Ok(SharedMemory::DmaBuf(DmaBuf {
            fd: std::fs::File::open("/dev/null")
                .expect("the null device")
                .into(),
            offset: 0,
            bytes: buffer.region().bytes.lock().unwrap().len() as u64,
            exporter: Rc::new(Arc::clone(&buffer.memory)),
        }))
    }

    fn import(
        &mut self,
        memory: &SharedMemory,
        _storage: BufferStorage,
        elems: usize,
    ) -> Result<Buf, ShareError> {
        match memory {
            SharedMemory::DmaBuf(dma_buf)
                if self
                    .spec
                    .topology
                    .share
                    .import
                    .contains(&memory.mechanism()) =>
            {
                let region = dma_buf
                    .exporter
                    .downcast_ref::<Arc<Region>>()
                    .expect("the fakes share only their own allocations");
                Ok(Rc::new(Alloc {
                    memory: Arc::clone(region),
                    elems,
                }))
            }
            _ => Err(ShareError::Unsupported(memory.mechanism())),
        }
    }

    fn publish(&mut self, buffer: &Buf) -> Result<(), Fault> {
        self.record(Recorded::Publish(Rc::clone(buffer)));
        Ok(())
    }

    fn acquire(&mut self, buffer: &Buf) -> Result<(), Fault> {
        self.record(Recorded::Acquire(Rc::clone(buffer)));
        Ok(())
    }

    fn copy_mechanism(&mut self) -> poot_executor::CopyMechanism<'_, Fault> {
        poot_executor::CopyMechanism::Native
    }

    fn allocate(
        &mut self,
        role: BufferRole,
        storage: BufferStorage,
        elems: usize,
    ) -> Result<Buf, Fault> {
        let memory = self.new_region(role, elems * storage.element().byte_width());
        Ok(Rc::new(Alloc { memory, elems }))
    }

    fn view(&self, buffer: &Buf, _storage: BufferStorage) -> Result<Buf, Fault> {
        Ok(Rc::clone(buffer))
    }

    fn buffer_elems(&self, buffer: &Buf) -> usize {
        buffer.elems
    }

    fn load_kernel(&mut self, key: &str, _kernel: CompiledKernel) -> Result<Body, Fault> {
        BODIES
            .with(|bodies| bodies.borrow().get(key).cloned())
            .ok_or_else(|| Fault(format!("no recorded body for kernel {key}")))
    }

    fn begin(&mut self) -> Result<(), Fault> {
        self.open = Some(Vec::new());
        Ok(())
    }

    fn dispatch(&mut self, dispatch: DeviceDispatch<'_, Self>) -> Result<(), Fault> {
        let args = dispatch
            .inputs
            .iter()
            .chain([&dispatch.output])
            .map(|arg| {
                assert_eq!(arg.offset, 0, "the fixtures bind whole buffers");
                (Rc::clone(arg.buffer), arg.elems)
            })
            .collect();
        let LaunchKind::Grid { threads, workgroup } = dispatch.launch else {
            return Err(Fault("the fakes run thread grids only".to_string()));
        };
        let workgroups = [0, 1, 2].map(|axis| threads[axis].div_ceil(workgroup[axis].max(1)));
        self.record(Recorded::Dispatch {
            body: dispatch.kernel.clone(),
            args,
            workgroups,
        });
        Ok(())
    }

    fn copy(&mut self, src: &Buf, src_offset: u64, dst: &Buf) -> Result<(), Fault> {
        self.record(Recorded::Copy(
            Rc::clone(src),
            src_offset as usize,
            Rc::clone(dst),
        ));
        Ok(())
    }

    fn finish(&mut self) -> Result<Recording, Fault> {
        let ops = self.open.take().expect("finish closes a recording");
        let touches = ops.iter().flat_map(Recorded::touches).collect();
        self.log.push(Event::Recorded(self.index, touches));
        Ok(Recording {
            device: self.index,
            ops,
            log: Arc::clone(&self.log),
        })
    }

    fn replay(&mut self, recording: &Recording) -> Result<(), Fault> {
        self.log.push(Event::Replayed(self.index));
        recording.ops.iter().try_for_each(|op| self.execute(op))
    }

    fn write_with(
        &mut self,
        dst: &Buf,
        offset: usize,
        len: usize,
        fill: &mut dyn FnMut(std::ops::Range<usize>, &mut [u8]),
    ) -> Result<(), Fault> {
        let region = dst.region();
        fill(
            offset..offset + len,
            &mut region.bytes.lock().unwrap()[offset..offset + len],
        );
        // A host write is visible to the domain when it returns (the contract of `Device::export`).
        let mut visibility = region.visibility.lock().unwrap();
        if visibility.shared {
            visibility.version += 1;
        }
        Ok(())
    }

    fn read(&mut self, src: &Buf, out: &mut [u8]) -> Result<(), Fault> {
        out.copy_from_slice(&src.region().bytes.lock().unwrap()[..out.len()]);
        Ok(())
    }

    fn synchronize(&mut self) -> Result<(), Fault> {
        self.log.push(Event::Synchronized(self.index));
        let mut slow = self.log.slow_wait.lock().unwrap();
        if let Some((_, delay)) = slow.take_if(|(device, _)| *device == self.index) {
            std::thread::sleep(delay);
        }
        let mut faulty = self.log.faulty_wait.lock().unwrap();
        if faulty.take_if(|device| *device == self.index).is_some() {
            return Err(Fault(KERNEL_FAULT.to_string()));
        }
        Ok(())
    }

    fn classify_fault(&self, error: &Fault) -> Option<(String, u32)> {
        (error.0 == KERNEL_FAULT).then(|| ("scatter".to_string(), 1))
    }

    fn device_time(&self) -> DeviceTime {
        DeviceTime::Unknown
    }

    fn abort(&mut self) -> Result<(), Fault> {
        self.open = None;
        Ok(())
    }
}

impl<K: Kind> Collectives for Fake<K> {
    type Event = ();

    fn native_counters(&self) -> NativeCounters {
        NativeCounters::default()
    }

    fn support_bound(&self) -> SupportBound {
        self.spec.support_bound
    }

    fn open_route(&mut self, _peer: &Self) -> Result<(), Fault> {
        Ok(())
    }

    fn create_event(&mut self) -> Result<(), Fault> {
        Ok(())
    }

    fn record_event(&mut self, _event: &()) -> Result<(), Fault> {
        Ok(())
    }

    fn wait_event(&mut self, _event: &()) -> Result<(), Fault> {
        Ok(())
    }

    fn peer_copy(&mut self, src: &Buf, dst: &Buf, bytes: usize) -> Result<(), Fault> {
        self.record(Recorded::PeerCopy {
            src: Rc::clone(src),
            dst: Rc::clone(dst),
            bytes,
        });
        Ok(())
    }
}

// ---------------------------------------------------------------------------------------------
// The programs.
// ---------------------------------------------------------------------------------------------

const ROWS: usize = 2;
const WIDTH: usize = 4;

fn options() -> CompileOptions {
    CompileOptions::new(CompileLimits::STANDARD)
}

/// A step over a recurrent state `s` of [`ROWS`] rows: `s' = s + x * w`, and the output `s' + x`. Its
/// output depends on every element of the state it read.
fn step_graph() -> (Graph, Arc<WeightStore>, Arc<WeightMap>) {
    let b = Builder::for_tests();
    let x = b
        .slot(Slot::Activation, TensorType::f32(vec![ROWS, WIDTH]))
        .unwrap();
    let w = b.constant("w", TensorType::f32(vec![ROWS, WIDTH])).unwrap();
    let state = b
        .state_input(
            "s",
            TensorType::f32(vec![ROWS, WIDTH]),
            StateRole::Recurrent,
        )
        .unwrap();
    let scaled = b.binary(ElementwiseBinOp::Mul, x, w).unwrap();
    let next = b.binary(ElementwiseBinOp::Add, state, scaled).unwrap();
    let out = b.binary(ElementwiseBinOp::Add, next, x).unwrap();
    let graph = b
        .finish(Outputs::new(out).with_state(&[(state, next)]))
        .unwrap();
    let mut builder = WeightStore::builder();
    let bytes: Vec<u8> = [0.5f32, 2.0, -1.25, 1.0, 3.0, -0.5, 0.25, 1.5]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    builder
        .insert(
            "w",
            WeightEntry::Dense(
                DenseWeight::try_new(DType::F32, vec![ROWS, WIDTH], StoredBytes::from(bytes))
                    .unwrap(),
            ),
        )
        .unwrap();
    let store = Arc::new(builder.build());
    let mut names = poot_graph_ir::test_support::const_weights::ConstWeights::new(&store);
    let graph = names.graph(&graph);
    let map = Arc::new(names.map());
    (graph, store, map)
}

fn planned(graph: &Graph, targets: &TargetSet) -> Arc<ResidencyPlan> {
    Arc::new(plan_residency(graph, targets, &[A, B], &options()).expect("a residency plan"))
}

/// `graph` as one entry on `device`, its states in the homes `plan` gives that device.
fn entry_on(
    graph: &Graph,
    targets: &TargetSet,
    plan: Option<&Arc<ResidencyPlan>>,
    device: DeviceId,
) -> StagedProgram {
    let program = compile_homed(graph, targets, device, plan.map(Arc::clone), &options())
        .expect("a one-device entry");
    record_bodies(&program);
    program
}

/// The handoff of `plan`'s states from `from` to `to`, `rows` rows of each.
fn handoff(
    plan: &ResidencyPlan,
    targets: &TargetSet,
    from: DeviceId,
    to: DeviceId,
    rows: usize,
) -> StagedProgram {
    let capacity = HandoffCapacity {
        rows: NonZeroUsize::new(rows).unwrap(),
        pool_slots: None,
    };
    let program =
        compile_handoff(plan, from, to, capacity, targets, &options()).expect("a handoff");
    record_bodies(&program);
    program
}

fn activation(step: usize) -> Vec<f32> {
    (0..ROWS * WIDTH)
        .map(|i| (step as f32 + 1.0) * 0.5 - i as f32 * 0.25)
        .collect()
}

/// One step of `entry` over activation `step`; its output bytes.
fn run(
    exec: &mut dyn Executor,
    exe: ExecutableId,
    entry: EntryId,
    step: usize,
) -> Result<Vec<u8>, ExecError> {
    let values = activation(step);
    let shape = [ROWS, WIDTH];
    let mut inputs = StepInputs::new();
    inputs.push(
        SlotKey::new(Slot::Activation, None),
        &shape,
        HostView::new(DType::F32, values.len(), bytemuck::cast_slice(&values)).unwrap(),
    );
    exec.step(exe, entry, &inputs, &mut NoSync)?.read()
}

/// One run of a handoff entry moving rows `0..rows`.
fn move_rows(
    exec: &mut dyn Executor,
    exe: ExecutableId,
    entry: EntryId,
    rows: usize,
    pool: usize,
) -> Result<(), ExecError> {
    let read: Vec<i32> = (0..rows as i32).collect();
    let write = ForwardSlotMap::new(read.clone(), pool).unwrap();
    let shape = [rows];
    let mut inputs = StepInputs::new();
    inputs.push(
        HandoffIndex::Rows.read_key(),
        &shape,
        HostView::new(DType::I32, rows, bytemuck::cast_slice(&read)).unwrap(),
    );
    inputs.push_write_map(HandoffIndex::Rows.write_key(), &write);
    exec.step(exe, entry, &inputs, &mut NoSync).map(drop)
}

/// What steps `0..count` of [`step_graph`] give on one device of type A.
fn one_device(count: usize) -> Vec<Vec<u8>> {
    let (graph, store, map) = step_graph();
    let log = Arc::new(Log::default());
    let spec = Spec::ample(MemoryDomain::Local);
    let mut engine = Engine::new(fake::<KindA>(&log, 0, spec));
    let program = poot_graph_plan::test_support::compile_single(&graph, spec.target, &options())
        .expect("one device");
    record_bodies(&program);
    let exe = engine.load_weights(store, map, None).unwrap();
    let entry = engine.add_entry(exe, &program).unwrap();
    (0..count)
        .map(|step| run(&mut engine, exe, entry, step).expect("a step on one device"))
        .collect()
}

fn floats(bytes: &[u8]) -> &[u32] {
    bytemuck::cast_slice(bytes)
}

/// A coordinator over `specs` with [`step_graph`] loaded under its residency plan and one entry of it
/// on each device.
struct Split {
    coordinator: Coordinator,
    log: Arc<Log>,
    plan: Arc<ResidencyPlan>,
    targets: TargetSet,
    exe: ExecutableId,
    on_a: EntryId,
    on_b: EntryId,
}

fn split(specs: [Spec; 2]) -> Split {
    let (graph, store, map) = step_graph();
    let log = Arc::new(Log::default());
    let mut coordinator = coordinator(&log, specs);
    let targets = coordinator.target_set();
    let plan = planned(&graph, &targets);
    let exe = coordinator
        .load_weights(store, map, Some(Arc::clone(&plan)))
        .expect("the homes load");
    let on_a = coordinator
        .add_entry(exe, &entry_on(&graph, &targets, Some(&plan), A))
        .expect("the entry on A");
    let on_b = coordinator
        .add_entry(exe, &entry_on(&graph, &targets, Some(&plan), B))
        .expect("the entry on B");
    Split {
        coordinator,
        log,
        plan,
        targets,
        exe,
        on_a,
        on_b,
    }
}

// ---------------------------------------------------------------------------------------------
// SC-001: two types, a staged exchange through the host.
// ---------------------------------------------------------------------------------------------

/// SC-001: an entry on A writes the state, the planned handoff moves its rows to B's home through host
/// staging, and an entry on B reads them: every element of both outputs equals the same steps on one
/// device, and then back again from B to A.
///
/// Mutation: skip the `write_import` of a host-staged hop in `Coordinator::submit`; B's import buffer
/// stays zero, so the handoff writes zero rows and B's output differs from the one device's.
#[test]
fn a_handoff_between_two_device_types_through_host_staging_matches_one_device() {
    let want = one_device(3);
    let mut run_split = split(apart());
    let Split {
        coordinator,
        plan,
        targets,
        exe,
        on_a,
        on_b,
        ..
    } = &mut run_split;
    let exe = *exe;
    assert!(
        !targets.peers(A, B),
        "two types of device copy to one another by no peer route"
    );
    let to_b = handoff(plan, targets, A, B, ROWS);
    let to_a = handoff(plan, targets, B, A, ROWS);
    let bytes: u64 = to_b.transfers().iter().map(|t| t.bytes).sum();
    assert_eq!(bytes, (ROWS * WIDTH * 4) as u64);
    assert!(
        to_b.transfers()
            .iter()
            .all(|t| t.route == Route::HostStaged)
    );
    let to_b = coordinator.add_entry(exe, &to_b).expect("A to B");
    let to_a = coordinator.add_entry(exe, &to_a).expect("B to A");

    let first = run(coordinator, exe, *on_a, 0).unwrap();
    move_rows(coordinator, exe, to_b, ROWS, ROWS).unwrap();
    let second = run(coordinator, exe, *on_b, 1).unwrap();
    assert_eq!(floats(&first), floats(&want[0]), "A's step");
    assert_eq!(
        floats(&second),
        floats(&want[1]),
        "B's step reads what A wrote"
    );

    move_rows(coordinator, exe, to_a, ROWS, ROWS).unwrap();
    let third = run(coordinator, exe, *on_a, 2).unwrap();
    assert_eq!(
        floats(&third),
        floats(&want[2]),
        "A's step reads what B wrote"
    );

    let counters = coordinator.counters();
    for (device, counter) in counters.devices.iter().enumerate() {
        assert_eq!(
            (
                counter.transfers,
                counter.transfer_bytes,
                counter.staged_bytes,
                counter.host_waits
            ),
            (1, bytes, bytes, 1),
            "device {device} sent one handoff, all of it staged, and was waited for once"
        );
    }
}

// ---------------------------------------------------------------------------------------------
// The host wait of a host-staged route (ADR-0112 decision 7).
// ---------------------------------------------------------------------------------------------

/// A pair of memories of their own on which A has stepped once, and the handoff of its rows to B,
/// loaded and not yet run.
fn staged_to_b() -> (Split, EntryId) {
    let mut pair = split(apart());
    let handoff = handoff(&pair.plan, &pair.targets, A, B, ROWS);
    let to_b = pair
        .coordinator
        .add_entry(pair.exe, &handoff)
        .expect("A to B");
    run(&mut pair.coordinator, pair.exe, pair.on_a, 0).unwrap();
    (pair, to_b)
}

/// The replays and device waits logged after the first `from` events, in order.
fn replays_and_waits(log: &Log, from: usize) -> Vec<Event> {
    log.events()
        .split_off(from)
        .into_iter()
        .filter(|event| matches!(event, Event::Replayed(_) | Event::Synchronized(_)))
        .collect()
}

/// The host orders a staged transfer: the producer's device is waited for after its stage is replayed
/// and before the consumer's is. The step's completion then waits for both.
///
/// Mutation: skip the `host_wait` call in `Coordinator::submit`; B's stage is replayed before any
/// device is waited for.
#[test]
fn a_staged_transfers_producer_is_waited_for_before_its_consumer_is_replayed() {
    let (mut pair, to_b) = staged_to_b();
    let mark = pair.log.events().len();

    move_rows(&mut pair.coordinator, pair.exe, to_b, ROWS, ROWS).unwrap();

    assert_eq!(
        replays_and_waits(&pair.log, mark),
        [
            Event::Replayed(0),
            Event::Synchronized(0),
            Event::Replayed(1),
            Event::Synchronized(0),
            Event::Synchronized(1),
        ]
    );
}

/// A producer's kernel fault surfaces at that wait, before the consumer runs: the consumer is not
/// replayed, and every device of the entry needs a reset, B too, which never faulted and never ran.
///
/// Mutation: skip the `host_wait` call in `Coordinator::submit`; the fault surfaces at the step's
/// completion, after B's stage was replayed. Drop the `require_reset_everywhere` call from
/// `Coordinator::enqueue_step`; B takes its next step.
#[test]
fn a_producer_fault_at_the_host_wait_stops_the_step_and_resets_every_participant() {
    let (mut pair, to_b) = staged_to_b();
    let mark = pair.log.events().len();
    *pair.log.faulty_wait.lock().unwrap() = Some(0);

    let error = move_rows(&mut pair.coordinator, pair.exe, to_b, ROWS, ROWS)
        .expect_err("A's kernel faulted");

    assert!(matches!(error, ExecError::Fault { .. }), "{error:?}");
    let ran = replays_and_waits(&pair.log, mark);
    assert!(
        !ran.contains(&Event::Replayed(1)),
        "B's stage never runs: {ran:?}"
    );
    // An entry of one device each, so each refusal is that device's own.
    for (device, entry) in [(B, pair.on_b), (A, pair.on_a)] {
        let refused = run(&mut pair.coordinator, pair.exe, entry, 1);
        assert!(
            matches!(refused, Err(ExecError::NeedsReset(_))),
            "{device:?}: {refused:?}"
        );
    }
}

/// The wait for a producer between two stages is time blocked on a device: the step's timing reports it
/// as wait, and not again as encode.
///
/// Mutations: in `run_step`, leave `Enqueued::waited` out of `wait`; the wait is shorter than the
/// device's. Leave it in `encode` too; the two add up to more than the step's wall.
#[test]
fn the_wait_for_a_staged_transfers_producer_is_timed_as_wait_not_as_encode() {
    const SLOW: Duration = Duration::from_millis(50);
    let (mut pair, to_b) = staged_to_b();
    // The first wait of A in the handoff's step is the one between its two stages.
    *pair.log.slow_wait.lock().unwrap() = Some((0, SLOW));
    let mark = pair.coordinator.stats().timing.mark();

    move_rows(&mut pair.coordinator, pair.exe, to_b, ROWS, ROWS).unwrap();

    let stats = pair.coordinator.stats();
    let report = poot_profile::Report::window(&stats.timing, &mark, &[to_b.raw()]);
    assert_eq!(report.steps, 1);
    let host = report.host;
    assert!(host.wait >= SLOW, "{host:?}");
    assert!(
        host.encode + host.wait <= host.wall,
        "no time is in both: {host:?}"
    );
}

// ---------------------------------------------------------------------------------------------
// SC-002 and SC-003: a shared home.
// ---------------------------------------------------------------------------------------------

/// The one home of state `s` of a sharing pair.
fn assert_one_shared_home(plan: &ResidencyPlan) {
    let [state] = plan.states() else {
        panic!("one state: {:?}", plan.states());
    };
    let [home] = state.homes.as_slice() else {
        panic!("one home: {:?}", state.homes);
    };
    assert_eq!(
        home.allocation,
        Allocation::Shared {
            exporter: A,
            importers: vec![B],
            mechanism: ShareMechanism::DmaBuf,
        }
    );
}

/// The allocation the recording `touches` published: the shared home.
fn published(touches: &[Touch]) -> usize {
    touches
        .iter()
        .find_map(|touch| match touch {
            Touch::Publish(id) => Some(*id),
            _ => None,
        })
        .unwrap_or_else(|| panic!("the recording publishes nothing: {touches:?}"))
}

/// SC-002: a shared home is one allocation. A exports it, B imports it, B's step reads what A's wrote,
/// and the coordinator moves and stages nothing. Unloading drops A's executable before B's, and the
/// allocation lives until B's recording, which addresses it through its import, has dropped; it is
/// freed once.
///
/// Mutation: have the import keep a `Weak` of the handle instead of an `Arc` (a borrow); the
/// allocation is freed when A's executable drops, before B's recording does.
#[test]
fn a_shared_home_is_one_allocation_that_outlives_its_exporter() {
    let want = one_device(2);
    let Split {
        mut coordinator,
        log,
        plan,
        exe,
        on_a,
        on_b,
        ..
    } = split(sharing());
    assert_one_shared_home(&plan);
    let state_bytes = (ROWS * WIDTH * 4) as u64;
    let live_state: u64 = coordinator
        .stats()
        .memory
        .iter()
        .filter(|(role, _)| *role == BufferRole::State)
        .map(|(_, snapshot)| snapshot.live_bytes)
        .sum();
    assert_eq!(live_state, state_bytes, "the home is allocated once");

    let first = run(&mut coordinator, exe, on_a, 0).unwrap();
    let second = run(&mut coordinator, exe, on_b, 1).unwrap();
    assert_eq!(floats(&first), floats(&want[0]));
    assert_eq!(
        floats(&second),
        floats(&want[1]),
        "B's step reads what A wrote into the one allocation"
    );
    for counter in coordinator.counters().devices {
        assert_eq!(
            (
                counter.transfers,
                counter.transfer_bytes,
                counter.staged_bytes,
                counter.staging_allocations,
                counter.host_waits
            ),
            (0, 0, 0, 0, 0),
            "nothing is moved: {counter:?}"
        );
    }

    let home = log
        .events()
        .iter()
        .find_map(|event| match event {
            Event::Recorded(0, touches) => Some(published(touches)),
            _ => None,
        })
        .expect("A recorded");
    coordinator.unload(exe).unwrap();
    let events = log.events();
    let freed: Vec<usize> = events
        .iter()
        .enumerate()
        .filter_map(|(at, event)| (*event == Event::Freed(home)).then_some(at))
        .collect();
    let [freed] = freed.as_slice() else {
        panic!("the home is freed once: {events:?}");
    };
    let dropped = |device| {
        events
            .iter()
            .position(|event| *event == Event::RecordingDropped(device))
            .unwrap_or_else(|| panic!("device {device}'s recording drops: {events:?}"))
    };
    assert!(dropped(0) < dropped(1), "A's executable drops first");
    assert!(
        dropped(1) < *freed,
        "the allocation outlives B's recording: {events:?}"
    );
}

/// SC-003: for a shared home, the writer's recording publishes it after its last write and the
/// reader's acquires it before its first access, in both directions, so steps alternating between the
/// two devices match one device's.
///
/// Mutation: remove the `publish` loop from the engine's walk; B's replay reads bytes A never
/// published and the step fails. Remove the `acquire` loop; the first replay fails as unacquired.
#[test]
fn a_shared_home_is_published_by_its_writer_and_acquired_by_its_reader() {
    let want = one_device(3);
    let Split {
        mut coordinator,
        log,
        exe,
        on_a,
        on_b,
        ..
    } = split(sharing());

    for (step, entry) in [on_a, on_b, on_a].into_iter().enumerate() {
        let got = run(&mut coordinator, exe, entry, step)
            .unwrap_or_else(|error| panic!("step {step}: {error}"));
        assert_eq!(floats(&got), floats(&want[step]), "step {step}");
    }

    let recordings: Vec<(usize, Vec<Touch>)> = log
        .events()
        .into_iter()
        .filter_map(|event| match event {
            Event::Recorded(device, touches) => Some((device, touches)),
            _ => None,
        })
        .collect();
    assert_eq!(recordings.len(), 2, "one recording per entry");
    let home = published(&recordings[0].1);
    for (device, touches) in &recordings {
        let on_home: Vec<Touch> = touches
            .iter()
            .copied()
            .filter(|touch| match touch {
                Touch::Acquire(id) | Touch::Read(id) | Touch::Write(id) | Touch::Publish(id) => {
                    *id == home
                }
            })
            .collect();
        assert_eq!(
            on_home.first(),
            Some(&Touch::Acquire(home)),
            "device {device} acquires before it touches the home: {on_home:?}"
        );
        assert_eq!(
            on_home.last(),
            Some(&Touch::Publish(home)),
            "device {device} publishes after its last write: {on_home:?}"
        );
        assert!(
            on_home.contains(&Touch::Read(home)) && on_home.contains(&Touch::Write(home)),
            "device {device} reads and writes the home: {on_home:?}"
        );
    }
}

/// A plan that shares a home between devices of one memory is refused over devices whose topologies do
/// not allow it, before anything is allocated: the plan was made for another set of devices.
#[test]
fn a_shared_home_no_device_declares_is_refused_before_allocation() {
    let (graph, store, map) = step_graph();
    let planned_on = coordinator(&Arc::new(Log::default()), sharing()).target_set();
    let plan = planned(&graph, &planned_on);
    let log = Arc::new(Log::default());
    let mut specs = sharing();
    specs[1] = Spec::ample(MemoryDomain::Host);
    let mut coordinator = coordinator(&log, specs);

    let error = coordinator
        .load_weights(store, map, Some(plan))
        .expect_err("B declares no import");

    assert!(
        matches!(
            &error,
            ExecError::Home(refused) if matches!(
                **refused,
                HomeError::Mechanism { device: B, mechanism: ShareMechanism::DmaBuf, .. }
            )
        ),
        "{error:?}"
    );
    assert_eq!(log.allocations(), 0);
}

/// A handoff planned for two homes, run over a plan that makes them one allocation, would read and
/// write one buffer from two devices with nothing ordering them: it is refused before any device work.
///
/// Mutation: drop the shared-in-step check from `Coordinator::check_states`; the entry loads.
#[test]
fn an_entry_that_writes_a_shared_home_from_two_devices_is_refused() {
    let (graph, store, map) = step_graph();
    let separate = coordinator(&Arc::new(Log::default()), apart()).target_set();
    let between_homes = handoff(&planned(&graph, &separate), &separate, A, B, ROWS);
    let log = Arc::new(Log::default());
    let mut coordinator = coordinator(&log, sharing());
    let plan = planned(&graph, &coordinator.target_set());
    let exe = coordinator.load_weights(store, map, Some(plan)).unwrap();
    let allocated = log.allocations();

    let error = coordinator
        .add_entry(exe, &between_homes)
        .expect_err("both stages bind the one home");

    assert!(
        matches!(
            &error,
            ExecError::Home(refused) if matches!(
                **refused,
                HomeError::SharedInStep { first: A, second: B, .. }
            )
        ),
        "{error:?}"
    );
    assert_eq!(log.allocations(), allocated, "nothing was allocated");
}

/// An entry whose compile did not conform to the executable's homes is refused before any device
/// work, naming the state and the device. B's own home keeps the cache's declared 512 positions; the
/// entry was compiled for B under another plan, one in which B shares a 513-position home with the
/// SPIR-V device.
///
/// Mutation: drop the `check_program` call from `Coordinator::check_states`; the entry reaches the
/// engine, whose own schema check refuses it only as a state schema mismatch, after it uploaded the
/// entry's weights.
#[test]
fn an_entry_in_another_form_than_its_home_is_refused_before_device_work() {
    let (graph, store, map) = kv_graph();
    let log = Arc::new(Log::default());
    let mut specs = apart();
    specs[0].target = spirv();
    let mut coordinator = coordinator(&log, specs);
    let targets = coordinator.target_set();
    let plan = planned(&graph, &targets);
    let exe = coordinator
        .load_weights(store, map, Some(Arc::clone(&plan)))
        .unwrap();
    let allocated = log.allocations();
    let mut other = sharing();
    other[0].target = spirv();
    let sharing_targets = self::coordinator(&Arc::new(Log::default()), other).target_set();
    let other_plan = planned(&graph, &sharing_targets);
    let positions = |plan: &ResidencyPlan| plan.home_on("kv.k", B).unwrap().stored.aval.shape[2];
    assert_eq!((positions(&plan), positions(&other_plan)), (512, 513));
    let unconformed = entry_on(&graph, &sharing_targets, Some(&other_plan), B);

    let error = coordinator
        .add_entry(exe, &unconformed)
        .expect_err("513 positions are not the home's 512");

    assert!(
        matches!(
            &error,
            ExecError::Home(refused) if matches!(
                &**refused,
                HomeError::Mismatch(HomeMismatch::Differs { device: B, .. })
            )
        ),
        "{error:?}"
    );
    assert_eq!(log.allocations(), allocated, "nothing was allocated");
}

// ---------------------------------------------------------------------------------------------
// SC-004: routes, and the staging a host-staged route allocates.
// ---------------------------------------------------------------------------------------------

/// Two layers of one multiply each, which a pipeline cuts between.
fn two_layers() -> (Graph, Arc<WeightStore>, Arc<WeightMap>) {
    let b = Builder::for_tests();
    let x = b
        .slot(Slot::Activation, TensorType::f32(vec![ROWS, WIDTH]))
        .unwrap();
    let mut hidden = x;
    for layer in 0..2 {
        let _scope = b.layer_scope(layer);
        hidden = b.binary(ElementwiseBinOp::Add, hidden, x).unwrap();
    }
    let graph = b.finish(Outputs::new(hidden)).unwrap();
    let (store, map) = no_weights();
    (graph, store, map)
}

fn no_weights() -> (Arc<WeightStore>, Arc<WeightMap>) {
    let store = Arc::new(WeightStore::builder().build());
    let names = poot_graph_ir::test_support::const_weights::ConstWeights::new(&store);
    let map = Arc::new(names.map());
    (store, map)
}

/// SC-004: a peer route between devices of two types is refused by name before any device work, though
/// both have collectives: the program was compiled for a set that wrongly says the two are peers. The
/// coordinator's own set does not say so, and compile refuses the cut over it.
///
/// Mutation: drop the type comparison from `Coordinator::check_peers`; the refusal is gone and the
/// load reaches the peer downcast, which panics.
#[test]
fn a_peer_route_between_two_device_types_is_refused() {
    let (graph, store, map) = two_layers();
    let log = Arc::new(Log::default());
    let mut coordinator = coordinator(&log, apart());
    let partition = Partition {
        experts: ExpertPlacement::AllResident,
        devices: DevicePlacement::Pipeline {
            after_layers: vec![0],
            devices: vec![A, B],
        },
        residency: None,
    };
    let own = coordinator.target_set();
    assert!(!own.peers(A, B));
    compile_staged(&graph, &own, &partition, &options())
        .expect_err("no cut between devices that are not peers");
    let claimed = compile_staged(
        &graph,
        &own.with_peer_group(&[A, B]),
        &partition,
        &options(),
    )
    .expect("a set that says they are");
    record_bodies(&claimed);
    assert!(claimed.transfers().iter().all(|t| t.route == Route::Peer));
    let exe = coordinator.load_weights(store, map, None).unwrap();

    let error = coordinator
        .add_entry(exe, &claimed)
        .expect_err("fake-a copies to no fake-b");

    let ExecError::Coordinator(refused) = &error else {
        panic!("expected a coordinator refusal, got {error:?}");
    };
    assert!(
        matches!(
            **refused,
            CoordinatorError::Route {
                from: A,
                to: B,
                source: RouteRefusal::Kinds {
                    from: "fake-a",
                    to: "fake-b"
                },
            }
        ),
        "{refused:?}"
    );
    assert_eq!(log.allocations(), 0);
    assert_eq!(log.events(), [], "nothing was recorded or freed");
}

const SEQUENCES: usize = 2;
const HEADS: usize = 2;
const HEAD_DIM: usize = 128;
const CAPACITY: usize = 512;

/// A decode step over one F16 K and V cache read by one attention, with the weights it reads: the
/// shape whose stored extent the SPIR-V target pads to 513 positions where an NVIDIA one keeps the
/// declared 512.
fn kv_graph() -> (Graph, Arc<WeightStore>, Arc<WeightMap>) {
    let b = Builder::for_tests();
    let constant = |name: &str, dtype, shape: Vec<usize>| {
        b.constant(name, TensorType::new(shape, dtype)).unwrap()
    };
    let query = constant("q", DType::F32, vec![SEQUENCES, HEADS, 1, HEAD_DIM]);
    let new_key = constant("new_k", DType::F16, vec![SEQUENCES, HEADS, 1, HEAD_DIM]);
    let new_value = constant("new_v", DType::F16, vec![SEQUENCES, HEADS, 1, HEAD_DIM]);
    let pos = b
        .slot_ranged(
            Slot::Pos,
            TensorType::new(vec![SEQUENCES, 1], DType::I32),
            IndexRange::below(CAPACITY).unwrap(),
        )
        .unwrap();
    let at = b.reshape(b.slice(pos, 0, 0, 1).unwrap(), vec![]).unwrap();
    let cache = |name: &str| {
        b.state_input(
            name,
            TensorType::new(vec![SEQUENCES, HEADS, CAPACITY, HEAD_DIM], DType::F16),
            StateRole::Positional { axis: 2 },
        )
        .unwrap()
    };
    let (key_in, value_in) = (cache("kv.k"), cache("kv.v"));
    let key = b.dynamic_update_slice_dyn(key_in, new_key, at, 2).unwrap();
    let value = b
        .dynamic_update_slice_dyn(value_in, new_value, at, 2)
        .unwrap();
    let mask = causal_mask_from_pos(&b, pos, CAPACITY, None).unwrap();
    let live = b
        .binary_scalar(
            ElementwiseBinOp::Add,
            b.reshape(pos, vec![SEQUENCES]).unwrap(),
            Scalar::I32(1),
        )
        .unwrap();
    let attended = attention_live(
        &b,
        MaskedAttention {
            q: query,
            keys: AttentionKeys::Single(b.cast(key, DType::F32).unwrap()),
            v: b.cast(value, DType::F32).unwrap(),
            mask,
            n_rep: 1,
            scale: 0.125,
            attn_logit_softcap: None,
            sinks: None,
        },
        live,
    )
    .unwrap()
    .out;
    let graph = b
        .finish(Outputs::new(attended).with_state(&[(key_in, key), (value_in, value)]))
        .unwrap();
    let mut builder = WeightStore::builder();
    let elems = SEQUENCES * HEADS * HEAD_DIM;
    for (name, dtype) in [
        ("q", DType::F32),
        ("new_k", DType::F16),
        ("new_v", DType::F16),
    ] {
        let shape = vec![SEQUENCES, HEADS, 1, HEAD_DIM];
        let bytes = StoredBytes::from(vec![0u8; elems * dtype.byte_size()]);
        builder
            .insert(
                name,
                WeightEntry::Dense(DenseWeight::try_new(dtype, shape, bytes).unwrap()),
            )
            .unwrap();
    }
    let store = Arc::new(builder.build());
    let mut names = poot_graph_ir::test_support::const_weights::ConstWeights::new(&store);
    let graph = names.graph(&graph);
    let map = Arc::new(names.map());
    (graph, store, map)
}

/// SC-004: a host-staged route allocates its staging once per entry, and the support plan names its
/// bytes exactly: the planned storage of the rows, which for a cache the writer stores 513 positions
/// long is more than the declared 512 would take. Steps allocate no more.
///
/// Mutation: size the staging by the logical (declared) rows in `Coordinator::add_entry`, as
/// `bytes / 513 * 512` for this cache; the actual no longer equals the planned.
#[test]
fn host_staging_is_allocated_once_with_the_planned_storage_bytes() {
    let (graph, store, map) = kv_graph();
    let log = Arc::new(Log::default());
    let mut specs = apart();
    specs[0].target = spirv();
    let mut coordinator = coordinator(&log, specs);
    let targets = coordinator.target_set();
    let plan = planned(&graph, &targets);
    let rows = 1;
    let program = handoff(&plan, &targets, A, B, rows);
    let planned_bytes: u64 = program.transfers().iter().map(|t| t.bytes).sum();
    let logical_bytes: u64 = plan
        .states()
        .iter()
        .map(|state| (rows * state.declared.numel() / SEQUENCES * 2) as u64)
        .sum();
    assert_eq!(
        (planned_bytes, logical_bytes),
        // K and V, one row each: two heads of 513 or 512 positions of 128 two-byte elements.
        (2 * 2 * 513 * 128 * 2, 2 * 2 * 512 * 128 * 2),
        "the fixture's planned storage is longer than its logical value"
    );
    let exe = coordinator
        .load_weights(store, map, Some(Arc::clone(&plan)))
        .unwrap();
    let entry = coordinator.add_entry(exe, &program).unwrap();

    let [sender, receiver] = coordinator.support(exe, entry).unwrap()[..] else {
        panic!("both devices hold a stage");
    };
    assert_eq!(
        (
            sender.planned.host_staging_bytes,
            sender.actual.host_staging_bytes
        ),
        (0, 0)
    );
    assert_eq!(receiver.planned.host_staging_bytes, planned_bytes);
    assert_eq!(
        receiver.actual.host_staging_bytes,
        receiver.planned.host_staging_bytes
    );
    assert_eq!(receiver.actual.import_bytes, receiver.planned.import_bytes);
    assert_eq!(receiver.planned.events, 0, "a staged route has no event");

    let allocated = coordinator.counters().devices[1].staging_allocations;
    assert_eq!(
        allocated,
        program.transfers().len() as u64,
        "one buffer per transfer"
    );
    let buffers = log.allocations();
    for _ in 0..3 {
        move_rows(&mut coordinator, exe, entry, rows, SEQUENCES).unwrap();
    }
    let counters = coordinator.counters().devices;
    assert_eq!(counters[1].staging_allocations, allocated);
    assert_eq!(counters[0].staged_bytes, 3 * planned_bytes);
    assert_eq!(log.allocations(), buffers, "a step allocates no buffer");
}

// ---------------------------------------------------------------------------------------------
// The block table of a home allocated after the host wrote it (reviews/1275.md F1).
// ---------------------------------------------------------------------------------------------

/// A step that only reads a paged layout's block table, which the host writes and no program moves.
fn table_graph() -> Graph {
    let b = Builder::for_tests();
    let table = b
        .block_table_state(
            "table",
            TensorType::new(vec![1, 4], DType::I32),
            IndexRange::new(-1, 8).unwrap(),
        )
        .unwrap();
    b.finish(Outputs::new(table).with_state(&[(table, table)]))
        .unwrap()
}

const TABLE_ROW: [i32; 4] = [3, 5, -1, -1];

fn write_table(
    coordinator: &mut Coordinator,
    exe: ExecutableId,
    row: &[i32; 4],
) -> Result<(), ExecError> {
    coordinator.write_state_range(
        exe,
        "table",
        0,
        0,
        HostView::new(DType::I32, 4, bytemuck::cast_slice(row)).unwrap(),
    )
}

fn read_table(coordinator: &mut Coordinator, exe: ExecutableId, entry: EntryId) -> Vec<u8> {
    coordinator
        .step(exe, entry, &StepInputs::new(), &mut NoSync)
        .expect("the probe steps")
        .read()
        .expect("the probe reads")
}

/// F1 under a plan: a block-table row written after the first device's entry and before the second
/// device's first entry is read on the second device, because both homes are allocated at load and the
/// host write reaches each. The range the table declares is checked from then on, before either home is
/// written.
///
/// On the coordinator before POOT-1276 the second home was allocated, zeroed, by the second entry, and
/// the device read zeros with no error. Mutation: skip `make_homes` in `Coordinator::load_ranked`.
#[test]
fn a_table_row_written_before_the_second_devices_first_entry_is_read_there() {
    let graph = table_graph();
    let (store, map) = no_weights();
    let log = Arc::new(Log::default());
    let mut coordinator = coordinator(&log, apart());
    let targets = coordinator.target_set();
    let plan = planned(&graph, &targets);
    let exe = coordinator
        .load_weights(store, map, Some(Arc::clone(&plan)))
        .unwrap();
    let wide = coordinator
        .add_entry(exe, &entry_on(&graph, &targets, Some(&plan), A))
        .unwrap();
    write_table(&mut coordinator, exe, &TABLE_ROW).unwrap();
    let narrow = coordinator
        .add_entry(exe, &entry_on(&graph, &targets, Some(&plan), B))
        .unwrap();

    let want: &[u8] = bytemuck::cast_slice(&TABLE_ROW);
    assert_eq!(read_table(&mut coordinator, exe, wide), want, "on A");
    assert_eq!(read_table(&mut coordinator, exe, narrow), want, "on B");

    write_table(&mut coordinator, exe, &[8, 0, 0, 0]).expect_err("8 is outside the declared range");
    assert_eq!(read_table(&mut coordinator, exe, wide), want, "unwritten");
    assert_eq!(read_table(&mut coordinator, exe, narrow), want, "unwritten");
}

/// F1 with no plan: an entry that would give a held state a second home is refused, so no home can
/// miss what the host or a step wrote to the first.
///
/// On the coordinator before POOT-1276 the entry loaded and read zeros. Mutation: drop the holder
/// check from `Coordinator::check_states`; the entry loads.
#[test]
fn a_second_home_without_a_residency_plan_is_refused() {
    let graph = table_graph();
    let (store, map) = no_weights();
    let log = Arc::new(Log::default());
    let mut coordinator = coordinator(&log, apart());
    let targets = coordinator.target_set();
    let exe = coordinator.load_weights(store, map, None).unwrap();
    coordinator
        .add_entry(exe, &entry_on(&graph, &targets, None, A))
        .unwrap();
    write_table(&mut coordinator, exe, &TABLE_ROW).unwrap();
    let allocated = log.allocations();

    let error = coordinator
        .add_entry(exe, &entry_on(&graph, &targets, None, B))
        .expect_err("A holds the table");

    assert!(
        matches!(
            &error,
            ExecError::Home(refused) if matches!(
                **refused,
                HomeError::SecondHome { held: A, device: B, .. }
            )
        ),
        "{error:?}"
    );
    assert_eq!(log.allocations(), allocated, "nothing was allocated");
}

/// A standalone engine drives one device, so a plan with a home elsewhere is a coordinator's.
#[test]
fn a_lone_engine_refuses_a_plan_with_a_home_on_another_device() {
    let (graph, store, map) = step_graph();
    let separate = coordinator(&Arc::new(Log::default()), apart()).target_set();
    let plan = planned(&graph, &separate);
    let log = Arc::new(Log::default());
    let mut engine = Engine::new(fake::<KindA>(&log, 0, apart()[0]));

    let error = engine
        .load_weights(store, map, Some(plan))
        .expect_err("B's home is not this engine's");

    assert!(
        matches!(
            &error,
            ExecError::Home(refused)
                if matches!(**refused, HomeError::ForeignDevice { device: B, .. })
        ),
        "{error:?}"
    );
    assert_eq!(log.allocations(), 0);
}

// ---------------------------------------------------------------------------------------------
// Combined admission per memory domain (POOT-1274's review notes).
// ---------------------------------------------------------------------------------------------

/// A width split with no plan between its two entries: [`step_graph`] on A and the same step over a
/// state of its own on B, as two one-device compiles, which admit nothing.
struct Widths {
    store: Arc<WeightStore>,
    map: Arc<WeightMap>,
    graph: Graph,
}

/// The live bytes of every device of `coordinator`, by their own counters.
fn live(coordinator: &Coordinator) -> Vec<u64> {
    coordinator
        .device_memory()
        .into_iter()
        .map(|memory| memory.live.iter().map(|(_, s)| s.live_bytes).sum())
        .collect()
}

/// Load the width split over `specs`: the shared plan, the entry on A, then the entry on B. Returns
/// the coordinator, B's refusal or success, and how many buffers B's entry allocated.
fn load_widths(specs: [Spec; 2]) -> (Coordinator, Result<(), ExecError>, usize) {
    let (graph, store, map) = step_graph();
    let widths = Widths { store, map, graph };
    let log = Arc::new(Log::default());
    let mut coordinator = coordinator(&log, specs);
    let targets = coordinator.target_set();
    let plan = planned(&widths.graph, &targets);
    let exe = coordinator
        .load_weights(widths.store, widths.map, Some(Arc::clone(&plan)))
        .expect("the homes fit");
    coordinator
        .add_entry(exe, &entry_on(&widths.graph, &targets, Some(&plan), A))
        .expect("the first entry fits alone");
    let before = log.allocations();
    let second = coordinator
        .add_entry(exe, &entry_on(&widths.graph, &targets, Some(&plan), B))
        .map(drop);
    let allocated = log.allocations() - before;
    (coordinator, second, allocated)
}

/// Both devices of the host's memory, of `host` bytes.
fn host_pair(host: u64) -> [Spec; 2] {
    let mut spec = Spec::ample(MemoryDomain::Host);
    spec.topology.host_memory_bytes = Queried::Known(host);
    [spec; 2]
}

/// Combined admission: two entries on two devices of the host's memory, compiled one at a time, are
/// admitted against that one memory together: both entries' weights and arenas and the homes. With a
/// host of exactly the bytes the two take by the devices' own counters both load, and with one byte
/// less the second is refused before it allocates: the planned figure is the allocated one.
///
/// Mutation: leave what the coordinator holds out of `Coordinator::admit_memory` (`owned` starting
/// empty); the second entry alone fits and loads.
#[test]
fn two_entries_are_admitted_together_against_the_one_host_memory() {
    let (fits, loaded, _) = load_widths(host_pair(GIB));
    loaded.expect("a gigabyte holds both");
    let each = live(&fits);
    let total: u64 = each.iter().sum();
    assert!(
        each.iter().all(|&bytes| bytes > 0 && bytes < total - 1),
        "each device's share alone is well under the sum: {each:?}"
    );

    let (_, exact, _) = load_widths(host_pair(total));
    exact.expect("exactly the bytes the two take");

    let (_, short, allocated) = load_widths(host_pair(total - 1));
    let error = short.expect_err("one byte short of the two");
    let ExecError::Coordinator(refused) = &error else {
        panic!("expected a coordinator refusal, got {error:?}");
    };
    assert!(
        matches!(
            **refused,
            CoordinatorError::Capacity(AccountingError::CapacityExceeded {
                domain: DomainKey::Host,
                required,
                capacity,
            }) if required == total && capacity == total - 1
        ),
        "{refused:?}"
    );
    assert_eq!(allocated, 0, "refused before the entry allocates anything");
}

/// Combined admission: two devices of the host's memory each report room for their own share of one
/// load, and the host can give less than the two shares together, though more than either: its total
/// size and each device's own figure admit the load, and only the sum of what is new in the host's
/// memory against what the host can give now refuses it. The host figure is the live one, which sees
/// memory in use and cgroup limits that the total does not
/// ([`poot_runtime_common::host_memory::available_bytes`]).
///
/// Mutation: drop the `new_in_host` check from `Coordinator::admit_memory`; the short load is admitted.
#[test]
fn what_is_new_in_the_hosts_memory_is_held_to_what_the_host_can_give_across_devices() {
    let (graph, store, map) = step_graph();
    // A home of its own on each device.
    let home = (ROWS * WIDTH * 4) as u64;
    let load = |host_free: u64| {
        let mut specs = host_pair(GIB);
        for spec in &mut specs {
            spec.free = Some(home);
            spec.host_free = Some(host_free);
        }
        let log = Arc::new(Log::default());
        let mut coordinator = coordinator(&log, specs);
        let plan = planned(&graph, &coordinator.target_set());
        let loaded = coordinator
            .load_weights(Arc::clone(&store), Arc::clone(&map), Some(plan))
            .map(drop);
        (loaded, log.allocations())
    };
    let (fits, allocations) = load(poot_runtime_common::host_memory::HOST_RESERVE_BYTES + 2 * home);
    fits.expect("the host gives both homes");
    assert_eq!(allocations, 2);

    let (short, allocations) =
        load(poot_runtime_common::host_memory::HOST_RESERVE_BYTES + 2 * home - 1);
    let error = short.expect_err("one byte short of the two homes");
    let ExecError::Coordinator(refused) = &error else {
        panic!("expected a coordinator refusal, got {error:?}");
    };
    assert!(
        matches!(
            **refused,
            CoordinatorError::HostMemory { need, free }
                if need == 2 * home && free == 2 * home - 1
        ),
        "{refused:?}"
    );
    assert_eq!(allocations, 0, "refused before either device allocates");
}

/// POOT-1712: two host-memory devices that each pass their own 8 GiB floor alone (and can each load their
/// own share alone) are refused when together, with the native-object bound of each `Host` device's
/// recording, they would dip into the host's 8 GiB reserve.
///
/// Mutations, each red: drop `HOST_RESERVE_BYTES` from `Coordinator::admit_memory` (the 8 GiB margin hides
/// the shortfall and both loads succeed); drop `demand.objects[rank]` from `new_in_host` (the 128-byte
/// native-object bound hides the 1-byte shortfall while both per-device checks still pass).
#[test]
fn two_host_devices_fitting_alone_are_refused_when_together_they_exceed_the_host_reserve() {
    assert_eq!(
        poot_runtime_common::host_memory::HOST_RESERVE_BYTES,
        8 << 30
    );

    const GRAPH_BYTES: u64 = 64;
    let (graph, store, map) = step_graph();
    let home = (ROWS * WIDTH * 4) as u64;
    let support = SupportBound {
        graph_bytes: GRAPH_BYTES,
        event_bytes: 0,
    };

    // Measure what the two-stage handoff entry newly allocates on A, on B, and in host staging.
    let (allocated_a, allocated_b, staging) = {
        let mut specs = host_pair(1 << 40);
        for spec in &mut specs {
            spec.support_bound = support;
        }
        let log = Arc::new(Log::default());
        let mut probe = coordinator(&log, specs);
        let targets = probe.target_set();
        let plan = planned(&graph, &targets);
        let exe = probe
            .load_weights(
                Arc::clone(&store),
                Arc::clone(&map),
                Some(Arc::clone(&plan)),
            )
            .unwrap();
        let before = live(&probe);
        probe
            .add_entry(exe, &handoff(&plan, &targets, A, B, ROWS))
            .unwrap();
        let after = live(&probe);
        let staging = probe.host_admission().unwrap().staging_bytes;
        (after[0] - before[0], after[1] - before[1], staging)
    };
    let need_a = allocated_a + GRAPH_BYTES;
    let need_b = allocated_b + GRAPH_BYTES;
    let need_handoff = need_a + need_b + staging;

    // 1. Over `load_weights`: at `(8 << 30) + 2 * home - 1`, each device's unified floor
    //    (`2 * home - 1 >= home`) admits its own home alone (and a shared single-allocation home loads),
    //    while two separate homes together dip 1 byte into the 8 GiB host reserve and are refused.
    let short_for_two = (8 << 30) + 2 * home - 1;
    {
        let mut specs = sharing();
        for spec in &mut specs {
            spec.tracks_host_pool = true;
            spec.unified_floor = true;
            spec.host_free = Some(short_for_two);
        }
        let log = Arc::new(Log::default());
        let mut one = coordinator(&log, specs);
        let plan = planned(&graph, &sharing_set(1 << 40));
        one.load_weights(Arc::clone(&store), Arc::clone(&map), Some(plan))
            .expect("one device's share fits above the 8 GiB host reserve");
        assert_eq!(log.allocations(), 1);
    }
    let load_homes = |pool: u64| {
        let mut specs = host_pair(1 << 40);
        for spec in &mut specs {
            spec.tracks_host_pool = true;
            spec.unified_floor = true;
            spec.host_free = Some(pool);
        }
        let log = Arc::new(Log::default());
        let mut exec = coordinator(&log, specs);
        let plan = planned(&graph, &exec.target_set());
        let res = exec
            .load_weights(Arc::clone(&store), Arc::clone(&map), Some(plan))
            .map(drop);
        (res, log.allocations())
    };
    let (fits, allocations) = load_homes((8 << 30) + 2 * home);
    fits.expect("two homes fit at exact 8 GiB reserve + 2 * home");
    assert_eq!(allocations, 2);

    let (short, allocations) = load_homes(short_for_two);
    let error = short.expect_err("two homes together dip 1 byte into the 8 GiB host reserve");
    let ExecError::Coordinator(refused) = &error else {
        panic!("expected a coordinator refusal, got {error:?}");
    };
    assert!(
        matches!(
            **refused,
            CoordinatorError::HostMemory { need, free }
                if need == 2 * home && free == 2 * home - 1
        ),
        "{refused:?}"
    );
    assert_eq!(allocations, 0, "refused before either device allocates");

    // 2. Over `add_entry` with native objects (`SupportBound`): `load_weights` consumes `2 * home` from the
    //    shared host pool, leaving `post_homes` before `add_entry`. At `post_homes = HOST_RESERVE_BYTES +
    //    need_handoff - 1`, each device's own unified floor (`need_handoff - 1`) exceeds both `need_a` and
    //    `need_b`, so neither per-device check fires; only `new_in_host` (including both `Host` devices'
    //    `demand.objects`) against `host_free - HOST_RESERVE_BYTES` refuses the entry.
    let load_handoff = |post_homes: u64| {
        let mut specs = host_pair(1 << 40);
        for spec in &mut specs {
            spec.support_bound = support;
            spec.tracks_host_pool = true;
            spec.unified_floor = true;
            spec.host_free = Some(2 * home + post_homes);
        }
        let log = Arc::new(Log::default());
        let mut exec = coordinator(&log, specs);
        let targets = exec.target_set();
        let plan = planned(&graph, &targets);
        let exe = exec
            .load_weights(
                Arc::clone(&store),
                Arc::clone(&map),
                Some(Arc::clone(&plan)),
            )
            .expect("the homes fit");
        let before = log.allocations();
        let res = exec
            .add_entry(exe, &handoff(&plan, &targets, A, B, ROWS))
            .map(drop);
        (res, log.allocations() - before)
    };
    let (fits, _) = load_handoff((8 << 30) + need_handoff);
    fits.expect("exact host reserve + allocations + staging + native objects fits");

    let (short, entry_allocations) = load_handoff((8 << 30) + need_handoff - 1);
    let error = short.expect_err("1 byte short once both devices' native objects are counted");
    let ExecError::Coordinator(refused) = &error else {
        panic!("expected a coordinator refusal, got {error:?}");
    };
    assert!(
        matches!(
            **refused,
            CoordinatorError::HostMemory { need, free }
                if need == need_handoff && free == need_handoff - 1
        ),
        "{refused:?}"
    );
    assert_eq!(entry_allocations, 0, "refused before the entry allocates");
}

/// Combined admission: the host staging between two devices that each have memory of their own is the
/// host's memory. A host too small for the staging refuses the handoff entry, though both devices'
/// own memories hold their shares.
///
/// Mutation: leave the staging out of the `Host` domain in `Coordinator::admit_memory`; the entry
/// loads.
#[test]
fn host_staging_between_local_devices_is_admitted_against_the_host_memory() {
    let (graph, store, map) = step_graph();
    let staging = (ROWS * WIDTH * 4) as u64;
    let load = |host: u64| {
        let mut specs = apart();
        for spec in &mut specs {
            spec.topology.host_memory_bytes = Queried::Known(host);
        }
        let log = Arc::new(Log::default());
        let mut coordinator = coordinator(&log, specs);
        let targets = coordinator.target_set();
        let plan = planned(&graph, &targets);
        let exe = coordinator
            .load_weights(
                Arc::clone(&store),
                Arc::clone(&map),
                Some(Arc::clone(&plan)),
            )
            .unwrap();
        coordinator
            .add_entry(exe, &handoff(&plan, &targets, A, B, ROWS))
            .map(drop)
    };
    load(staging).expect("the host holds exactly the staging");

    let error = load(staging - 1).expect_err("one byte short of the staging");
    assert!(
        matches!(
            &error,
            ExecError::Coordinator(refused) if matches!(
                **refused,
                CoordinatorError::Capacity(AccountingError::CapacityExceeded {
                    domain: DomainKey::Host,
                    required,
                    ..
                }) if required == staging
            )
        ),
        "{error:?}"
    );
}

/// Combined admission: the staging of every loaded entry is admitted with a new entry's. Two handoffs
/// between devices of memories of their own, one each way, hold two staging buffers in the host: a host
/// of both loads both, and with one byte less the second is refused, though each alone fits.
///
/// Mutation: count only the new entry's staging in `Coordinator::admit_memory` (`demand.staging`
/// without the loaded entries'); the second handoff is admitted.
#[test]
fn a_loaded_entrys_staging_is_admitted_with_a_new_entrys() {
    let (graph, store, map) = step_graph();
    let staging = (ROWS * WIDTH * 4) as u64;
    let load = |host: u64| {
        let mut specs = apart();
        for spec in &mut specs {
            spec.topology.host_memory_bytes = Queried::Known(host);
        }
        let log = Arc::new(Log::default());
        let mut coordinator = coordinator(&log, specs);
        let targets = coordinator.target_set();
        let plan = planned(&graph, &targets);
        let exe = coordinator
            .load_weights(
                Arc::clone(&store),
                Arc::clone(&map),
                Some(Arc::clone(&plan)),
            )
            .unwrap();
        coordinator
            .add_entry(exe, &handoff(&plan, &targets, A, B, ROWS))
            .expect("one handoff's staging fits alone");
        coordinator
            .add_entry(exe, &handoff(&plan, &targets, B, A, ROWS))
            .map(drop)
    };
    load(2 * staging).expect("the host holds both stagings");

    let error = load(2 * staging - 1).expect_err("one byte short of the two");
    assert!(
        matches!(
            &error,
            ExecError::Coordinator(refused) if matches!(
                **refused,
                CoordinatorError::Capacity(AccountingError::CapacityExceeded {
                    domain: DomainKey::Host,
                    required,
                    capacity,
                }) if required == 2 * staging && capacity == 2 * staging - 1
            )
        ),
        "{error:?}"
    );
}

/// Combined admission: homes are admitted at load, a shared one once in the host's memory and on each
/// device's budget that addresses it. A host of one home's bytes loads a shared home; an importer
/// whose budget is a byte short of it is refused, before either device allocates.
///
/// Mutation: count a shared home on its importers' memory too (add `imported` to `owned`); the first
/// load needs two homes' bytes and is refused. Leave it off the importers' budgets (drop `imported`
/// from `reached`); the second load is admitted.
#[test]
fn a_shared_home_counts_once_in_its_memory_and_on_every_budget_that_addresses_it() {
    let (graph, store, map) = step_graph();
    let home = (ROWS * WIDTH * 4) as u64;
    let load = |host: u64, importer_budget: u64| {
        let mut specs = sharing();
        for spec in &mut specs {
            spec.topology.host_memory_bytes = Queried::Known(host);
        }
        specs[1].target = nvidia(importer_budget);
        let log = Arc::new(Log::default());
        let mut coordinator = coordinator(&log, specs);
        let plan = planned(&graph, &sharing_set(host));
        let loaded = coordinator
            .load_weights(Arc::clone(&store), Arc::clone(&map), Some(plan))
            .map(drop);
        (loaded, log.allocations())
    };
    let (fits, allocations) = load(home, home);
    fits.expect("one home's bytes hold the one allocation both address");
    assert_eq!(allocations, 1);

    let (short, allocations) = load(home, home - 1);
    let error = short.expect_err("B addresses the home through its import");
    assert!(
        matches!(
            &error,
            ExecError::Coordinator(refused) if matches!(
                **refused,
                CoordinatorError::Capacity(AccountingError::DeviceCapacityExceeded {
                    device: B,
                    required,
                    ..
                }) if required == home
            )
        ),
        "{error:?}"
    );
    assert_eq!(allocations, 0);
}

/// The target set of a sharing pair, planned with ample budgets whatever the pair under test states.
fn sharing_set(host: u64) -> TargetSet {
    let mut specs = sharing();
    for spec in &mut specs {
        spec.topology.host_memory_bytes = Queried::Known(host);
    }
    coordinator(&Arc::new(Log::default()), specs).target_set()
}

// ---------------------------------------------------------------------------------------------
// SC-005 on a fake.
// ---------------------------------------------------------------------------------------------

/// SC-005 over the fakes: each exports exactly the mechanisms its topology declares, and answers
/// `Unsupported` for any other. The device lanes run the same check over the real devices.
///
/// Mutation: declare `DmaBuf` for export on a fake type that does not implement `export`
/// (delete `Fake::export`, leaving the default); the declared mechanism fails.
#[test]
fn a_fake_exports_exactly_the_mechanisms_it_declares() {
    for specs in [sharing(), apart()] {
        let log = Arc::new(Log::default());
        poot_executor::test_support::assert_shares_as_declared(&mut fake::<KindA>(
            &log, 0, specs[0],
        ));
        poot_executor::test_support::assert_shares_as_declared(&mut fake::<KindB>(
            &log, 1, specs[1],
        ));
    }
}

/// POOT-1690 (R2): two handles opened on one physical PCI GPU (`0000:c6:00.0`, such as ROCm + Vulkan or
/// Vulkan + wgpu on one iGPU) share one physical GPU pool: `Coordinator::load_weights` refuses before any
/// allocation when their distinct homes exceed either the shared pool's static ceiling
/// (`AccountingError::SharedDeviceCapacityExceeded`) or its live free bytes
/// (`CoordinatorError::SharedDeviceMemory`), even though each handle fits its own budget and `free_memory_bytes`
/// and the host's `MemTotal` and `MemAvailable - HOST_RESERVE_BYTES` hold the sum.
///
/// Mutations, each red: omit `on_pci` in `Coordinator::admit_memory` (the `2 * home - 1` static ceiling case
/// allocates); omit the `ranks_by_pci` loop in `Coordinator::admit_memory` (the `2 * home - 1` live free-bytes
/// case allocates).
#[test]
fn two_handles_on_one_pci_gpu_are_bounded_by_its_pool_ceiling_and_live_free_bytes() {
    let (graph, store, map) = step_graph();
    let home = (ROWS * WIDTH * 4) as u64;
    let igpu = poot_target::PciAddress {
        domain: 0,
        bus: 0xc6,
        device: 0,
        function: 0,
    };
    let plan_set = {
        let specs = [
            Spec::ample(MemoryDomain::Host),
            Spec::ample(MemoryDomain::Host),
        ];
        coordinator(&Arc::new(Log::default()), specs).target_set()
    };
    let plan = planned(&graph, &plan_set);

    let load_ceiling = |pool_ceiling: u64| {
        let mut specs = [
            Spec::ample(MemoryDomain::Host),
            Spec::ample(MemoryDomain::Host),
        ];
        specs[0].target = nvidia(pool_ceiling);
        specs[1].target = nvidia(home);
        for spec in &mut specs {
            spec.topology = spec.topology.at_pci(Queried::Known(igpu));
        }
        let log = Arc::new(Log::default());
        let mut coord = coordinator(&log, specs);
        let result = coord
            .load_weights(
                Arc::clone(&store),
                Arc::clone(&map),
                Some(Arc::clone(&plan)),
            )
            .map(drop);
        (result, log.allocations())
    };
    let (fits, allocations) = load_ceiling(2 * home);
    fits.expect("the shared GPU pool holds both separate homes");
    assert_eq!(allocations, 2);

    let (short, allocations) = load_ceiling(2 * home - 1);
    let error = short.expect_err("one byte over the shared physical GPU pool ceiling");
    assert!(
        matches!(
            &error,
            ExecError::Coordinator(refused) if matches!(
                **refused,
                CoordinatorError::Capacity(AccountingError::SharedDeviceCapacityExceeded {
                    pci,
                    required,
                    usable,
                }) if pci == igpu && required == 2 * home && usable == 2 * home - 1
            )
        ),
        "{error:?}"
    );
    assert_eq!(allocations, 0);

    let load_live = |pool_free: u64| {
        let mut specs = [
            Spec::ample(MemoryDomain::Host),
            Spec::ample(MemoryDomain::Host),
        ];
        specs[0].free = Some(pool_free);
        specs[1].free = Some(home);
        for spec in &mut specs {
            spec.topology = spec.topology.at_pci(Queried::Known(igpu));
        }
        let log = Arc::new(Log::default());
        let mut coord = coordinator(&log, specs);
        let result = coord
            .load_weights(
                Arc::clone(&store),
                Arc::clone(&map),
                Some(Arc::clone(&plan)),
            )
            .map(drop);
        (result, log.allocations())
    };
    let (fits_live, allocations) = load_live(2 * home);
    fits_live.expect("live shared GPU pool headroom holds both separate homes");
    assert_eq!(allocations, 2);

    let (short_live, allocations) = load_live(2 * home - 1);
    let error =
        short_live.expect_err("one byte over the shared physical GPU pool's live free memory");
    assert!(
        matches!(
            &error,
            ExecError::Coordinator(refused) if matches!(
                **refused,
                CoordinatorError::SharedDeviceMemory {
                    pci,
                    need,
                    free,
                    charged,
                } if pci == igpu
                    && need == 2 * home
                    && free == 2 * home - 1
                    && charged == GIB - (2 * home - 1)
            )
        ),
        "{error:?}"
    );
    assert_eq!(allocations, 0);
}

/// POOT-1713: two `MemoryDomain::Local` handles on the same discrete physical GPU (`PciAddress`) are bounded
/// once against that single GPU's VRAM ceiling (`SharedDeviceCapacityExceeded`) and live free VRAM
/// (`SharedDeviceMemory`), while two `MemoryDomain::Local` handles at distinct `PciAddress`es are admitted
/// independently against each GPU's own VRAM.
///
/// Mutations, each red: omit `on_pci` or `ranks_by_pci` in `Coordinator::admit_memory` (the same-PCI discrete
/// cases allocate past the single GPU's VRAM).
#[test]
fn discrete_gpu_handles_share_vram_when_pci_matches_and_stay_independent_when_pci_differs() {
    let (graph, store, map) = step_graph();
    let home = (ROWS * WIDTH * 4) as u64;
    let gpu_a = poot_target::PciAddress {
        domain: 0,
        bus: 0x01,
        device: 0,
        function: 0,
    };
    let gpu_b = poot_target::PciAddress {
        domain: 0,
        bus: 0x41,
        device: 0,
        function: 0,
    };
    let plan_set = {
        let specs = [
            Spec::ample(MemoryDomain::Local),
            Spec::ample(MemoryDomain::Local),
        ];
        coordinator(&Arc::new(Log::default()), specs).target_set()
    };
    let plan = planned(&graph, &plan_set);

    let load = |pcis: [poot_target::PciAddress; 2], budgets: [u64; 2], frees: [u64; 2]| {
        let mut specs = [
            Spec::ample(MemoryDomain::Local),
            Spec::ample(MemoryDomain::Local),
        ];
        for i in 0..2 {
            specs[i].target = nvidia(budgets[i]);
            specs[i].free = Some(frees[i]);
            specs[i].topology = specs[i].topology.at_pci(Queried::Known(pcis[i]));
        }
        let log = Arc::new(Log::default());
        let mut coord = coordinator(&log, specs);
        let result = coord
            .load_weights(
                Arc::clone(&store),
                Arc::clone(&map),
                Some(Arc::clone(&plan)),
            )
            .map(drop);
        (result, log.allocations())
    };

    // Distinct discrete GPUs: each has VRAM for `home` only (sum `2 * home > home`), admitted!
    let (distinct, allocations) = load([gpu_a, gpu_b], [home, home], [home, home]);
    distinct.expect("two distinct discrete GPUs each hold their own home independently");
    assert_eq!(allocations, 2);

    // Same discrete GPU, static ceiling 1 byte short of `2 * home`: refused with zero allocations.
    let (same_ceiling, allocations) =
        load([gpu_a, gpu_a], [2 * home - 1, home], [2 * home, 2 * home]);
    let error = same_ceiling.expect_err("one discrete GPU named twice exceeds its VRAM ceiling");
    assert!(
        matches!(
            &error,
            ExecError::Coordinator(refused) if matches!(
                **refused,
                CoordinatorError::Capacity(AccountingError::SharedDeviceCapacityExceeded {
                    pci,
                    required,
                    usable,
                }) if pci == gpu_a && required == 2 * home && usable == 2 * home - 1
            )
        ),
        "{error:?}"
    );
    assert_eq!(allocations, 0);

    // Same discrete GPU, live free VRAM 1 byte short of `2 * home`: refused with zero allocations.
    let (same_live, allocations) = load([gpu_a, gpu_a], [GIB, GIB], [2 * home - 1, home]);
    let error = same_live.expect_err("one discrete GPU named twice exceeds its live free VRAM");
    assert!(
        matches!(
            &error,
            ExecError::Coordinator(refused) if matches!(
                **refused,
                CoordinatorError::SharedDeviceMemory {
                    pci,
                    need,
                    free,
                    charged,
                } if pci == gpu_a
                    && need == 2 * home
                    && free == 2 * home - 1
                    && charged == GIB - (2 * home - 1)
            )
        ),
        "{error:?}"
    );
    assert_eq!(allocations, 0);
}
