use crate::driver::ResourceDispatch;
use crate::owner::{DeviceOwner, PipelineShape};
use crate::resources::allocate_buffer_resources;
use poot_codegen::CompiledKernel;
use poot_runtime_common::BufferRole;
use poot_target::BufferStorage;
use std::collections::HashMap;
use std::ffi::{CStr, c_char, c_void};
use std::mem::size_of;
use std::ptr;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

/// The fence-wait bound every mock context is built with.
const WAIT_BOUND: Duration = Duration::from_millis(50);

use ash::vk::Handle;

use super::*;
use crate::graph::*;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum FailPoint {
    CreateBuffer,
    AllocateMemory,
    BindBufferMemory,
    MapMemory,
    CreateCommandPool,
    AllocateCommandBuffer,
    CreateFence,
    BeginCommandBuffer,
    /// `vkQueueSubmit` fails with out-of-memory: the spec guarantees nothing was queued.
    QueueSubmitOutOfMemory,
    /// The second `vkQueueSubmit` of the run fails with out-of-memory, after the first was accepted.
    SecondQueueSubmitOutOfMemory,
    /// `vkQueueSubmit` fails with device loss: no guarantee that nothing was queued.
    QueueSubmitDeviceLost,
    /// The submission is accepted but its fence is never signalled (a hung device).
    FenceNeverSignalled,
    /// `vkWaitForFences` fails after a successful submit.
    WaitForFences,
}

struct MockDispatch {
    events: Mutex<Vec<&'static str>>,
    fail_at: Mutex<Option<FailPoint>>,
    next_handle: AtomicU64,
    backing: Mutex<Box<[f32]>>,
}

impl MockDispatch {
    fn new(fail_at: Option<FailPoint>) -> Self {
        Self {
            events: Mutex::new(Vec::new()),
            fail_at: Mutex::new(fail_at),
            next_handle: AtomicU64::new(10),
            backing: Mutex::new(vec![0.0; 1 << 18].into_boxed_slice()),
        }
    }

    fn event(&self, name: &'static str) {
        self.events.lock().unwrap().push(name);
    }

    fn fail_at(&self) -> Option<FailPoint> {
        *self.fail_at.lock().unwrap()
    }

    fn set_fail_at(&self, point: Option<FailPoint>) {
        *self.fail_at.lock().unwrap() = point;
    }

    fn result<T: Handle>(&self, point: FailPoint) -> Result<T, ash::vk::Result> {
        if self.fail_at() == Some(point) {
            return Err(ash::vk::Result::ERROR_UNKNOWN);
        }
        Ok(T::from_raw(
            self.next_handle.fetch_add(1, Ordering::Relaxed),
        ))
    }

    fn events(&self) -> Vec<&'static str> {
        self.events.lock().unwrap().clone()
    }
}

impl ResourceDispatch for MockDispatch {
    unsafe fn create_buffer(
        &self,
        _device: &ash::Device,
        info: &ash::vk::BufferCreateInfo<'_>,
    ) -> Result<ash::vk::Buffer, ash::vk::Result> {
        self.event("create_buffer");
        // A zero size violates VUID-VkBufferCreateInfo-size-00912; the mock fails the call the way a
        // validating driver reports invalid usage.
        if info.size == 0 {
            return Err(ash::vk::Result::ERROR_VALIDATION_FAILED_EXT);
        }
        self.result(FailPoint::CreateBuffer)
    }

    unsafe fn get_buffer_memory_requirements(
        &self,
        _device: &ash::Device,
        _buffer: ash::vk::Buffer,
    ) -> ash::vk::MemoryRequirements {
        self.event("get_buffer_memory_requirements");
        ash::vk::MemoryRequirements {
            size: 64,
            alignment: 4,
            memory_type_bits: 1,
        }
    }

    unsafe fn allocate_memory(
        &self,
        _device: &ash::Device,
        _info: &ash::vk::MemoryAllocateInfo<'_>,
    ) -> Result<ash::vk::DeviceMemory, ash::vk::Result> {
        self.event("allocate_memory");
        self.result(FailPoint::AllocateMemory)
    }

    unsafe fn bind_buffer_memory(
        &self,
        _device: &ash::Device,
        _buffer: ash::vk::Buffer,
        _memory: ash::vk::DeviceMemory,
    ) -> Result<(), ash::vk::Result> {
        self.event("bind_buffer_memory");
        if self.fail_at() == Some(FailPoint::BindBufferMemory) {
            Err(ash::vk::Result::ERROR_UNKNOWN)
        } else {
            Ok(())
        }
    }

    unsafe fn map_memory(
        &self,
        _device: &ash::Device,
        _memory: ash::vk::DeviceMemory,
    ) -> Result<*mut c_void, ash::vk::Result> {
        self.event("map_memory");
        if self.fail_at() == Some(FailPoint::MapMemory) {
            return Err(ash::vk::Result::ERROR_UNKNOWN);
        }
        // The pointer stays valid after the lock is released: the boxed backing is never resized.
        Ok(self.backing.lock().unwrap().as_mut_ptr().cast())
    }

    unsafe fn unmap_memory(&self, _device: &ash::Device, _memory: ash::vk::DeviceMemory) {
        self.event("unmap_memory");
    }

    unsafe fn destroy_buffer(&self, _device: &ash::Device, _buffer: ash::vk::Buffer) {
        self.event("destroy_buffer");
    }

    unsafe fn free_memory(&self, _device: &ash::Device, _memory: ash::vk::DeviceMemory) {
        self.event("free_memory");
    }

    unsafe fn create_command_pool(
        &self,
        _device: &ash::Device,
        _info: &ash::vk::CommandPoolCreateInfo<'_>,
    ) -> Result<ash::vk::CommandPool, ash::vk::Result> {
        self.event("create_command_pool");
        self.result(FailPoint::CreateCommandPool)
    }

    unsafe fn allocate_command_buffers(
        &self,
        _device: &ash::Device,
        _info: &ash::vk::CommandBufferAllocateInfo<'_>,
    ) -> Result<Vec<ash::vk::CommandBuffer>, ash::vk::Result> {
        self.event("allocate_command_buffers");
        self.result(FailPoint::AllocateCommandBuffer)
            .map(|command_buffer| vec![command_buffer])
    }

    unsafe fn create_fence(
        &self,
        _device: &ash::Device,
        _info: &ash::vk::FenceCreateInfo<'_>,
    ) -> Result<ash::vk::Fence, ash::vk::Result> {
        self.event("create_fence");
        self.result(FailPoint::CreateFence)
    }

    unsafe fn begin_command_buffer(
        &self,
        _device: &ash::Device,
        _command_buffer: ash::vk::CommandBuffer,
        _info: &ash::vk::CommandBufferBeginInfo<'_>,
    ) -> Result<(), ash::vk::Result> {
        self.event("begin_command_buffer");
        if self.fail_at() == Some(FailPoint::BeginCommandBuffer) {
            Err(ash::vk::Result::ERROR_UNKNOWN)
        } else {
            Ok(())
        }
    }

    unsafe fn end_command_buffer(
        &self,
        _device: &ash::Device,
        _command_buffer: ash::vk::CommandBuffer,
    ) -> Result<(), ash::vk::Result> {
        self.event("end_command_buffer");
        Ok(())
    }

    unsafe fn reset_fences(
        &self,
        _device: &ash::Device,
        _fences: &[ash::vk::Fence],
    ) -> Result<(), ash::vk::Result> {
        self.event("reset_fences");
        Ok(())
    }

    unsafe fn queue_submit(
        &self,
        _device: &ash::Device,
        _queue: ash::vk::Queue,
        _submits: &[ash::vk::SubmitInfo<'_>],
        _fence: ash::vk::Fence,
    ) -> Result<(), ash::vk::Result> {
        self.event("queue_submit");
        let submits = self
            .events()
            .iter()
            .filter(|&&e| e == "queue_submit")
            .count();
        match self.fail_at() {
            Some(FailPoint::SecondQueueSubmitOutOfMemory) if submits == 2 => {
                Err(ash::vk::Result::ERROR_OUT_OF_DEVICE_MEMORY)
            }
            Some(FailPoint::QueueSubmitOutOfMemory) => {
                Err(ash::vk::Result::ERROR_OUT_OF_DEVICE_MEMORY)
            }
            Some(FailPoint::QueueSubmitDeviceLost) => Err(ash::vk::Result::ERROR_DEVICE_LOST),
            _ => Ok(()),
        }
    }

    unsafe fn wait_for_fences(
        &self,
        _device: &ash::Device,
        _fences: &[ash::vk::Fence],
        timeout: std::time::Duration,
    ) -> Result<(), ash::vk::Result> {
        self.event("wait_for_fences");
        match self.fail_at() {
            Some(FailPoint::WaitForFences) => Err(ash::vk::Result::ERROR_OUT_OF_HOST_MEMORY),
            // A fence nothing signals: it blocks for the whole bound, then reports the timeout. With no
            // bound it would block forever, which is the hang the bound exists to prevent.
            Some(FailPoint::FenceNeverSignalled) => {
                if timeout >= Duration::from_secs(3600) {
                    std::thread::sleep(Duration::from_secs(3600));
                }
                std::thread::sleep(timeout);
                Err(ash::vk::Result::TIMEOUT)
            }
            _ => Ok(()),
        }
    }

    unsafe fn destroy_fence(&self, _device: &ash::Device, _fence: ash::vk::Fence) {
        self.event("destroy_fence");
    }

    unsafe fn destroy_descriptor_pool(
        &self,
        _device: &ash::Device,
        _pool: ash::vk::DescriptorPool,
    ) {
        self.event("destroy_descriptor_pool");
    }

    unsafe fn destroy_command_pool(&self, _device: &ash::Device, _pool: ash::vk::CommandPool) {
        self.event("destroy_command_pool");
    }

    unsafe fn destroy_pipeline(&self, _device: &ash::Device, _pipeline: ash::vk::Pipeline) {
        self.event("destroy_pipeline");
    }

    unsafe fn destroy_pipeline_layout(
        &self,
        _device: &ash::Device,
        _layout: ash::vk::PipelineLayout,
    ) {
        self.event("destroy_pipeline_layout");
    }

    unsafe fn destroy_descriptor_set_layout(
        &self,
        _device: &ash::Device,
        _layout: ash::vk::DescriptorSetLayout,
    ) {
        self.event("destroy_descriptor_set_layout");
    }

    unsafe fn destroy_shader_module(&self, _device: &ash::Device, _module: ash::vk::ShaderModule) {
        self.event("destroy_shader_module");
    }

    unsafe fn destroy_device(&self, _device: &ash::Device) {
        self.event("destroy_device");
    }

    unsafe fn destroy_instance(&self, _instance: &ash::Instance) {
        self.event("destroy_instance");
    }

    fn release_loader(&self) {
        self.event("release_loader");
    }
}

unsafe extern "system" fn no_instance_proc_addr(
    _instance: ash::vk::Instance,
    _name: *const c_char,
) -> ash::vk::PFN_vkVoidFunction {
    None
}

fn mock_context(fail_at: Option<FailPoint>) -> (VulkanContext, Arc<MockDispatch>) {
    let mock = Arc::new(MockDispatch::new(fail_at));
    let static_fn = ash::StaticFn {
        get_instance_proc_addr: no_instance_proc_addr,
    };
    // SAFETY: `no_instance_proc_addr` has the loader signature and resolves nothing. No function of
    // this entry, instance or device is ever called: every native call goes through the mock dispatch.
    let entry = unsafe { ash::Entry::from_static_fn(static_fn) };
    // SAFETY: as above; the null function pointers are never called.
    let instance = unsafe {
        ash::Instance::load_with(|_name: &CStr| ptr::null(), ash::vk::Instance::from_raw(1))
    };
    // SAFETY: as above; the null function pointers are never called.
    let device =
        unsafe { ash::Device::load_with(|_name: &CStr| ptr::null(), ash::vk::Device::from_raw(2)) };
    let dispatch: Arc<dyn ResourceDispatch> = mock.clone();
    let owner = Arc::new(DeviceOwner::new(
        device,
        instance,
        entry,
        ash::vk::Queue::from_raw(3),
        dispatch,
        None,
        WAIT_BOUND,
    ));
    (
        VulkanContext {
            instance: owner.instance.clone(),
            device: owner.device.clone(),
            physical_device: ash::vk::PhysicalDevice::null(),
            queue_family_index: 0,
            timestamp_period_ns: 0.0,
            timestamp_valid_mask: 0,
            coopmat_subgroup_sizes: None,
            shuffle_subgroup_size: None,
            max_workgroup_count: [65_535, 65_535, 65_535],
            device_caps: poot_target::DeviceCaps {
                max_buffer_bytes: u64::MAX,
                lds_bytes: 0,
                max_workgroup_size: [1, 1, 1],
                max_workgroup_invocations: 1,
                subgroup: poot_target::Queried::Unknown,
                max_grid: [65_535, 65_535, 65_535],
                watchdog_budget: None,
                matrix_units: poot_target::Queried::Unknown,
                register_file: poot_target::Queried::Unknown,
                known_miscompiles: poot_target::KnownMiscompiles::default(),
                compute_units: poot_target::Queried::Known(poot_target::STRIX_HALO_COMPUTE_UNITS),
                memory_budget_bytes: None,
                dram_channels: None,
                shader_features: poot_target::ShaderFeatures::default(),
                e4m3_storage: poot_target::E4m3Storage::None,
                native_two_byte_floats: false,
                rounding_conversions: poot_target::RoundingConversions::NONE,
                storage_offset_align: std::num::NonZeroU64::new(256).unwrap(),
                perf_calibration: poot_target::calibration::Calibrated::Portable,
                async_global_to_lds: false,
                lds_bytes_per_compute_unit: poot_target::Queried::Unknown,
            },
            memory_budget: false,
            memory_domain: poot_target::MemoryDomain::Host,
            pci_address: poot_target::Queried::Unknown,
            pipeline_cache: HashMap::new(),
            pipeline_builds: 0,
            graphs_recorded: AtomicUsize::new(0),
            owner,
        },
        mock,
    )
}

/// A pipeline of fake handles for a kernel of `data_buffers` f32 arguments, owned by `context`'s device.
fn mock_pipeline(context: &VulkanContext, data_buffers: usize) -> Arc<Pipeline> {
    Arc::new(Pipeline {
        module: ash::vk::ShaderModule::from_raw(20),
        dsl: ash::vk::DescriptorSetLayout::from_raw(21),
        pipeline_layout: ash::vk::PipelineLayout::from_raw(22),
        pipeline: ash::vk::Pipeline::from_raw(23),
        shape: PipelineShape::of(&test_kernel(data_buffers)).expect("a SPIR-V test kernel"),
        owner: Arc::clone(&context.owner),
    })
}

fn mock_buffer(context: &VulkanContext, byte_len: usize) -> Result<VulkanBuffer, VulkanError> {
    mock_buffer_with_storage(context, byte_len, BufferStorage::f32())
}

/// `data` as little-endian bytes, for [`VulkanBuffer::write_with`] (Card 547a: the storage-typed
/// primitive replacing the deleted per-dtype `write_f32`).
fn f32_bytes(data: &[f32]) -> Vec<u8> {
    data.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// [`VulkanBuffer::read_bytes`] decoded as little-endian f32, for the deleted per-dtype `read_f32`'s
/// test callers.
fn read_f32_bytes(buffer: &VulkanBuffer) -> Result<Vec<f32>, VulkanError> {
    let mut bytes = vec![0u8; buffer.elem_count() as usize * 4];
    buffer.read_bytes(&mut bytes)?;
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

fn mock_buffer_with_storage(
    context: &VulkanContext,
    byte_len: usize,
    storage: BufferStorage,
) -> Result<VulkanBuffer, VulkanError> {
    let resources = allocate_buffer_resources(&context.owner, byte_len, |_reqs| Some(0))?;
    Ok(VulkanBuffer::from_resources(
        resources,
        byte_len,
        storage,
        BufferRole::Activation,
        &context.owner,
    ))
}

/// Card 527 (R484-001, R471-009): before this card a Vulkan buffer carried no element kind at all, so
/// any dtype bound cleanly. `bf16_packed()` canonicalizes on `ElementKind::I32` (review F2, the word a
/// packed-BF16 upload would use if this runtime ever packed); a packed-BF16 value and a plain dense I32
/// value share native element kind, so only the full `BufferStorage` comparison (not element kind
/// alone) tells them apart. `poot-vulkan-runtime` has no `*-gpu` binder crate yet (raw Vulkan's
/// executor is a later card, D4), so this calls `check_storage` directly on a real allocation.
///
/// Card 547a: `check_storage` is `#[cfg(test)]` (Card 547a: `read_bytes`/`write_with`, this
/// crate's own storage-typed primitives, are deliberately dtype-agnostic and never call it), so this is
/// evidence that the full storage contract check itself is correct, not evidence that a release bind
/// path enforces it - there is no such path on this backend yet. Wire `check_storage` into a real
/// bind-time entry point when D4 lands the Vulkan binder.
#[test]
fn bf16_packed_word_rejected_by_dense_i32_bind() {
    let (context, _mock) = mock_context(None);
    let buffer =
        mock_buffer_with_storage(&context, 4 * size_of::<i32>(), BufferStorage::bf16_packed())
            .expect("mock allocation");

    let error = buffer
        .check_storage("test_bind", BufferStorage::i32())
        .expect_err("packed bf16 lanes must not bind as dense I32");
    let VulkanError::RepresentationMismatch {
        op: "test_bind",
        expected,
        actual,
    } = error
    else {
        panic!("expected RepresentationMismatch, got {error:?}");
    };
    assert_eq!(expected, BufferStorage::i32());
    assert_eq!(actual, BufferStorage::bf16_packed());
    assert_eq!(actual.element(), expected.element(), "same native element");
}

/// Card 527 (R471-009): a buffer allocated dense F32 bound as BF16 - this runtime carried no element
/// kind at all before this card, so any dtype was previously accepted.
#[test]
fn dense_f32_buffer_rejects_a_bf16_bind() {
    let (context, _mock) = mock_context(None);
    let buffer = mock_buffer(&context, 2 * size_of::<f32>()).expect("mock allocation");

    let error = buffer
        .check_storage("test_bind", BufferStorage::bf16())
        .expect_err("a dense F32 buffer must not bind as BF16");
    let VulkanError::RepresentationMismatch {
        op: "test_bind", ..
    } = error
    else {
        panic!("expected RepresentationMismatch, got {error:?}");
    };
}

#[test]
fn buffer_and_clone_outlive_context_and_readback_does_not_alias_writes() {
    let (context, mock) = mock_context(None);
    let buffer = mock_buffer(&context, 3 * size_of::<f32>()).expect("mock allocation");
    write_host_bytes(&buffer, 0, &f32_bytes(&[1.0, 2.0, 3.0])).expect("write");
    let clone = buffer.clone();
    let snapshot: Vec<f32> = read_f32_bytes(&buffer).expect("read back");

    drop(context);
    assert!(!mock.events().contains(&"destroy_device"));

    write_host_bytes(&clone, 0, &f32_bytes(&[4.0, 5.0, 6.0])).expect("write");
    assert_eq!(snapshot, [1.0, 2.0, 3.0]);
    assert_eq!(read_f32_bytes(&buffer).expect("read back"), [4.0, 5.0, 6.0]);

    drop(buffer);
    assert_eq!(
        mock.events()
            .iter()
            .filter(|&&e| e == "unmap_memory")
            .count(),
        0
    );
    drop(clone);
    assert_eq!(
        &mock.events()[mock.events().len() - 6..],
        [
            "unmap_memory",
            "destroy_buffer",
            "free_memory",
            "destroy_device",
            "destroy_instance",
            "release_loader",
        ]
    );
}

#[test]
fn recorded_graph_directly_retains_owner_and_replays_after_context_drop() {
    let (context, mock) = mock_context(None);
    let graph = context.begin_graph(GraphTiming::Off).expect("mock graph");
    let graph = context.end_graph(graph).expect("end mock graph");

    drop(context);
    assert!(!mock.events().contains(&"destroy_device"));
    graph.replay().expect("synchronous mock replay");
    assert_eq!(
        &mock.events()[mock.events().len() - 3..],
        ["reset_fences", "queue_submit", "wait_for_fences"]
    );

    drop(graph);
    assert_eq!(
        &mock.events()[mock.events().len() - 6..],
        [
            "destroy_fence",
            "destroy_fence",
            "destroy_command_pool",
            "destroy_device",
            "destroy_instance",
            "release_loader",
        ]
    );
}

#[test]
fn recorded_graph_retains_buffers_and_pipelines_after_context_drop() {
    let (mut context, mock) = mock_context(None);
    let buffer = mock_buffer(&context, size_of::<f32>()).expect("mock allocation");
    let mut graph = context.begin_graph(GraphTiming::Off).expect("mock graph");
    graph.core.held.push(buffer);
    let pipeline = mock_pipeline(&context, 1);
    graph.core.pipelines.push(Arc::clone(&pipeline));
    context.pipeline_cache.insert("mock".into(), pipeline);
    let graph = context.end_graph(graph).expect("end mock graph");

    drop(context);
    assert!(!mock.events().contains(&"destroy_pipeline"));
    assert!(!mock.events().contains(&"destroy_device"));

    graph.replay().expect("synchronous mock replay");
    assert_eq!(
        &mock.events()[mock.events().len() - 3..],
        ["reset_fences", "queue_submit", "wait_for_fences"]
    );
    drop(graph);
    assert_eq!(
        &mock.events()[mock.events().len() - 13..],
        [
            "destroy_fence",
            "destroy_fence",
            "destroy_command_pool",
            "unmap_memory",
            "destroy_buffer",
            "free_memory",
            "destroy_pipeline",
            "destroy_pipeline_layout",
            "destroy_descriptor_set_layout",
            "destroy_shader_module",
            "destroy_device",
            "destroy_instance",
            "release_loader",
        ]
    );
}

#[test]
fn buffer_partial_failures_clean_up_exactly_acquired_resources() {
    let cases: &[(FailPoint, &[&str])] = &[
        (FailPoint::CreateBuffer, &["create_buffer"]),
        (
            FailPoint::AllocateMemory,
            &[
                "create_buffer",
                "get_buffer_memory_requirements",
                "allocate_memory",
                "destroy_buffer",
            ],
        ),
        (
            FailPoint::BindBufferMemory,
            &[
                "create_buffer",
                "get_buffer_memory_requirements",
                "allocate_memory",
                "bind_buffer_memory",
                "destroy_buffer",
                "free_memory",
            ],
        ),
        (
            FailPoint::MapMemory,
            &[
                "create_buffer",
                "get_buffer_memory_requirements",
                "allocate_memory",
                "bind_buffer_memory",
                "map_memory",
                "destroy_buffer",
                "free_memory",
            ],
        ),
    ];
    for &(fail_at, expected) in cases {
        let (context, mock) = mock_context(Some(fail_at));
        assert!(mock_buffer(&context, size_of::<f32>()).is_err());
        assert_eq!(mock.events(), expected, "failure at {fail_at:?}");
    }

    let (context, mock) = mock_context(None);
    assert!(allocate_buffer_resources(&context.owner, size_of::<f32>(), |_reqs| None).is_err());
    assert_eq!(
        mock.events(),
        [
            "create_buffer",
            "get_buffer_memory_requirements",
            "destroy_buffer"
        ]
    );
}

#[test]
fn graph_partial_failures_clean_up_exactly_acquired_resources() {
    let cases: &[(FailPoint, &[&str])] = &[
        (FailPoint::CreateCommandPool, &["create_command_pool"]),
        (
            FailPoint::AllocateCommandBuffer,
            &[
                "create_command_pool",
                "allocate_command_buffers",
                "destroy_command_pool",
            ],
        ),
        (
            FailPoint::CreateFence,
            &[
                "create_command_pool",
                "allocate_command_buffers",
                "create_fence",
                "destroy_command_pool",
            ],
        ),
        (
            FailPoint::BeginCommandBuffer,
            &[
                "create_command_pool",
                "allocate_command_buffers",
                "create_fence",
                "create_fence",
                "begin_command_buffer",
                "destroy_fence",
                "destroy_fence",
                "destroy_command_pool",
            ],
        ),
    ];
    for &(fail_at, expected) in cases {
        let (context, mock) = mock_context(Some(fail_at));
        assert!(context.begin_graph(GraphTiming::Off).is_err());
        assert_eq!(mock.events(), expected, "failure at {fail_at:?}");
    }
}

/// A recorded graph holding one buffer, finished and ready to replay, plus a second handle to the buffer.
fn mock_replayable_graph(
    fail_at: FailPoint,
) -> (VulkanContext, Arc<MockDispatch>, VulkanGraph, VulkanBuffer) {
    let (context, mock) = mock_context(None);
    let buffer = mock_buffer(&context, size_of::<f32>()).expect("mock allocation");
    let mut graph = context.begin_graph(GraphTiming::Off).expect("mock graph");
    graph.core.held.push(buffer.clone());
    let graph = context.end_graph(graph).expect("end mock graph");
    mock.set_fail_at(Some(fail_at));
    (context, mock, graph, buffer)
}

const DESTROY_EVENTS: &[&str] = &[
    "unmap_memory",
    "destroy_buffer",
    "free_memory",
    "destroy_fence",
    "destroy_descriptor_pool",
    "destroy_command_pool",
    "destroy_device",
    "destroy_instance",
    "release_loader",
];

/// M2 (Card 516b review): once a submitted replay's fence wait fails, the command buffer may still be
/// pending. Nothing it references is destroyed, the graph cannot be resubmitted, and mapped memory
/// cannot be read or written.
#[test]
fn failed_fence_wait_after_submit_poisons_and_leaks_everything() {
    let (context, mock, graph, buffer) = mock_replayable_graph(FailPoint::WaitForFences);
    let before = mock.events().len();
    let result = graph.replay();
    assert!(
        matches!(
            result,
            Err(VulkanError::SubmissionLost(
                ash::vk::Result::ERROR_OUT_OF_HOST_MEMORY
            ))
        ),
        "got {result:?}"
    );
    assert_eq!(
        &mock.events()[before..],
        ["reset_fences", "queue_submit", "wait_for_fences"]
    );

    let after_loss = mock.events().len();
    assert!(matches!(
        graph.replay(),
        Err(VulkanError::Poisoned { op: "replay" })
    ));
    assert!(matches!(
        buffer.read_bytes(&mut [0u8; 4]),
        Err(VulkanError::Poisoned { op: "read_bytes" })
    ));
    assert!(matches!(
        write_host_bytes(&buffer, 0, &[0u8; 4]),
        Err(VulkanError::Poisoned { op: "write_with" })
    ));
    assert!(matches!(
        context.begin_graph(GraphTiming::Off),
        Err(VulkanError::Poisoned { op: "begin_graph" })
    ));
    assert_eq!(
        mock.events().len(),
        after_loss,
        "a poisoned device makes no further native call"
    );

    drop(graph);
    drop(buffer);
    drop(context);
    let teardown = &mock.events()[after_loss..];
    assert!(
        teardown.iter().all(|event| !DESTROY_EVENTS.contains(event)),
        "nothing a lost submission could reference may be destroyed; got {teardown:?}"
    );
}

/// SC-004 (raw Vulkan): a fence nothing signals ends the wait at the configured bound with the typed
/// `WaitTimeout`, poisons the device, and leaks instead of destroying. Mutation: pass `Duration::MAX`
/// to `wait_for_fences` in `DeviceOwner::submit_and_wait`; the mock fence then blocks for an hour and
/// the test hangs to the harness timeout (red).
#[test]
fn a_fence_that_never_signals_times_out_within_the_bound_and_poisons() {
    let (context, mock, graph, buffer) = mock_replayable_graph(FailPoint::FenceNeverSignalled);
    let start = std::time::Instant::now();
    let result = graph.replay();
    assert!(
        matches!(result, Err(VulkanError::WaitTimeout { secs: 0 })),
        "got {result:?}"
    );
    assert!(start.elapsed() >= WAIT_BOUND && start.elapsed() < WAIT_BOUND * 20);
    assert!(matches!(
        graph.replay(),
        Err(VulkanError::Poisoned { op: "replay" })
    ));
    let after_loss = mock.events().len();
    drop(graph);
    drop(buffer);
    drop(context);
    assert!(
        mock.events()[after_loss..]
            .iter()
            .all(|event| !DESTROY_EVENTS.contains(event)),
        "a hung submission may still reference everything: nothing is destroyed"
    );
}

#[test]
fn submit_lost_to_device_loss_poisons() {
    let (_context, mock, graph, buffer) = mock_replayable_graph(FailPoint::QueueSubmitDeviceLost);
    let before = mock.events().len();
    assert!(matches!(
        graph.replay(),
        Err(VulkanError::SubmissionLost(
            ash::vk::Result::ERROR_DEVICE_LOST
        ))
    ));
    assert_eq!(&mock.events()[before..], ["reset_fences", "queue_submit"]);
    assert!(matches!(
        buffer.read_bytes(&mut [0u8; 4]),
        Err(VulkanError::Poisoned { .. })
    ));
}

/// An out-of-memory submit leaves nothing queued (the spec guarantees it): a typed error, no poison,
/// and the graph replays and tears down normally afterwards.
#[test]
fn submit_refused_for_memory_is_retired_not_poisoned() {
    let (context, mock, graph, buffer) = mock_replayable_graph(FailPoint::QueueSubmitOutOfMemory);
    assert!(matches!(
        graph.replay(),
        Err(VulkanError::Vk(ash::vk::Result::ERROR_OUT_OF_DEVICE_MEMORY))
    ));
    mock.set_fail_at(None);
    graph
        .replay()
        .expect("the retired submission left the graph replayable");
    assert!(buffer.read_bytes(&mut [0u8; 4]).is_ok());
    drop((graph, buffer, context));
    assert_eq!(
        &mock.events()[mock.events().len() - 9..],
        [
            "destroy_fence",
            "destroy_fence",
            "destroy_command_pool",
            "unmap_memory",
            "destroy_buffer",
            "free_memory",
            "destroy_device",
            "destroy_instance",
            "release_loader",
        ]
    );
}

/// A graph of `segments` command buffers, finished and ready to replay on a mock device. The mock records no
/// commands, so each cut is preceded by the one count a recorded command would have set; the cut, the end and
/// the replay are the production paths.
fn mock_segmented_graph(segments: usize) -> (VulkanContext, Arc<MockDispatch>, VulkanGraph) {
    let (context, mock) = mock_context(None);
    let mut graph = context.begin_graph(GraphTiming::Off).expect("mock graph");
    for _ in 1..segments {
        graph.core.commands_in_segment = 1;
        context.cut_graph(&mut graph).expect("mock cut");
    }
    let graph = context.end_graph(graph).expect("end mock graph");
    assert_eq!(graph.segment_count(), segments);
    (context, mock, graph)
}

/// The submissions pending after each native call of `events`: a submit queues one, a fence wait retires the
/// oldest.
fn pending_after_each(events: &[&str]) -> Vec<usize> {
    let mut pending = 0usize;
    events
        .iter()
        .map(|&event| {
            match event {
                "queue_submit" => pending += 1,
                "wait_for_fences" => pending -= 1,
                _ => {}
            }
            pending
        })
        .collect()
}

/// POOT-1449: a replay cut into several submissions keeps two pending and waits only for the oldest, so the
/// device always has the next segment queued while it runs the previous one; the host waits out the last two
/// before returning. Five segments are five submits; the third needs the first retired, the fourth the second,
/// the fifth the third, and two waits close the replay. Waiting after every segment (the pre-1449 replay) never
/// holds two pending.
///
/// Mutation: `IN_FLIGHT_SUBMITS` of 1 in `graph.rs` (one fence, a wait after every submit): the pending peak is
/// 1 and the first assertion goes red.
#[test]
fn a_cut_replay_keeps_two_submissions_pending() {
    let (_context, mock, graph) = mock_segmented_graph(5);
    let before = mock.events().len();
    graph.replay().expect("mock replay");
    let events = mock.events()[before..].to_vec();
    let pending = pending_after_each(&events);
    assert_eq!(
        pending.iter().max(),
        Some(&2),
        "two submissions in flight: {events:?}"
    );
    assert_eq!(
        events.iter().filter(|&&e| e == "queue_submit").count(),
        5,
        "every segment is submitted once"
    );
    assert_eq!(
        events.iter().filter(|&&e| e == "wait_for_fences").count(),
        5,
        "every submission is waited exactly once"
    );
    assert_eq!(
        pending.last(),
        Some(&0),
        "nothing pending when replay returns"
    );
    // The window is full from the second submit on, and the third submit is preceded by the wait that
    // makes room for it.
    assert_eq!(
        &events[..8],
        [
            "reset_fences",
            "queue_submit",
            "reset_fences",
            "queue_submit",
            "wait_for_fences",
            "reset_fences",
            "queue_submit",
            "wait_for_fences",
        ]
    );
}

/// A graph shorter than the window waits only at the end: the device is never asked to idle for it.
#[test]
fn a_replay_inside_the_window_waits_once_at_the_end() {
    let (_context, mock, graph) = mock_segmented_graph(2);
    let before = mock.events().len();
    graph.replay().expect("mock replay");
    assert_eq!(
        &mock.events()[before..],
        [
            "reset_fences",
            "queue_submit",
            "reset_fences",
            "queue_submit",
            "wait_for_fences",
            "wait_for_fences",
        ]
    );
}

/// A submit refused for memory after an earlier segment was accepted: the accepted one is still running, so the
/// replay waits it out before the error returns (the caller may drop the graph on that error), and the device
/// stays usable.
///
/// Mutation: skip `wait_pending` when `submit_segments` failed (`VulkanGraph::replay`): the event list ends at
/// the refused submit and the assertion goes red.
#[test]
fn a_refused_submit_retires_the_pending_ones_first() {
    let (context, mock, graph) = mock_segmented_graph(3);
    mock.set_fail_at(Some(FailPoint::SecondQueueSubmitOutOfMemory));
    let before = mock.events().len();
    assert!(matches!(
        graph.replay(),
        Err(VulkanError::Vk(ash::vk::Result::ERROR_OUT_OF_DEVICE_MEMORY))
    ));
    assert_eq!(
        &mock.events()[before..],
        [
            "reset_fences",
            "queue_submit",
            "reset_fences",
            "queue_submit",
            "wait_for_fences",
        ],
        "the first submission is retired before the error returns"
    );
    assert!(!context.is_poisoned());
}

/// SC-003: a zero-size buffer request is refused with a typed error before `vkCreateBuffer`.
#[test]
fn zero_size_buffer_is_refused_before_the_driver_call() {
    let (context, mock) = mock_context(None);
    let result = mock_buffer(&context, 0);
    assert!(
        matches!(result, Err(VulkanError::ZeroSizeBuffer)),
        "a zero-size buffer must be refused with ZeroSizeBuffer, got {:?}",
        result.as_ref().err()
    );
    assert_eq!(
        mock.events(),
        Vec::<&str>::new(),
        "no driver call may be made"
    );
}

#[test]
fn buffer_whose_element_count_exceeds_u32_is_refused() {
    let (context, mock) = mock_context(None);
    let bytes = (u32::MAX as usize + 1) * 4;
    let result = mock_buffer(&context, bytes);
    assert!(
        matches!(result, Err(VulkanError::BufferTooLarge { bytes: b }) if b == bytes),
        "got {:?}",
        result.as_ref().err()
    );
    assert_eq!(mock.events(), Vec::<&str>::new());
}

fn test_kernel(data_buffers: usize) -> CompiledKernel {
    test_kernel_with_code(data_buffers, 0x0723_0203)
}

fn test_kernel_with_code(data_buffers: usize, first_word: u32) -> CompiledKernel {
    // Never reaches the driver: every test below is refused before a pipeline is built.
    let args: Vec<poot_codegen::ArgSchema> = (0..data_buffers)
        .map(|_| {
            poot_codegen::ArgSchema::new(
                poot_target::ElementKind::F32,
                poot_target::ArgAccess::Read,
            )
        })
        .collect();
    // SAFETY: test-only handle whose code is never dispatched to a real driver (every test below is
    // refused by the schema/foreign-object check first).
    unsafe {
        CompiledKernel::new(
            poot_target::TargetId::Gpu(poot_target::Backend::SpirvVulkan),
            "main",
            poot_codegen::KernelCode::SpirvWords(Box::new([first_word])),
            args,
            false,
        )
    }
}

#[test]
fn dispatch_refuses_a_buffer_count_other_than_the_kernels() {
    let (context, _mock) = mock_context(None);
    let buffer = mock_buffer(&context, 4 * size_of::<f32>()).expect("mock allocation");
    let result = context.dispatch(&test_kernel(2), [64, 1, 1], [4, 1, 1], &[&buffer]);
    assert!(
        matches!(
            result,
            Err(VulkanError::KernelArgs(
                poot_codegen::KernelArgError::Count {
                    expected: 2,
                    actual: 1
                }
            ))
        ),
        "got {result:?}"
    );
}

#[test]
fn dispatch_and_recording_refuse_objects_of_another_context() {
    let (context, _mock) = mock_context(None);
    let (other, _other_mock) = mock_context(None);
    let foreign = mock_buffer(&other, 4 * size_of::<f32>()).expect("mock allocation");
    let kernel = test_kernel(1);
    let result = context.dispatch(&kernel, [64, 1, 1], [4, 1, 1], &[&foreign]);
    assert!(
        matches!(result, Err(VulkanError::ForeignObject { object: "buffer" })),
        "got {result:?}"
    );

    let mut foreign_graph = other.begin_graph(GraphTiming::Off).expect("mock graph");
    let own = mock_buffer(&context, 4 * size_of::<f32>()).expect("mock allocation");
    let pipeline = mock_pipeline(&context, 1);
    let args = [VulkanKernelArg {
        buffer: &own,
        offset: 0,
        elems: 4,
    }];
    let result = context.record_dispatch(
        &mut foreign_graph,
        "k",
        &pipeline,
        [64, 1, 1],
        [4, 1, 1],
        &args,
    );
    assert!(
        matches!(result, Err(VulkanError::ForeignObject { object: "graph" })),
        "got {result:?}"
    );
    let mut own_graph = context.begin_graph(GraphTiming::Off).expect("mock graph");
    let foreign_pipeline = mock_pipeline(&other, 1);
    let result = context.record_dispatch(
        &mut own_graph,
        "k",
        &foreign_pipeline,
        [64, 1, 1],
        [4, 1, 1],
        &args,
    );
    assert!(
        matches!(
            result,
            Err(VulkanError::ForeignObject { object: "pipeline" })
        ),
        "got {result:?}"
    );
    let result = context.record_copy(&mut own_graph, &own, 0, &foreign);
    assert!(
        matches!(result, Err(VulkanError::ForeignObject { object: "buffer" })),
        "got {result:?}"
    );
    let result = context.end_graph(foreign_graph);
    assert!(
        matches!(result, Err(VulkanError::ForeignObject { object: "graph" })),
        "got {:?}",
        result.as_ref().err()
    );
    assert_eq!(context.graphs_recorded(), 0);
}

/// SC-001: a grid over the device's `maxComputeWorkGroupCount` is refused with the typed `GridCap`, before
/// anything is recorded, never folded onto y (a kernel planned as a 1-D launch reads only x, so a fold
/// computes wrong results silently). The mock context's limit is 65535 per axis.
///
/// Mutation: restore the fold in `resolve_groups` (`poot_runtime_common::fold_grid` over the limits); the
/// 66560-group launch becomes `[65535, 2, 1]`, the dispatch is recorded, and this row goes red (on a
/// real device it was observed diverging from the oracle by 5.769e-1 on a flash prefill).
#[test]
fn a_grid_over_the_device_limit_is_refused_not_folded() {
    let (context, _mock) = mock_context(None);
    let mut graph = context.begin_graph(GraphTiming::Off).expect("mock graph");
    let buffer = mock_buffer(&context, 4 * size_of::<f32>()).expect("mock allocation");
    let pipeline = mock_pipeline(&context, 1);
    let args = [VulkanKernelArg {
        buffer: &buffer,
        offset: 0,
        elems: 4,
    }];
    let result = context.record_dispatch(
        &mut graph,
        "k",
        &pipeline,
        [64, 1, 1],
        [66_560 * 64, 1, 1],
        &args,
    );
    assert!(
        matches!(result, Err(VulkanError::GridCap([66_560, 1, 1], 65_535))),
        "got {result:?}"
    );
    assert_eq!(graph.core.dispatch_count, 0);
}

/// A dispatch that tells the kernel its buffer holds one element more than it does is refused with the typed
/// `ArgExceedsBuffer` naming the argument, before anything is recorded.
///
/// Mutation: delete the capacity loop in `VulkanContext::check_bindings`; the over-length dispatch goes on to
/// record against the mock, which has no descriptor-set entry point, and the row aborts (red).
#[test]
fn a_dispatch_length_beyond_its_buffer_is_refused() {
    let (context, _mock) = mock_context(None);
    let mut graph = context.begin_graph(GraphTiming::Off).expect("mock graph");
    let buffer = mock_buffer(&context, 4 * size_of::<f32>()).expect("mock allocation");
    let pipeline = mock_pipeline(&context, 1);
    let record = |graph: &mut RecordingGraph, elems| {
        context.record_dispatch(
            graph,
            "k",
            &pipeline,
            [64, 1, 1],
            [4, 1, 1],
            &[VulkanKernelArg {
                buffer: &buffer,
                offset: 0,
                elems,
            }],
        )
    };
    let result = record(&mut graph, 5);
    assert!(
        matches!(
            result,
            Err(VulkanError::ArgExceedsBuffer {
                arg: 0,
                elems: 5,
                capacity: 4
            })
        ),
        "got {result:?}"
    );
    assert_eq!(graph.core.dispatch_count, 0);
}

/// The capacity a dispatch length is bounded by is in the unit of `VulkanKernelArg::elems`, the buffer's native
/// element kind, not 4-byte words: a 16-byte buffer holds 4 F32 or I32, 8 F16 or Bf16 and 16 raw bytes, and
/// the exact count is accepted while one more is refused naming that capacity. (An F16 buffer was once
/// compared in words and refused a real coopmat dispatch at half its length.) Packed F16/BF16/FP8 buffers
/// are allocated as `I32`, so their unit is the word and they are the I32 row.
///
/// Mutation: in `VulkanContext::check_bindings` take the capacity from `buffer.elem_count()` (words); the F16,
/// Bf16 and raw-byte exact-capacity rows are refused, `Err(ArgExceedsBuffer { elems: 8, capacity: 4 })`.
#[test]
fn a_dispatch_length_is_bounded_in_the_buffers_native_elements() {
    use poot_codegen::ArgSchema;
    use poot_target::ArgAccess;
    use poot_target::ElementKind;
    let (context, _mock) = mock_context(None);
    for (element, storage, native) in [
        (ElementKind::F32, BufferStorage::f32(), 4),
        (ElementKind::I32, BufferStorage::f16_packed(), 4),
        (ElementKind::F16, BufferStorage::f16(), 8),
        (ElementKind::Bf16, BufferStorage::bf16(), 8),
        (ElementKind::RawBytes, BufferStorage::raw_bytes(), 16),
    ] {
        let buffer = mock_buffer_with_storage(&context, 16, storage).expect("mock allocation");
        let schema = [ArgSchema::new(element, ArgAccess::Read)];
        let check = |elems| {
            context.check_bindings(
                &schema,
                [64, 1, 1],
                [4, 1, 1],
                &[VulkanKernelArg {
                    buffer: &buffer,
                    offset: 0,
                    elems,
                }],
            )
        };
        check(native).unwrap_or_else(|e| panic!("{element:?}: the exact capacity is refused: {e}"));
        let over = check(native + 1);
        assert!(
            matches!(
                over,
                Err(VulkanError::ArgExceedsBuffer { arg: 0, elems, capacity })
                    if elems == native + 1 && capacity == native
            ),
            "{element:?}: got {over:?}"
        );
    }
}

#[test]
fn a_cached_key_answers_for_one_kernel_only() {
    let (mut context, _mock) = mock_context(None);
    context
        .pipeline_cache
        .insert("k".into(), mock_pipeline(&context, 1));
    let result = context.pipeline("k", &test_kernel(3));
    assert!(
        matches!(&result, Err(VulkanError::PipelineKeyConflict { key }) if key == "k"),
        "a key reused for a kernel with another argument schema is refused, got {:?}",
        result.as_ref().err()
    );
    let other_code = test_kernel_with_code(1, 0x0723_0204);
    let result = context.pipeline("k", &other_code);
    assert!(
        matches!(&result, Err(VulkanError::PipelineKeyConflict { .. })),
        "a key reused for a kernel with other code is refused, got {:?}",
        result.as_ref().err()
    );
    assert!(context.pipeline("k", &test_kernel(1)).is_ok());
    assert_eq!(context.pipeline_builds(), 0);
}

/// POOT-1074: a write at a non-zero byte offset lands there and leaves its neighbours intact; an offset
/// outside the buffer and an overflowing one are typed refusals that write nothing.
/// Mutation: write at offset 0 in `VulkanBuffer::write_with_at`; the neighbour check goes red.
#[test]
fn a_write_at_an_offset_leaves_its_neighbours_intact_and_bad_ranges_are_typed() {
    let (context, _mock) = mock_context(None);
    let buffer = mock_buffer(&context, 4 * size_of::<f32>()).expect("mock allocation");
    write_host_bytes(&buffer, 0, &f32_bytes(&[1.0, 2.0, 3.0, 4.0])).unwrap();
    write_host_bytes(&buffer, 4, &f32_bytes(&[9.0, 9.0])).unwrap();
    assert_eq!(read_f32_bytes(&buffer).unwrap(), [1.0, 9.0, 9.0, 4.0]);
    for (offset, len) in [(16, 4), (12, 8), (usize::MAX, 4)] {
        let error = write_host_bytes(&buffer, offset, &vec![0u8; len]).unwrap_err();
        assert!(
            matches!(error, VulkanError::WriteCapacity { .. }),
            "offset {offset} len {len}: {error:?}"
        );
    }
    assert_eq!(read_f32_bytes(&buffer).unwrap(), [1.0, 9.0, 9.0, 4.0]);
}

/// POOT-1748 (P2-07, SC-003): `check_bindings` refuses `offset >= buffer.byte_len()` even when
/// `elems == 0` (which binds `vk::WHOLE_SIZE` and would otherwise violate
/// `VUID-VkDescriptorBufferInfo-offset-00340`), while accepting `elems == 0` at aligned offsets
/// strictly below `byte_len`.
///
/// Mutation: remove the `bound.offset >= byte_len` check in `VulkanContext::check_bindings`;
/// binding `offset == byte_len` with `elems == 0` returns `Ok` and this row goes red.
#[test]
fn a_zero_element_binding_at_or_past_buffer_end_is_refused() {
    use poot_codegen::ArgSchema;
    use poot_target::{ArgAccess, ElementKind};

    let (context, _mock) = mock_context(None);
    let align = context.device_caps.storage_offset_align.get();
    let byte_len = (align * 2) as usize;
    let buffer = mock_buffer(&context, byte_len).expect("mock allocation");
    let schema = [ArgSchema::new(ElementKind::F32, ArgAccess::Read)];
    let check = |offset: u64, elems: usize| {
        context.check_bindings(
            &schema,
            [64, 1, 1],
            [4, 1, 1],
            &[VulkanKernelArg {
                buffer: &buffer,
                offset,
                elems,
            }],
        )
    };

    // Valid zero-element bindings strictly inside the buffer.
    assert!(check(0, 0).is_ok());
    assert!(check(align, 0).is_ok());

    // Invalid zero-element bindings at or past the buffer end (VUID-VkDescriptorBufferInfo-offset-00340).
    for bad_offset in [byte_len as u64, byte_len as u64 + align] {
        let result = check(bad_offset, 0);
        assert!(
            matches!(
                result,
                Err(VulkanError::BindingOffsetOutOfBounds {
                    arg: 0,
                    offset,
                    byte_len: len,
                }) if offset == bad_offset && len == byte_len
            ),
            "offset={bad_offset}: expected BindingOffsetOutOfBounds, got {result:?}"
        );
    }
}

/// Write `bytes` at `offset` of `buffer` through `VulkanBuffer::write_with` (a test helper).
fn write_host_bytes(buffer: &VulkanBuffer, offset: usize, bytes: &[u8]) -> Result<(), VulkanError> {
    buffer.write_with(offset, bytes.len(), &mut |range, out| {
        out.copy_from_slice(&bytes[range.start - offset..range.end - offset]);
    })
}

mod barrier_device_tests;
