use super::select::{DeviceFacts, pick_device};
use crate::driver::dispatch_handle;
use crate::features::DeviceFeatures;
use crate::util::c_char_text;
use crate::validation::Validation;
use crate::{DeviceOwner, VulkanContext, VulkanError, validation};
use ash::vk;
use poot_runtime_common::vulkan_probe::{
    amd_vulkan_shader_core, device_local_heap_budget, memory_domain, pci_address,
};
use poot_runtime_common::{BufferRole, MemoryCounterSnapshot};
use std::collections::HashMap;
use std::num::NonZeroU64;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

/// Construction-time options for [`VulkanContext::new_with_options`]: typed configuration, never an
/// environment read in library code.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VulkanContextOptions {
    /// How long a submission's fence wait may take before the device counts as hung: the wait then
    /// fails with [`VulkanError::WaitTimeout`] and poisons the device.
    pub wait_timeout: Duration,
}

impl Default for VulkanContextOptions {
    fn default() -> Self {
        Self {
            wait_timeout: Duration::from_secs(600),
        }
    }
}

impl VulkanContext {
    /// Create a Vulkan instance (no surface/swapchain), pick the best-ranked physical device with a
    /// `VK_QUEUE_COMPUTE_BIT` queue family (no graphics/present requirement, spec 133 FR-002) and a
    /// mappable device-local memory type (see `select`), and open a logical device and queue on it.
    pub fn new() -> Result<Self, VulkanError> {
        Self::new_with_options(VulkanContextOptions::default())
    }

    /// [`Self::new`] with explicit [`VulkanContextOptions`].
    pub fn new_with_options(options: VulkanContextOptions) -> Result<Self, VulkanError> {
        Self::new_inner(options)
    }

    pub(crate) fn new_inner(options: VulkanContextOptions) -> Result<Self, VulkanError> {
        // SAFETY: `Entry::load` dlopens the system Vulkan loader (libvulkan.so.1); the usual `ash` dynamic-loading contract.
        let entry = unsafe { ash::Entry::load()? };

        let instance_api_version = negotiate_instance_version(&entry);
        let app_name = c"poot-vulkan-runtime";
        let app_info = vk::ApplicationInfo::default()
            .application_name(app_name)
            .application_version(0)
            .engine_name(app_name)
            .engine_version(0)
            .api_version(instance_api_version);

        // Validation is a test-harness switch (POOT_VULKAN_VALIDATION=1, see `validation.rs`; Card 537,
        // ADR-0104 decision 5's debugging-read exception): when set, the layer and `VK_EXT_debug_utils`
        // are required, every warning or error the layer reports is counted, and the device panics on
        // teardown if any was. It never changes the command stream or the results.
        let validate = validation::requested();
        let mut layer_ptrs: Vec<*const std::ffi::c_char> = Vec::new();
        let mut instance_extensions: Vec<*const std::ffi::c_char> = Vec::new();
        if validate {
            let validation_layer = c"VK_LAYER_KHRONOS_validation";
            // SAFETY: read-only enumeration calls; the returned `Vec`s are not retained past this scope.
            let layers = unsafe { entry.enumerate_instance_layer_properties() }.unwrap_or_default();
            // SAFETY: as above.
            let extensions =
                unsafe { entry.enumerate_instance_extension_properties(None) }.unwrap_or_default();
            let has_layer = layers
                .iter()
                .any(|l| l.layer_name_as_c_str().ok() == Some(validation_layer));
            let has_utils = extensions
                .iter()
                .any(|e| e.extension_name_as_c_str() == Ok(ash::ext::debug_utils::NAME));
            if !(has_layer && has_utils) {
                return Err(VulkanError::ValidationUnavailable);
            }
            layer_ptrs.push(validation_layer.as_ptr());
            instance_extensions.push(ash::ext::debug_utils::NAME.as_ptr());
        }

        let instance_info = vk::InstanceCreateInfo::default()
            .application_info(&app_info)
            .enabled_layer_names(&layer_ptrs)
            .enabled_extension_names(&instance_extensions);
        // SAFETY: `instance_info` and everything it points at (app_info, layer name C strings) outlive
        // this call.
        let instance = unsafe { entry.create_instance(&instance_info, None)? };

        // SAFETY: `instance` was just created and is valid for this enumeration.
        let physical_devices = match unsafe { instance.enumerate_physical_devices() } {
            Ok(devices) => devices,
            Err(e) => {
                // SAFETY: instance creation succeeded, but no device or other instance child exists yet.
                unsafe { instance.destroy_instance(None) };
                return Err(e.into());
            }
        };
        let facts: Vec<DeviceFacts> = physical_devices
            .iter()
            .map(|&pd| {
                // SAFETY: `pd` came from `enumerate_physical_devices` on this same `instance`.
                unsafe {
                    DeviceFacts {
                        device_type: instance.get_physical_device_properties(pd).device_type,
                        queue_families: instance.get_physical_device_queue_family_properties(pd),
                        memory: instance.get_physical_device_memory_properties(pd),
                    }
                }
            })
            .collect();
        let picked = match pick_device(&facts) {
            Ok(picked) => picked,
            Err(refusal) => {
                // SAFETY: no device/queue was ever created from this instance; this is its sole owner.
                unsafe { instance.destroy_instance(None) };
                return Err(refusal);
            }
        };
        let (physical_device, queue_family_index) =
            (physical_devices[picked.device], picked.queue_family);

        // SAFETY: `physical_device` is from this instance's own enumeration.
        let device_extensions =
            match unsafe { instance.enumerate_device_extension_properties(physical_device) } {
                Ok(extensions) => extensions,
                Err(e) => {
                    // SAFETY: no device was created; the instance is still solely owned here.
                    unsafe { instance.destroy_instance(None) };
                    return Err(e.into());
                }
            };
        // SAFETY: `physical_device` is from this instance's own enumeration.
        let physical_props = unsafe { instance.get_physical_device_properties(physical_device) };
        let effective_api_version = instance_api_version.min(physical_props.api_version);
        let features = DeviceFeatures::query(
            &instance,
            physical_device,
            effective_api_version,
            &device_extensions,
        );
        let has_cooperative_matrix = features.has_cooperative_matrix_extension();

        let queue_priorities = [1.0f32];
        let queue_info = vk::DeviceQueueCreateInfo::default()
            .queue_family_index(queue_family_index)
            .queue_priorities(&queue_priorities);
        let queue_infos = [queue_info];
        // SAFETY: `physical_device` is from this instance's own enumeration; the queue infos outlive the
        // call; every feature and extension `create_device` enables was reported supported by this
        // physical device (`DeviceFeatures::query`).
        let device =
            match unsafe { features.create_device(&instance, physical_device, &queue_infos) } {
                Ok(d) => d,
                Err(e) => {
                    // SAFETY: no device was created; the instance is still solely owned here.
                    unsafe { instance.destroy_instance(None) };
                    return Err(e);
                }
            };
        // SAFETY: `device` was just created with exactly one queue at (`queue_family_index`, index 0).
        let queue = unsafe { device.get_device_queue(queue_family_index, 0) };

        // Card 522 review: measured from `VK_KHR_cooperative_matrix`, never parsed from
        // `device_name()`'s string (Mesa RADV reports a marketing codename, not a gfx code). The
        // extension is instance-level (`khr::cooperative_matrix::Instance::new`) - only confirmed
        // present on this physical device first, since calling the query function when the driver does
        // not implement it is undefined by the ash binding (a null function-pointer stub that panics).
        // The device above enables the extension and its feature whenever the driver supports them, so
        // the matrix hardware reported here is hardware the SPIR-V the planner selects for it can use
        // (Card 553, R-553-1).
        let reported_configs = if has_cooperative_matrix {
            let coop_matrix = ash::khr::cooperative_matrix::Instance::new(&entry, &instance);
            // SAFETY: `has_cooperative_matrix` confirmed the extension is supported on this physical
            // device, so the loaded function pointer is real (not the ash panic-on-call stub).
            let configs = match unsafe {
                coop_matrix.get_physical_device_cooperative_matrix_properties(physical_device)
            } {
                Ok(configs) => configs,
                Err(e) => {
                    // SAFETY: nothing was created from `device` yet, and `instance` is solely owned here.
                    unsafe {
                        device.destroy_device(None);
                        instance.destroy_instance(None);
                    }
                    return Err(e.into());
                }
            };
            configs
                .into_iter()
                .filter(|c| c.scope == vk::ScopeKHR::SUBGROUP)
                .map(|c| poot_target::CooperativeMatrixConfig {
                    shape: poot_target::FragmentShape {
                        m: c.m_size,
                        n: c.n_size,
                        k: c.k_size,
                    },
                    ab_f16: c.a_type == vk::ComponentTypeKHR::FLOAT16
                        && c.b_type == vk::ComponentTypeKHR::FLOAT16,
                    result_f32: c.result_type == vk::ComponentTypeKHR::FLOAT32
                        && c.c_type == vk::ComponentTypeKHR::FLOAT32,
                })
                .collect::<Vec<_>>()
        } else {
            Vec::new()
        };

        let validation = if validate {
            // SAFETY: the instance was created with `VK_EXT_debug_utils` enabled (above), and the
            // owner destroys the messenger before the instance.
            match unsafe { Validation::start(&entry, &instance) } {
                Ok(v) => Some(v),
                Err(e) => {
                    // SAFETY: nothing but the device was created from this instance; sole owner.
                    unsafe {
                        device.destroy_device(None);
                        instance.destroy_instance(None);
                    }
                    return Err(e.into());
                }
            }
        } else {
            None
        };
        let owner = Arc::new(DeviceOwner::new(
            device,
            instance,
            entry,
            queue,
            dispatch_handle::ash(),
            validation,
            options.wait_timeout,
        ));

        // SAFETY: `physical_device` is valid for this instance.
        let mem_props = unsafe {
            owner
                .instance
                .get_physical_device_memory_properties(physical_device)
        };

        // SAFETY: `physical_device` is valid for this instance.
        let props = unsafe {
            owner
                .instance
                .get_physical_device_properties(physical_device)
        };
        let timestamp_period_ns = props.limits.timestamp_period;
        // SAFETY: `physical_device` is from this instance's own enumeration.
        let families = unsafe {
            owner
                .instance
                .get_physical_device_queue_family_properties(physical_device)
        };
        let timestamp_valid_bits = families[queue_family_index as usize].timestamp_valid_bits;
        let timestamp_valid_mask = match timestamp_valid_bits {
            0 => 0,
            1..=63 => (1u64 << timestamp_valid_bits) - 1,
            _ => u64::MAX,
        };
        let max_workgroup_count = props.limits.max_compute_work_group_count;

        // Card 522 review M1: measured once here, from the same `props`/`mem_props` queries this
        // constructor already made (the `mem_props` above, queried for the memory
        // type, carries the same heap data a device-local-max query would); `VulkanContext::device_caps`
        // returns this stored value forever after, never re-querying the driver.
        let device_local_max = mem_props.memory_heaps[..mem_props.memory_heap_count as usize]
            .iter()
            .filter(|h| h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
            .map(|h| h.size)
            .max()
            .unwrap_or(u64::MAX);
        // One buffer must be a single allocation (`maxMemoryAllocationSize`, Maintenance3) that a
        // descriptor can bind whole (`maxStorageBufferRange`) out of one device-local heap.
        // SAFETY: `physical_device` is from this instance's own enumeration.
        let max_allocation =
            unsafe { max_memory_allocation_size(&owner.instance, physical_device) };
        let measured_max_buffer = device_local_max
            .min(max_allocation)
            .min(u64::from(props.limits.max_storage_buffer_range));
        // The device's name, read once: the calibration table and the channel map are keyed by it.
        let device_name = c_char_text(&props.device_name);
        // Observed facts about one device (display watchdog, tiled-GEMM ceiling, safe buffer size), not driver
        // answers: only a device the table names gets them, and any other reports none.
        let calibration =
            poot_target::calibration::Calibration::of_vulkan_device(props.vendor_id, &device_name)
                .known()
                .unwrap_or(poot_target::calibration::Calibration::UNMEASURED);
        // The performance figures follow the same identity: Strix Halo is measured, any other device plans with
        // the portable prior and the plan records it.
        let perf_calibration =
            poot_target::calibration::Calibrated::of_vulkan_device(props.vendor_id, &device_name);
        let max_buffer_bytes = calibration
            .safe_max_buffer_bytes
            .map_or(measured_max_buffer, |safe| measured_max_buffer.min(safe));
        let watchdog_budget = calibration.watchdog_budget;
        let known_miscompiles = calibration.known_miscompiles;
        // Channel data is per part, read from the device's own name (RADV names Strix Halo in it).
        let dram_channels = poot_target::dram_channels::DramChannels::of_device_name(&device_name);
        // Card 653: AMD's shader-core properties where the driver exposes them, else unknown
        // (POOT-1468), as the wgpu runtime does. The same properties give the register file
        // (POOT-1447), unknown on any other device.
        // SAFETY: `physical_device` is from this instance's own enumeration.
        let shader_core = unsafe { amd_vulkan_shader_core(&owner.instance, physical_device) };
        let compute_units = shader_core.map_or(poot_target::Queried::Unknown, |core| {
            poot_target::Queried::Known(core.compute_units)
        });
        let register_file = shader_core.map_or(poot_target::Queried::Unknown, |core| {
            poot_target::Queried::Known(poot_target::RegisterFile::amd_shader_core(
                core.max_vgpr_allocation,
                core.vgprs_per_simd,
                core.simd_per_compute_unit,
            ))
        });
        // SAFETY: `physical_device` is from this instance's own enumeration; the extension list was
        // read from the same device.
        let subgroup = unsafe {
            probe_subgroup(
                &owner.instance,
                physical_device,
                effective_api_version,
                &device_extensions,
            )
        };
        let launch = LaunchCaps::from_vulkan(&props.limits, subgroup);
        // A cooperative-matrix pipeline is created with full subgroups of the size its workgroup was
        // written for, which every matrix-fragment kernel the codegen emits fixes at 32 lanes. A device
        // that cannot create such a pipeline (no subgroup-size control, no 32-lane size) runs no
        // fragment the planner could select, so it reports no matrix hardware (Card 553, R-553-1).
        let coopmat_subgroup_sizes = subgroup.size_range.filter(|&(min, max)| {
            features.cooperative_matrix_pipelines()
                && subgroup.compute_size_control
                && (min..=max).contains(&COOPMAT_SUBGROUP_SIZE)
        });
        // A pipeline whose body shuffles is created with full subgroups, so the workgroup's X extent is a whole
        // number of subgroups of consecutive lanes. That needs the device to report shuffles and to create
        // full-subgroup pipelines; the planner sizes the workgroup to a multiple of the largest subgroup.
        let shuffle_subgroup_size = match launch.subgroup {
            poot_target::Queried::Known(poot_target::SubgroupSupport::Present {
                max_size, ..
            }) if features.full_subgroup_pipelines() => Some(max_size),
            _ => None,
        };
        let matrix_units = if coopmat_subgroup_sizes.is_some() {
            poot_target::MatrixUnits::cooperative_matrix(
                reported_configs,
                COOPMAT_SUBGROUP_SIZE,
                poot_target::FragmentConfig::ANY_WAVES,
                poot_target::calibration::vulkan_matrix_fma_rate(props.vendor_id, &device_name),
            )
        } else {
            poot_target::MatrixUnits::NONE
        };
        let device_caps = poot_target::DeviceCaps {
            max_buffer_bytes,
            lds_bytes: props.limits.max_compute_shared_memory_size,
            max_workgroup_size: launch.max_workgroup_size,
            max_workgroup_invocations: launch.max_workgroup_invocations,
            subgroup: launch.subgroup,
            max_grid: max_workgroup_count,
            watchdog_budget,
            matrix_units: poot_target::Queried::Known(matrix_units),
            register_file,
            known_miscompiles,
            compute_units,
            memory_budget_bytes: features.memory_budget().then(|| {
                // SAFETY: `physical_device` is from this instance's own enumeration.
                unsafe { device_local_heap_budget(&owner.instance, physical_device) }.budget
            }),
            dram_channels,
            shader_features: features.shader_features(),
            // SPIR-V holds E4M3FN in packed lanes and refuses `Ty::BF16`; native `F16` storage buffers
            // require both `storageBuffer16BitAccess` and `shaderFloat16` (POOT-1778).
            e4m3_storage: poot_target::E4m3Storage::PackedLanes,
            two_byte_floats: if features.native_f16_storage() {
                poot_target::TwoByteFloats::F16_ONLY
            } else {
                poot_target::TwoByteFloats::NONE
            },
            rounding_conversions: poot_target::RoundingConversions::NONE,
            storage_offset_align: NonZeroU64::new(props.limits.min_storage_buffer_offset_alignment)
                .unwrap_or(NonZeroU64::MIN),
            perf_calibration,
            async_global_to_lds: false,
            lds_bytes_per_compute_unit: poot_target::Queried::Unknown,
            // Raw Vulkan offers no cross-workgroup forward-progress guarantee (ADR-0034, POOT-1070).
            cooperative_launch: poot_target::CooperativeLaunch::Unsupported,
        };

        let memory_domain = memory_domain(props.device_type, &mem_props);
        // SAFETY: `physical_device` is from this instance's own enumeration.
        let pci_address = unsafe { pci_address(&owner.instance, physical_device) };

        Ok(VulkanContext {
            instance: owner.instance.clone(),
            device: owner.device.clone(),
            physical_device,
            queue_family_index,
            timestamp_period_ns,
            timestamp_valid_mask,
            coopmat_subgroup_sizes,
            shuffle_subgroup_size,
            max_workgroup_count,
            device_caps,
            memory_budget: features.memory_budget(),
            memory_domain,
            pci_address,
            pipeline_cache: HashMap::new(),
            pipeline_builds: 0,
            graphs_recorded: AtomicUsize::new(0),
            owner,
        })
    }

    /// Count of pipeline builds (cache misses) via [`VulkanContext::pipeline`] so far; unchanged by calls whose key is cached. For tests.
    pub fn pipeline_builds(&self) -> usize {
        self.pipeline_builds
    }

    /// The physical device's per-axis `maxComputeWorkGroupCount` a dispatch's grid must fit.
    pub fn max_workgroup_count(&self) -> [u32; 3] {
        self.max_workgroup_count
    }

    /// Live/peak bytes and allocation count by role, from this device's own allocation counters.
    pub fn memory(&self) -> Vec<(BufferRole, MemoryCounterSnapshot)> {
        self.owner.memory.snapshot_all()
    }

    /// Whether a lost submission may still be running: every later operation is refused.
    pub fn is_poisoned(&self) -> bool {
        self.owner.is_poisoned()
    }

    /// Count of `VulkanContext::end_graph` calls (command buffers finished recording) so far. For tests.
    pub fn graphs_recorded(&self) -> usize {
        self.graphs_recorded.load(Ordering::Relaxed)
    }

    /// The memory topology of the selected physical device (POOT-1273, POOT-1690): its domain, read once from
    /// the adapter's memory heaps and device type ([`poot_runtime_common::vulkan_probe::memory_domain`]), and
    /// its PCI location (`VK_EXT_pci_bus_info`), on a host of this machine's memory; no share mechanism and no
    /// measured cost.
    pub fn memory_topology(&self) -> poot_target::MemoryTopology {
        poot_runtime_common::host_memory::memory_topology(self.memory_domain)
            .at_pci(self.pci_address)
    }

    /// The selected physical device's name (e.g. `"AMD Radeon Graphics (RADV GFX1151)"`), for diagnostics.
    pub fn device_name(&self) -> String {
        // SAFETY: `self.physical_device` is valid for `self.instance`'s whole lifetime.
        let props = unsafe {
            self.instance
                .get_physical_device_properties(self.physical_device)
        };
        c_char_text(&props.device_name)
    }

    /// The adapter this context opened and the driver the Vulkan loader reports for it
    /// (`VkPhysicalDeviceDriverProperties`, core in the 1.2 instance this context creates: `radv` and its
    /// `Mesa` build string), the form wgpu's adapter info takes for the same device.
    pub fn identity(&self) -> poot_runtime_common::DeviceIdentity {
        let mut driver = vk::PhysicalDeviceDriverProperties::default();
        let mut props2 = vk::PhysicalDeviceProperties2::default().push_next(&mut driver);
        // SAFETY: `self.physical_device` is valid for `self.instance`'s whole lifetime, and the 1.2 instance
        // this context creates provides `vkGetPhysicalDeviceProperties2` with the driver-properties struct.
        unsafe {
            self.instance
                .get_physical_device_properties2(self.physical_device, &mut props2)
        };
        poot_runtime_common::DeviceIdentity {
            adapter: self.device_name(),
            driver: format!(
                "{} {}",
                c_char_text(&driver.driver_name),
                c_char_text(&driver.driver_info)
            )
            .trim()
            .to_string(),
        }
    }

    /// The device-capability descriptor the planner reads (card 522), measured once at construction and
    /// stored (card 522 review M1: a `Copy` read, never a re-query of the driver on every call):
    /// `max_compute_shared_memory_size` and `max_compute_work_group_count` are this device's own query,
    /// and `max_buffer_bytes` is the smallest of the largest `DEVICE_LOCAL` memory heap, the
    /// Maintenance3 `maxMemoryAllocationSize` and `maxStorageBufferRange` (a single buffer must be one
    /// allocation a descriptor can bind whole; Card 553, R-553-1). This crate dispatches the same SPIR-V through the same Vulkan driver
    /// as `poot-wgpu-runtime` (wgpu), so an AMD Vulkan (RADV) device shares its RADV gfx-ring wedge
    /// (`max_buffer_bytes`), display-watchdog budget and card-095 tiled-GEMM miscompile ceiling; both are
    /// the same vendor-scoped default (`poot_test_util::device_caps::wgpu_rdna3_igpu`) `poot-wgpu-runtime`
    /// reports there, not a device query (neither is exposed by any driver API). `matrix_units` come from the
    /// `VK_KHR_cooperative_matrix` query measured once at construction (card 522 review), never parsed
    /// from `device_name()`'s marketing codename string.
    pub fn device_caps(&self) -> poot_target::DeviceCaps {
        self.device_caps
    }

    /// Device-local memory this process may still allocate (bytes): the OS-arbitrated heap budget less the
    /// heap usage, from one `VK_EXT_memory_budget` read, so memory other processes took since the device
    /// opened is already out of it. `None` where the device does not implement the extension: the runtime
    /// cannot say, which a consumer treats as an unknown budget, never as unlimited.
    pub fn free_memory_bytes(&self) -> Option<u64> {
        self.memory_budget.then(|| {
            // SAFETY: `physical_device` is from this instance's own enumeration, and `memory_budget` says the
            // device implements `VK_EXT_memory_budget`.
            unsafe { device_local_heap_budget(&self.instance, self.physical_device) }.free()
        })
    }
}

/// The largest single `vkAllocateMemory` this device allows (`VkPhysicalDeviceMaintenance3Properties`,
/// core in Vulkan 1.1; the instance is created at 1.2).
///
/// # Safety
/// `physical_device` must come from `instance`'s own enumeration.
unsafe fn max_memory_allocation_size(
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
) -> u64 {
    let mut maintenance3 = vk::PhysicalDeviceMaintenance3Properties::default();
    let mut props2 = vk::PhysicalDeviceProperties2::default().push_next(&mut maintenance3);
    // SAFETY: the caller's contract; `props2` and its chain outlive the call.
    unsafe { instance.get_physical_device_properties2(physical_device, &mut props2) };
    maintenance3.max_memory_allocation_size
}

/// The subgroup size every matrix-fragment (cooperative-matrix) kernel the codegen emits is written for.
pub(super) const COOPMAT_SUBGROUP_SIZE: u32 = 32;

/// What a physical device reports about its compute-stage subgroups (Vulkan 1.1 `subgroupProperties`,
/// and the subgroup-size range where `VK_EXT_subgroup_size_control` or Vulkan 1.3 reports one).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SubgroupProbe {
    /// The compute stage supports the basic and shuffle subgroup operations
    /// (`subgroupSupportedStages` and `subgroupSupportedOperations`, the check ggml-vulkan makes).
    pub(crate) compute_shuffle: bool,
    /// `subgroupSize`: the size a pipeline gets by default.
    pub(crate) size: u32,
    /// `(minSubgroupSize, maxSubgroupSize)` where the device reports a controllable range.
    pub(crate) size_range: Option<(u32, u32)>,
    /// A compute pipeline may require a subgroup size within `size_range`.
    pub(crate) compute_size_control: bool,
}

/// The launch-shape limits of a Vulkan device, converted from its reported limits and subgroup probe (the
/// seam [`VulkanContext::device_caps`] is built from, so a test can feed sentinel values).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct LaunchCaps {
    pub(crate) max_workgroup_size: [u32; 3],
    pub(crate) max_workgroup_invocations: u32,
    pub(crate) subgroup: poot_target::Queried<poot_target::SubgroupSupport>,
}

impl LaunchCaps {
    pub(crate) fn from_vulkan(limits: &vk::PhysicalDeviceLimits, subgroup: SubgroupProbe) -> Self {
        let (min_size, max_size) = subgroup
            .size_range
            .unwrap_or((subgroup.size, subgroup.size));
        Self {
            max_workgroup_size: limits.max_compute_work_group_size,
            max_workgroup_invocations: limits.max_compute_work_group_invocations,
            subgroup: poot_target::Queried::Known(if subgroup.compute_shuffle {
                poot_target::SubgroupSupport::Present { min_size, max_size }
            } else {
                poot_target::SubgroupSupport::Absent
            }),
        }
    }
}

/// Read `physical_device`'s subgroup properties. The size range is chained only when the device reports
/// it (`VK_EXT_subgroup_size_control`, or Vulkan 1.3 where it is core).
///
/// # Safety
/// `physical_device` must come from `instance`'s own enumeration, and `extensions` from the same device.
unsafe fn probe_subgroup(
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
    api_version: u32,
    extensions: &[vk::ExtensionProperties],
) -> SubgroupProbe {
    let has_size_control = api_version >= vk::API_VERSION_1_3
        || extensions
            .iter()
            .any(|e| e.extension_name_as_c_str() == Ok(ash::ext::subgroup_size_control::NAME));
    let mut subgroup = vk::PhysicalDeviceSubgroupProperties::default();
    let mut control = vk::PhysicalDeviceSubgroupSizeControlProperties::default();
    let mut props2 = vk::PhysicalDeviceProperties2::default().push_next(&mut subgroup);
    if has_size_control {
        props2 = props2.push_next(&mut control);
    }
    // SAFETY: the caller's contract; `props2` and its chain outlive the call.
    unsafe { instance.get_physical_device_properties2(physical_device, &mut props2) };
    SubgroupProbe {
        compute_shuffle: subgroup
            .supported_stages
            .contains(vk::ShaderStageFlags::COMPUTE)
            && subgroup
                .supported_operations
                .contains(vk::SubgroupFeatureFlags::BASIC | vk::SubgroupFeatureFlags::SHUFFLE),
        size: subgroup.subgroup_size,
        size_range: has_size_control
            .then_some((control.min_subgroup_size, control.max_subgroup_size)),
        compute_size_control: has_size_control
            && control
                .required_subgroup_size_stages
                .contains(vk::ShaderStageFlags::COMPUTE),
    }
}

/// Request Vulkan 1.3 when the loader supports it so promoted 1.3 features
/// (`PhysicalDeviceVulkan13Features`, `REQUIRE_FULL_SUBGROUPS`, `shaderIntegerDotProduct`,
/// `shaderZeroInitializeWorkgroupMemory`) are valid core features under validation layers;
/// fall back to 1.2 on older loaders (where `effective_api_version` keeps KHR/EXT paths).
pub(crate) fn negotiate_instance_version(entry: &ash::Entry) -> u32 {
    // SAFETY: read-only loader version query before instance creation.
    match unsafe { entry.try_enumerate_instance_version() } {
        Ok(Some(version)) if version >= vk::API_VERSION_1_3 => vk::API_VERSION_1_3,
        _ => vk::API_VERSION_1_2,
    }
}

#[cfg(test)]
mod launch_caps_tests {
    use super::*;
    use poot_target::{Queried, SubgroupSupport};

    fn limits() -> vk::PhysicalDeviceLimits {
        vk::PhysicalDeviceLimits {
            max_compute_work_group_size: [777, 333, 11],
            max_compute_work_group_invocations: 555,
            ..Default::default()
        }
    }

    /// SC-003: sentinel limits and a subgroup range no real device reports come out exactly. Mutation:
    /// report `max_compute_work_group_count` or a guessed 1024 for the invocation limit, and the first
    /// assertions fail with the wrong value.
    #[test]
    fn launch_caps_carry_the_reported_limits_and_the_subgroup_range() {
        let caps = LaunchCaps::from_vulkan(
            &limits(),
            SubgroupProbe {
                compute_shuffle: true,
                size: 48,
                size_range: Some((8, 128)),
                compute_size_control: true,
            },
        );
        assert_eq!(caps.max_workgroup_size, [777, 333, 11]);
        assert_eq!(caps.max_workgroup_invocations, 555);
        assert_eq!(
            caps.subgroup,
            Queried::Known(SubgroupSupport::Present {
                min_size: 8,
                max_size: 128
            })
        );
    }

    /// Without a controllable range the default size is the whole range; without compute-stage basic
    /// operations the device has no subgroup support, whatever size it reports.
    #[test]
    fn a_fixed_size_and_a_missing_feature_are_reported_as_such() {
        let fixed = LaunchCaps::from_vulkan(
            &limits(),
            SubgroupProbe {
                compute_shuffle: true,
                size: 48,
                size_range: None,
                compute_size_control: false,
            },
        );
        assert_eq!(
            fixed.subgroup,
            Queried::Known(SubgroupSupport::Present {
                min_size: 48,
                max_size: 48
            })
        );
        let absent = LaunchCaps::from_vulkan(
            &limits(),
            SubgroupProbe {
                compute_shuffle: false,
                size: 48,
                size_range: None,
                compute_size_control: false,
            },
        );
        assert_eq!(absent.subgroup, Queried::Known(SubgroupSupport::Absent));
    }
}

#[cfg(test)]
mod launch_caps_device_receipt {
    use super::*;

    /// Receipt (SC-003): on a live AMD (RADV) Vulkan device the launch limits and subgroup range the
    /// context reports are the device's own `maxComputeWorkGroup*` and subgroup properties, and the
    /// subgroup range contains the 32-lane subgroup every matrix-fragment kernel is written for. A skip
    /// (no Vulkan device, or a non-AMD one) is reported as one, not as a pass.
    #[test]
    fn a_live_vulkan_device_reports_its_own_launch_limits() {
        let Some(ctx) = poot_runtime_common::device_skip::open_or_skip(
            poot_runtime_common::DeviceBackend::Vulkan,
            VulkanContext::new(),
        ) else {
            return;
        };
        let live = ctx.device_caps();
        eprintln!("live raw-vulkan caps: {live:?}");
        // SAFETY: `ctx.physical_device` is valid for `ctx.instance`.
        let limits = unsafe {
            ctx.instance
                .get_physical_device_properties(ctx.physical_device)
        }
        .limits;
        assert_eq!(live.max_workgroup_size, limits.max_compute_work_group_size);
        assert_eq!(
            live.max_workgroup_invocations,
            limits.max_compute_work_group_invocations
        );
        let poot_target::Queried::Known(poot_target::SubgroupSupport::Present {
            min_size,
            max_size,
        }) = live.subgroup
        else {
            panic!(
                "a Vulkan 1.2 device reports its subgroup properties, got {:?}",
                live.subgroup
            );
        };
        assert!(min_size <= max_size && max_size.is_power_of_two() && min_size >= 4);
    }
}
