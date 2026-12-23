use std::ffi::{CStr, c_char};

use ash::vk;

use crate::error::VulkanError;

/// The shader and storage features a physical device supports out of those poot's SPIR-V can declare:
/// the `Float16`/`Int8`/`Int16`/`Int64`/`Float64` arithmetic capabilities, 8- and 16-bit storage-buffer
/// access, the Vulkan memory model (cooperative-matrix modules require it), zero-initialized workgroup
/// memory (the SPIR-V backend emits initializers), subgroup-size control and cooperative matrices.
/// Everything supported is enabled at device creation, the way the wgpu runtime requests its optional
/// features; nothing unsupported is ever requested.
#[derive(Clone, Copy, Default)]
pub(crate) struct DeviceFeatures {
    /// `robustBufferAccess`: an out-of-bounds buffer access is defined (a read returns an unspecified
    /// value, a write is dropped or redirected). Debranched SPIR-V runs on past a failed bounds assert, so
    /// a device without it is refused at creation.
    robust_buffer_access: bool,
    shader_float64: bool,
    shader_int16: bool,
    shader_int64: bool,
    /// The device is Vulkan 1.2, so the 1.1 and 1.2 feature structs below were queried.
    vulkan12_core: bool,
    /// The device is Vulkan 1.3, so `PhysicalDeviceVulkan13Features` carries zero-init, subgroup-size
    /// control and integer dot product directly without chaining their promoted KHR/EXT feature structs.
    vulkan13_core: bool,
    storage_buffer16: bool,
    shader_float16: bool,
    shader_int8: bool,
    shader_integer_dot_product: bool,
    storage_buffer8: bool,
    memory_model: bool,
    memory_model_device_scope: bool,
    subgroup_extended_types: bool,
    /// `VK_KHR_cooperative_matrix` is present (its query functions exist), whether or not its feature
    /// is supported.
    cooperative_matrix_extension: bool,
    cooperative_matrix: bool,
    zero_initialize_workgroup_memory: bool,
    /// `VK_EXT_subgroup_size_control` with `subgroupSizeControl` and `computeFullSubgroups`: a pipeline
    /// can require full subgroups of a chosen size.
    subgroup_size_control: bool,
    /// `VK_EXT_memory_budget`: the driver reports each heap's OS-arbitrated budget and this process's usage.
    memory_budget: bool,
}

impl DeviceFeatures {
    pub(crate) fn query(
        instance: &ash::Instance,
        physical_device: vk::PhysicalDevice,
        api_version: u32,
        extensions: &[vk::ExtensionProperties],
    ) -> Self {
        let has = |name: &CStr| {
            extensions
                .iter()
                .any(|e| e.extension_name_as_c_str() == Ok(name))
        };
        let vulkan12_core = api_version >= vk::API_VERSION_1_2;
        let vulkan13_core = api_version >= vk::API_VERSION_1_3;
        let has_coop = has(ash::khr::cooperative_matrix::NAME);
        let has_zero_init = !vulkan13_core && has(ash::khr::zero_initialize_workgroup_memory::NAME);
        let has_size_control = !vulkan13_core && has(ash::ext::subgroup_size_control::NAME);
        let has_int_dot_ext =
            !vulkan13_core && vulkan12_core && has(ash::khr::shader_integer_dot_product::NAME);
        let has_memory_budget = has(ash::ext::memory_budget::NAME);
        let mut v11 = vk::PhysicalDeviceVulkan11Features::default();
        let mut v12 = vk::PhysicalDeviceVulkan12Features::default();
        let mut v13 = vk::PhysicalDeviceVulkan13Features::default();
        let mut coop = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default();
        let mut zero_init = vk::PhysicalDeviceZeroInitializeWorkgroupMemoryFeatures::default();
        let mut size_control = vk::PhysicalDeviceSubgroupSizeControlFeatures::default();
        let mut int_dot = vk::PhysicalDeviceShaderIntegerDotProductFeaturesKHR::default();
        let mut features2 = vk::PhysicalDeviceFeatures2::default();
        if vulkan12_core {
            features2 = features2.push_next(&mut v11).push_next(&mut v12);
        }
        if vulkan13_core {
            features2 = features2.push_next(&mut v13);
        }
        if has_coop {
            features2 = features2.push_next(&mut coop);
        }
        if has_zero_init {
            features2 = features2.push_next(&mut zero_init);
        }
        if has_size_control {
            features2 = features2.push_next(&mut size_control);
        }
        if has_int_dot_ext {
            features2 = features2.push_next(&mut int_dot);
        }
        // SAFETY: `physical_device` is from `instance`'s own enumeration; the chain only holds structs
        // the device's API version (1.2/1.3) or its extension list says it knows, never mixing
        // `PhysicalDeviceVulkan13Features` with the individual KHR/EXT structs promoted into 1.3,
        // and every struct outlives the call.
        unsafe { instance.get_physical_device_features2(physical_device, &mut features2) };
        let core = features2.features;
        let on = |flag: vk::Bool32| flag == vk::TRUE;
        let zero_initialize_workgroup_memory = if vulkan13_core {
            on(v13.shader_zero_initialize_workgroup_memory)
        } else {
            has_zero_init && on(zero_init.shader_zero_initialize_workgroup_memory)
        };
        let subgroup_size_control = if vulkan13_core {
            on(v13.subgroup_size_control) && on(v13.compute_full_subgroups)
        } else {
            has_size_control
                && on(size_control.subgroup_size_control)
                && on(size_control.compute_full_subgroups)
        };
        let shader_integer_dot_product = if vulkan13_core {
            on(v13.shader_integer_dot_product)
        } else {
            has_int_dot_ext && on(int_dot.shader_integer_dot_product)
        };
        DeviceFeatures {
            robust_buffer_access: on(core.robust_buffer_access),
            shader_float64: on(core.shader_float64),
            shader_int16: on(core.shader_int16),
            shader_int64: on(core.shader_int64),
            vulkan12_core,
            vulkan13_core,
            storage_buffer16: vulkan12_core && on(v11.storage_buffer16_bit_access),
            shader_float16: vulkan12_core && on(v12.shader_float16),
            shader_int8: vulkan12_core && on(v12.shader_int8),
            shader_integer_dot_product,
            storage_buffer8: vulkan12_core && on(v12.storage_buffer8_bit_access),
            memory_model: vulkan12_core && on(v12.vulkan_memory_model),
            memory_model_device_scope: vulkan12_core && on(v12.vulkan_memory_model_device_scope),
            subgroup_extended_types: vulkan12_core && on(v12.shader_subgroup_extended_types),
            cooperative_matrix_extension: has_coop,
            cooperative_matrix: has_coop && on(coop.cooperative_matrix),
            zero_initialize_workgroup_memory,
            subgroup_size_control,
            memory_budget: has_memory_budget,
        }
    }

    /// The optional shader features the logical device enables ([`Self::create_device`] enables everything
    /// supported).
    pub(crate) fn shader_features(&self) -> poot_target::ShaderFeatures {
        poot_target::ShaderFeatures {
            float64: self.shader_float64,
            integer_dot_product: self.shader_int8 && self.shader_integer_dot_product,
        }
    }

    /// Whether the logical device enables both `storageBuffer16BitAccess` and `shaderFloat16`,
    /// unlocking native `F16` storage buffers and arithmetic on raw Vulkan (POOT-1778).
    pub(crate) fn native_f16_storage(&self) -> bool {
        self.storage_buffer16 && self.shader_float16
    }

    /// Whether `VK_EXT_memory_budget` is enabled on the device, so the heap budget can be queried.
    pub(crate) fn memory_budget(&self) -> bool {
        self.memory_budget
    }

    /// Whether `VK_KHR_cooperative_matrix` is present, so its properties can be queried.
    pub(crate) fn has_cooperative_matrix_extension(&self) -> bool {
        self.cooperative_matrix_extension
    }

    /// Whether the device can create a pipeline for a module that declares cooperative matrices: the
    /// feature is enabled, and the pipeline can require full subgroups of a chosen size (a pre-1.6
    /// module needs `REQUIRE_FULL_SUBGROUPS`, and a workgroup that is not a multiple of the device's
    /// default subgroup size needs a required size).
    pub(crate) fn cooperative_matrix_pipelines(&self) -> bool {
        self.cooperative_matrix && self.subgroup_size_control
    }

    /// Whether a pipeline can require full subgroups (`computeFullSubgroups` of `VK_EXT_subgroup_size_control`).
    pub(crate) fn full_subgroup_pipelines(&self) -> bool {
        self.subgroup_size_control
    }

    /// The core features the logical device enables: everything supported that poot's SPIR-V can use.
    /// Robust buffer access is not optional here: `create_device` refuses a device without it.
    fn enabled_core(&self) -> vk::PhysicalDeviceFeatures {
        vk::PhysicalDeviceFeatures::default()
            .robust_buffer_access(true)
            .shader_float64(self.shader_float64)
            .shader_int16(self.shader_int16)
            .shader_int64(self.shader_int64)
    }

    /// Create the logical device with every supported feature enabled.
    ///
    /// Refuses ([`VulkanError::RobustBufferAccessUnsupported`]) a device without `robustBufferAccess`:
    /// debranched SPIR-V (`poot_codegen::debranch`) continues past a failed bounds assert and is sound
    /// only because robust buffer access makes the skipped access harmless.
    ///
    /// # Safety
    ///
    /// `physical_device` must come from `instance`'s own enumeration, and `self` must be the result of
    /// [`DeviceFeatures::query`] on that device.
    pub(crate) unsafe fn create_device(
        &self,
        instance: &ash::Instance,
        physical_device: vk::PhysicalDevice,
        queue_infos: &[vk::DeviceQueueCreateInfo<'_>],
    ) -> Result<ash::Device, VulkanError> {
        if !self.robust_buffer_access {
            return Err(VulkanError::RobustBufferAccessUnsupported);
        }
        let mut extension_names: Vec<*const c_char> = Vec::new();
        if self.cooperative_matrix {
            extension_names.push(ash::khr::cooperative_matrix::NAME.as_ptr());
        }
        if !self.vulkan13_core && self.zero_initialize_workgroup_memory {
            extension_names.push(ash::khr::zero_initialize_workgroup_memory::NAME.as_ptr());
        }
        if !self.vulkan13_core && self.subgroup_size_control {
            extension_names.push(ash::ext::subgroup_size_control::NAME.as_ptr());
        }
        if !self.vulkan13_core && self.shader_integer_dot_product {
            extension_names.push(ash::khr::shader_integer_dot_product::NAME.as_ptr());
        }
        if self.memory_budget {
            extension_names.push(ash::ext::memory_budget::NAME.as_ptr());
        }
        let core = self.enabled_core();
        let mut v11 = vk::PhysicalDeviceVulkan11Features::default()
            .storage_buffer16_bit_access(self.storage_buffer16);
        let mut v12 = vk::PhysicalDeviceVulkan12Features::default()
            .shader_float16(self.shader_float16)
            .shader_int8(self.shader_int8)
            .storage_buffer8_bit_access(self.storage_buffer8)
            .vulkan_memory_model(self.memory_model)
            .vulkan_memory_model_device_scope(self.memory_model_device_scope)
            .shader_subgroup_extended_types(self.subgroup_extended_types);
        let mut v13 = vk::PhysicalDeviceVulkan13Features::default()
            .shader_zero_initialize_workgroup_memory(self.zero_initialize_workgroup_memory)
            .subgroup_size_control(self.subgroup_size_control)
            .compute_full_subgroups(self.subgroup_size_control)
            .shader_integer_dot_product(self.shader_integer_dot_product);
        let mut coop = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default()
            .cooperative_matrix(self.cooperative_matrix);
        let mut zero_init = vk::PhysicalDeviceZeroInitializeWorkgroupMemoryFeatures::default()
            .shader_zero_initialize_workgroup_memory(self.zero_initialize_workgroup_memory);
        let mut size_control = vk::PhysicalDeviceSubgroupSizeControlFeatures::default()
            .subgroup_size_control(self.subgroup_size_control)
            .compute_full_subgroups(self.subgroup_size_control);
        let mut int_dot = vk::PhysicalDeviceShaderIntegerDotProductFeaturesKHR::default()
            .shader_integer_dot_product(self.shader_integer_dot_product);
        let mut info = vk::DeviceCreateInfo::default()
            .queue_create_infos(queue_infos)
            .enabled_features(&core)
            .enabled_extension_names(&extension_names);
        if self.vulkan12_core {
            info = info.push_next(&mut v11).push_next(&mut v12);
        }
        if self.vulkan13_core {
            info = info.push_next(&mut v13);
        }
        if self.cooperative_matrix {
            info = info.push_next(&mut coop);
        }
        if !self.vulkan13_core && self.zero_initialize_workgroup_memory {
            info = info.push_next(&mut zero_init);
        }
        if !self.vulkan13_core && self.subgroup_size_control {
            info = info.push_next(&mut size_control);
        }
        if !self.vulkan13_core && self.shader_integer_dot_product {
            info = info.push_next(&mut int_dot);
        }
        // SAFETY: the caller's contract; `info` and the structs chained into it outlive the call.
        Ok(unsafe { instance.create_device(physical_device, &info, None)? })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// SC-002: a feature set without `robustBufferAccess` is refused with the typed error before the
    /// instance is touched. The instance has no loaded entry points, so any driver call would panic.
    /// Mutation: drop the refusal in `create_device`; the call then reaches the driver stubs and the test
    /// fails (panic) instead of seeing the typed error.
    #[test]
    fn a_device_without_robust_buffer_access_is_refused() {
        // SAFETY: a null instance with every entry point unloaded; `create_device` must return before
        // calling any of them.
        let instance =
            unsafe { ash::Instance::load_with(|_| std::ptr::null(), vk::Instance::null()) };
        let features = DeviceFeatures::default();
        // SAFETY: the refusal returns before `physical_device` or `instance` are used.
        let result = unsafe { features.create_device(&instance, vk::PhysicalDevice::null(), &[]) };
        assert!(
            matches!(result, Err(VulkanError::RobustBufferAccessUnsupported)),
            "expected the typed robustBufferAccess refusal, got {:?}",
            result.map(|_| ())
        );
    }

    /// SC-001: on the local GPU the features the runtime enables include `robustBufferAccess`. Queries
    /// the device the way `VulkanContext::new` does and checks the very struct `create_device` passes to
    /// `vkCreateDevice`. Mutation: remove `.robust_buffer_access(true)` from `enabled_core`.
    #[test]
    fn the_enabled_core_features_include_robust_buffer_access() {
        let Some(ctx) = poot_runtime_common::device_skip::open_or_skip(
            poot_runtime_common::DeviceBackend::Vulkan,
            crate::VulkanContext::new(),
        ) else {
            return;
        };
        // SAFETY: `Entry::load` increments the loader handle already opened for `ctx`.
        let entry = unsafe { ash::Entry::load() }.unwrap();
        let instance_ver = crate::context::init::negotiate_instance_version(&entry);
        // SAFETY: `ctx.physical_device` is valid for `ctx.instance`.
        let props = unsafe {
            ctx.instance
                .get_physical_device_properties(ctx.physical_device)
        };
        // SAFETY: `ctx.physical_device` is valid for `ctx.instance`.
        let extensions = unsafe {
            ctx.instance
                .enumerate_device_extension_properties(ctx.physical_device)
        }
        .unwrap_or_default();
        let features = DeviceFeatures::query(
            &ctx.instance,
            ctx.physical_device,
            instance_ver.min(props.api_version),
            &extensions,
        );
        assert_eq!(
            features.enabled_core().robust_buffer_access,
            vk::TRUE,
            "the device must be created with robustBufferAccess"
        );
    }

    /// FR-015: `shader_features().integer_dot_product` is true if and only if both `shader_int8` and
    /// `shader_integer_dot_product` are supported and enabled. Mutation: drop the `shader_int8` conjunct;
    /// the dot-without-int8 row goes red.
    #[test]
    fn integer_dot_product_requires_both_shader_int8_and_dot_product() {
        let neither = DeviceFeatures::default();
        assert!(!neither.shader_features().integer_dot_product);

        let only_int8 = DeviceFeatures {
            shader_int8: true,
            ..DeviceFeatures::default()
        };
        assert!(!only_int8.shader_features().integer_dot_product);

        let only_dot = DeviceFeatures {
            shader_integer_dot_product: true,
            ..DeviceFeatures::default()
        };
        assert!(!only_dot.shader_features().integer_dot_product);

        let both = DeviceFeatures {
            shader_int8: true,
            shader_integer_dot_product: true,
            ..DeviceFeatures::default()
        };
        assert!(both.shader_features().integer_dot_product);
    }

    /// POOT-1778 FR-001: `native_f16_storage()` is true if and only if both `storage_buffer16`
    /// and `shader_float16` are supported and enabled. Mutation: drop either conjunct; the
    /// single-feature row goes red.
    #[test]
    fn native_f16_storage_requires_both_storage16_and_shader_float16() {
        assert!(!DeviceFeatures::default().native_f16_storage());
        assert!(
            !DeviceFeatures {
                storage_buffer16: true,
                ..DeviceFeatures::default()
            }
            .native_f16_storage()
        );
        assert!(
            !DeviceFeatures {
                shader_float16: true,
                ..DeviceFeatures::default()
            }
            .native_f16_storage()
        );
        assert!(
            DeviceFeatures {
                storage_buffer16: true,
                shader_float16: true,
                ..DeviceFeatures::default()
            }
            .native_f16_storage()
        );
    }
}
