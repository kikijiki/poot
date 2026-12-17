//! Memory another driver allocated, addressed by this device with no copy (POOT-1279): a dma-buf imported as a
//! buffer, and the queue family ownership transfers Vulkan requires around every use of it.
//!
//! wgpu has no API for either, so both go through wgpu-hal's Vulkan device: the buffer is a `VkBuffer` over
//! memory imported with `VK_EXT_external_memory_dma_buf` (an extension wgpu-hal enables itself), handed to
//! wgpu to own; the transfers are barriers recorded into a command buffer of their own and submitted to
//! wgpu's queue. They name `VK_QUEUE_FAMILY_FOREIGN_EXT`, the family of every queue outside this driver, so
//! the device is opened with `VK_EXT_queue_family_foreign` where the adapter has it ([`open_device`]).

use std::any::Any;
use std::io::{Seek, SeekFrom};
use std::os::fd::{AsRawFd, BorrowedFd, IntoRawFd};
use std::rc::Rc;
use std::time::Duration;

use ash::vk;
use wgpu_hal::vulkan::Api as Vulkan;

use crate::pipeline::next_buffer_id;
use crate::{WgpuBuffer, WgpuContext, WgpuError};
use poot_runtime_common::link_calibration::{
    CALIBRATION_TIMEOUT, LARGE_TRANSFER_BYTES, SMALL_TRANSFER_BYTES, median_time, staging_cost,
};
use poot_target::{BufferStorage, LinkCalibration, Queried};

/// Which way [`WgpuContext::transfer_ownership`] hands imported buffers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ownership {
    /// From the other drivers of the memory to this device's queue, before it reads or writes them.
    Acquire,
    /// From this device's queue back to them, after its last access.
    Release,
}

/// What an imported buffer holds beside its `wgpu::Buffer`.
pub(crate) struct Imported {
    /// The buffer's `VkBuffer`, which the ownership barriers name. The `wgpu::Buffer` owns it.
    raw: vk::Buffer,
    /// The exporter's hold on the allocation, dropped with the last holder of this buffer.
    _exporter: Rc<dyn Any>,
}

/// The opened wgpu device and queue together with the Vulkan-HAL shader features enabled on it
/// that `wgpu::Features` does not expose directly.
pub(super) struct OpenedDevice {
    pub(super) device: wgpu::Device,
    pub(super) queue: wgpu::Queue,
    /// True iff both `shaderInt8` and `shaderIntegerDotProduct` are enabled on the opened logical device.
    pub(super) integer_dot_product: bool,
}

/// Inspect a `VkDeviceCreateInfo` `pNext` chain for `shaderInt8` and `shaderIntegerDotProduct` feature
/// structs so we never duplicate a struct `wgpu-hal` already chained (Vulkan VUID-VkDeviceCreateInfo-pNext-00373).
struct PNextDotFeatures {
    has_int8_struct: bool,
    int8_enabled: bool,
    has_dot_struct: bool,
    dot_enabled: bool,
}

/// Walk a mutable `VkBaseOutStructure` `pNext` chain built by `wgpu-hal`'s temporary
/// `add_to_device_create` probe, enable `shaderInt8` and `shaderIntegerDotProduct` in place on any
/// matching feature structs when `enable` is `true`, and unlink every node's `p_next` back to null
/// so `wgpu-hal`'s subsequent `add_to_device_create` never creates a `pNext` cycle.
///
/// # Safety
///
/// Every pointer reachable from `node` must be null or point to a uniquely accessible, valid,
/// properly aligned Vulkan structure whose `s_type` matches its concrete layout and whose `p_next`
/// chain is acyclic.
unsafe fn inspect_and_unlink_pnext_dot_features(
    mut node: *mut vk::BaseOutStructure<'_>,
    enable: bool,
) -> PNextDotFeatures {
    let mut found = PNextDotFeatures {
        has_int8_struct: false,
        int8_enabled: false,
        has_dot_struct: false,
        dot_enabled: false,
    };
    while !node.is_null() {
        // SAFETY: caller contract guarantees `node` points to a valid, mutable Vulkan structure.
        // Save `next` BEFORE mutating the struct or resetting `p_next`.
        let (s_type, next) = unsafe { ((*node).s_type, (*node).p_next) };
        match s_type {
            vk::StructureType::PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES => {
                // SAFETY: `s_type` identifies `PhysicalDeviceShaderFloat16Int8Features`.
                let f = unsafe {
                    &mut *(node.cast::<vk::PhysicalDeviceShaderFloat16Int8Features<'_>>())
                };
                if enable {
                    f.shader_int8 = vk::TRUE;
                }
                found.has_int8_struct = true;
                found.int8_enabled |= f.shader_int8 == vk::TRUE;
            }
            vk::StructureType::PHYSICAL_DEVICE_VULKAN_1_2_FEATURES => {
                // SAFETY: `s_type` identifies `PhysicalDeviceVulkan12Features`.
                let f = unsafe { &mut *(node.cast::<vk::PhysicalDeviceVulkan12Features<'_>>()) };
                if enable {
                    f.shader_int8 = vk::TRUE;
                }
                found.has_int8_struct = true;
                found.int8_enabled |= f.shader_int8 == vk::TRUE;
            }
            vk::StructureType::PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES => {
                // SAFETY: `s_type` identifies `PhysicalDeviceShaderIntegerDotProductFeatures`.
                let f = unsafe {
                    &mut *(node.cast::<vk::PhysicalDeviceShaderIntegerDotProductFeatures<'_>>())
                };
                if enable {
                    f.shader_integer_dot_product = vk::TRUE;
                }
                found.has_dot_struct = true;
                found.dot_enabled |= f.shader_integer_dot_product == vk::TRUE;
            }
            vk::StructureType::PHYSICAL_DEVICE_VULKAN_1_3_FEATURES => {
                // SAFETY: `s_type` identifies `PhysicalDeviceVulkan13Features`.
                let f = unsafe { &mut *(node.cast::<vk::PhysicalDeviceVulkan13Features<'_>>()) };
                if enable {
                    f.shader_integer_dot_product = vk::TRUE;
                }
                found.has_dot_struct = true;
                found.dot_enabled |= f.shader_integer_dot_product == vk::TRUE;
            }
            _ => {}
        }
        // Reset `p_next` to null before advancing so `wgpu-hal`'s subsequent `add_to_device_create`
        // call never walks stale links and creates a cycle.
        // SAFETY: `node` is valid and uniquely accessible; no mutable reference to `*node` is live.
        unsafe { (*node).p_next = std::ptr::null_mut() };
        node = next;
    }
    found
}

/// Enable `shaderInt8` and `shaderIntegerDotProduct` across `wgpu-hal`'s queued feature structs
/// (`probe_head`, which is unlinked back to null) and `create_info` (pushing missing feature
/// structs and required pre-core extensions).
///
/// Returns `true` iff both `shaderInt8` and `shaderIntegerDotProduct` are enabled.
///
/// # Safety
///
/// `probe_head` must satisfy [`inspect_and_unlink_pnext_dot_features`]'s safety contract.
unsafe fn enable_integer_dot_features<'a, 'b>(
    probe_head: *mut vk::BaseOutStructure<'_>,
    create_info: &mut vk::DeviceCreateInfo<'a>,
    extensions: &mut Vec<&'static std::ffi::CStr>,
    api_version: u32,
    extra_f16_int8: &'a mut vk::PhysicalDeviceShaderFloat16Int8Features<'b>,
    extra_int_dot: &'a mut vk::PhysicalDeviceShaderIntegerDotProductFeatures<'b>,
) -> bool {
    // SAFETY: caller contract matches `inspect_and_unlink_pnext_dot_features`.
    let existing = unsafe { inspect_and_unlink_pnext_dot_features(probe_head, true) };
    let mut int8_on = existing.int8_enabled;
    let mut dot_on = existing.dot_enabled;
    if api_version < vk::API_VERSION_1_2 {
        let ext = ash::khr::shader_float16_int8::NAME;
        if !extensions.contains(&ext) {
            extensions.push(ext);
        }
    }
    if !existing.has_int8_struct {
        *create_info = create_info.push_next(extra_f16_int8);
        int8_on = true;
    }
    if api_version < vk::API_VERSION_1_3 {
        let ext = ash::khr::shader_integer_dot_product::NAME;
        if !extensions.contains(&ext) {
            extensions.push(ext);
        }
    }
    if !existing.has_dot_struct {
        *create_info = create_info.push_next(extra_int_dot);
        dot_on = true;
    }
    int8_on && dot_on
}

/// Probe whether `physical_device` supports both `shaderInt8` and `shaderIntegerDotProduct`.
///
/// # Safety
///
/// `physical_device` must belong to `instance`, and `listed` must be its enumerated device extensions.
unsafe fn probe_physical_integer_dot(
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
    api_version: u32,
    listed: &[vk::ExtensionProperties],
) -> bool {
    let has = |name: &std::ffi::CStr| {
        listed
            .iter()
            .any(|extension| extension.extension_name_as_c_str() == Ok(name))
    };
    let can_int8 = api_version >= vk::API_VERSION_1_2 || has(ash::khr::shader_float16_int8::NAME);
    let can_dot =
        api_version >= vk::API_VERSION_1_3 || has(ash::khr::shader_integer_dot_product::NAME);
    if !can_int8 || !can_dot {
        return false;
    }
    let mut f16_int8 = vk::PhysicalDeviceShaderFloat16Int8Features::default();
    let mut int_dot = vk::PhysicalDeviceShaderIntegerDotProductFeatures::default();
    let mut features2 = vk::PhysicalDeviceFeatures2::default()
        .push_next(&mut f16_int8)
        .push_next(&mut int_dot);
    // SAFETY: `physical_device` is from `instance`'s enumeration and both structs are supported by
    // the device's API version or extension list and outlive the call.
    unsafe { instance.get_physical_device_features2(physical_device, &mut features2) };
    f16_int8.shader_int8 == vk::TRUE && int_dot.shader_integer_dot_product == vk::TRUE
}

/// Open `adapter`'s device as `desc` says: on Vulkan, with `VK_EXT_queue_family_foreign` where the adapter has
/// it and probing/enabling `shaderInt8` + `shaderIntegerDotProduct` via `open_with_callback` where supported
/// (without duplicating feature structs `wgpu-hal` already chains). A `desc` the adapter does not support is
/// refused before either open ([`check_supported`]).
pub(super) async fn open_device(
    adapter: &wgpu::Adapter,
    desc: &wgpu::DeviceDescriptor<'_>,
) -> Result<OpenedDevice, WgpuError> {
    check_supported(adapter, desc)?;
    let mut integer_dot_product = false;
    let mut extra_f16_int8 =
        vk::PhysicalDeviceShaderFloat16Int8Features::default().shader_int8(true);
    let mut extra_int_dot = vk::PhysicalDeviceShaderIntegerDotProductFeatures::default()
        .shader_integer_dot_product(true);
    // SAFETY: `as_hal` yields the live wgpu-hal Vulkan adapter for the guard's lifetime, so its instance and
    // physical device are valid for the enumeration and for the open; the callback only adds extensions or
    // feature structs the physical device supports and `wgpu-hal` has not already chained. wgpu-hal's open,
    // unlike wgpu's `request_device`, checks nothing of `desc`: `check_supported` has established that the
    // adapter offers every feature and limit `desc` asks for and that an experimental feature comes with its
    // opt-in token.
    let opened = unsafe {
        match adapter.as_hal::<Vulkan>() {
            None => None,
            Some(hal) => {
                let raw_instance = hal.shared_instance().raw_instance();
                let raw_phd = hal.raw_physical_device();
                let api_version = raw_instance
                    .get_physical_device_properties(raw_phd)
                    .api_version;
                let listed = raw_instance
                    .enumerate_device_extension_properties(raw_phd)
                    .map_err(vulkan("vkEnumerateDeviceExtensionProperties"))?;
                let foreign = ash::ext::queue_family_foreign::NAME;
                let has_foreign = listed
                    .iter()
                    .any(|extension| extension.extension_name_as_c_str() == Ok(foreign));
                let phys_int_dot =
                    probe_physical_integer_dot(raw_instance, raw_phd, api_version, &listed);
                if has_foreign || phys_int_dot {
                    let dot_enabled_out = &mut integer_dot_product;
                    let extra_f16_int8_ref = &mut extra_f16_int8;
                    let extra_int_dot_ref = &mut extra_int_dot;
                    let add: Box<wgpu_hal::vulkan::CreateDeviceCallback<'_>> =
                        Box::new(move |args| {
                            if has_foreign && !args.extensions.contains(&foreign) {
                                args.extensions.push(foreign);
                            }
                            if phys_int_dot {
                                let probe_info = args
                                    .device_features
                                    .add_to_device_create(vk::DeviceCreateInfo::default());
                                *dot_enabled_out = enable_integer_dot_features(
                                    probe_info
                                        .p_next
                                        .cast_mut()
                                        .cast::<vk::BaseOutStructure<'_>>(),
                                    args.create_info,
                                    args.extensions,
                                    api_version,
                                    extra_f16_int8_ref,
                                    extra_int_dot_ref,
                                );
                            }
                        });
                    Some(
                        hal.open_with_callback(
                            desc.required_features,
                            &desc.required_limits,
                            &desc.memory_hints,
                            Some(add),
                        )
                        .map_err(WgpuError::HalDeviceInit)?,
                    )
                } else {
                    None
                }
            }
        }
    };
    let (device, queue) = match opened {
        // SAFETY: `opened` came from this adapter, with the features and limits `desc` states, which the
        // adapter offers (`check_supported`).
        Some(opened) => unsafe { adapter.create_device_from_hal::<Vulkan>(opened, desc) },
        None => adapter.request_device(desc).await,
    }
    .map_err(WgpuError::DeviceInit)?;
    Ok(OpenedDevice {
        device,
        queue,
        integer_dot_product,
    })
}

/// The three things wgpu's `request_device` refuses before it opens a device and an open through wgpu-hal does
/// not check: a feature the adapter does not offer, an experimental feature without its opt-in token, and a limit
/// past the adapter's. A hal open asked for any of them succeeds silently or fails in the driver.
fn check_supported(
    adapter: &wgpu::Adapter,
    desc: &wgpu::DeviceDescriptor<'_>,
) -> Result<(), WgpuError> {
    let missing = desc.required_features - adapter.features();
    if !missing.is_empty() {
        return Err(WgpuError::MissingFeatures(missing));
    }
    let experimental = desc.required_features & wgpu::Features::all_experimental_mask();
    if !experimental.is_empty() && !desc.experimental_features.is_enabled() {
        return Err(WgpuError::ExperimentalFeaturesNotEnabled(experimental));
    }
    let mut exceeded = None;
    desc.required_limits.check_limits_with_fail_fn(
        &adapter.limits(),
        true,
        |name, requested, allowed| exceeded = Some((name, requested, allowed)),
    );
    match exceeded {
        Some((name, requested, allowed)) => Err(WgpuError::LimitExceeded {
            name,
            requested,
            allowed,
        }),
        None => Ok(()),
    }
}

/// Whether `device` can import a dma-buf and hand it to and from the other drivers of the memory: a Vulkan
/// device with the three extensions that takes.
pub(super) fn imports_dma_buf(device: &wgpu::Device) -> bool {
    let needed = [
        ash::khr::external_memory_fd::NAME,
        ash::ext::external_memory_dma_buf::NAME,
        ash::ext::queue_family_foreign::NAME,
    ];
    // SAFETY: `as_hal` yields the live wgpu-hal Vulkan device for the guard's lifetime.
    unsafe { device.as_hal::<Vulkan>() }.is_some_and(|hal| {
        needed
            .iter()
            .all(|name| hal.enabled_device_extensions().contains(name))
    })
}

impl WgpuContext {
    /// A buffer of `elems` native elements of `storage` over the dma-buf `fd` names, which another driver
    /// allocated: no copy, no allocation of this device's and nothing charged to its memory. The buffer, every
    /// clone of it and every recording that holds one keep `exporter`. Its bytes are this device's to read or
    /// write only between an [`Ownership::Acquire`] and an [`Ownership::Release`] of it
    /// ([`Self::transfer_ownership`]).
    ///
    /// # Errors
    ///
    /// [`WgpuError::NoDmaBufImport`] on a device that cannot import, [`WgpuError::DmaBufTooSmall`] when the
    /// exported slice (`export_bytes`) or backing dma-buf holds fewer bytes than the buffer,
    /// [`WgpuError::DmaBufAlignment`] when `offset` does not satisfy Vulkan's buffer alignment,
    /// [`WgpuError::DmaBufMemory`] when no memory type of the device takes it, or the Vulkan call that failed.
    pub fn import_dma_buf(
        &self,
        fd: BorrowedFd<'_>,
        offset: u64,
        export_bytes: u64,
        storage: BufferStorage,
        elems: usize,
        exporter: Rc<dyn Any>,
    ) -> Result<WgpuBuffer, WgpuError> {
        self.health.check_live("import_dma_buf")?;
        if !self.imports_dma_buf {
            return Err(WgpuError::NoDmaBufImport);
        }
        let logical_bytes =
            elems
                .checked_mul(storage.element().byte_width())
                .ok_or(WgpuError::ImportTooLarge {
                    bytes: usize::MAX,
                    limit: self.max_buffer_size,
                })?;
        let bytes =
            logical_bytes
                .max(1)
                .div_ceil(4)
                .checked_mul(4)
                .ok_or(WgpuError::ImportTooLarge {
                    bytes: usize::MAX,
                    limit: self.max_buffer_size,
                })?;
        if bytes as u64 > self.max_buffer_size {
            return Err(WgpuError::ImportTooLarge {
                bytes,
                limit: self.max_buffer_size,
            });
        }
        if logical_bytes as u64 > export_bytes {
            return Err(WgpuError::DmaBufTooSmall {
                need: logical_bytes as u64,
                held: export_bytes,
            });
        }
        let fd = fd
            .try_clone_to_owned()
            .map_err(WgpuError::DmaBufDescriptor)?;
        let mut seeker = std::fs::File::from(fd.try_clone().map_err(WgpuError::DmaBufDescriptor)?);
        let held = seeker
            .seek(SeekFrom::End(0))
            .map_err(WgpuError::DmaBufDescriptor)?;
        let slice_end = offset
            .checked_add(export_bytes)
            .ok_or(WgpuError::DmaBufTooSmall {
                need: u64::MAX,
                held,
            })?;
        if slice_end > held {
            return Err(WgpuError::DmaBufTooSmall {
                need: slice_end,
                held,
            });
        }
        // SAFETY: `as_hal` yields the live wgpu-hal Vulkan device for the guard's lifetime; `imports_dma_buf`
        // established that it is one, with the extensions the calls below use.
        let hal = unsafe { self.device.as_hal::<Vulkan>() }.ok_or(WgpuError::NoDmaBufImport)?;
        let device = hal.raw_device();
        let instance = hal.shared_instance().raw_instance();
        let mut external = vk::ExternalMemoryBufferCreateInfo::default()
            .handle_types(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT);
        // The usages wgpu gives the buffers `alloc_storage` makes.
        let info = vk::BufferCreateInfo::default()
            .size(bytes as u64)
            .usage(
                vk::BufferUsageFlags::STORAGE_BUFFER
                    | vk::BufferUsageFlags::TRANSFER_SRC
                    | vk::BufferUsageFlags::TRANSFER_DST,
            )
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .push_next(&mut external);
        // SAFETY: `device` is live and `info` and its chain outlive the call.
        let raw = unsafe { device.create_buffer(&info, None) }.map_err(vulkan("vkCreateBuffer"))?;
        let imported = (|| {
            // SAFETY: `raw` was just created on `device`.
            let needs = unsafe { device.get_buffer_memory_requirements(raw) };
            if needs.alignment > 0 && !offset.is_multiple_of(needs.alignment) {
                return Err(WgpuError::DmaBufAlignment {
                    offset,
                    alignment: needs.alignment,
                });
            }
            let end = offset
                .checked_add(needs.size)
                .ok_or(WgpuError::DmaBufTooSmall {
                    need: u64::MAX,
                    held,
                })?;
            if end > held {
                return Err(WgpuError::DmaBufTooSmall { need: end, held });
            }
            let mut takes = vk::MemoryFdPropertiesKHR::default();
            let loader = ash::khr::external_memory_fd::Device::new(instance, device);
            // SAFETY: the extension is enabled on `device`, `fd` is open for the call and `takes` is typed.
            unsafe {
                loader.get_memory_fd_properties(
                    vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT,
                    fd.as_raw_fd(),
                    &mut takes,
                )
            }
            .map_err(vulkan("vkGetMemoryFdPropertiesKHR"))?;
            // SAFETY: the physical device is the one `device` was opened on.
            let memory = unsafe {
                instance.get_physical_device_memory_properties(hal.raw_physical_device())
            };
            let kind = memory_type(&memory, needs.memory_type_bits & takes.memory_type_bits)
                .ok_or(WgpuError::DmaBufMemory {
                    buffer: needs.memory_type_bits,
                    dma_buf: takes.memory_type_bits,
                })?;
            let given = fd.try_clone().map_err(WgpuError::DmaBufDescriptor)?;
            let mut import = vk::ImportMemoryFdInfoKHR::default()
                .handle_type(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT)
                .fd(given.as_raw_fd());
            // Vulkan VUID-vkBindBufferMemory-memory-01508 forbids a non-zero bind offset on a dedicated
            // allocation: sub-allocated dma-buf slabs (such as ROCr's 2 MiB slabs) bind at `offset` over the
            // whole imported slab (`held`), while zero-offset imports stay dedicated to `raw`.
            let mut dedicated = vk::MemoryDedicatedAllocateInfo::default().buffer(raw);
            let allocate = if offset == 0 {
                vk::MemoryAllocateInfo::default()
                    .allocation_size(needs.size)
                    .memory_type_index(kind)
                    .push_next(&mut import)
                    .push_next(&mut dedicated)
            } else {
                vk::MemoryAllocateInfo::default()
                    .allocation_size(held)
                    .memory_type_index(kind)
                    .push_next(&mut import)
            };
            // SAFETY: `allocate` and its chain outlive the call; a successful import takes `given`.
            let memory = unsafe { device.allocate_memory(&allocate, None) }
                .map_err(vulkan("vkAllocateMemory"))?;
            // Vulkan owns the descriptor now and closes it with the memory.
            let _ = given.into_raw_fd();
            // SAFETY: `memory` was imported for `raw`, which is unbound, and `offset + needs.size <= held`.
            if let Err(error) = unsafe { device.bind_buffer_memory(raw, memory, offset) } {
                // SAFETY: nothing uses `memory`.
                unsafe { device.free_memory(memory, None) };
                return Err(vulkan("vkBindBufferMemory")(error));
            }
            Ok((memory, needs.size))
        })();
        let (memory, size) = match imported {
            Ok(imported) => imported,
            Err(error) => {
                // SAFETY: `raw` was created above and nothing uses it.
                unsafe { device.destroy_buffer(raw, None) };
                return Err(error);
            }
        };
        // SAFETY: `raw` is bound to `memory` at `offset` for `size` bytes, and both are handed to wgpu,
        // which destroys them when it destroys the buffer.
        let hal_buffer =
            unsafe { wgpu_hal::vulkan::Buffer::from_raw_managed(raw, memory, offset, size) };
        drop(hal);
        // SAFETY: `hal_buffer` is of this device, made with the size and usages the descriptor states; its
        // bytes are the exporter's, which is what an initialized buffer needs.
        let buf = unsafe {
            self.device.create_buffer_from_hal::<Vulkan>(
                hal_buffer,
                &wgpu::BufferDescriptor {
                    label: Some("imported"),
                    size: bytes as wgpu::BufferAddress,
                    usage: wgpu::BufferUsages::STORAGE
                        | wgpu::BufferUsages::COPY_SRC
                        | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                },
            )
        };
        Ok(WgpuBuffer {
            buf,
            elem_count: elems,
            id: next_buffer_id(),
            storage,
            imported: Some(Rc::new(Imported {
                raw,
                _exporter: exporter,
            })),
            _guard: None,
        })
    }

    /// Hand every imported buffer of `buffers` to or from this device's queue, in queue order with the work
    /// around it: the explicit ownership transfer Vulkan requires of memory shared with another API, without
    /// which its contents are undefined to the reader. It goes ahead of the next submission, in the same
    /// `queue.submit`, so it adds none to a replay; a wait submits it by itself where no submission followed,
    /// so a release has completed when the wait returns. Buffers that are not imported are passed over, a buffer
    /// named twice is transferred once, and each buffer transferred is counted
    /// ([`crate::RuntimeCounterSnapshot`]).
    pub fn transfer_ownership<'a>(
        &self,
        buffers: impl IntoIterator<Item = &'a WgpuBuffer>,
        direction: Ownership,
    ) -> Result<(), WgpuError> {
        let mut raws: Vec<vk::Buffer> = Vec::new();
        let mut kept: Vec<wgpu::Buffer> = Vec::new();
        for buffer in buffers {
            let Some(imported) = buffer.imported.as_ref() else {
                continue;
            };
            if !raws.contains(&imported.raw) {
                raws.push(imported.raw);
                kept.push(buffer.buf.clone());
            }
        }
        if raws.is_empty() {
            return Ok(());
        }
        // Only now: on a lost context a host read of nothing imported is refused under its own name.
        self.health.check_live("transfer_ownership")?;
        let command = record_transfer(&self.device, &raws, direction)?;
        // wgpu does not see the barriers, so it would let the buffers go while they are queued: they are held
        // until the queue is next drained.
        self.transferred.borrow_mut().extend(kept);
        self.ahead.borrow_mut().push(command);
        let counter = match direction {
            Ownership::Acquire => &self.ownership_acquires,
            Ownership::Release => &self.ownership_releases,
        };
        counter.set(counter.get() + raws.len());
        Ok(())
    }
}

/// What `device`'s memory costs to use with another device, timed as it opens: a staging hop through the
/// queue's write and a mapped readback; the host's wait for a submission that does nothing; and, where the
/// device imports shared memory (`imports`), what the two ownership transfers a recording over it records cost
/// the host, which go ahead of submissions the recording makes anyway, timed over a buffer of its own. Its waits
/// are bounded by [`CALIBRATION_TIMEOUT`], never by the context's own wait bound.
pub(super) fn calibrate(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    imports: bool,
) -> Result<LinkCalibration, WgpuError> {
    let wait = || {
        device
            .poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: Some(CALIBRATION_TIMEOUT),
            })
            .map(drop)
            .map_err(WgpuError::Calibration)
    };
    let buffer = |usage| {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("calibration"),
            size: LARGE_TRANSFER_BYTES as u64,
            usage,
            mapped_at_creation: false,
        })
    };
    let resident = buffer(wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC);
    let readback = buffer(wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ);
    let mut host = vec![0u8; LARGE_TRANSFER_BYTES];
    let staging = staging_cost(|bytes| {
        queue.write_buffer(&resident, 0, &host[..bytes]);
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(&resident, 0, &readback, 0, bytes as u64);
        queue.submit(Some(encoder.finish()));
        let slice = readback.slice(..bytes as u64);
        let mapped = std::sync::Arc::new(std::sync::OnceLock::new());
        let report = std::sync::Arc::clone(&mapped);
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = report.set(result);
        });
        wait()?;
        mapped
            .get()
            .cloned()
            .ok_or(WgpuError::MapNotCompleted)?
            .map_err(WgpuError::MapFailed)?;
        host[..bytes].copy_from_slice(
            &slice
                .get_mapped_range()
                .map_err(|error| WgpuError::map_range("calibrate", error))?,
        );
        readback.unmap();
        Ok::<_, WgpuError>(())
    })?;
    let completion = median_time(|| {
        queue.submit(Some(
            device.create_command_encoder(&Default::default()).finish(),
        ));
        wait()
    })?;
    let visibility_ns = if imports {
        let scratch = Scratch::new(device)?;
        let transfers = median_time(|| {
            for direction in [Ownership::Acquire, Ownership::Release] {
                // Recorded and dropped: submitted with other work, they add no submission of their own.
                drop(record_transfer(device, &[scratch.raw], direction)?);
            }
            Ok::<_, WgpuError>(())
        })?;
        Queried::Known(nanoseconds(transfers))
    } else {
        Queried::Unknown
    };
    Ok(LinkCalibration {
        staging,
        visibility_ns,
        completion_wait_ns: nanoseconds(completion),
    })
}

fn nanoseconds(time: Duration) -> u64 {
    u64::try_from(time.as_nanos()).unwrap_or(u64::MAX)
}

/// A small device buffer of this crate's own, for the ownership transfers a calibration times: wgpu hands out no
/// `VkBuffer` of the buffers it makes.
struct Scratch<'a> {
    device: &'a wgpu::Device,
    raw: vk::Buffer,
    memory: vk::DeviceMemory,
}

impl<'a> Scratch<'a> {
    fn new(device: &'a wgpu::Device) -> Result<Self, WgpuError> {
        // SAFETY: `as_hal` yields the live wgpu-hal Vulkan device for the guard's lifetime.
        let hal = unsafe { device.as_hal::<Vulkan>() }.ok_or(WgpuError::NoDmaBufImport)?;
        let raw_device = hal.raw_device();
        let info = vk::BufferCreateInfo::default()
            .size(SMALL_TRANSFER_BYTES as u64)
            .usage(vk::BufferUsageFlags::STORAGE_BUFFER)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        // SAFETY: `raw_device` is live and `info` outlives the call.
        let raw =
            unsafe { raw_device.create_buffer(&info, None) }.map_err(vulkan("vkCreateBuffer"))?;
        let bound = (|| {
            // SAFETY: `raw` was just created on `raw_device`.
            let needs = unsafe { raw_device.get_buffer_memory_requirements(raw) };
            // SAFETY: the physical device is the one `raw_device` was opened on.
            let properties = unsafe {
                hal.shared_instance()
                    .raw_instance()
                    .get_physical_device_memory_properties(hal.raw_physical_device())
            };
            let kind = memory_type(&properties, needs.memory_type_bits)
                .ok_or(WgpuError::NoMemoryType(needs.memory_type_bits))?;
            let allocate = vk::MemoryAllocateInfo::default()
                .allocation_size(needs.size)
                .memory_type_index(kind);
            // SAFETY: `allocate` outlives the call.
            let memory = unsafe { raw_device.allocate_memory(&allocate, None) }
                .map_err(vulkan("vkAllocateMemory"))?;
            // SAFETY: `memory` was allocated for `raw`, which is unbound.
            if let Err(error) = unsafe { raw_device.bind_buffer_memory(raw, memory, 0) } {
                // SAFETY: nothing uses `memory`.
                unsafe { raw_device.free_memory(memory, None) };
                return Err(vulkan("vkBindBufferMemory")(error));
            }
            Ok(memory)
        })();
        match bound {
            Ok(memory) => Ok(Self {
                device,
                raw,
                memory,
            }),
            Err(error) => {
                // SAFETY: `raw` was created above and nothing uses it.
                unsafe { raw_device.destroy_buffer(raw, None) };
                Err(error)
            }
        }
    }
}

impl Drop for Scratch<'_> {
    fn drop(&mut self) {
        // SAFETY: `as_hal` yields the live wgpu-hal Vulkan device for the guard's lifetime.
        if let Some(hal) = unsafe { self.device.as_hal::<Vulkan>() } {
            // SAFETY: no submission names the buffer, which is this calibration's own.
            unsafe {
                hal.raw_device().destroy_buffer(self.raw, None);
                hal.raw_device().free_memory(self.memory, None);
            }
        }
    }
}

/// A command buffer holding the ownership transfer of `buffers` in `direction`.
pub(super) fn record_transfer(
    device: &wgpu::Device,
    buffers: &[vk::Buffer],
    direction: Ownership,
) -> Result<wgpu::CommandBuffer, WgpuError> {
    // SAFETY: `as_hal` yields the live wgpu-hal Vulkan device for the guard's lifetime.
    let hal = unsafe { device.as_hal::<Vulkan>() }.ok_or(WgpuError::NoDmaBufImport)?;
    let family = hal.queue_family_index();
    let foreign = vk::QUEUE_FAMILY_FOREIGN_EXT;
    let all = vk::PipelineStageFlags::ALL_COMMANDS;
    let access = vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE;
    // The access mask of the side outside this queue is ignored by the transfer.
    let (from, to, src_access, dst_access) = match direction {
        Ownership::Acquire => (foreign, family, vk::AccessFlags::empty(), access),
        Ownership::Release => (
            family,
            foreign,
            vk::AccessFlags::MEMORY_WRITE,
            vk::AccessFlags::empty(),
        ),
    };
    let barriers: Vec<vk::BufferMemoryBarrier<'_>> = buffers
        .iter()
        .map(|&buffer| {
            vk::BufferMemoryBarrier::default()
                .src_access_mask(src_access)
                .dst_access_mask(dst_access)
                .src_queue_family_index(from)
                .dst_queue_family_index(to)
                .buffer(buffer)
                .size(vk::WHOLE_SIZE)
        })
        .collect();
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("ownership"),
    });
    // SAFETY: the callback records one pipeline barrier into the encoder wgpu readied, over live buffers of
    // this device, naming the foreign queue family, whose extension the device was opened with; it ends and
    // destroys nothing, and wgpu's encoder is not touched while it runs.
    let recorded = unsafe {
        encoder.as_hal_mut::<Vulkan, _, _>(|encoder| {
            let command = encoder?.raw_handle();
            hal.raw_device().cmd_pipeline_barrier(
                command,
                all,
                all,
                vk::DependencyFlags::empty(),
                &[],
                &barriers,
                &[],
            );
            Some(())
        })
    };
    recorded.ok_or(WgpuError::NoDmaBufImport)?;
    Ok(encoder.finish())
}

/// The first memory type of `bits` that is not protected memory, a device-local one if any.
fn memory_type(memory: &vk::PhysicalDeviceMemoryProperties, bits: u32) -> Option<u32> {
    let usable = |index: &u32| {
        bits & (1 << index) != 0
            && !memory.memory_types[*index as usize]
                .property_flags
                .contains(vk::MemoryPropertyFlags::PROTECTED)
    };
    let local = |index: &u32| {
        memory.memory_types[*index as usize]
            .property_flags
            .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
    };
    let indices = || (0..memory.memory_type_count).filter(usable);
    indices().find(local).or_else(|| indices().next())
}

fn vulkan(call: &'static str) -> impl FnOnce(vk::Result) -> WgpuError {
    move |result| WgpuError::Vulkan { call, result }
}

#[cfg(test)]
mod open_device_tests {
    use super::*;
    use poot_runtime_common::DeviceBackend;
    use poot_runtime_common::device_skip::open_or_skip;

    fn adapter() -> Result<wgpu::Adapter, WgpuError> {
        let instance =
            wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
        pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            // Same exact limits as `WgpuContext::new_async` asks for: no bucketing.
            apply_limit_buckets: false,
        }))
        .map_err(WgpuError::NoAdapter)
    }

    /// A device asked for more than the adapter offers is refused with the typed error before any open: a
    /// feature it lacks, an experimental feature without its opt-in token, and a limit past its own. On a
    /// Vulkan adapter with the foreign queue family the open goes through wgpu-hal, which checks none of the
    /// three.
    ///
    /// Mutation: drop the `check_supported` call in `open_device`; a hal open then succeeds or fails in the driver,
    /// and elsewhere wgpu refuses the request untyped.
    #[test]
    fn a_device_the_adapter_cannot_open_is_refused_before_the_open() {
        let Some(adapter) = open_or_skip(DeviceBackend::Wgpu, adapter()) else {
            return;
        };
        let open = |required_features, required_limits| {
            pollster::block_on(open_device(
                &adapter,
                &wgpu::DeviceDescriptor {
                    required_features,
                    required_limits,
                    ..Default::default()
                },
            ))
            .map(drop)
        };
        let offered = adapter.features();
        let experimental = wgpu::Features::all_experimental_mask();
        let missing = (wgpu::Features::all() - experimental - offered)
            .iter()
            .next()
            .expect("no adapter offers every feature");
        let refused = open(missing, adapter.limits());
        assert!(
            matches!(refused, Err(WgpuError::MissingFeatures(lacked)) if lacked == missing),
            "{missing:?}: {refused:?}"
        );
        if let Some(offered) = (offered & experimental).iter().next() {
            let refused = open(offered, adapter.limits());
            assert!(
                matches!(refused, Err(WgpuError::ExperimentalFeaturesNotEnabled(asked)) if asked == offered),
                "{offered:?}: {refused:?}"
            );
        }
        let mut limits = adapter.limits();
        limits.max_compute_workgroup_size_x += 1;
        let refused = open(wgpu::Features::empty(), limits);
        assert!(
            matches!(
                refused,
                Err(WgpuError::LimitExceeded {
                    name: "max_compute_workgroup_size_x",
                    ..
                })
            ),
            "{refused:?}"
        );
    }
}

#[cfg(test)]
mod pnext_dot_feature_tests {
    use super::*;
    use std::collections::HashSet;

    struct ChainSummary {
        s_types: Vec<vk::StructureType>,
        int8_enabled: bool,
        dot_enabled: bool,
    }

    /// Walk `head` with a step cap so a `pNext` cycle fails immediately instead of looping forever.
    unsafe fn summarize_chain(mut head: *const vk::BaseInStructure<'_>) -> ChainSummary {
        let mut s_types = Vec::new();
        let mut seen = HashSet::new();
        let mut int8_enabled = false;
        let mut dot_enabled = false;
        let mut steps = 0usize;
        while !head.is_null() {
            steps += 1;
            assert!(steps <= 16, "pNext cycle detected after {steps} steps");
            // SAFETY: test constructs valid Vulkan feature structs on the stack.
            let base = unsafe { &*head };
            assert!(
                seen.insert(base.s_type),
                "duplicate s_type {:?} in DeviceCreateInfo pNext chain",
                base.s_type
            );
            s_types.push(base.s_type);
            match base.s_type {
                vk::StructureType::PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES => {
                    // SAFETY: `s_type` identifies `PhysicalDeviceShaderFloat16Int8Features`.
                    let f = unsafe {
                        &*(head.cast::<vk::PhysicalDeviceShaderFloat16Int8Features<'_>>())
                    };
                    int8_enabled |= f.shader_int8 == vk::TRUE;
                }
                vk::StructureType::PHYSICAL_DEVICE_VULKAN_1_2_FEATURES => {
                    // SAFETY: `s_type` identifies `PhysicalDeviceVulkan12Features`.
                    let f = unsafe { &*(head.cast::<vk::PhysicalDeviceVulkan12Features<'_>>()) };
                    int8_enabled |= f.shader_int8 == vk::TRUE;
                }
                vk::StructureType::PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES => {
                    // SAFETY: `s_type` identifies `PhysicalDeviceShaderIntegerDotProductFeatures`.
                    let f = unsafe {
                        &*(head.cast::<vk::PhysicalDeviceShaderIntegerDotProductFeatures<'_>>())
                    };
                    dot_enabled |= f.shader_integer_dot_product == vk::TRUE;
                }
                vk::StructureType::PHYSICAL_DEVICE_VULKAN_1_3_FEATURES => {
                    // SAFETY: `s_type` identifies `PhysicalDeviceVulkan13Features`.
                    let f = unsafe { &*(head.cast::<vk::PhysicalDeviceVulkan13Features<'_>>()) };
                    dot_enabled |= f.shader_integer_dot_product == vk::TRUE;
                }
                _ => {}
            }
            head = base.p_next;
        }
        ChainSummary {
            s_types,
            int8_enabled,
            dot_enabled,
        }
    }

    /// Two consecutive `push_next` passes (our temporary probe inside `open_with_callback`, then
    /// `wgpu-hal`'s subsequent `enabled_phd_features.add_to_device_create(pre_info)`) must leave an
    /// acyclic `pNext` chain with unique `s_type` entries and both `shaderInt8` and
    /// `shaderIntegerDotProduct` enabled, including when `wgpu-hal` already queued those feature
    /// structs with `vk::FALSE`.
    ///
    /// Mutation: remove `(*node).p_next = std::ptr::null_mut()` in
    /// `inspect_and_unlink_pnext_dot_features`; the second `push_next` pass forms a self-cycle and
    /// `summarize_chain` panics. Remove in-place enablement (`if enable { ... }`); the `vk::FALSE`
    /// cases report disabled features.
    #[test]
    fn two_pass_pnext_probe_and_attach_is_acyclic_unique_and_enables_dot_features() {
        // Case 1: Vulkan 1.3 device where wgpu-hal already queued Vulkan12Features and
        // Vulkan13Features with both dot features set to vk::FALSE, plus an unrelated struct.
        {
            let mut v12 = vk::PhysicalDeviceVulkan12Features::default().shader_int8(false);
            let mut v13 =
                vk::PhysicalDeviceVulkan13Features::default().shader_integer_dot_product(false);
            let mut subgroup_ctl = vk::PhysicalDeviceSubgroupSizeControlFeatures::default();
            let mut extra_f16_int8 =
                vk::PhysicalDeviceShaderFloat16Int8Features::default().shader_int8(true);
            let mut extra_int_dot = vk::PhysicalDeviceShaderIntegerDotProductFeatures::default()
                .shader_integer_dot_product(true);
            let mut extensions = Vec::new();
            let mut create_info = vk::DeviceCreateInfo::default();

            // Pass 1: temporary probe mimicking `device_features.add_to_device_create(default())`.
            let probe_info = vk::DeviceCreateInfo::default()
                .push_next(&mut v12)
                .push_next(&mut v13)
                .push_next(&mut subgroup_ctl);
            // SAFETY: probe_info's pNext chain holds uniquely owned stack structs.
            let enabled = unsafe {
                enable_integer_dot_features(
                    probe_info
                        .p_next
                        .cast_mut()
                        .cast::<vk::BaseOutStructure<'_>>(),
                    &mut create_info,
                    &mut extensions,
                    vk::API_VERSION_1_3,
                    &mut extra_f16_int8,
                    &mut extra_int_dot,
                )
            };
            let _ = probe_info;
            assert!(enabled);
            assert!(extensions.is_empty());

            // Pass 2: wgpu-hal's real `add_to_device_create(pre_info)` after the callback returns.
            let final_info = create_info
                .push_next(&mut v12)
                .push_next(&mut v13)
                .push_next(&mut subgroup_ctl);
            // SAFETY: final_info's pNext chain holds live stack structs.
            let summary =
                unsafe { summarize_chain(final_info.p_next.cast::<vk::BaseInStructure<'_>>()) };
            assert!(summary.int8_enabled);
            assert!(summary.dot_enabled);
            assert_eq!(summary.s_types.len(), 3);
            assert!(
                !summary
                    .s_types
                    .contains(&vk::StructureType::PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES)
            );
            assert!(
                !summary.s_types.contains(
                    &vk::StructureType::PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES
                )
            );
        }

        // Case 2: Vulkan 1.2 device where wgpu-hal queued Vulkan12Features (shader_int8 = FALSE)
        // and an unrelated struct, but no integer-dot struct.
        {
            let mut v12 = vk::PhysicalDeviceVulkan12Features::default().shader_int8(false);
            let mut subgroup_ctl = vk::PhysicalDeviceSubgroupSizeControlFeatures::default();
            let mut extra_f16_int8 =
                vk::PhysicalDeviceShaderFloat16Int8Features::default().shader_int8(true);
            let mut extra_int_dot = vk::PhysicalDeviceShaderIntegerDotProductFeatures::default()
                .shader_integer_dot_product(true);
            let mut extensions = Vec::new();
            let mut create_info = vk::DeviceCreateInfo::default();

            let probe_info = vk::DeviceCreateInfo::default()
                .push_next(&mut v12)
                .push_next(&mut subgroup_ctl);
            // SAFETY: probe_info's pNext chain holds uniquely owned stack structs.
            let enabled = unsafe {
                enable_integer_dot_features(
                    probe_info
                        .p_next
                        .cast_mut()
                        .cast::<vk::BaseOutStructure<'_>>(),
                    &mut create_info,
                    &mut extensions,
                    vk::API_VERSION_1_2,
                    &mut extra_f16_int8,
                    &mut extra_int_dot,
                )
            };
            let _ = probe_info;
            assert!(enabled);
            assert_eq!(extensions, vec![ash::khr::shader_integer_dot_product::NAME]);

            let final_info = create_info.push_next(&mut v12).push_next(&mut subgroup_ctl);
            // SAFETY: final_info's pNext chain holds live stack structs.
            let summary =
                unsafe { summarize_chain(final_info.p_next.cast::<vk::BaseInStructure<'_>>()) };
            assert!(summary.int8_enabled);
            assert!(summary.dot_enabled);
            assert_eq!(summary.s_types.len(), 3);
            assert!(
                summary
                    .s_types
                    .contains(&vk::StructureType::PHYSICAL_DEVICE_VULKAN_1_2_FEATURES)
            );
            assert!(
                summary.s_types.contains(
                    &vk::StructureType::PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES
                )
            );
        }

        // Case 3: Vulkan 1.1 device where wgpu-hal queued KHR feature structs with vk::FALSE.
        {
            let mut f16_int8 =
                vk::PhysicalDeviceShaderFloat16Int8Features::default().shader_int8(false);
            let mut int_dot = vk::PhysicalDeviceShaderIntegerDotProductFeatures::default()
                .shader_integer_dot_product(false);
            let mut extra_f16_int8 =
                vk::PhysicalDeviceShaderFloat16Int8Features::default().shader_int8(true);
            let mut extra_int_dot = vk::PhysicalDeviceShaderIntegerDotProductFeatures::default()
                .shader_integer_dot_product(true);
            let mut extensions = Vec::new();
            let mut create_info = vk::DeviceCreateInfo::default();

            let probe_info = vk::DeviceCreateInfo::default()
                .push_next(&mut f16_int8)
                .push_next(&mut int_dot);
            // SAFETY: probe_info's pNext chain holds uniquely owned stack structs.
            let enabled = unsafe {
                enable_integer_dot_features(
                    probe_info
                        .p_next
                        .cast_mut()
                        .cast::<vk::BaseOutStructure<'_>>(),
                    &mut create_info,
                    &mut extensions,
                    vk::API_VERSION_1_1,
                    &mut extra_f16_int8,
                    &mut extra_int_dot,
                )
            };
            let _ = probe_info;
            assert!(enabled);
            assert!(extensions.contains(&ash::khr::shader_float16_int8::NAME));
            assert!(extensions.contains(&ash::khr::shader_integer_dot_product::NAME));

            let final_info = create_info.push_next(&mut f16_int8).push_next(&mut int_dot);
            // SAFETY: final_info's pNext chain holds live stack structs.
            let summary =
                unsafe { summarize_chain(final_info.p_next.cast::<vk::BaseInStructure<'_>>()) };
            assert!(summary.int8_enabled);
            assert!(summary.dot_enabled);
            assert_eq!(summary.s_types.len(), 2);
        }

        // Case 4: Vulkan 1.1 device with an empty probe chain pushes both extra structs and
        // both pre-core extensions.
        {
            let mut extra_f16_int8 =
                vk::PhysicalDeviceShaderFloat16Int8Features::default().shader_int8(true);
            let mut extra_int_dot = vk::PhysicalDeviceShaderIntegerDotProductFeatures::default()
                .shader_integer_dot_product(true);
            let mut extensions = Vec::new();
            let mut create_info = vk::DeviceCreateInfo::default();

            // SAFETY: null probe head is valid and empty.
            let enabled = unsafe {
                enable_integer_dot_features(
                    std::ptr::null_mut(),
                    &mut create_info,
                    &mut extensions,
                    vk::API_VERSION_1_1,
                    &mut extra_f16_int8,
                    &mut extra_int_dot,
                )
            };
            assert!(enabled);
            assert!(extensions.contains(&ash::khr::shader_float16_int8::NAME));
            assert!(extensions.contains(&ash::khr::shader_integer_dot_product::NAME));

            // SAFETY: create_info's pNext chain holds live stack structs.
            let summary =
                unsafe { summarize_chain(create_info.p_next.cast::<vk::BaseInStructure<'_>>()) };
            assert!(summary.int8_enabled);
            assert!(summary.dot_enabled);
            assert_eq!(summary.s_types.len(), 2);
        }
    }
}
