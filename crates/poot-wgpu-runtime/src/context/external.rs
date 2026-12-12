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

/// Open `adapter`'s device as `desc` says: on Vulkan, with `VK_EXT_queue_family_foreign` where the adapter has
/// it. wgpu enables the dma-buf extensions itself and not this one, so that device is opened through
/// wgpu-hal with the extension added; every other adapter is opened by wgpu. A `desc` the adapter does not
/// support is refused before either open ([`check_supported`]).
pub(super) async fn open_device(
    adapter: &wgpu::Adapter,
    desc: &wgpu::DeviceDescriptor<'_>,
) -> Result<(wgpu::Device, wgpu::Queue), WgpuError> {
    check_supported(adapter, desc)?;
    // SAFETY: `as_hal` yields the live wgpu-hal Vulkan adapter for the guard's lifetime, so its instance and
    // physical device are valid for the enumeration and for the open; the callback only adds an extension the
    // physical device lists. wgpu-hal's open, unlike wgpu's `request_device`, checks nothing of `desc`:
    // `check_supported` has established that the adapter offers every feature and limit `desc` asks for and
    // that an experimental feature comes with its opt-in token.
    let opened = unsafe {
        match adapter.as_hal::<Vulkan>() {
            None => None,
            Some(hal) => {
                let listed = hal
                    .shared_instance()
                    .raw_instance()
                    .enumerate_device_extension_properties(hal.raw_physical_device())
                    .map_err(vulkan("vkEnumerateDeviceExtensionProperties"))?;
                let foreign = ash::ext::queue_family_foreign::NAME;
                if listed
                    .iter()
                    .any(|extension| extension.extension_name_as_c_str() == Ok(foreign))
                {
                    let add: Box<wgpu_hal::vulkan::CreateDeviceCallback<'_>> =
                        Box::new(move |args| args.extensions.push(foreign));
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
    let device = match opened {
        // SAFETY: `opened` came from this adapter, with the features and limits `desc` states, which the
        // adapter offers (`check_supported`).
        Some(opened) => unsafe { adapter.create_device_from_hal::<Vulkan>(opened, desc) },
        None => adapter.request_device(desc).await,
    };
    device.map_err(WgpuError::DeviceInit)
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
