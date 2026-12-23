use super::external;
use crate::timestamps::storage_entry;
use crate::{
    CachedPipeline, DeviceHealth, DeviceLoss, DeviceTimingAccumulator, WgpuContext,
    WgpuContextOptions, WgpuError,
};
use poot_codegen::CompiledKernel;
use poot_target::ArgAccess;
use std::borrow::Cow;
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::num::NonZeroU64;

impl WgpuContext {
    /// A context with device-timing off (the default; no per-dispatch overhead).
    pub fn new() -> Result<Self, WgpuError> {
        Self::new_with_options(WgpuContextOptions::default())
    }

    /// [`Self::new`] with explicit [`WgpuContextOptions`].
    pub fn new_with_options(options: WgpuContextOptions) -> Result<Self, WgpuError> {
        pollster::block_on(Self::new_async(false, 0, options))
    }

    /// A context for the typed Card 552 timing path. `max_in_flight_queries` is the declared bound
    /// (review F3) on concurrently un-drained timestamp-readback resources - `0` means detailed
    /// collection is off entirely (the counters-only default: no query resources are ever created,
    /// and [`WgpuContext::drain_device_timing`] always reports nothing); any positive value turns
    /// collection on and bounds it.
    pub fn new_with_device_timing(max_in_flight_queries: usize) -> Result<Self, WgpuError> {
        pollster::block_on(Self::new_async(
            max_in_flight_queries > 0,
            max_in_flight_queries,
            WgpuContextOptions::default(),
        ))
    }

    /// Whether this context was built with [`WgpuContext::new_with_device_timing`] at a positive bound
    /// (Card 552): read by [`WgpuContext::submit_encoded`] (the one submit path, review F1) to decide
    /// whether to request per-dispatch timestamps on the replayed work at all.
    pub fn device_timing(&self) -> bool {
        self.device_timing.get()
    }

    /// Card 552: discard every pending/already-drained device-timing readback without
    /// reading it, and reset the next-dispatch-index counter - called once at the start of every
    /// `WgpuDevice::replay` (and, defensively, from `abort`), so a step that failed before
    /// `drain_device_timing` ever ran cannot contaminate the next step's sum/span/kind-name
    /// buckets.
    pub fn discard_device_timing(&self) {
        self.pending_device_timing.borrow_mut().clear();
        self.drained_device_timing.take();
        self.next_dispatch_index.set(0);
    }

    /// Whether device-time recording is available (the adapter supports `TIMESTAMP_QUERY`); when it is
    /// not, a timing-enabled context still reports no device time.
    #[cfg(any(test, feature = "test-support"))]
    pub fn timestamps_available(&self) -> bool {
        self.timestamps
    }

    /// The device `max_compute_workgroups_per_dimension` used to fold oversized 1-D dispatch grids.
    pub fn max_workgroups(&self) -> u32 {
        self.max_workgroups
    }

    /// The raw device `max_buffer_size` from wgpu `Limits` (bytes): the largest single buffer
    /// `Device::create_buffer` accepts. Queried at init, never hardcoded (Card 453 D1).
    pub fn max_buffer_size(&self) -> u64 {
        self.max_buffer_size
    }

    /// The **effective** single-buffer limit for allocation planning: `min` of the raw device
    /// `max_buffer_size` and [`poot_target::AMD_RADV_SAFE_MAX_BUFFER_BYTES`] on AMD Vulkan (RADV) adapters,
    /// else the raw limit. This is the number exact-model traces must consume (Card 453 D1);
    /// see the constant's doc for the observed RADV gfx-ring wedge at the raw device max.
    pub fn effective_max_buffer_size(&self) -> u64 {
        self.effective_max_buffer_size
    }

    /// The memory topology of the adapter this context opened (POOT-1273, POOT-1690): its domain and PCI
    /// location, read once from the adapter as it opened, on a host of this machine's memory; an import of
    /// dma-bufs where the device can take one and hand it to and from the other drivers of the memory; and the
    /// costs timed as it opened. It exports nothing.
    pub fn memory_topology(&self) -> poot_target::MemoryTopology {
        let mut topology = poot_runtime_common::host_memory::memory_topology(self.memory_domain)
            .at_pci(self.pci_address);
        if self.imports_dma_buf {
            topology.share.import = &[poot_target::ShareMechanism::DmaBuf];
        }
        topology.calibrated(self.links)
    }

    /// The device-capability descriptor the planner reads (card 522): the buffer, LDS and grid limits, the
    /// shader features and the tensor-core family are this device's own query. The display-watchdog budget and
    /// the tiled-GEMM miscompile ceiling are not device-queryable at all (they are calibrated from observed
    /// hangs and wrong output, not reported by any driver API), so they come from the calibration table keyed
    /// by this device's identity ([`poot_target::calibration::Calibration::of_vulkan_device`]); a device nobody
    /// measured reports none.
    pub fn device_caps(&self) -> poot_target::DeviceCaps {
        let calibration = self
            .calibration
            .known()
            .unwrap_or(poot_target::calibration::Calibration::UNMEASURED);
        // Channel data is per part, read from the device's own identity (RADV names Strix Halo in its device
        // name), never given to every AMD device.
        let dram_channels = poot_target::dram_channels::DramChannels::of_device_name(
            &self._adapter.get_info().name,
        );
        let launch = LaunchCaps::from_wgpu(
            &self.device.limits(),
            self.device.features().contains(wgpu::Features::SUBGROUP),
            {
                let info = self._adapter.get_info();
                (info.subgroup_min_size, info.subgroup_max_size)
            },
        );
        poot_target::DeviceCaps {
            max_buffer_bytes: self.effective_max_buffer_size,
            lds_bytes: self.lds_bytes,
            max_workgroup_size: launch.max_workgroup_size,
            max_workgroup_invocations: launch.max_workgroup_invocations,
            subgroup: launch.subgroup,
            max_grid: [self.max_workgroups; 3],
            watchdog_budget: calibration.watchdog_budget,
            matrix_units: self.matrix_units,
            register_file: self.register_file,
            known_miscompiles: calibration.known_miscompiles,
            compute_units: self.compute_units,
            memory_budget_bytes: self.memory_budget_bytes,
            dram_channels,
            shader_features: self.shader_features,
            // SPIR-V holds E4M3FN in packed lanes; wgpu keeps WebGPU/naga storage rules with no native
            // two-byte float buffers.
            e4m3_storage: poot_target::E4m3Storage::PackedLanes,
            two_byte_floats: poot_target::TwoByteFloats::NONE,
            rounding_conversions: poot_target::RoundingConversions::NONE,
            // The limit of the device as opened: wgpu-core raises every adapter's value to the WebGPU floor and
            // refuses a binding offset that is not a multiple of it.
            storage_offset_align: NonZeroU64::new(u64::from(
                self.device.limits().min_storage_buffer_offset_alignment,
            ))
            .unwrap_or(NonZeroU64::MIN),
            perf_calibration: self.perf_calibration,
            async_global_to_lds: false,
            lds_bytes_per_compute_unit: poot_target::Queried::Unknown,
            // WebGPU/wgpu offers no cross-workgroup forward-progress guarantee (ADR-0034, POOT-1070).
            cooperative_launch: poot_target::CooperativeLaunch::Unsupported,
        }
    }

    pub(crate) async fn new_async(
        device_timing: bool,
        max_in_flight_queries: usize,
        options: WgpuContextOptions,
    ) -> Result<Self, WgpuError> {
        let instance =
            wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
                // wgpu 31 can snap an adapter's reported limits down to coarse buckets to make it harder
                // to fingerprint. That only ever lowers what is reported, so it would plan less than the
                // silicon offers; this runtime is not a browser and keeps the exact limits, as wgpu 29 gave.
                apply_limit_buckets: false,
            })
            .await
            .map_err(WgpuError::NoAdapter)?;

        // PASSTHROUGH_SHADERS is required for raw SPIR-V; the rest are enabled only if available.
        // SHADER_I16 and SHADER_INT64 are required too: the codegen's SPIR-V may declare the Int16 and
        // Int64 capabilities and `DeviceCaps` has no field to plan around their absence, so an adapter
        // without them is refused at open (`MissingFeatures`) instead of running modules that declare a
        // capability the device never enabled. `shaderInt16`/`shaderInt64` are reported by every
        // Vulkan driver this backend targets (RADV, NVIDIA, Intel, lavapipe), and `poot-vulkan-runtime`
        // enables both wherever they exist.
        let mut features = wgpu::Features::PASSTHROUGH_SHADERS
            | wgpu::Features::SHADER_I16
            | wgpu::Features::SHADER_INT64;
        for opt in [
            wgpu::Features::SHADER_F64,
            wgpu::Features::SHADER_FLOAT32_ATOMIC,
            wgpu::Features::SHADER_F16,
            wgpu::Features::SUBGROUP,
            // Cooperative matrices: wgpu-hal enables the Vulkan memory model and its device scope
            // together with this feature, which the matrix kernels' SPIR-V declares.
            wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX,
        ] {
            if adapter.features().contains(opt) {
                features |= opt;
            }
        }
        // Device-time timing needs TIMESTAMP_QUERY; request it only when the Card 552 typed
        // device-timing path is on, and degrade (host wall + bytes only, or `DeviceTime::Unknown`) if
        // the adapter lacks it (FR-005).
        let timestamps =
            device_timing && adapter.features().contains(wgpu::Features::TIMESTAMP_QUERY);
        if timestamps {
            features |= wgpu::Features::TIMESTAMP_QUERY;
        }
        // Open the device with the adapter's own limits, the way the raw Vulkan runtime does: the downlevel
        // defaults cap workgroup memory at 16 KiB and the y and z workgroup extents far below what the
        // silicon offers, so the same GPU planned different attention lanes here than under raw Vulkan.
        let limits = adapter.limits();

        // Experimental features need the opt-in token, and only the cooperative-matrix feature is
        // experimental here, so the token is given exactly when that feature is requested.
        let experimental_features =
            if features.contains(wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX) {
                // SAFETY: the only experimental feature requested is cooperative matrices; the kernels
                // using it are `spirv-val`-clean.
                unsafe { wgpu::ExperimentalFeatures::enabled() }
            } else {
                wgpu::ExperimentalFeatures::default()
            };
        let external::OpenedDevice {
            device,
            queue,
            integer_dot_product,
        } = external::open_device(
            &adapter,
            &wgpu::DeviceDescriptor {
                label: Some("poot-wgpu-runtime"),
                required_features: features,
                required_limits: limits,
                // wgpu 31 asks for the default queue in the device descriptor: same name as the device.
                default_queue: wgpu::QueueDescriptor {
                    label: Some("poot-wgpu-runtime"),
                },
                // Sub-allocate small buffers in 8..64 MiB device blocks (4..32 MiB host blocks) and give
                // larger persistent weight and arena buffers dedicated allocations of their exact size
                // instead of 256 MiB blocks that strand tens of megabytes per 64..256 MiB tensor.
                memory_hints: wgpu::MemoryHints::MemoryUsage,
                experimental_features,
                trace: wgpu::Trace::Off,
            },
        )
        .await?;
        // The granted device limit (source of truth for dispatch folding), not a hardcoded 65535.
        let max_workgroups = device.limits().max_compute_workgroups_per_dimension;
        // Card 453 D1: raw largest single buffer this device accepts (queried, not hardcoded).
        let max_buffer_size = device.limits().max_buffer_size;
        // Card 453 D1: effective limit for allocation planning. A device whose calibration measured a safe
        // single-buffer ceiling below its advertised maximum (RADV on Strix Halo: a chunk at the raw device max
        // wedged the gfx ring on first dispatch) is held to it; any other device uses the raw limit.
        let adapter_info = adapter.get_info();
        let calibration = if adapter_info.backend == wgpu::Backend::Vulkan {
            poot_target::calibration::Calibration::of_vulkan_device(
                adapter_info.vendor,
                &adapter_info.name,
            )
        } else {
            poot_target::Queried::Unknown
        };
        let perf_calibration = if adapter_info.backend == wgpu::Backend::Vulkan {
            poot_target::calibration::Calibrated::of_vulkan_device(
                adapter_info.vendor,
                &adapter_info.name,
            )
        } else {
            poot_target::calibration::Calibrated::Portable
        };
        let effective_max_buffer_size = calibration
            .known()
            .and_then(|c| c.safe_max_buffer_bytes)
            .map_or(max_buffer_size, |safe| max_buffer_size.min(safe));
        // The LDS/shared-memory budget one dispatch may use: the granted device limit, which is the adapter's
        // own.
        let lds_bytes = device.limits().max_compute_workgroup_storage_size;
        let shader_features = granted_shader_features(device.features(), integer_dot_product);
        // Card 522 review: measured from `VK_KHR_cooperative_matrix` (via wgpu's own
        // `Adapter::cooperative_matrix_properties`), never parsed from the adapter's device-name
        // string - Mesa RADV reports a marketing codename, not a gfx code. Reported only for what
        // the device was granted (`device.features()`), not what the adapter advertises.
        let matrix_units = granted_matrix_units(
            adapter_info.backend,
            device.features(),
            &adapter.cooperative_matrix_properties(),
            poot_target::calibration::vulkan_matrix_fma_rate(
                adapter_info.vendor,
                &adapter_info.name,
            ),
        );
        // Card 653: wgpu has no compute-unit query, so read AMD's own Vulkan
        // shader-core properties through the wgpu-hal adapter where the driver exposes them; any other
        // device reports its compute units unknown (POOT-1468), and the planner takes the schedule that
        // needs no count.
        // POOT-1447: the same properties give the register file; any other device reports it unknown.
        let shader_core = probe_amd_shader_core(&adapter);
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
        // Card 158 diagnostic (debug-only, off by default): a deferred wgpu validation error (e.g. one
        // surfacing only on `Device::poll`, like the real-35B batched-prefill panic) shows as a bare
        // "Validation Error" if the failing resource has no debug label. This handler covers the other
        // class (submission/creation-time errors routed through wgpu's error sink, which does consult this
        // callback, unlike the `Device::poll` fatal path that panics in `wgpu-core`'s formatter): it prints
        // the `Display` and `Debug` forms plus each link of the `source()` chain to stderr, then re-raises
        // (card 537, SC-003). Gated behind `WgpuContextOptions::uncaptured_error_diagnostics`: wgpu's own default uncaptured-error handler panics, so installing a custom one here
        // must never turn that into silent continuation - the option only adds detail to a fatal
        // error, it never decides whether one is fatal. Debugging-only: the extra diagnostics never change
        // whether or what panics, only what gets printed first.
        if options.uncaptured_error_diagnostics {
            device.on_uncaptured_error(std::sync::Arc::new(|err: wgpu::Error| {
                eprintln!("[poot-wgpu-debug] uncaptured wgpu error (Display):\n{err}");
                eprintln!("[poot-wgpu-debug] uncaptured wgpu error (Debug):\n{err:?}");
                let mut source = std::error::Error::source(&err);
                let mut depth = 0usize;
                while let Some(s) = source {
                    eprintln!("[poot-wgpu-debug]   caused by [{depth}]: {s}");
                    source = s.source();
                    depth += 1;
                }
                panic!("[poot-wgpu-debug] uncaptured wgpu error (see diagnostics above): {err}");
            }));
        }
        let health = std::sync::Arc::new(DeviceHealth::default());
        let lost = std::sync::Arc::clone(&health);
        device.set_device_lost_callback(move |kind, driver_message| {
            lost.lose(DeviceLoss {
                kind,
                driver_message,
            });
        });
        let memory_domain = adapter_memory_domain(&adapter);
        let pci_address = adapter_pci_address(&adapter);
        let imports_dma_buf = external::imports_dma_buf(&device);
        // Timed over the queue directly, so no counter of the context moves.
        let links = external::calibrate(&device, &queue, imports_dma_buf)?;
        let mut context = WgpuContext {
            health,
            wait_timeout: options.wait_timeout,
            _instance: instance,
            _adapter: adapter,
            device,
            queue,
            timestamps,
            device_timing: Cell::new(device_timing),
            max_in_flight_queries: Cell::new(max_in_flight_queries),
            drained_device_timing: RefCell::new(DeviceTimingAccumulator::default()),
            next_dispatch_index: Cell::new(0),
            pending_device_timing: RefCell::new(Vec::new()),
            max_workgroups,
            max_buffer_size,
            effective_max_buffer_size,
            lds_bytes,
            matrix_units,
            register_file,
            compute_units,
            memory_budget_bytes: None,
            calibration,
            perf_calibration,
            shader_features,
            pipelines: RefCell::new(HashMap::new()),
            pipeline_builds: Default::default(),
            submits: Default::default(),
            native_submits: Default::default(),
            waits: Default::default(),
            dispatches: Default::default(),
            compute_passes: Default::default(),
            ownership_acquires: Default::default(),
            ownership_releases: Default::default(),

            buffer_allocs: Default::default(),
            bind_group_creates: Default::default(),
            length_buffer_creates: Default::default(),
            readbacks: Default::default(),
            readback_staging_allocs: Cell::new(0),
            memory: poot_runtime_common::MemoryCounters::new(),
            blocked: Cell::new(std::time::Duration::ZERO),
            pending_faults: RefCell::new(Vec::new()),
            imports_dma_buf,
            memory_domain,
            pci_address,
            links,
            ahead: RefCell::new(Vec::new()),
            transferred: RefCell::new(Vec::new()),
            staging: RefCell::new(crate::context::transfer::StagingWindow::new()),
        };
        context.memory_budget_bytes = context.vram_budget_bytes();
        Ok(context)
    }

    /// G4: get (or build + cache) the compute pipeline + bind-group layout for `key`, from a
    /// compiler-produced `kernel` (card 608). The number of data buffers is `kernel.args().len()`
    /// (inputs + the one output); the length buffer is bound at slot `n`, and (card 531c) the reserved
    /// error-word buffer at slot `n + 1` when `kernel.has_trap()`. `key` buckets the cache and labels
    /// the wgpu objects; a hit must be built from `kernel`'s exact SPIR-V, binding count and error
    /// word (card 656), so a key naming several kernels holds one pipeline per kernel. Built at most
    /// once per kernel per key per context.
    pub(crate) fn cached_pipeline(
        &self,
        key: &str,
        kernel: &CompiledKernel,
    ) -> Result<(wgpu::ComputePipeline, wgpu::BindGroupLayout), WgpuError> {
        let poot_codegen::KernelCode::SpirvWords(words) = kernel.code() else {
            return Err(WgpuError::WrongKernelTarget {
                actual: kernel.target(),
            });
        };
        let n = kernel.args().len();
        let has_error_word = kernel.has_trap();
        // Card 656: `key` only buckets the cache; the hit is the pipeline built from this exact module
        // and layout. One plan key can name several kernels (the planner widens a shape-free key's
        // workgroup at a large extent), and a key-only hit dispatched the narrow module.
        if let Some(cp) = self.pipelines.borrow().get(key).and_then(|variants| {
            variants
                .iter()
                .find(|cp| cp.built_from(words, n, has_error_word))
        }) {
            return Ok((cp.pipeline.clone(), cp.bgl.clone()));
        }
        let device = &self.device;
        // Card 158 diagnostic: label the shader module/layout/pipeline with the plan `key` (op+dtype+shape,
        // e.g. "matmul_dq:q4k:[1,1536]:k4096") instead of the generic "kernel"/"bgl"/"pl". wgpu-core error
        // types name resources via `ResourceErrorIdent` ("{type} with '{label}' label"), which feeds the
        // panic text for a deferred `Device::poll` validation error; an unlabeled resource prints an empty
        // label, which is why the card-158 batched-prefill panic (`Validation Error`, wgpu_core.rs:1911)
        // named no op/buffer.
        // SAFETY: wgpu's passthrough contract needs the SPIR-V to be a valid module whose buffer accesses
        // stay in bounds; wgpu checks neither. `kernel` is a `CompiledKernel`, constructible only by
        // poot-codegen's `unsafe` constructor from its own `spirv-val`-clean output, which bounds-checks
        // every slice against the length buffer this crate builds (see the crate doc's "Kernel contract").
        let module = unsafe {
            device.create_shader_module_passthrough(wgpu::ShaderModuleDescriptorPassthrough {
                label: Some(key),
                spirv: Some(Cow::Borrowed(words.as_ref())),
                // wgpu 31's passthrough contract names the module's entry points here; wgpu never parses
                // the SPIR-V to fill this in, and a module that declares none fails pipeline creation with
                // "Unable to find entry point main". The emitter hardcodes "main"
                // (`poot_codegen`'s entry-point symbol), and `workgroup_size` is Metal-only metadata, which
                // this Vulkan runtime never reads.
                entry_points: Cow::Owned(vec![wgpu::PassthroughShaderEntryPoint {
                    name: Cow::Borrowed("main"),
                    workgroup_size: (0, 0, 0),
                }]),
                ..Default::default()
            })
        };
        // The layout matches the emitted SPIR-V's binding declarations: a `&[T]` data buffer is read-only (the
        // emitter declares it `NonWritable`, so WebGPU's rule on overlapping writable bindings never applies
        // to inputs, POOT-1575), a `&mut [T]` one is writable, and the length buffer at slot n is read-only.
        // The reserved error-word buffer at slot n+1, when the body has a Trap (card 531c), is writable.
        let mut bgl_entries: Vec<wgpu::BindGroupLayoutEntry> = kernel
            .args()
            .iter()
            .zip(0u32..)
            .map(|(arg, i)| storage_entry(i, arg.access() == ArgAccess::Read))
            .collect();
        bgl_entries.push(storage_entry(n as u32, true));
        if has_error_word {
            bgl_entries.push(storage_entry(n as u32 + 1, false));
        }
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(&format!("bgl:{key}")),
            entries: &bgl_entries,
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(&format!("pl:{key}")),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(key),
            layout: Some(&pl),
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        self.pipeline_builds.set(self.pipeline_builds.get() + 1);
        self.pipelines
            .borrow_mut()
            .entry(key.to_string())
            .or_default()
            .push(CachedPipeline {
                words: words.clone(),
                bindings: n,
                has_error_word,
                pipeline: pipeline.clone(),
                bgl: bgl.clone(),
            });
        Ok((pipeline, bgl))
    }
}

/// The matrix units a device reports: its cooperative-matrix configurations classified by
/// [`poot_target::MatrixUnits::cooperative_matrix`], but only when `granted` holds the cooperative-matrix
/// feature, since a kernel using it on a device created without it declares an unenabled capability.
/// `wgpu::Backend::Vulkan` is the only backend whose property list is meaningfully populated, so any
/// other backend is `Unknown`.
fn granted_matrix_units(
    backend: wgpu::Backend,
    granted: wgpu::Features,
    properties: &[wgpu::CooperativeMatrixProperties],
    fma_rate: poot_target::Queried<u8>,
) -> poot_target::Queried<poot_target::MatrixUnits> {
    if backend != wgpu::Backend::Vulkan {
        return poot_target::Queried::Unknown;
    }
    if !granted.contains(wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX) {
        return poot_target::Queried::Known(poot_target::MatrixUnits::NONE);
    }
    poot_target::Queried::Known(cooperative_matrix_units(properties, fma_rate))
}

/// Lanes per cooperative-matrix fragment: every fragment kernel the code generator emits fixes 32.
const COOPMAT_SUBGROUP_SIZE: u32 = 32;

/// Subgroups per workgroup of a fragment kernel on wgpu: one. wgpu creates the pipeline with the driver's own
/// subgroup size (it has no required-size control), which on RADV is 64 for a larger workgroup: that is one
/// 64-lane subgroup, not two fragment collectives.
const COOPMAT_WORKGROUP_SUBGROUPS: u32 = 1;

/// The units of a device's reported cooperative-matrix properties (the same data raw Vulkan reads).
fn cooperative_matrix_units(
    properties: &[wgpu::CooperativeMatrixProperties],
    fma_rate: poot_target::Queried<u8>,
) -> poot_target::MatrixUnits {
    poot_target::MatrixUnits::cooperative_matrix(
        properties
            .iter()
            .map(|c| poot_target::CooperativeMatrixConfig {
                shape: poot_target::FragmentShape {
                    m: c.m_size,
                    n: c.n_size,
                    k: c.k_size,
                },
                ab_f16: c.ab_type == wgpu::CooperativeScalarType::F16,
                result_f32: c.cr_type == wgpu::CooperativeScalarType::F32,
            }),
        COOPMAT_SUBGROUP_SIZE,
        COOPMAT_WORKGROUP_SUBGROUPS,
        fma_rate,
    )
}

/// The optional shader features the device was granted.
fn granted_shader_features(
    granted: wgpu::Features,
    integer_dot_product: bool,
) -> poot_target::ShaderFeatures {
    poot_target::ShaderFeatures {
        float64: granted.contains(wgpu::Features::SHADER_F64),
        integer_dot_product,
    }
}

/// The memory domain of `adapter`: on Vulkan read from the physical device's memory heaps and device type
/// through the wgpu-hal adapter ([`poot_runtime_common::vulkan_probe::memory_domain`], the query raw Vulkan makes
/// too); on another API, where wgpu exposes no heaps, from its device type ([`domain_of_device_type`]).
fn adapter_memory_domain(adapter: &wgpu::Adapter) -> poot_target::MemoryDomain {
    // SAFETY: `as_hal` yields the live wgpu-hal Vulkan adapter for the guard's lifetime, so its instance and
    // physical device are valid for the calls.
    let vulkan = unsafe {
        adapter.as_hal::<wgpu_hal::vulkan::Api>().map(|hal| {
            let instance = hal.shared_instance().raw_instance();
            let physical_device = hal.raw_physical_device();
            poot_runtime_common::vulkan_probe::memory_domain(
                instance
                    .get_physical_device_properties(physical_device)
                    .device_type,
                &instance.get_physical_device_memory_properties(physical_device),
            )
        })
    };
    vulkan.unwrap_or_else(|| domain_of_device_type(adapter.get_info().device_type))
}

/// The memory domain a wgpu device type implies where the adapter's heaps cannot be read: an integrated GPU
/// or a CPU adapter shares the host's RAM; a discrete, virtual or unclassified one is `Local`, the choice that
/// plans a staging copy rather than assume memory is shared.
fn domain_of_device_type(device_type: wgpu::DeviceType) -> poot_target::MemoryDomain {
    match device_type {
        wgpu::DeviceType::IntegratedGpu | wgpu::DeviceType::Cpu => poot_target::MemoryDomain::Host,
        wgpu::DeviceType::DiscreteGpu | wgpu::DeviceType::VirtualGpu | wgpu::DeviceType::Other => {
            poot_target::MemoryDomain::Local
        }
    }
}

/// The adapter's AMD shader-core properties through
/// [`poot_runtime_common::vulkan_probe::amd_vulkan_shader_core`]; `None` off Vulkan or off AMD.
fn probe_amd_shader_core(
    adapter: &wgpu::Adapter,
) -> Option<poot_runtime_common::vulkan_probe::AmdShaderCore> {
    // SAFETY: `as_hal` yields the live wgpu-hal Vulkan adapter for the guard's lifetime, so its
    // instance and physical device are valid for the call.
    unsafe {
        let hal = adapter.as_hal::<wgpu_hal::vulkan::Api>()?;
        poot_runtime_common::vulkan_probe::amd_vulkan_shader_core(
            hal.shared_instance().raw_instance(),
            hal.raw_physical_device(),
        )
    }
}

/// The adapter's PCI location through [`poot_runtime_common::vulkan_probe::pci_address`];
/// [`poot_target::Queried::Unknown`] off Vulkan or where the driver exposes no PCI bus info.
fn adapter_pci_address(adapter: &wgpu::Adapter) -> poot_target::Queried<poot_target::PciAddress> {
    // SAFETY: `as_hal` yields the live wgpu-hal Vulkan adapter for the guard's lifetime, so its
    // instance and physical device are valid for the call.
    unsafe {
        adapter
            .as_hal::<wgpu_hal::vulkan::Api>()
            .map_or(poot_target::Queried::Unknown, |hal| {
                poot_runtime_common::vulkan_probe::pci_address(
                    hal.shared_instance().raw_instance(),
                    hal.raw_physical_device(),
                )
            })
    }
}

/// The launch-shape limits of a wgpu device, converted from what the device was granted and what its
/// adapter reports (the seam [`WgpuContext::device_caps`] reads, so a test can feed sentinel values).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct LaunchCaps {
    pub(crate) max_workgroup_size: [u32; 3],
    pub(crate) max_workgroup_invocations: u32,
    pub(crate) subgroup: poot_target::Queried<poot_target::SubgroupSupport>,
}

impl LaunchCaps {
    /// `limits` is the device's granted limits; `subgroup_feature` is whether the adapter supports
    /// `Features::SUBGROUP`; `subgroup_sizes` is the adapter's `(min, max)` subgroup size, which wgpu
    /// fills whether or not the feature exists and so is read only when the feature does.
    pub(crate) fn from_wgpu(
        limits: &wgpu::Limits,
        subgroup_feature: bool,
        subgroup_sizes: (u32, u32),
    ) -> Self {
        Self {
            max_workgroup_size: [
                limits.max_compute_workgroup_size_x,
                limits.max_compute_workgroup_size_y,
                limits.max_compute_workgroup_size_z,
            ],
            max_workgroup_invocations: limits.max_compute_invocations_per_workgroup,
            subgroup: poot_target::Queried::Known(if subgroup_feature {
                poot_target::SubgroupSupport::Present {
                    min_size: subgroup_sizes.0,
                    max_size: subgroup_sizes.1,
                }
            } else {
                poot_target::SubgroupSupport::Absent
            }),
        }
    }
}

#[cfg(test)]
mod memory_domain_tests {
    use super::*;
    use poot_target::MemoryDomain;

    #[test]
    fn an_integrated_or_cpu_adapter_is_host_and_a_discrete_one_is_local() {
        assert_eq!(
            domain_of_device_type(wgpu::DeviceType::IntegratedGpu),
            MemoryDomain::Host
        );
        assert_eq!(
            domain_of_device_type(wgpu::DeviceType::Cpu),
            MemoryDomain::Host
        );
        assert_eq!(
            domain_of_device_type(wgpu::DeviceType::DiscreteGpu),
            MemoryDomain::Local
        );
        assert_eq!(
            domain_of_device_type(wgpu::DeviceType::VirtualGpu),
            MemoryDomain::Local
        );
    }
}

#[cfg(test)]
mod matrix_units_tests {
    use super::*;

    fn f16_16x16x16() -> wgpu::CooperativeMatrixProperties {
        wgpu::CooperativeMatrixProperties {
            m_size: 16,
            n_size: 16,
            k_size: 16,
            ab_type: wgpu::CooperativeScalarType::F16,
            cr_type: wgpu::CooperativeScalarType::F32,
            saturating_accumulation: false,
        }
    }

    /// SC-001: an adapter that advertises cooperative matrices but whose device was created without
    /// the feature reports no matrix unit; with the feature granted the same properties are reported.
    /// Mutation: read the properties without checking `granted` and the first assertion fails.
    #[test]
    fn matrix_units_are_reported_only_for_a_granted_feature() {
        let props = [f16_16x16x16()];
        let ungranted = granted_matrix_units(
            wgpu::Backend::Vulkan,
            wgpu::Features::PASSTHROUGH_SHADERS,
            &props,
            poot_target::Queried::Unknown,
        );
        assert_eq!(
            ungranted,
            poot_target::Queried::Known(poot_target::MatrixUnits::NONE)
        );
        let granted = granted_matrix_units(
            wgpu::Backend::Vulkan,
            wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX,
            &props,
            poot_target::Queried::Unknown,
        );
        assert_ne!(ungranted, granted);
    }

    #[test]
    fn a_non_vulkan_backend_is_unknown_whatever_was_granted() {
        assert_eq!(
            granted_matrix_units(
                wgpu::Backend::Metal,
                wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX,
                &[f16_16x16x16()],
                poot_target::Queried::Unknown,
            ),
            poot_target::Queried::Unknown
        );
    }
}

#[cfg(test)]
mod launch_caps_tests {
    use super::*;

    /// SC-003: sentinel limits and a subgroup range no real device reports come out exactly, in the
    /// right fields. Mutation: report `downlevel_defaults()` values or swap y and z, and the first
    /// assertion fails with the wrong extents.
    #[test]
    fn launch_caps_carry_the_granted_limits_and_the_adapter_subgroup_range() {
        let limits = wgpu::Limits {
            max_compute_workgroup_size_x: 777,
            max_compute_workgroup_size_y: 333,
            max_compute_workgroup_size_z: 11,
            max_compute_invocations_per_workgroup: 555,
            ..wgpu::Limits::downlevel_defaults()
        };
        let caps = LaunchCaps::from_wgpu(&limits, true, (8, 128));
        assert_eq!(caps.max_workgroup_size, [777, 333, 11]);
        assert_eq!(caps.max_workgroup_invocations, 555);
        assert_eq!(
            caps.subgroup,
            poot_target::Queried::Known(poot_target::SubgroupSupport::Present {
                min_size: 8,
                max_size: 128
            })
        );
    }

    /// A device without the subgroup feature is a confirmed absence, and its adapter size range (which
    /// wgpu fills regardless) is ignored.
    #[test]
    fn an_adapter_without_the_subgroup_feature_reports_absent() {
        let caps = LaunchCaps::from_wgpu(&wgpu::Limits::downlevel_defaults(), false, (8, 128));
        assert_eq!(
            caps.subgroup,
            poot_target::Queried::Known(poot_target::SubgroupSupport::Absent)
        );
    }
}

#[cfg(test)]
mod launch_caps_device_receipt {
    use super::*;

    /// Receipt (SC-003): on a live AMD Vulkan device the launch limits and subgroup range the context
    /// reports equal the ones [`poot_test_util::device_caps::wgpu_rdna3_igpu`] documents as measured on this
    /// device family. A skip (no GPU, or a non-AMD adapter) is reported as one, not as a pass.
    #[test]
    fn a_live_amd_device_reports_the_launch_limits_the_fixture_documents() {
        let Some(ctx) = poot_runtime_common::device_skip::open_or_skip(
            poot_runtime_common::DeviceBackend::Wgpu,
            WgpuContext::new(),
        ) else {
            return;
        };
        if ctx.calibration.known().is_none() {
            eprintln!(
                "POOT-SKIP a_live_amd_device_reports_the_launch_limits_the_fixture_documents: not the calibrated device"
            );
            return;
        }
        let live = ctx.device_caps();
        eprintln!("live wgpu caps: {live:?}");
        let fixture = poot_test_util::device_caps::wgpu_rdna3_igpu();
        assert_eq!(live.max_workgroup_size, fixture.max_workgroup_size);
        assert_eq!(
            live.max_workgroup_invocations,
            fixture.max_workgroup_invocations
        );
        assert_eq!(live.subgroup, fixture.subgroup);
        // Granted, not merely advertised: the device holds the cooperative-matrix feature that the
        // reported matrix hardware depends on.
        assert_eq!(live.matrix_units, fixture.matrix_units);
        assert!(
            ctx.device
                .features()
                .contains(wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX)
        );
    }
}

#[cfg(test)]
mod card537_wgpu_debug_tests {
    use super::*;

    /// SC-003: with `WgpuContextOptions::uncaptured_error_diagnostics` set, an injected wgpu validation error is
    /// still fatal - the custom `on_uncaptured_error` handler decorates it with diagnostics and re-panics, it
    /// never swallows it into silent continuation. Skips cleanly without a wgpu device.
    ///
    /// Mutation (recorded here, never left in the tree): removing the trailing `panic!` from the
    /// `on_uncaptured_error` closure above (the R482-013 bug: log the error, then continue) made this
    /// test observe no panic across the injected out-of-range write - red (`caught.is_err()` was
    /// `false`, the write silently continued); restoring the `panic!` made it green.
    #[test]
    fn wgpu_debug_never_downgrades_a_fatal_uncaptured_error() {
        let Some(ctx) = poot_runtime_common::device_skip::open_or_skip(
            poot_runtime_common::DeviceBackend::Wgpu,
            WgpuContext::new_with_options(WgpuContextOptions {
                uncaptured_error_diagnostics: true,
                ..WgpuContextOptions::default()
            }),
        ) else {
            return;
        };
        // A 4-byte buffer with a 16-byte write is out of range: wgpu validates `write_buffer`'s size
        // against the destination buffer and routes the violation through `on_uncaptured_error`, not a
        // `Result` (unlike this crate's own `write_f32`/`write_with`, which range-check first).
        let buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("card537-sc003-undersized"),
            size: 4,
            usage: wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            ctx.queue.write_buffer(&buf, 0, &[0u8; 16]);
            let _ = ctx.poll_wait();
        }));
        assert!(
            caught.is_err(),
            "an out-of-range write_buffer must still panic with the diagnostics on"
        );
    }
}
