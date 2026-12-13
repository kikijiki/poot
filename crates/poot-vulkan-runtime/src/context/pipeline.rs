use crate::context::init::COOPMAT_SUBGROUP_SIZE;
use crate::kernel::spirv_words;
use crate::owner::PipelineShape;
use crate::{Pipeline, VulkanContext, VulkanError, VulkanKernelArg};
use ash::vk;
use poot_codegen::CompiledKernel;
use poot_target::ElementKind;
use std::sync::Arc;

impl VulkanContext {
    /// Validate one dispatch's bindings against the kernel's argument `schema` (card 608, SC-002) and
    /// this context, and validate its grid. Every dispatch path goes through here, so a kernel is only ever
    /// bound to exactly the number and native kind of buffers its schema names, all of them children of
    /// this context's device, and none is told more elements than it holds
    /// ([`VulkanError::ArgExceedsBuffer`], counted from the binding's byte offset) and no binding
    /// starts off the device's storage binding alignment ([`VulkanError::MisalignedBinding`]): the kernel trusts the length it is published, and this safe
    /// API is the last place that can refuse it. The executor bounds the same count first on the device
    /// path (`poot_executor::DispatchError::ArgExceedsBuffer`).
    pub(crate) fn check_bindings(
        &self,
        schema: &[poot_codegen::ArgSchema],
        wg: [u32; 3],
        threads: [u32; 3],
        args: &[VulkanKernelArg<'_>],
    ) -> Result<[u32; 3], VulkanError> {
        self.owner.check_live("dispatch")?;
        let elements: Vec<ElementKind> = args.iter().map(|a| a.buffer.element()).collect();
        poot_codegen::check_element_schema(schema, &elements)?;
        if args.iter().any(|a| !a.buffer.belongs_to(&self.owner)) {
            return Err(VulkanError::ForeignObject { object: "buffer" });
        }
        let alignment = self.device_caps.storage_offset_align.get();
        for (arg, bound) in args.iter().enumerate() {
            if !bound.offset.is_multiple_of(alignment) {
                return Err(VulkanError::MisalignedBinding {
                    arg,
                    offset: bound.offset,
                    alignment,
                });
            }
            // VUID-VkDescriptorBufferInfo-offset-00340 requires `offset < buffer.size`, even when
            // `elems == 0` (which binds `vk::WHOLE_SIZE`).
            let byte_len = bound.buffer.byte_len() as u64;
            if bound.offset >= byte_len {
                return Err(VulkanError::BindingOffsetOutOfBounds {
                    arg,
                    offset: bound.offset,
                    byte_len: bound.buffer.byte_len(),
                });
            }
            // The window is the buffer from its offset on: the kernel is told no more than it holds.
            let width = bound.buffer.element().byte_width() as u64;
            let capacity = ((byte_len - bound.offset) / width) as usize;
            if bound.elems > capacity {
                return Err(VulkanError::ArgExceedsBuffer {
                    arg,
                    elems: bound.elems,
                    capacity,
                });
            }
        }
        // Fold first so the length block carries the X-thread extent for `thread_index` reconstruction.
        crate::util::resolve_groups(threads, wg, self.max_workgroup_count)
    }

    /// Build the (module, descriptor-set-layout, pipeline-layout, pipeline) quartet for `kernel`: its
    /// data buffers at bindings `0..n`, the length buffer at binding `n`, and for a trapping kernel the
    /// error word at `n + 1`. Used uncached by [`VulkanContext::dispatch`] and through the cache by
    /// [`VulkanContext::pipeline`]. On failure, everything built so far is torn down before returning the
    /// error.
    pub(crate) fn build_pipeline(&self, kernel: &CompiledKernel) -> Result<Pipeline, VulkanError> {
        let shape = PipelineShape::of(kernel)?;
        let facts = crate::spirv::scan(&shape.words);
        // A module with cooperative matrices needs full subgroups of the size its fragments are held across
        // (`REQUIRE_FULL_SUBGROUPS` and a required size of `COOPMAT_SUBGROUP_SIZE`): pre-1.6 modules cannot
        // use the extension otherwise. A workgroup of several fragment collectives (a multiple of that size in
        // `LocalSize` X) is that many subgroups, not one wider one, so a schedule can give each wave its own
        // output fragments.
        let required_subgroup_size = if facts.cooperative_matrix {
            match (self.coopmat_subgroup_sizes, facts.local_size_x) {
                (Some((min, max)), Some(x))
                    if x.is_multiple_of(COOPMAT_SUBGROUP_SIZE)
                        && (min..=max).contains(&COOPMAT_SUBGROUP_SIZE) =>
                {
                    Some(COOPMAT_SUBGROUP_SIZE)
                }
                (supported, local_size_x) => {
                    return Err(VulkanError::CooperativeMatrixUnsupported {
                        local_size_x,
                        supported,
                    });
                }
            }
        } else {
            None
        };
        // A module that shuffles needs its workgroup to be whole subgroups of consecutive lanes (no required
        // size: the device default divides the largest subgroup, which the workgroup X is a multiple of).
        let full_subgroups = facts.subgroup_shuffle || required_subgroup_size.is_some();
        if facts.subgroup_shuffle && required_subgroup_size.is_none() {
            check_shuffle_workgroup(self.shuffle_subgroup_size, facts.local_size_x)?;
        }
        let n = shape.args.len();
        let bound = n + 1 + usize::from(shape.has_trap);
        let words = &*shape.words;
        let module_info = vk::ShaderModuleCreateInfo::default().code(words);
        // SAFETY: `module_info` borrows the kernel's words, which outlive the call; `self.device` is
        // valid. `kernel` is a `CompiledKernel`, constructible only by poot-codegen's `unsafe`
        // constructor, whose contract makes the words a valid SPIR-V module.
        let module = unsafe { self.device.create_shader_module(&module_info, None)? };

        let bindings: Vec<vk::DescriptorSetLayoutBinding> = (0..bound as u32)
            .map(|i| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(i)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE)
            })
            .collect();
        let dsl_info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
        // SAFETY: `self.device` is valid; `bindings` outlives the call.
        let dsl = match unsafe { self.device.create_descriptor_set_layout(&dsl_info, None) } {
            Ok(d) => d,
            Err(e) => {
                // SAFETY: `module` has no other owner yet.
                unsafe { self.device.destroy_shader_module(module, None) };
                return Err(e.into());
            }
        };

        let set_layouts = [dsl];
        let pl_info = vk::PipelineLayoutCreateInfo::default().set_layouts(&set_layouts);
        // SAFETY: `self.device`/`dsl` are valid; `pl_info` outlives the call.
        let pipeline_layout = match unsafe { self.device.create_pipeline_layout(&pl_info, None) } {
            Ok(p) => p,
            Err(e) => {
                // SAFETY: neither has any other owner yet.
                unsafe {
                    self.device.destroy_descriptor_set_layout(dsl, None);
                    self.device.destroy_shader_module(module, None);
                }
                return Err(e.into());
            }
        };

        let entry_point = c"main";
        let mut required_size = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default()
            .required_subgroup_size(required_subgroup_size.unwrap_or(0));
        let mut stage_info = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(module)
            .name(entry_point);
        if full_subgroups {
            stage_info =
                stage_info.flags(vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS);
        }
        if required_subgroup_size.is_some() {
            stage_info = stage_info.push_next(&mut required_size);
        }
        let pipeline_info = vk::ComputePipelineCreateInfo::default()
            .stage(stage_info)
            .layout(pipeline_layout);
        // SAFETY: `self.device` is valid; `pipeline_info` (and the stage/module/layout it references)
        // outlive the call; a null pipeline cache is a valid "no cache" argument.
        let pipeline = match unsafe {
            self.device
                .create_compute_pipelines(vk::PipelineCache::null(), &[pipeline_info], None)
        } {
            Ok(p) => p[0],
            Err((_, e)) => {
                // SAFETY: none of these have any other owner yet.
                unsafe {
                    self.device.destroy_pipeline_layout(pipeline_layout, None);
                    self.device.destroy_descriptor_set_layout(dsl, None);
                    self.device.destroy_shader_module(module, None);
                }
                return Err(e.into());
            }
        };

        Ok(Pipeline {
            module,
            dsl,
            pipeline_layout,
            pipeline,
            shape,
            owner: Arc::clone(&self.owner),
        })
    }
}

impl PipelineShape {
    /// Whether `kernel` is the kernel this shape was built from (the cache's identity check, with no
    /// copy of the module), or a typed error if `kernel` was compiled for another backend.
    pub(crate) fn matches(&self, kernel: &CompiledKernel) -> Result<bool, VulkanError> {
        Ok(*self.args == *kernel.args()
            && self.has_trap == kernel.has_trap()
            && *self.words == *spirv_words(kernel)?)
    }

    /// The identity of `kernel`'s pipeline: its SPIR-V module and binding shape, or a typed error if it
    /// was compiled for another backend.
    pub(crate) fn of(kernel: &CompiledKernel) -> Result<Self, VulkanError> {
        Ok(PipelineShape {
            args: kernel.args().into(),
            has_trap: kernel.has_trap(),
            words: spirv_words(kernel)?.into(),
        })
    }
}

/// A shuffling module is created with full subgroups, which needs a device that can (`subgroup_size` is its
/// largest subgroup) and a workgroup X that is a whole number of them.
fn check_shuffle_workgroup(
    subgroup_size: Option<u32>,
    local_size_x: Option<u32>,
) -> Result<(), VulkanError> {
    match (subgroup_size, local_size_x) {
        (Some(size), Some(x)) if x.is_multiple_of(size) => Ok(()),
        _ => Err(VulkanError::SubgroupShuffleUnsupported {
            local_size_x,
            subgroup_size,
        }),
    }
}

#[cfg(test)]
mod shuffle_workgroup_tests {
    use super::*;

    /// A device that runs full subgroups admits a workgroup of whole subgroups and refuses a partial one, one
    /// with no declared X, and a device that cannot create full-subgroup pipelines. Mutation: admit every X
    /// (drop the `is_multiple_of`); the 96-lane row is admitted and goes red.
    #[test]
    fn a_shuffling_workgroup_must_be_whole_subgroups_of_a_device_that_runs_them() {
        assert!(check_shuffle_workgroup(Some(64), Some(128)).is_ok());
        for (size, x) in [(Some(64), Some(96)), (Some(64), None), (None, Some(128))] {
            assert!(
                matches!(
                    check_shuffle_workgroup(size, x),
                    Err(VulkanError::SubgroupShuffleUnsupported { .. })
                ),
                "{size:?} {x:?}"
            );
        }
    }
}
