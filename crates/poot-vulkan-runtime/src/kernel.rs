use crate::VulkanError;
use poot_codegen::CompiledKernel;

/// The SPIR-V words of a compiler-produced `kernel`, or a typed error if it was compiled for another
/// backend (card 608): the one check every entry point that reads a `CompiledKernel`'s code runs before
/// touching it.
pub(crate) fn spirv_words(kernel: &CompiledKernel) -> Result<&[u32], VulkanError> {
    match kernel.code() {
        poot_codegen::KernelCode::SpirvWords(words) => Ok(words.as_ref()),
        _ => Err(VulkanError::WrongKernelTarget {
            actual: kernel.target(),
        }),
    }
}
