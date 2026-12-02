//! One dispatch run by the reference interpreter over the little-endian bytes of its buffers: what a
//! test device that keeps real bytes executes a kernel with.

use crate::interp::{Buffer, run};
use crate::{Body, Ty};

/// One buffer argument of a dispatch: its first bytes, of which the kernel binds `elems` elements.
pub struct BoundBytes {
    /// The buffer's bytes, at least the `elems` elements the kernel binds.
    pub bytes: Vec<u8>,
    /// The elements the kernel binds, in the parameter's element type.
    pub elems: usize,
}

/// The element type of kernel parameter `index` (zero-based).
fn element_of(body: &Body, index: usize) -> Result<Ty, String> {
    let param = body
        .params()
        .nth(index)
        .ok_or_else(|| format!("kernel {} has no parameter {index}", body.name))?;
    match body.local_ty(param) {
        Ty::Ref { pointee, .. } => match &**pointee {
            Ty::Slice(elem) => Ok((**elem).clone()),
            other => Err(format!("parameter {index} points at {other:?}")),
        },
        other => Err(format!("parameter {index} is {other:?}")),
    }
}

/// The bytes one element of a kernel buffer of `elem` occupies: two for an f16 or bf16 buffer, four for
/// every other element this runs.
fn element_bytes(elem: &Ty) -> usize {
    match elem {
        Ty::F16 | Ty::BF16 => 2,
        _ => 4,
    }
}

/// Run `workgroups` of `body` over `args`, in parameter order with the output last, and return each
/// argument's bound bytes as the kernel left them. Every argument is read before any is written, so a
/// buffer bound twice is written back in parameter order.
///
/// # Errors
///
/// A description of the parameter whose element type this does not run, or the interpreter's refusal.
pub fn run_over_bytes(
    body: &Body,
    workgroups: [u32; 3],
    args: &[BoundBytes],
) -> Result<Vec<Vec<u8>>, String> {
    let kernel = |error: String| format!("kernel {}: {error}", body.name);
    let mut buffers = Vec::with_capacity(args.len());
    for (index, arg) in args.iter().enumerate() {
        let elem = element_of(body, index)?;
        let bytes = &arg.bytes[..arg.elems * element_bytes(&elem)];
        let (words, _) = bytes.as_chunks::<4>();
        let (halves, _) = bytes.as_chunks::<2>();
        let half = |decode: fn(u16) -> f32| -> Vec<f32> {
            halves
                .iter()
                .map(|half| decode(u16::from_le_bytes(*half)))
                .collect()
        };
        buffers.push(match elem {
            Ty::F16 => Buffer::from_halves(Ty::F16, &half(poot_tensor::float::f16_to_f32)),
            Ty::BF16 => Buffer::from_halves(Ty::BF16, &half(poot_tensor::float::bf16_to_f32)),
            Ty::F32 => Buffer::from_f32s(
                &words
                    .iter()
                    .map(|word| f32::from_le_bytes(*word))
                    .collect::<Vec<_>>(),
            ),
            Ty::I32 => Buffer::from_i32s(
                &words
                    .iter()
                    .map(|word| i32::from_le_bytes(*word))
                    .collect::<Vec<_>>(),
            ),
            Ty::U32 => Buffer::from_u32s(
                &words
                    .iter()
                    .map(|word| u32::from_le_bytes(*word))
                    .collect::<Vec<_>>(),
            ),
            other => return Err(kernel(format!("it binds {other:?}"))),
        });
    }
    run(body, workgroups, &mut buffers).map_err(|error| kernel(error.to_string()))?;
    buffers
        .iter()
        .enumerate()
        .map(|(index, buffer)| bytes_of(&element_of(body, index)?, buffer).map_err(kernel))
        .collect()
}

/// The little-endian bytes of `buffer`, whose elements are `elem`.
fn bytes_of(elem: &Ty, buffer: &Buffer) -> Result<Vec<u8>, String> {
    let bytes = match elem {
        Ty::F16 => buffer
            .to_halves()
            .map_err(|error| error.to_string())?
            .iter()
            .flat_map(|&value| poot_tensor::float::f32_to_f16(value).to_le_bytes())
            .collect(),
        Ty::BF16 => buffer
            .to_halves()
            .map_err(|error| error.to_string())?
            .iter()
            .flat_map(|&value| poot_tensor::float::f32_to_bf16(value).to_le_bytes())
            .collect(),
        Ty::F32 => buffer
            .to_f32s()
            .map_err(|error| error.to_string())?
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect(),
        Ty::I32 => buffer
            .to_i32s()
            .map_err(|error| error.to_string())?
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect(),
        _ => buffer
            .to_u32s()
            .map_err(|error| error.to_string())?
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect(),
    };
    Ok(bytes)
}
