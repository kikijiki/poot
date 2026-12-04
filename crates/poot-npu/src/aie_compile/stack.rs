//! The stack a core object needs, read off the object Peano wrote (POOT-1665).
//!
//! An AIE core's stack sits in its tile's data memory below the FIFO buffers and grows toward them, and nothing
//! checks it: a kernel past it overwrites a buffer without a fault. So every core object is held to what the
//! core leaves its kernel before anything is linked. The object's `.stack_sizes` section (Peano's
//! `--stack-size-section`) gives the frames of its own functions; the routines it calls come from Peano's
//! runtime library, which is linked later, so each one's stack is the measured figure of
//! [`RUNTIME_STACK_BYTES`], and a call to any other routine is refused.

use object::{Object, ObjectSection, ObjectSymbol};

use super::AieCompileError;

/// The bytes of stack each core is given, which the link driver passes IRON for every worker (IRON's own
/// default, stated so that the two cannot drift; `aie-link/poot-aie-link.py` `CORE_STACK_BYTES`).
pub(crate) const CORE_STACK_BYTES: u32 = 1024;

/// What the core's generated `main` keeps of the stack below the kernels it calls. Measured on the mlir-aie 1.4.2
/// and Peano of `aie-toolchain.pin` (2026-12-01): 64 bytes for a tile of three ports with a first and a carried
/// kernel, and for one of four ports, the most a tile's two input and two output channels allow; this keeps twice
/// that.
const CORE_MAIN_STACK_BYTES: u64 = 128;

/// The stack each runtime routine a core kernel calls uses, with what it calls in turn: read off the pinned
/// Peano's `libclang_rt.builtins.a` (2026-12-01, `llvm-objdump -d` of each routine's stack adjustments and
/// `llvm-nm -u` of its calls). `__subsf3` calls `__addsf3`; `__addsf3`, `__mulsf3` and `__divsf3` each adjust
/// the stack by 64 bytes and call routines that adjust it by nothing. The integer routines (an index's
/// multiply or remainder) and the conversions and comparisons adjust it by nothing and call nothing.
const RUNTIME_STACK_BYTES: &[(&str, u64)] = &[
    ("__addsf3", 64),
    ("__subsf3", 64),
    ("__mulsf3", 64),
    ("__divsf3", 64),
    ("__muldi3", 0),
    ("__udivsi3", 0),
    ("__umodsi3", 0),
    ("__divsi3", 0),
    ("__modsi3", 0),
    ("__udivdi3", 0),
    ("__umoddi3", 0),
    ("__ashldi3", 0),
    ("__lshrdi3", 0),
    ("__ashrdi3", 0),
    ("__floatsisf", 0),
    ("__floatunsisf", 0),
    ("__fixsfsi", 0),
    ("__fixunssfsi", 0),
    ("__eqsf2", 0),
    ("__nesf2", 0),
    ("__gesf2", 0),
    ("__gtsf2", 0),
    ("__lesf2", 0),
    ("__ltsf2", 0),
    ("__unordsf2", 0),
];

/// Refuse the core object `bytes` (its entry `symbol`) unless its kernel's frames and the deepest runtime
/// routine it calls fit the stack the core leaves its kernel.
pub(super) fn check_core_stack(symbol: &str, bytes: &[u8]) -> Result<(), AieCompileError> {
    let unreadable = || AieCompileError::CoreObject {
        symbol: symbol.to_string(),
    };
    let object = object::File::parse(bytes).map_err(|_| unreadable())?;
    let address = if object.is_64() { 8 } else { 4 };
    // Every function's frame, summed: a kernel object that kept a helper of its own would call it from the
    // kernel's frame.
    let mut frames = 0u64;
    let mut sections = 0usize;
    for section in object.sections() {
        if section.name() != Ok(".stack_sizes") {
            continue;
        }
        sections += 1;
        let data = section.data().map_err(|_| unreadable())?;
        frames = frames.saturating_add(sum_of_frames(data, address).ok_or_else(unreadable)?);
    }
    if sections == 0 {
        return Err(unreadable());
    }
    let mut runtime = 0u64;
    for called in object.symbols().filter(ObjectSymbol::is_undefined) {
        let name = called.name().map_err(|_| unreadable())?;
        if name.is_empty() {
            continue;
        }
        let &(_, bytes) = RUNTIME_STACK_BYTES
            .iter()
            .find(|&&(routine, _)| routine == name)
            .ok_or_else(|| AieCompileError::CoreRoutine {
                symbol: symbol.to_string(),
                routine: name.to_string(),
            })?;
        runtime = runtime.max(bytes);
    }
    let budget = u64::from(CORE_STACK_BYTES) - CORE_MAIN_STACK_BYTES;
    if frames.saturating_add(runtime) > budget {
        return Err(AieCompileError::CoreStack {
            symbol: symbol.to_string(),
            frames,
            runtime,
            budget,
        });
    }
    Ok(())
}

/// The sum of a `.stack_sizes` section's frames: entries of a function address of `address` bytes and its
/// frame size in ULEB128. `None` for a truncated entry or a sum past `u64`.
fn sum_of_frames(mut data: &[u8], address: usize) -> Option<u64> {
    let mut total = 0u64;
    while !data.is_empty() {
        data = data.get(address..)?;
        let mut size = 0u64;
        let mut shift = 0u32;
        loop {
            let (&byte, rest) = data.split_first()?;
            data = rest;
            size |= u64::from(byte & 0x7f).checked_shl(shift)?;
            if byte & 0x80 == 0 {
                break;
            }
            shift += 7;
        }
        total = total.checked_add(size)?;
    }
    Some(total)
}
