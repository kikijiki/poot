//! Backend-neutral helpers shared by poot GPU runtimes.

#![expect(
    unsafe_code,
    reason = "dlopen of device libraries, the raw Vulkan probe and the libc calls of a private directory"
)]

#[cfg(any(test, feature = "test-support"))]
pub mod device_skip;
mod dl;
pub mod host_memory;
mod identity;
pub mod link_calibration;
mod memory;
mod private_dir;
mod ring;
pub mod vulkan_probe;
pub use dl::{DlError, Library, LoadScope};
pub use identity::DeviceIdentity;
pub use memory::{AllocGuard, BufferRole, MemoryCounterSnapshot, MemoryCounters};
use poot_target::BufferStorage;
pub use private_dir::{FileRefusal, PrivateDir, PrivateDirError, PrivateFile};
pub use ring::{RING_SLOTS, RingCursor, UPLOAD_CHUNK_BYTES, chunks, overlaps, slot_bytes};

/// Failure while converting a logical element count into a native buffer layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayoutError {
    /// The logical element count does not fit a backend's 32-bit kernel-length ABI
    /// ([`kernel_len_u32`]); only a backend whose kernels take `u32` lengths raises it.
    ElementCountTooLarge,
    /// Multiplying the element count by its storage width overflowed `usize`.
    ByteSizeOverflow,
}

/// The allocation size in bytes of `elements` elements of `element_bytes` each. The element count
/// itself is 64-bit everywhere: the only bound a count has here is the byte size it implies.
pub fn checked_byte_capacity(elements: usize, element_bytes: usize) -> Result<usize, LayoutError> {
    elements
        .checked_mul(element_bytes)
        .ok_or(LayoutError::ByteSizeOverflow)
}

/// `elements` as the `u32` length a 32-bit kernel ABI (WGSL/SPIR-V storage arrays) passes. A backend
/// with 64-bit kernel lengths (PTX, ROCm) never calls this; one without it refuses a larger buffer
/// with a typed error instead of truncating the length.
pub fn kernel_len_u32(elements: usize) -> Result<u32, LayoutError> {
    u32::try_from(elements).map_err(|_| LayoutError::ElementCountTooLarge)
}

/// A validated byte range inside a native buffer: the span a backend copy may touch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CopyRange {
    /// Byte offset from the start of the allocation.
    pub byte_offset: usize,
    /// Number of bytes in the range.
    pub byte_len: usize,
}

/// Failure while validating a copy range against a native buffer's logical length and capacity.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CopyRangeError {
    /// `whole_buffer` was requested but the elements do not span exactly the whole buffer.
    SizeMismatch {
        /// Logical element count of the buffer.
        have: usize,
        /// Element count the caller asked to copy.
        got: usize,
    },
    /// Converting the element range to bytes overflowed `usize`.
    RangeOverflow,
    /// The computed byte end exceeds the buffer's byte capacity.
    RangeOutOfBounds {
        /// Byte offset where the range starts.
        byte_offset: usize,
        /// Byte offset one past the range's last byte.
        byte_end: usize,
        /// Buffer byte capacity the range was checked against.
        byte_capacity: usize,
    },
}

/// Validate an element range against a buffer and compute the byte range a copy may touch.
///
/// When `whole_buffer` is set, the request must start at element offset 0 and cover exactly
/// `elem_count` elements. The resulting span `[byte_offset, byte_offset + byte_len)` must end at
/// or before `byte_capacity` (a zero-length range at the capacity boundary is valid).
pub fn checked_copy_range(
    element_offset: usize,
    elements: usize,
    element_bytes: usize,
    whole_buffer: bool,
    elem_count: usize,
    byte_capacity: usize,
) -> Result<CopyRange, CopyRangeError> {
    if whole_buffer && (element_offset != 0 || elements != elem_count) {
        return Err(CopyRangeError::SizeMismatch {
            have: elem_count,
            got: elements,
        });
    }
    let byte_offset = element_offset
        .checked_mul(element_bytes)
        .ok_or(CopyRangeError::RangeOverflow)?;
    let byte_len = elements
        .checked_mul(element_bytes)
        .ok_or(CopyRangeError::RangeOverflow)?;
    let byte_end = byte_offset
        .checked_add(byte_len)
        .ok_or(CopyRangeError::RangeOverflow)?;
    if byte_end > byte_capacity {
        return Err(CopyRangeError::RangeOutOfBounds {
            byte_offset,
            byte_end,
            byte_capacity,
        });
    }
    Ok(CopyRange {
        byte_offset,
        byte_len,
    })
}

/// One error and its causes in one line, for a presenter that prints a diagnostic: a message names what
/// failed and `source()` carries the cause, so the chain is rendered exactly once.
pub fn error_chain(error: &(dyn std::error::Error + 'static)) -> String {
    let mut text = error.to_string();
    let mut source = error.source();
    while let Some(cause) = source {
        text.push_str(": ");
        text.push_str(&cause.to_string());
        source = cause.source();
    }
    text
}

/// The refusals a typed copy or allocation can raise, as constructors a runtime's own error enum
/// implements. The checks live here once ([`checked_layout`], [`checked_copy`], [`checked_byte_range`]);
/// a runtime keeps only its error type and the mapping onto it.
pub trait CopyErrors: Sized {
    /// Element count times element width overflowed `usize` before an allocation.
    fn byte_size_overflow(op: &'static str, elements: usize, element_bytes: usize) -> Self;
    /// A typed transfer met a differently represented allocation.
    fn representation_mismatch(
        op: &'static str,
        expected: BufferStorage,
        actual: BufferStorage,
    ) -> Self;
    /// A whole-buffer transfer had the wrong logical element count.
    fn size_mismatch(op: &'static str, have: usize, got: usize) -> Self;
    /// Offset or length arithmetic overflowed.
    fn range_overflow(op: &'static str, element_offset: usize, elements: usize) -> Self;
    /// The byte range ends past the allocation's capacity.
    fn range_out_of_bounds(
        op: &'static str,
        byte_offset: usize,
        byte_end: usize,
        byte_capacity: usize,
    ) -> Self;
}

/// A native buffer handle a copy is validated against: the three facts a check reads, and the
/// runtime error it raises.
pub trait CopyTarget {
    /// The runtime's error type.
    type Error: CopyErrors;
    /// The handle's storage (element kind, logical dtype and layout).
    fn storage(&self) -> BufferStorage;
    /// Logical element count of the handle.
    fn elem_count(&self) -> usize;
    /// Byte capacity of the allocation.
    fn byte_capacity(&self) -> usize;
}

/// The allocation size in bytes of `elements` elements of `storage`, or the runtime's
/// [`CopyErrors::byte_size_overflow`].
pub fn checked_layout<E: CopyErrors>(
    op: &'static str,
    elements: usize,
    storage: BufferStorage,
) -> Result<usize, E> {
    let element_bytes = storage.element().byte_width();
    checked_byte_capacity(elements, element_bytes)
        .map_err(|_| E::byte_size_overflow(op, elements, element_bytes))
}

fn map_copy_range_error<E: CopyErrors>(
    op: &'static str,
    element_offset: usize,
    elements: usize,
    error: CopyRangeError,
) -> E {
    match error {
        CopyRangeError::SizeMismatch { have, got } => E::size_mismatch(op, have, got),
        CopyRangeError::RangeOverflow => E::range_overflow(op, element_offset, elements),
        CopyRangeError::RangeOutOfBounds {
            byte_offset,
            byte_end,
            byte_capacity,
        } => E::range_out_of_bounds(op, byte_offset, byte_end, byte_capacity),
    }
}

/// Validate a copy against `buf`'s full storage contract: a release check on element kind, logical
/// dtype and layout together, not element kind alone (which a packed or widened value can share with a
/// buffer of a different logical meaning; see [`BufferStorage`]), then the element range
/// ([`checked_copy_range`]).
pub fn checked_copy<B: CopyTarget>(
    buf: &B,
    op: &'static str,
    expected: BufferStorage,
    element_offset: usize,
    elements: usize,
    whole_buffer: bool,
) -> Result<CopyRange, B::Error> {
    if buf.storage() != expected {
        return Err(B::Error::representation_mismatch(
            op,
            expected,
            buf.storage(),
        ));
    }
    checked_copy_range(
        element_offset,
        elements,
        expected.element().byte_width(),
        whole_buffer,
        buf.elem_count(),
        buf.byte_capacity(),
    )
    .map_err(|error| map_copy_range_error(op, element_offset, elements, error))
}

/// Validate a byte range against `buf`'s capacity alone, with no storage or dtype check: the
/// storage-typed primitives' own range check for raw `write_with`/`read_bytes`, which serve any
/// role's buffer.
pub fn checked_byte_range<B: CopyTarget>(
    op: &'static str,
    buf: &B,
    offset: usize,
    len: usize,
) -> Result<CopyRange, B::Error> {
    checked_copy_range(offset, len, 1, false, buf.elem_count(), buf.byte_capacity())
        .map_err(|error| map_copy_range_error(op, offset, len, error))
}

/// A device backend whose availability a test run can make mandatory.
///
/// Device tests skip when their backend cannot open. A skip reads as a pass, so a broken environment
/// (no driver, wrong shell, no GPU) reports green while running nothing. `POOT_REQUIRE_<BACKEND>=1`
/// turns that skip into a panic. Whether a backend is required is decided by [`Self::required`] over an
/// environment lookup the caller passes in; device constructors never ask (they return their error), and the
/// device tests' skip helpers (`device_skip`, test-only) panic on it.
/// `scripts/with-required-backend.sh` sets exactly one backend's variable per lane.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeviceBackend {
    /// The wgpu executor (`poot-wgpu-device`, `poot-wgpu-runtime`).
    Wgpu,
    /// The Vulkan runtime (`poot-vulkan-runtime`).
    Vulkan,
    /// The ROCm/HSA runtime (`poot-rocm-runtime`, `poot-rocm-device`).
    Rocm,
    /// The NVIDIA PTX runtime (`poot-ptx-runtime`, `poot-ptx-device`).
    Ptx,
    /// The AMD XDNA2 NPU over XRT (`poot-npu`).
    Npu,
    /// The Intel NPU over Level Zero (`poot-npu`, feature `vpu`).
    IntelNpu,
}

impl DeviceBackend {
    /// Every backend, for tests and scripts that must cover all of them.
    pub const ALL: [Self; 6] = [
        Self::Wgpu,
        Self::Vulkan,
        Self::Rocm,
        Self::Ptx,
        Self::Npu,
        Self::IntelNpu,
    ];

    /// The environment variable that requires this backend (`POOT_REQUIRE_<BACKEND>`).
    pub const fn variable(self) -> &'static str {
        match self {
            Self::Wgpu => "POOT_REQUIRE_WGPU",
            Self::Vulkan => "POOT_REQUIRE_VULKAN",
            Self::Rocm => "POOT_REQUIRE_ROCM",
            Self::Ptx => "POOT_REQUIRE_PTX",
            Self::Npu => "POOT_REQUIRE_NPU",
            Self::IntelNpu => "POOT_REQUIRE_INTEL_NPU",
        }
    }

    /// The name used in skip and failure messages.
    pub const fn label(self) -> &'static str {
        match self {
            Self::Wgpu => "wgpu",
            Self::Vulkan => "Vulkan",
            Self::Rocm => "ROCm",
            Self::Ptx => "PTX",
            Self::Npu => "NPU",
            Self::IntelNpu => "Intel NPU",
        }
    }

    /// Whether this backend is required: its own variable is `1`.
    pub fn required(self, get: impl Fn(&str) -> Option<String>) -> bool {
        get(self.variable()).is_some_and(|value| value == "1")
    }
}

/// Fold a 1-D workgroup grid so the X dimension stays within `limit_x` (and the resulting Y within
/// `limit_y`). A pure 1-D grid `[n, 1, 1]` with `n > limit_x` becomes
/// `[limit_x, ceil(n / limit_x), 1]`. A grid that already has `y > 1` or `z > 1` is refused when
/// `x` is over the cap (`None`): the caller must keep the plan-level 2-D layout that already
/// respects the cap. Returns the input unchanged when `x` already fits. Returns `None` when the
/// fold cannot stay within both limits (or the input is a non-1-D grid over the X cap), so the
/// caller reports GridCap instead of dispatching an illegal grid.
///
/// This is the single host-side fold for wgpu/Vulkan dispatch sizing. The kernel side reconstructs
/// the linear index as `group_y * (folded_x * workgroup_size) + global_id.x` in shared codegen
/// (`poot-codegen`'s `thread_index` emission for SpirvVulkan), with the usual tail bounds guard.
pub fn fold_grid(groups: [u32; 3], limit_x: u32, limit_y: u32) -> Option<[u32; 3]> {
    let (x, y, z) = (groups[0], groups[1], groups[2]);
    if x <= limit_x {
        return Some(groups);
    }
    if y != 1 || z != 1 {
        // Already multi-dimensional and still over the X cap: no safe further fold without a Z scheme.
        return None;
    }
    let x_fold = limit_x.max(1);
    let y_fold = x.div_ceil(x_fold);
    if y_fold > limit_y.max(1) {
        return None;
    }
    Some([x_fold, y_fold, 1])
}

/// FNV-1a (64-bit) over bytes: the one deterministic fingerprint behind every kernel-cache key, HSACO/PTX
/// entry digest and backend cache key. Every crate that needs a content fingerprint imports this one
/// rather than keeping its own copy of the loop (cards 211/226, 501/608).
pub fn fnv1a_bytes(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

/// FNV-1a (64-bit) over a string: a deterministic content fingerprint for backend cache keys.
pub fn fnv1a(s: &str) -> u64 {
    fnv1a_bytes(s.as_bytes())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fnv1a_bytes_matches_the_published_test_vectors() {
        assert_eq!(fnv1a_bytes(b""), 0xcbf29ce484222325);
        assert_eq!(fnv1a_bytes(b"a"), 0xaf63dc4c8601ec8c);
        assert_eq!(fnv1a_bytes(b"foobar"), 0x85944171f73967e8);
    }

    /// A count past `u32` is a valid 64-bit layout (the byte size is the only bound); only the 32-bit
    /// kernel-length conversion refuses it, and a byte-size overflow is its own error.
    #[test]
    fn layout_bounds_bytes_and_only_the_u32_kernel_length_bounds_the_count() {
        let past_u32 = u32::MAX as usize + 1;
        assert_eq!(checked_byte_capacity(past_u32, 4), Ok(past_u32 * 4));
        assert_eq!(
            kernel_len_u32(past_u32),
            Err(LayoutError::ElementCountTooLarge)
        );
        assert_eq!(kernel_len_u32(u32::MAX as usize), Ok(u32::MAX));
        assert_eq!(
            checked_byte_capacity(2, usize::MAX),
            Err(LayoutError::ByteSizeOverflow)
        );
    }

    /// A whole-buffer request must start at 0 and cover exactly `elem_count`. Both a wrong count
    /// and a nonzero offset are size mismatches; the check runs before any byte arithmetic, so an
    /// overflowing request against a wrong count reports the mismatch.
    #[test]
    fn checked_copy_range_reports_whole_buffer_size_mismatch() {
        assert_eq!(
            checked_copy_range(0, 3, 4, true, 2, 8),
            Err(CopyRangeError::SizeMismatch { have: 2, got: 3 })
        );
        assert_eq!(
            checked_copy_range(1, 2, 4, true, 2, 8),
            Err(CopyRangeError::SizeMismatch { have: 2, got: 2 })
        );
        assert_eq!(
            checked_copy_range(usize::MAX, usize::MAX, 4, true, 4, 16),
            Err(CopyRangeError::SizeMismatch {
                have: 4,
                got: usize::MAX
            })
        );
        assert_eq!(
            checked_copy_range(0, 4, 4, true, 4, 16),
            Ok(CopyRange {
                byte_offset: 0,
                byte_len: 16
            })
        );
    }

    /// Each stage of the byte-range arithmetic reports [`CopyRangeError::RangeOverflow`]:
    /// offset*width, length*width, and offset+len (the third needs width 1 so both muls succeed).
    #[test]
    fn checked_copy_range_reports_range_overflow() {
        assert_eq!(
            checked_copy_range(usize::MAX, 1, 4, false, 4, 16),
            Err(CopyRangeError::RangeOverflow)
        );
        assert_eq!(
            checked_copy_range(0, usize::MAX, 2, false, 4, 8),
            Err(CopyRangeError::RangeOverflow)
        );
        assert_eq!(
            checked_copy_range(usize::MAX, 1, 1, false, 4, 8),
            Err(CopyRangeError::RangeOverflow)
        );
    }

    /// `[4, 12)` against an 8-byte capacity: the error carries the computed span literally.
    #[test]
    fn checked_copy_range_reports_out_of_bounds() {
        assert_eq!(
            checked_copy_range(1, 2, 4, false, 4, 8),
            Err(CopyRangeError::RangeOutOfBounds {
                byte_offset: 4,
                byte_end: 12,
                byte_capacity: 8
            })
        );
    }

    /// Boundary: end == capacity is accepted, end == capacity + 1 is rejected.
    #[test]
    fn checked_copy_range_accepts_capacity_and_rejects_capacity_plus_one() {
        assert_eq!(
            checked_copy_range(0, 8, 1, false, 8, 8),
            Ok(CopyRange {
                byte_offset: 0,
                byte_len: 8
            })
        );
        assert_eq!(
            checked_copy_range(0, 8, 1, false, 8, 7),
            Err(CopyRangeError::RangeOutOfBounds {
                byte_offset: 0,
                byte_end: 8,
                byte_capacity: 7
            })
        );
    }

    /// Zero-length edges: an empty range ending exactly at capacity is valid, an empty range
    /// starting past capacity is out of bounds, and a whole-buffer zero request against a
    /// non-empty buffer is a size mismatch.
    #[test]
    fn checked_copy_range_zero_length_edges() {
        assert_eq!(
            checked_copy_range(2, 0, 4, false, 4, 8),
            Ok(CopyRange {
                byte_offset: 8,
                byte_len: 0
            })
        );
        assert_eq!(
            checked_copy_range(3, 0, 4, false, 4, 8),
            Err(CopyRangeError::RangeOutOfBounds {
                byte_offset: 12,
                byte_end: 12,
                byte_capacity: 8
            })
        );
        assert_eq!(
            checked_copy_range(0, 0, 4, true, 4, 16),
            Err(CopyRangeError::SizeMismatch { have: 4, got: 0 })
        );
    }

    /// Literal expected dims for [`fold_grid`]: below / at / over the X cap, `limit*k + r`, and a
    /// huge 1-D count. Every expectation is written out, not derived from the function under test.
    #[test]
    fn fold_grid_literal_table() {
        const L: u32 = 65_535;
        // Below the cap: unchanged.
        assert_eq!(fold_grid([1, 1, 1], L, L), Some([1, 1, 1]));
        assert_eq!(fold_grid([65_534, 1, 1], L, L), Some([65_534, 1, 1]));
        // At the cap: unchanged (x is legal).
        assert_eq!(fold_grid([65_535, 1, 1], L, L), Some([65_535, 1, 1]));
        // One over: fold to x=limit, y=2.
        assert_eq!(fold_grid([65_536, 1, 1], L, L), Some([65_535, 2, 1]));
        // limit*1 + r (r in 1..limit): y=2.
        assert_eq!(fold_grid([65_535 + 100, 1, 1], L, L), Some([65_535, 2, 1]));
        // Exact limit*2: y=2 (div_ceil of 2*limit by limit).
        assert_eq!(fold_grid([131_070, 1, 1], L, L), Some([65_535, 2, 1]));
        // limit*2 + 1: y=3.
        assert_eq!(fold_grid([131_071, 1, 1], L, L), Some([65_535, 3, 1]));
        // The olmo2 isl=2048 repro grid (65536 workgroups).
        assert_eq!(fold_grid([65_536, 1, 1], L, L), Some([65_535, 2, 1]));
        // Huge: y = ceil(n / limit).
        assert_eq!(fold_grid([1_000_000, 1, 1], L, L), Some([65_535, 16, 1]));
        // Already 2-D under the cap: unchanged (plan-level fold stays).
        assert_eq!(fold_grid([65_535, 3, 1], L, L), Some([65_535, 3, 1]));
        // Already 2-D over the X cap: refuse (no safe further fold).
        assert_eq!(fold_grid([65_536, 2, 1], L, L), None);
        // Folded Y would exceed limit_y: refuse.
        assert_eq!(fold_grid([u32::MAX, 1, 1], L, 1), None);
        // Non-1-D with a legal X: unchanged even when Z > 1.
        assert_eq!(fold_grid([10, 1, 4], L, L), Some([10, 1, 4]));
    }

    impl DeviceBackend {
        /// [`Self::required`] read from the process environment.
        pub(crate) fn required_in_env(self) -> bool {
            self.required(|name| std::env::var(name).ok())
        }
    }
}

#[cfg(test)]
mod device_backend_tests {
    use super::DeviceBackend;

    /// A backend is required by its own variable and by nothing else, not another backend's variable. This
    /// is the isolation `scripts/with-required-backend.sh` relies on.
    #[test]
    fn each_backend_is_required_by_its_own_variable_only() {
        let variables = [
            "POOT_REQUIRE_WGPU",
            "POOT_REQUIRE_VULKAN",
            "POOT_REQUIRE_ROCM",
            "POOT_REQUIRE_PTX",
            "POOT_REQUIRE_NPU",
            "POOT_REQUIRE_INTEL_NPU",
        ];
        for (backend, own) in DeviceBackend::ALL.into_iter().zip(variables) {
            assert_eq!(backend.variable(), own);
            assert!(!backend.required(|_| None), "{backend:?} unset");
            assert!(
                backend.required(|name| (name == own).then(|| "1".to_string())),
                "{backend:?} with only {own}=1"
            );
            for other in variables.into_iter().filter(|other| *other != own) {
                assert!(
                    !backend.required(|name| (name == other).then(|| "1".to_string())),
                    "{backend:?} must not be required by {other}=1"
                );
            }
            for value in ["0", "true", "yes", ""] {
                assert!(
                    !backend.required(|name| (name == own).then(|| value.to_string())),
                    "{backend:?} must only accept the value 1, not {value:?}"
                );
            }
        }
    }

    // card 671: the three tests that used to live here (a device that opened is returned even when
    // required, a missing device skips when not required, skip_unavailable panics only when
    // required) exercised skip_unavailable_with/open_or_skip_with directly - both deleted (dead
    // production code, moved to poot_runtime_common::device_skip, whose own tests now cover this
    // Option-wrapping/skip-printing behavior). The panic-when-required half of that behavior is
    // fail_if_required's, covered below by fail_if_required_passes_the_error_through_unless_required.

    /// The model-free lane (`scripts/test-model-free.sh`) names each `POOT_REQUIRE_<BACKEND>` by hand. A
    /// device test classed model-free must fail there, not skip, so a backend added to
    /// [`DeviceBackend::ALL`] and left out of that list would skip silently. The lane sets
    /// `POOT_MODEL_FREE_LANE=1`; under it every backend must read as required. Outside the lane this
    /// has nothing to check.
    #[test]
    fn the_model_free_lane_requires_every_backend() {
        if std::env::var("POOT_MODEL_FREE_LANE").as_deref() != Ok("1") {
            return;
        }
        for backend in DeviceBackend::ALL {
            assert!(
                backend.required_in_env(),
                "the model-free lane does not set {}=1: add it to lane_environment in scripts/test-model-free.sh",
                backend.variable()
            );
        }
    }
}

#[cfg(test)]
mod error_chain_tests {
    use super::error_chain;

    #[derive(Debug, thiserror::Error)]
    #[error("outer")]
    struct Outer(#[from] Inner);

    #[derive(Debug, thiserror::Error)]
    #[error("inner")]
    struct Inner(#[source] std::io::Error);

    /// Each link appears once, in order: a presenter that prints a chain names the cause once.
    #[test]
    fn error_chain_prints_each_link_once() {
        let error = Outer::from(Inner(std::io::Error::other("root")));
        assert_eq!(error_chain(&error), "outer: inner: root");
    }
}
