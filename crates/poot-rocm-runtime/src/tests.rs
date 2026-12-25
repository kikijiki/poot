use crate::aql::{
    AQL_PACKET_HEADER_INVALID, AqlRingWriter, DispatchAxis, DispatchGeometry,
    DispatchGeometryViolation, LiveAqlChunkSink, kernel_dispatch_packet,
};
use crate::bindings::{
    HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_COARSE_GRAINED,
    HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_EXTENDED_SCOPE_FINE_GRAINED,
    HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_FINE_GRAINED, HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_KERNARG_INIT,
    HSA_AMD_MEMORY_POOL_LOCATION_CPU, HSA_AMD_MEMORY_POOL_LOCATION_GPU, hsa_queue_t,
};
use crate::buffer::{Pool, RocmAlloc};
use crate::context::{
    DevicePoison, Held, PendingSubmission, StagingBuffer, TimeoutLeaks, UploadStrategy,
    memory_domain_for_agent, pci_address_from_hsa, ticks_to_duration, upload_strategy_for_pool,
};
use crate::discovery::agent_isa_name;
use crate::error::{check, describe};
use crate::fake_hsa;
use crate::hsaco::KernargSlot;
use crate::hsaco::{KernelDescriptorInfo, ModuleConstruction, kernel_symbol_matches};
use crate::in_flight::InFlightBuilder;
use crate::owner::ResourceOwner;
use crate::queue::{
    QueueProperties, destroy_queue_reference, queue_request, refuse_device_memory_ring,
    validate_created_queue,
};
use poot_runtime_common::{BufferRole, MemoryCounters, UPLOAD_CHUNK_BYTES, fnv1a};
use poot_runtime_common::{checked_copy, checked_layout};
use poot_target::MemoryDomain;
use poot_target::{BufferStorage, ElementKind};
use std::cell::Cell;
use std::ffi::c_void;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};

use super::*;
use crate::hsaco::{Awaited, await_below_one};

#[test]
fn hsa_queue_constants_match_the_public_abi() {
    assert_eq!(bindings::HSA_QUEUE_TYPE_MULTI, 0);
    assert_eq!(bindings::test_only::HSA_QUEUE_TYPE_SINGLE, 1);
    assert_eq!(bindings::HSA_QUEUE_TYPE_COOPERATIVE, 2);
    assert_eq!(bindings::HSA_QUEUE_FEATURE_KERNEL_DISPATCH, 1);
}

/// The production queue's ring must be in system memory: a launch that set the device-memory ring
/// variable to anything is refused before HSA loads. Mutation: `refuse_device_memory_ring` returns
/// `Ok(())` for `Some(_)`.
#[test]
fn a_launch_with_the_device_memory_ring_variable_is_refused() {
    refuse_device_memory_ring(None).unwrap();
    for launched_with in [true, false] {
        assert!(matches!(
            refuse_device_memory_ring(Some(launched_with)),
            Err(RocmError::DeviceMemoryRing)
        ));
        let options = RocmContextOptions {
            device_ring_override: Some(launched_with),
            ..RocmContextOptions::default()
        };
        // The constructor itself refuses, before it loads HSA, so this row needs no device.
        let refused = RocmContext::new_with_options(options)
            .map_err(|error| matches!(error, RocmError::DeviceMemoryRing))
            .err();
        assert_eq!(refused, Some(true));
    }
}

#[test]
fn returned_queue_contract_is_validated_before_use() {
    let request = queue_request(16_384);
    validate_created_queue(
        request,
        QueueProperties {
            queue_type: 0,
            features: 1,
            size: 1_024,
        },
    )
    .expect("a smaller returned ring is valid when its real properties are admitted");

    let (queue_type, features, size) = (0, 1, 1_024);
    for (queue_type, features, size, violation) in [
        (
            2,
            features,
            size,
            QueueViolation::Type {
                requested: 0,
                returned: 2,
            },
        ),
        (
            queue_type,
            0,
            size,
            QueueViolation::NoKernelDispatch { features: 0 },
        ),
        (queue_type, features, 0, QueueViolation::Size { size: 0 }),
        (
            queue_type,
            features,
            1_000,
            QueueViolation::Size { size: 1_000 },
        ),
    ] {
        let actual = QueueProperties {
            queue_type,
            features,
            size,
        };
        let refused = validate_created_queue(request, actual);
        assert!(
            matches!(&refused, Err(RocmError::QueueContract(found)) if *found == violation),
            "{actual:?}: {refused:?}"
        );
    }
}

#[test]
fn one_queue_reference_is_destroyed_once() {
    let mut queue = std::ptr::NonNull::<hsa_queue_t>::dangling().as_ptr();
    let mut destroyed = 0;
    for _ in 0..2 {
        let _ = destroy_queue_reference(&mut queue, |_| destroyed += 1);
    }
    assert_eq!(destroyed, 1);
    assert!(queue.is_null());
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum CleanupEvent {
    Free { runtime: usize, ptr: usize },
    Reader { runtime: usize, handle: u64 },
    Executable { runtime: usize, handle: u64 },
    Shutdown { runtime: usize },
}

struct RecordingOwner {
    runtime: usize,
    events: Arc<Mutex<Vec<CleanupEvent>>>,
}

impl ResourceOwner for RecordingOwner {
    fn free_memory(&self, ptr: *mut c_void) -> bool {
        self.events.lock().unwrap().push(CleanupEvent::Free {
            runtime: self.runtime,
            ptr: ptr as usize,
        });
        true
    }

    fn destroy_reader(&self, reader: bindings::hsa_code_object_reader_t) {
        self.events.lock().unwrap().push(CleanupEvent::Reader {
            runtime: self.runtime,
            handle: reader.handle,
        });
    }

    fn destroy_executable(&self, executable: bindings::hsa_executable_t) {
        self.events.lock().unwrap().push(CleanupEvent::Executable {
            runtime: self.runtime,
            handle: executable.handle,
        });
    }
}

impl Drop for RecordingOwner {
    fn drop(&mut self) {
        self.events.lock().unwrap().push(CleanupEvent::Shutdown {
            runtime: self.runtime,
        });
    }
}

fn recording_owner(runtime: usize) -> (Arc<dyn ResourceOwner>, Arc<Mutex<Vec<CleanupEvent>>>) {
    let events = Arc::new(Mutex::new(Vec::new()));
    let owner: Arc<dyn ResourceOwner> = Arc::new(RecordingOwner {
        runtime,
        events: Arc::clone(&events),
    });
    (owner, events)
}

fn recorded(events: &Arc<Mutex<Vec<CleanupEvent>>>) -> Vec<CleanupEvent> {
    events.lock().unwrap().clone()
}

fn mock_buffer(ptr: usize, owner: Arc<dyn ResourceOwner>) -> RocmBuffer {
    mock_buffer_sharing(ptr, owner, DevicePoison::default())
}

/// A mock allocation that shares `poison` with the runtime that "created" it, charged to its own
/// fresh [`MemoryCounters`] under `BufferRole::Activation` (Card 547a). Every mock here is 4 bytes
/// (one f32), so a test can read "how many of these are live" as `memory.snapshot(Activation).live_bytes / 4`.
fn mock_buffer_sharing(
    ptr: usize,
    owner: Arc<dyn ResourceOwner>,
    poison: DevicePoison,
) -> RocmBuffer {
    mock_buffer_sharing_with(ptr, owner, poison, &MemoryCounters::new())
}

/// [`mock_buffer_sharing`] charged to a caller-supplied, shared [`MemoryCounters`] instead of a fresh
/// one, so a test can read the live total across several mocks.
fn mock_buffer_sharing_with(
    ptr: usize,
    owner: Arc<dyn ResourceOwner>,
    poison: DevicePoison,
    memory: &MemoryCounters,
) -> RocmBuffer {
    RocmBuffer {
        alloc: Arc::new(RocmAlloc {
            ptr,
            pool: Pool::Fine,
            owner,
            guard: std::mem::ManuallyDrop::new(memory.record_alloc(BufferRole::Activation, 4)),
            poison,
            exported: std::sync::atomic::AtomicBool::new(false),
            host_write_active: std::sync::atomic::AtomicBool::new(false),
        }),
        elem_count: 1,
        byte_capacity: 4,
        storage: BufferStorage::f32(),
    }
}

/// A finished mock module whose executable destruction goes to `owner`, sharing `poison`.
fn mock_module(owner: Arc<dyn ResourceOwner>, poison: DevicePoison, exec: u64) -> Arc<HsacoModule> {
    let mut construction = ModuleConstruction::new(owner, poison);
    construction.executable = Some(bindings::hsa_executable_t { handle: exec });
    Arc::new(construction.finish(
        KernelDescriptorInfo {
            kernel_object: 0x1,
            kernarg_size: 64,
            group_segment_size: 0,
            private_segment_size: 0,
            vgpr_count: Some(32),
        },
        "kernel.kd".into(),
        Arc::from([]),
    ))
}

fn is_release(event: &CleanupEvent) -> bool {
    matches!(
        event,
        CleanupEvent::Free { .. } | CleanupEvent::Executable { .. }
    )
}

/// Card 602 SC-002 (model-free half): once the shared poison is set, dropping the last handle of a
/// module or allocation releases neither; on a healthy runtime both are released. Letting
/// `HsacoModule`'s drop destroy its executable unconditionally, or `RocmAlloc`'s drop free
/// unconditionally, turns the poisoned case red.
#[test]
fn poisoned_runtime_neither_frees_allocations_nor_destroys_executables() {
    for poisoned in [false, true] {
        let (owner, events) = recording_owner(7);
        let poison = DevicePoison::default();
        let module = mock_module(Arc::clone(&owner), poison.clone(), 0x71);
        let memory = MemoryCounters::new();
        let buffers = [0x700, 0x710]
            .map(|ptr| mock_buffer_sharing_with(ptr, Arc::clone(&owner), poison.clone(), &memory));
        if poisoned {
            poison.poison();
        }

        drop(module);
        drop(buffers);

        let releases: Vec<CleanupEvent> =
            recorded(&events).into_iter().filter(is_release).collect();
        if poisoned {
            assert_eq!(
                releases,
                vec![],
                "a poisoned runtime must not free or destroy what a hung packet may use"
            );
            assert_eq!(
                memory.snapshot(BufferRole::Activation).live_bytes,
                8,
                "both leaked allocations (4 bytes each) stay live"
            );
        } else {
            assert_eq!(
                releases,
                vec![
                    CleanupEvent::Executable {
                        runtime: 7,
                        handle: 0x71,
                    },
                    CleanupEvent::Free {
                        runtime: 7,
                        ptr: 0x700,
                    },
                    CleanupEvent::Free {
                        runtime: 7,
                        ptr: 0x710,
                    },
                ]
            );
            assert_eq!(memory.snapshot(BufferRole::Activation).live_bytes, 0);
        }
    }
}

/// Card 602 SC-003: a poisoned context keeps its queue on the leak list instead of destroying it,
/// since a packet may still be in flight; a healthy one destroys it exactly once. Removing the poison
/// check in `TimeoutLeaks::retire_queue` (the queue release of `impl Drop for RocmContext`) turns the
/// poisoned case red.
#[test]
fn poisoned_context_keeps_its_queue_and_healthy_one_destroys_it() {
    for poisoned in [false, true] {
        let mut leaks = TimeoutLeaks::default();
        if poisoned {
            leaks.poison();
        }
        let original = std::ptr::NonNull::<hsa_queue_t>::dangling().as_ptr();
        let mut queue = original;
        let mut destroyed = Vec::new();

        leaks.retire_queue(&mut queue, |q| destroyed.push(q));
        leaks.retire_queue(&mut queue, |q| destroyed.push(q));

        assert!(queue.is_null(), "the context gives up its queue reference");
        if poisoned {
            assert_eq!(destroyed, vec![], "a poisoned queue must not be destroyed");
            assert_eq!(leaks.retired_queues(), &[original]);
        } else {
            assert_eq!(
                destroyed,
                vec![original],
                "a healthy queue is destroyed once"
            );
            assert!(leaks.retired_queues().is_empty());
        }
    }
}

#[test]
fn ownership_allocation_frees_once_after_clones_and_thread_handoff() {
    let (owner, events) = recording_owner(1);
    let memory = MemoryCounters::new();
    let first =
        mock_buffer_sharing_with(0x1000, Arc::clone(&owner), DevicePoison::default(), &memory);
    let middle = first.clone();
    let last = first.clone();
    assert_eq!(
        memory.snapshot(BufferRole::Activation).live_bytes,
        4,
        "clones are not new allocations"
    );
    drop(owner);

    drop(first);
    drop(middle);
    assert!(
        recorded(&events).is_empty(),
        "a live clone must retain the allocation"
    );
    assert_eq!(memory.snapshot(BufferRole::Activation).live_bytes, 4);

    std::thread::spawn(move || drop(last)).join().unwrap();
    assert_eq!(memory.snapshot(BufferRole::Activation).live_bytes, 0);
    assert_eq!(
        recorded(&events),
        vec![
            CleanupEvent::Free {
                runtime: 1,
                ptr: 0x1000,
            },
            CleanupEvent::Shutdown { runtime: 1 },
        ]
    );
}

#[test]
fn ownership_module_destroys_executable_before_runtime_after_thread_handoff() {
    let (owner, events) = recording_owner(2);
    let mut construction = ModuleConstruction::new(Arc::clone(&owner), DevicePoison::default());
    construction.reader = Some(bindings::hsa_code_object_reader_t { handle: 0x21 });
    construction.executable = Some(bindings::hsa_executable_t { handle: 0x22 });
    let module = construction.finish(
        KernelDescriptorInfo {
            kernel_object: 0x23,
            kernarg_size: 4,
            group_segment_size: 5,
            private_segment_size: 6,
            vgpr_count: Some(32),
        },
        "kernel.kd".into(),
        Arc::from([]),
    );

    assert_eq!(
        recorded(&events),
        vec![CleanupEvent::Reader {
            runtime: 2,
            handle: 0x21,
        }]
    );
    drop(owner);
    std::thread::spawn(move || drop(module)).join().unwrap();
    assert_eq!(
        recorded(&events),
        vec![
            CleanupEvent::Reader {
                runtime: 2,
                handle: 0x21,
            },
            CleanupEvent::Executable {
                runtime: 2,
                handle: 0x22,
            },
            CleanupEvent::Shutdown { runtime: 2 },
        ]
    );
}

#[test]
fn ownership_multiple_runtime_owners_cleanup_independently() {
    let (owner_a, events_a) = recording_owner(3);
    let (owner_b, events_b) = recording_owner(4);
    let buffer_a = mock_buffer(0x30, Arc::clone(&owner_a));
    let buffer_b = mock_buffer(0x40, Arc::clone(&owner_b));
    drop(owner_a);
    drop(owner_b);

    drop(buffer_a);
    assert_eq!(
        recorded(&events_a),
        vec![
            CleanupEvent::Free {
                runtime: 3,
                ptr: 0x30,
            },
            CleanupEvent::Shutdown { runtime: 3 },
        ]
    );
    assert!(
        recorded(&events_b).is_empty(),
        "dropping one runtime must not affect another"
    );

    drop(buffer_b);
    assert_eq!(
        recorded(&events_b),
        vec![
            CleanupEvent::Free {
                runtime: 4,
                ptr: 0x40,
            },
            CleanupEvent::Shutdown { runtime: 4 },
        ]
    );
}

#[test]
fn ownership_module_constructor_errors_unwind_every_acquired_handle() {
    let cases = [
        (
            Some(0x51),
            None,
            vec![
                CleanupEvent::Reader {
                    runtime: 5,
                    handle: 0x51,
                },
                CleanupEvent::Shutdown { runtime: 5 },
            ],
        ),
        (
            Some(0x61),
            Some(0x62),
            vec![
                CleanupEvent::Executable {
                    runtime: 5,
                    handle: 0x62,
                },
                CleanupEvent::Reader {
                    runtime: 5,
                    handle: 0x61,
                },
                CleanupEvent::Shutdown { runtime: 5 },
            ],
        ),
    ];

    for (reader, executable, expected) in cases {
        let (owner, events) = recording_owner(5);
        let mut construction = ModuleConstruction::new(Arc::clone(&owner), DevicePoison::default());
        construction.reader = reader.map(|handle| bindings::hsa_code_object_reader_t { handle });
        construction.executable = executable.map(|handle| bindings::hsa_executable_t { handle });
        drop(owner);

        drop(construction);
        assert_eq!(recorded(&events), expected);
    }
}

#[test]
fn ownership_resources_are_send() {
    fn assert_send<T: Send>() {}

    assert_send::<RocmBuffer>();
    assert_send::<HsacoModule>();
}

fn test_buffer(elements: usize, storage: BufferStorage) -> RocmBuffer {
    let byte_capacity =
        checked_layout::<RocmError>("test_buffer", elements, storage).expect("valid test buffer");
    let (owner, _) = recording_owner(0);
    let memory = MemoryCounters::new();
    RocmBuffer {
        alloc: Arc::new(RocmAlloc {
            ptr: 0,
            pool: Pool::Fine,
            owner,
            guard: std::mem::ManuallyDrop::new(
                memory.record_alloc(BufferRole::Activation, byte_capacity as u64),
            ),
            poison: DevicePoison::default(),
            exported: std::sync::atomic::AtomicBool::new(false),
            host_write_active: std::sync::atomic::AtomicBool::new(false),
        }),
        elem_count: elements,
        byte_capacity,
        storage,
    }
}

fn count_copy(
    buffer: &RocmBuffer,
    expected: BufferStorage,
    offset: usize,
    elements: usize,
    whole: bool,
    calls: &Cell<usize>,
) -> Result<(), RocmError> {
    checked_copy(buffer, "test_copy", expected, offset, elements, whole)?;
    calls.set(calls.get() + 1);
    Ok(())
}

#[test]
fn rejected_oversized_write_makes_zero_copy_calls() {
    let buffer = test_buffer(2, BufferStorage::f32());
    let calls = Cell::new(0);

    let error = count_copy(&buffer, BufferStorage::f32(), 0, 3, true, &calls)
        .expect_err("oversized whole write must fail");

    assert!(matches!(
        error,
        RocmError::SizeMismatch {
            op: "test_copy",
            have: 2,
            got: 3
        }
    ));
    assert_eq!(
        calls.get(),
        0,
        "rejection entered the host/DMA copy closure"
    );
}

#[test]
fn narrow_buffer_rejected_by_f32_operation_before_copy() {
    let buffer = test_buffer(4, BufferStorage::bf16());
    let calls = Cell::new(0);

    let error = count_copy(&buffer, BufferStorage::f32(), 0, 4, true, &calls)
        .expect_err("bf16 storage must not admit an f32 copy");

    let RocmError::RepresentationMismatch {
        op: "test_copy",
        expected,
        actual,
    } = error
    else {
        panic!("expected RepresentationMismatch, got {error:?}");
    };
    assert_eq!(expected, BufferStorage::f32());
    assert_eq!(actual, BufferStorage::bf16());
    assert_eq!(
        calls.get(),
        0,
        "rejection entered the host/DMA copy closure"
    );
}

/// Card 527, mechanism-level: `bf16_packed()` canonicalizes on `ElementKind::I32` (review F2), the one word ROCm's packed upload
/// actually uses (`upload_i32`). A packed-BF16 value and a plain dense I32 value share native element
/// kind; only `checked_copy`'s full `BufferStorage` comparison (not element kind alone) tells them
/// apart.
#[test]
fn bf16_packed_word_rejected_by_dense_i32_bind() {
    let buffer = test_buffer(7, BufferStorage::bf16_packed());
    let calls = Cell::new(0);

    let error = count_copy(&buffer, BufferStorage::i32(), 2, 3, false, &calls)
        .expect_err("packed bf16 lanes must not admit a dense-i32 copy");

    let RocmError::RepresentationMismatch {
        op: "test_copy",
        expected,
        actual,
    } = error
    else {
        panic!("expected RepresentationMismatch, got {error:?}");
    };
    assert_eq!(expected, BufferStorage::i32());
    assert_eq!(actual, BufferStorage::bf16_packed());
    assert_eq!(actual.element(), expected.element(), "same native element");
    assert_eq!(
        calls.get(),
        0,
        "rejection entered the host/DMA copy closure"
    );
}

#[test]
fn overflowing_partial_offset_makes_zero_copy_calls() {
    let buffer = test_buffer(4, BufferStorage::f32());
    let calls = Cell::new(0);

    let error = count_copy(&buffer, BufferStorage::f32(), usize::MAX, 1, false, &calls)
        .expect_err("overflowing element offset must fail");

    assert!(matches!(
        error,
        RocmError::RangeOverflow {
            op: "test_copy",
            element_offset: usize::MAX,
            elements: 1,
        }
    ));
    assert_eq!(
        calls.get(),
        0,
        "rejection entered the host/DMA copy closure"
    );
}

#[test]
fn immutable_metadata_and_valid_copy_share_one_allocation_contract() {
    let buffer = test_buffer(7, BufferStorage::i32());
    let clone = buffer.clone();
    let calls = Cell::new(0);

    count_copy(&clone, BufferStorage::i32(), 2, 3, false, &calls)
        .expect("valid packed-I32 subrange");

    assert_eq!(buffer.elem_count(), 7);
    assert_eq!(clone.byte_capacity(), 28);
    assert_eq!(clone.element(), poot_target::ElementKind::I32);
    assert!(Arc::ptr_eq(&buffer.alloc, &clone.alloc));
    assert_eq!(calls.get(), 1);
}

#[test]
fn allocation_arithmetic_is_checked_before_native_allocation() {
    assert!(matches!(
        checked_layout::<RocmError>("allocate_f32", usize::MAX, BufferStorage::f32()),
        Err(RocmError::ByteSizeOverflow { .. })
    ));
}

/// POOT-1317 on a real device: a buffer of more than `u32::MAX` elements allocates, reports its true
/// element count, and its last bytes are writable (Flash-Next's PLE table is 7.2 G words). Only the host
/// layout bounds the count; the kernarg lengths are 64-bit.
///
/// Mutation: make `poot_runtime_common::checked_byte_capacity` refuse a count past `u32::MAX`; the
/// allocation is refused and the first expectation goes red.
#[test]
fn a_buffer_past_u32_elements_allocates_and_its_tail_is_writable() {
    let Some(ctx) =
        open_context_or_skip("a_buffer_past_u32_elements_allocates_and_its_tail_is_writable")
    else {
        return;
    };
    let elements = u32::MAX as usize + 2;
    let buffer = ctx
        .allocate(BufferRole::Weight, BufferStorage::raw_bytes(), elements)
        .expect("a buffer past u32 elements");
    assert_eq!(buffer.elem_count(), elements);
    write_host_bytes(&ctx, &buffer, elements - 4, &[1, 2, 3, 4]).expect("the tail is in range");
    let error = write_host_bytes(&ctx, &buffer, buffer.byte_capacity() - 3, &[0; 4]).unwrap_err();
    assert!(
        matches!(error, RocmError::RangeOutOfBounds { .. }),
        "a write past the end is a typed range error, got {error:?}"
    );
}

/// The kernarg lengths are 64-bit (`bind_kernarg`), so an element count past `u32::MAX` is a valid
/// layout whose size is its byte count (POOT-1317: Flash-Next's 7.2 G-word PLE table).
#[test]
fn allocation_layout_accepts_an_element_count_past_u32() {
    let elements = u32::MAX as usize + 1;
    assert_eq!(
        checked_layout::<RocmError>("allocate_i32", elements, BufferStorage::i32())
            .expect("a 64-bit layout"),
        elements * 4
    );
}

#[test]
fn raw_byte_range_and_kernarg_size_reject_before_boundary_calls() {
    let raw = test_buffer(16, BufferStorage::raw_bytes());
    let calls = Cell::new(0);
    let error = count_copy(&raw, BufferStorage::raw_bytes(), 15, 2, false, &calls)
        .expect_err("out-of-range raw-byte write must fail");
    assert!(matches!(error, RocmError::RangeOutOfBounds { .. }));
    assert_eq!(calls.get(), 0);
}

/// More pointer/length pairs than the kernel's kernarg segment holds are refused before any kernarg is
/// allocated. Mutation: drop the `required <= segment` filter in `bind_kernarg`; the call then writes
/// past the segment (or allocates a too-small one) and this row sees `Ok`.
#[test]
fn bind_kernarg_refuses_more_buffers_than_the_segment_holds() {
    let Some(ctx) =
        open_context_or_skip("bind_kernarg_refuses_more_buffers_than_the_segment_holds")
    else {
        return;
    };
    let kernel = KernelHandle::for_test(0, 24, 0, 0, &[]);
    let a = ctx.allocate_f32(4, BufferRole::Input).expect("allocate a");
    let b = ctx.allocate_f32(4, BufferRole::Input).expect("allocate b");
    let refused = ctx.bind_kernarg(
        &kernel,
        &[KernargSlot::at_base(&a, 4), KernargSlot::at_base(&b, 4)],
    );
    assert!(
        matches!(
            refused,
            Err(RocmError::KernargSlotsExceedSegment {
                slots: 2,
                segment: 24,
                ..
            })
        ),
        "got {refused:?}"
    );
    ctx.bind_kernarg(&kernel, &[KernargSlot::at_base(&a, 4)])
        .expect("one pair fits a 24-byte segment");
}

#[test]
fn native_buffer_contract_roundtrip_rocm() {
    let Some(ctx) = open_context_or_skip("native_buffer_contract_roundtrip_rocm") else {
        return;
    };

    let f32_buffer = ctx
        .upload_f32(&[1.0, 2.0, 3.0, 4.0], BufferRole::Activation)
        .expect("upload f32");
    let mut f32_out = [0.0; 4];
    ctx.download_f32(&f32_buffer, &mut f32_out)
        .expect("download f32");
    assert_eq!(f32_out, [1.0, 2.0, 3.0, 4.0]);
    assert_eq!(f32_buffer.byte_capacity(), 16);
    assert_eq!(f32_buffer.element(), ElementKind::F32);

    let i32_buffer = ctx
        .upload_i32(&[1, 2, 3, 4], BufferRole::Activation)
        .expect("upload i32");
    let mut i32_out = [0; 4];
    ctx.download_i32(&i32_buffer, &mut i32_out)
        .expect("download i32");
    assert_eq!(i32_out, [1, 2, 3, 4]);
    assert_eq!(i32_buffer.element(), ElementKind::I32);
}

#[test]
fn fnv1a_known_value() {
    // The empty string is the standard FNV-1a-64 offset basis.
    assert_eq!(fnv1a(""), 0xcbf29ce484222325);
    // "foobar" -> canonical FNV-1a-64 hash.
    assert_eq!(fnv1a("foobar"), 0x85944171f73967e8);
}

#[test]
fn hsa_status_describe_known_codes() {
    assert_eq!(describe(0), "HSA_STATUS_SUCCESS");
    assert_eq!(describe(0x1004), "HSA_STATUS_ERROR_INVALID_AGENT");
    assert_eq!(describe(0x9999), "HSA_STATUS_ERROR_OTHER");
}

#[test]
fn kernel_symbol_matching_is_exact_except_for_amdhsa_descriptor_suffix() {
    assert!(kernel_symbol_matches("resident.kd", "resident"));
    assert!(kernel_symbol_matches("resident", "resident.kd"));
    assert!(kernel_symbol_matches("resident", "resident"));
    assert!(!kernel_symbol_matches("resident_suffix.kd", "resident"));
    assert!(!kernel_symbol_matches("other.kd", "resident"));
}

#[test]
fn hsa_bdfid_decodes_domain_bus_device_and_function() {
    assert_eq!(
        pci_address_from_hsa(0, 0xc600),
        Some(poot_target::PciAddress {
            domain: 0,
            bus: 0xc6,
            device: 0,
            function: 0,
        })
    );
    assert_eq!(
        pci_address_from_hsa(7, (0x3b << 8) | (0x1f << 3) | 0x5),
        Some(poot_target::PciAddress {
            domain: 7,
            bus: 0x3b,
            device: 0x1f,
            function: 5,
        })
    );
    assert_eq!(pci_address_from_hsa(0, 1 << 16), None);
}

// Card 125 (spec 120 FR-004/SC-004): `upload_strategy_for_pool` is a pure function of (location,
// flags), so it is unit-checkable with no HSA context. The DMA transfer itself and the second-target
// run are the hardware gate (card 125).

#[test]
fn upload_strategy_cpu_pool_is_host_write() {
    // A CPU-located pool is always host-visible regardless of its coherency flags.
    assert_eq!(
        upload_strategy_for_pool(HSA_AMD_MEMORY_POOL_LOCATION_CPU, 0),
        UploadStrategy::HostWrite
    );
    assert_eq!(
        upload_strategy_for_pool(
            HSA_AMD_MEMORY_POOL_LOCATION_CPU,
            HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_COARSE_GRAINED
        ),
        UploadStrategy::HostWrite
    );
}

#[test]
fn upload_strategy_gpu_extended_scope_fine_is_host_write() {
    // Strix Halo's aliased unified-memory view and MI300X's host-visible fine pool: GPU-located,
    // EXTENDED_SCOPE_FINE_GRAINED.
    assert_eq!(
        upload_strategy_for_pool(
            HSA_AMD_MEMORY_POOL_LOCATION_GPU,
            HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_EXTENDED_SCOPE_FINE_GRAINED
        ),
        UploadStrategy::HostWrite
    );
    // KERNARG_INIT alongside EXTENDED_SCOPE_FINE_GRAINED (the realistic combination) still counts.
    assert_eq!(
        upload_strategy_for_pool(
            HSA_AMD_MEMORY_POOL_LOCATION_GPU,
            HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_EXTENDED_SCOPE_FINE_GRAINED
                | HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_KERNARG_INIT
        ),
        UploadStrategy::HostWrite
    );
}

#[test]
fn upload_strategy_gpu_coarse_grained_is_dma() {
    // A discrete GPU's plain VRAM pool: GPU-located, COARSE_GRAINED only.
    assert_eq!(
        upload_strategy_for_pool(
            HSA_AMD_MEMORY_POOL_LOCATION_GPU,
            HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_COARSE_GRAINED
        ),
        UploadStrategy::Dma
    );
}

#[test]
fn upload_strategy_gpu_plain_fine_grained_is_dma() {
    // FR-004: a GPU-located pool that is FINE_GRAINED (device-coherent) but not
    // EXTENDED_SCOPE_FINE_GRAINED guarantees device coherency, not host-mappability (e.g. a
    // coherent-fabric multi-GPU VRAM pool on CDNA without an APU-style host-mapped alias). It must
    // resolve to Dma.
    assert_eq!(
        upload_strategy_for_pool(
            HSA_AMD_MEMORY_POOL_LOCATION_GPU,
            HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_FINE_GRAINED
        ),
        UploadStrategy::Dma
    );
}

/// POOT-1713 (R1): a discrete AMD GPU (`unified_memory == false`, such as MI300X) reports
/// `MemoryDomain::Local` (and advertises no host-memory `DmaBuf` export) even when its `fine_pool`
/// carries `EXTENDED_SCOPE_FINE_GRAINED` and selects `UploadStrategy::HostWrite`, while an APU
/// (`unified_memory == true`) reports `MemoryDomain::Host` and exports `DmaBuf`.
///
/// Mutation: derive `memory_domain` from `fine_pool`'s `(location, flags)` instead of `unified_memory`
/// (the pre-POOT-1713 bug); the discrete MI300X descriptor resolves to `MemoryDomain::Host` and exports
/// `DmaBuf`, turning this row red.
#[test]
fn discrete_rocm_agent_with_host_visible_fine_pool_reports_local_domain_and_host_write_strategy() {
    let fine_strategy = upload_strategy_for_pool(
        HSA_AMD_MEMORY_POOL_LOCATION_GPU,
        HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_EXTENDED_SCOPE_FINE_GRAINED
            | HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_KERNARG_INIT,
    );
    assert_eq!(fine_strategy, UploadStrategy::HostWrite);
    assert_eq!(memory_domain_for_agent(false), MemoryDomain::Local);
    assert_eq!(memory_domain_for_agent(true), MemoryDomain::Host);

    let session = fake_hsa::FakeSession::start(fake_hsa::CopyPlan::Deferred { polls: 0 }, []);
    let discrete = session.context_with(false, fine_strategy);
    assert_eq!(discrete.memory_domain(), MemoryDomain::Local);
    assert_eq!(discrete.upload_strategy(), UploadStrategy::HostWrite);
    assert!(discrete.is_host_addressable(Pool::Fine));
    assert!(!discrete.is_host_addressable(Pool::Coarse));
    let discrete_topology = discrete.memory_topology();
    assert_eq!(discrete_topology.domain, MemoryDomain::Local);
    assert!(
        discrete_topology.share.export.is_empty(),
        "a discrete ROCm GPU must not advertise Host dma-buf export: {discrete_topology:?}"
    );
    drop(discrete);

    let apu = session.context_with(true, fine_strategy);
    assert_eq!(apu.memory_domain(), MemoryDomain::Host);
    assert_eq!(apu.upload_strategy(), UploadStrategy::HostWrite);
    let apu_topology = apu.memory_topology();
    assert_eq!(apu_topology.domain, MemoryDomain::Host);
    assert_eq!(
        apu_topology.share.export,
        &[poot_target::ShareMechanism::DmaBuf]
    );
}

/// M0 acceptance: build a context, assert the agent picker found a GPU and the ISA name is
/// non-empty. Skips cleanly if ROCm is not installed (no `/dev/kfd`, no `libhsa-runtime64.so.1`, no
/// GPU agent) per FR-004 / FR-005.
#[test]
fn agent_enumeration_works() {
    let Some(ctx) = open_context_or_skip("agent_enumeration_works") else {
        return;
    };
    assert!(
        ctx.gpu_agent.handle != 0,
        "context picked a GPU agent with a zero handle"
    );
    assert!(
        !ctx.isa_name.is_empty(),
        "ISA name was empty; env var HSA_OVERRIDE_GFX_VERSION unset?"
    );
    tracing::info!(
        "poot-rocm-runtime: agent_enumeration_works OK on ISA={}",
        ctx.isa_name
    );
}

/// Card 030: `vram_budget_bytes` returns a plausible value on real gfx1151: within a device-scale range
/// for this box's ~96 GB-class unified-memory budget (generous bounds; the carveout varies by BIOS/GTT
/// config). Skips cleanly if ROCm is not installed.
#[test]
fn vram_budget_bytes_reports_a_plausible_value() {
    let Some(ctx) = open_context_or_skip("vram_budget_bytes_reports_a_plausible_value") else {
        return;
    };

    let budget = ctx
        .vram_budget_bytes()
        .expect("HSA_AMD_MEMORY_POOL_INFO_SIZE sum should return a value on this device");
    eprintln!(
        "ROCm device VRAM budget (pool-size total): {:.1} MiB",
        budget as f64 / (1024.0 * 1024.0)
    );
    assert!(
        budget > 256 * 1024 * 1024 && budget < 256u64 * 1024 * 1024 * 1024,
        "device VRAM budget implausible: {budget} bytes"
    );
}

/// POOT-1382: on a unified-memory device the free figure the driver plans against leaves the host its
/// floor. The HSA pool alone reports about what the host has available (the box the card measured: 111.9
/// GiB pool, 112 GiB `MemAvailable`), so a plan that filled the pool left the host 2 GiB and starved it.
/// The slack covers the host's memory moving between the two reads.
///
/// Mutation: return the pool's figure unbounded in `RocmContext::vram_free_bytes`; free is then within the
/// slack of `MemAvailable` and the row goes red. Skips (logged) where ROCm, a GPU, or an APU is absent.
#[test]
fn a_unified_memory_device_leaves_the_host_its_floor() {
    let Some(ctx) = open_context_or_skip("a_unified_memory_device_leaves_the_host_its_floor")
    else {
        return;
    };
    if !ctx.unified_memory {
        tracing::info!(
            "POOT-SKIP poot-rocm-runtime: a_unified_memory_device_leaves_the_host_its_floor (discrete GPU)"
        );
        return;
    }
    const SLACK: u64 = 2 << 30;
    let free = ctx.vram_free_bytes().expect("a pool free figure");
    let host = crate::host_memory::host_available_bytes().expect("MemAvailable");
    assert!(
        free + poot_runtime_common::host_memory::HOST_RESERVE_BYTES <= host + SLACK,
        "free {free} leaves the host less than its floor of {} (MemAvailable {host})",
        poot_runtime_common::host_memory::HOST_RESERVE_BYTES
    );
}

/// Open a context for a device test, or `None` (a logged skip) when ROCm or a GPU is absent. The open
/// installs the test log ([`poot_runtime_common::device_skip::open_or_skip`]), so a fault under the row
/// leaves its report in the lane log.
fn open_context_or_skip(test: &str) -> Option<RocmContext> {
    let opened = match RocmContext::new() {
        Ok(ctx) => Ok(ctx),
        Err(error @ (RocmError::LibraryNotFound(_) | RocmError::NoGpuAgent)) => Err(error),
        Err(e) => panic!("{test} failed: {e}"),
    };
    poot_runtime_common::device_skip::open_or_skip(poot_runtime_common::DeviceBackend::Rocm, opened)
}

/// [`open_context_or_skip`] with a 1-second [`RocmContextOptions::wait_timeout`] (Card 548:
/// typed construction-time configuration, never an environment read) instead of the 600s
/// default, so a forced-timeout test runs in ~1-2s.
fn open_context_with_one_second_wait_bound_or_skip(test: &str) -> Option<RocmContext> {
    open_context_with_wait_bound_or_skip(test, std::time::Duration::from_secs(1))
}

/// [`open_context_or_skip`] with `wait_timeout` as the context's wait bound.
fn open_context_with_wait_bound_or_skip(
    test: &str,
    wait_timeout: std::time::Duration,
) -> Option<RocmContext> {
    let opened = match RocmContext::new_with_options(RocmContextOptions {
        wait_timeout,
        ..RocmContextOptions::default()
    }) {
        Ok(ctx) => Ok(ctx),
        Err(error @ (RocmError::LibraryNotFound(_) | RocmError::NoGpuAgent)) => Err(error),
        Err(e) => panic!("{test} failed: {e}"),
    };
    poot_runtime_common::device_skip::open_or_skip(poot_runtime_common::DeviceBackend::Rocm, opened)
}

fn create_signal(ctx: &RocmContext, initial: i64) -> bindings::hsa_signal_t {
    let mut signal = bindings::hsa_signal_t { handle: 0 };
    // SAFETY: zero consumers with a null list is allowed; `signal` is a valid out-pointer.
    let status =
        unsafe { (ctx.hsa.funcs.hsa_signal_create)(initial, 0, std::ptr::null(), &mut signal) };
    check(status).expect("hsa_signal_create failed");
    signal
}

/// The queue's current write index, read without changing it.
fn write_index(ctx: &RocmContext) -> u64 {
    // SAFETY: the context's live queue; adding 0 only reads the index.
    unsafe { (ctx.hsa.funcs.hsa_queue_add_write_index_relaxed)(ctx.queue, 0) }
}

/// A kernel handle and matching kernarg buffer for calls that must be refused or fail before any
/// packet is written. `kernel_object` 0 is never executed by these tests.
fn unexecuted_dispatch(ctx: &RocmContext) -> (KernelHandle, BoundKernarg) {
    let kernel = KernelHandle::for_test(0, 64, 0, 0, &[]);
    let kernarg = ctx.bind_kernarg(&kernel, &[]).expect("bind_kernarg");
    (kernel, kernarg)
}

/// `dispatch` checked and encoded as record does it, for a block.
fn prepared(
    ctx: &RocmContext,
    kernel: &KernelHandle,
    kernarg: &BoundKernarg,
    elements: &[ElementKind],
    grid: (u32, u32, u32),
    block: (u32, u32, u32),
) -> PreparedDispatch {
    ctx.prepare_dispatch(kernel, kernarg, elements, grid, block)
        .expect("prepare_dispatch")
}

/// The block of one [`unexecuted_dispatch`], a 1x1x1 launch.
fn one_packet_block(
    ctx: &RocmContext,
    kernel: &KernelHandle,
    kernarg: &BoundKernarg,
) -> PacketBlock {
    PacketBlock::new([prepared(ctx, kernel, kernarg, &[], (1, 1, 1), (1, 1, 1))])
}

/// A poisoned context refuses a submission with the typed error and leaves the queue untouched.
fn assert_submissions_refused_without_touching_the_queue(ctx: &RocmContext, timed_out_path: &str) {
    assert!(
        ctx.is_poisoned(),
        "a timed-out {timed_out_path} wait must poison the context"
    );
    let (kernel, kernarg) = unexecuted_dispatch(ctx);
    let write_index_before = write_index(ctx);
    let dispatch = ctx.dispatch(&kernel, &kernarg, &[], (1, 1, 1), (1, 1, 1));
    assert!(
        matches!(dispatch, Err(RocmError::ContextPoisoned { op: "dispatch" })),
        "dispatch after a {timed_out_path} timeout must return ContextPoisoned, got {dispatch:?}"
    );
    let replay = ctx.enqueue_block(&one_packet_block(ctx, &kernel, &kernarg));
    assert!(
        matches!(
            replay,
            Err(RocmError::ContextPoisoned {
                op: "enqueue_block"
            })
        ),
        "replay after a {timed_out_path} timeout must return ContextPoisoned, got {replay:?}"
    );
    let synchronize = ctx.synchronize();
    assert!(
        matches!(
            synchronize,
            Err(RocmError::ContextPoisoned { op: "synchronize" })
        ),
        "synchronize after a {timed_out_path} timeout must return ContextPoisoned, got {synchronize:?}"
    );
    assert_eq!(
        write_index(ctx),
        write_index_before,
        "a refused submission must not reserve a queue slot"
    );
}

/// Run a bounded wait on a completion signal that is never decremented, so it must time out.
fn force_completion_wait_timeout(ctx: &RocmContext, held: Held) -> RocmError {
    let completion = create_signal(ctx, 1);
    ctx.wait_completion_bounded(completion, "test", held)
        .expect_err("a signal that is never decremented must time out")
}

/// Regression test for `wait_completion_bounded`: a completion signal that never decrements must
/// surface as `QueueWaitTimeout`, not spin forever, and must not free what the packet may still use:
/// the signal and the staging buffer move to the context's leak list, the context is poisoned, and
/// the kernarg allocation stays live after its last handle drops. The 1-second
/// [`RocmContextOptions::wait_timeout`] keeps it to ~1-2s instead of the 600s default. Skips
/// cleanly if ROCm is not installed. Restoring
/// free-on-timeout (destroy the signal and drop `held`, no leak, no poison) turns it red.
#[test]
fn wait_completion_bounded_times_out() {
    let Some(ctx) =
        open_context_with_one_second_wait_bound_or_skip("wait_completion_bounded_times_out")
    else {
        return;
    };

    let completion = create_signal(&ctx, 1);
    let memory = ctx.hsa.memory.clone();
    let kernarg = ctx.allocate_kernarg(64).expect("allocate_kernarg");
    let live_with_kernarg = memory.total_live_bytes();
    let staging = ctx.dma_staging(4096).expect("dma_staging");
    let staging_ptr = staging.agent_ptr();

    let start = std::time::Instant::now();
    let result = ctx.wait_completion_bounded(
        completion,
        "test",
        Held {
            staging: Some(staging),
            ..Held::default()
        },
    );
    let elapsed = start.elapsed();
    // The caller drops its own handle, as `dispatch`'s caller does when it propagates the error.
    drop(kernarg);

    match result {
        Err(RocmError::QueueWaitTimeout(timeout, tag)) => {
            assert_eq!(tag, "test");
            assert_eq!(timeout, 1);
            tracing::info!(
                "poot-rocm-runtime: wait_completion_bounded_times_out OK, timed out after {:?}",
                elapsed
            );
        }
        other => {
            panic!("expected Err(QueueWaitTimeout(1, \"test\")), got {other:?} after {elapsed:?}")
        }
    }
    assert!(
        ctx.is_poisoned(),
        "a timed-out wait must poison the context"
    );
    let abandoned = ctx.timeouts.abandoned();
    assert_eq!(
        abandoned.len(),
        1,
        "the timed-out submission must be on the leak list"
    );
    let entry = &abandoned[0];
    assert_eq!(
        entry.signal, completion,
        "the leaked signal is the waited one"
    );
    assert_eq!(
        entry.held.staging.as_ref().map(StagingBuffer::agent_ptr),
        Some(staging_ptr),
        "the pinned staging buffer must be on the leak list, not unlocked or freed"
    );
    assert_eq!(
        memory.total_live_bytes(),
        live_with_kernarg,
        "the kernarg allocation must stay alive after the caller dropped its handle"
    );
    // SAFETY: the leaked signal is never destroyed, so it is still live.
    let signal_value = unsafe { (ctx.hsa.funcs.hsa_signal_load_relaxed)(completion) };
    assert_eq!(
        signal_value, 1,
        "the leaked signal must still be a live, undecremented signal"
    );
}

/// After a timed-out completion wait, every later submission returns the typed poisoned error
/// before touching the queue. Skipping the poison in the wait's timeout branch turns it red.
#[test]
fn submissions_after_a_timed_out_completion_wait_are_refused() {
    let Some(ctx) = open_context_with_one_second_wait_bound_or_skip(
        "submissions_after_a_timed_out_completion_wait_are_refused",
    ) else {
        return;
    };

    let error = force_completion_wait_timeout(&ctx, Held::default());

    assert!(matches!(error, RocmError::QueueWaitTimeout(1, "test")));
    assert_submissions_refused_without_touching_the_queue(&ctx, "completion");
}

/// Claim a slot of the context's queue that no packet ever fills. The read index stops at it, so every
/// batch published behind it stays pending and never runs.
fn stall_the_queue(ctx: &RocmContext) {
    // SAFETY: the context's live queue; the claimed slot keeps its INVALID header, so the packet
    // processor never consumes it or anything after it.
    unsafe {
        (ctx.hsa.funcs.hsa_queue_add_write_index_relaxed)(ctx.queue, 1);
    }
}

/// A `synchronize` that outlives its bound poisons the context: the queued packets may still run.
/// Skipping the poison in `synchronize`'s timeout branch turns it red.
#[test]
fn submissions_after_a_timed_out_synchronize_are_refused() {
    let Some(ctx) = open_context_with_one_second_wait_bound_or_skip(
        "submissions_after_a_timed_out_synchronize_are_refused",
    ) else {
        return;
    };
    stall_the_queue(&ctx);

    let error = ctx.synchronize().expect_err("synchronize must time out");

    assert!(
        matches!(error, RocmError::QueueWaitTimeout(1, "synchronize")),
        "got {error:?}"
    );
    assert_submissions_refused_without_touching_the_queue(&ctx, "synchronize");
}

/// The queue-space wait of the packet publisher reads the env-overridable bound, and its timeout
/// leaks the completion signal and poisons the context: earlier chunks of the batch may already be
/// in flight. Skipping the poison on this path turns it red.
///
/// POOT-1254: the same wait is blocked time, which the engine takes out of a replay's host cost: it is the one
/// wait on this path, so the context's total advances by the whole bound. Mutation: drop the `record_blocked`
/// in the publisher's `wait_for_space`; the total does not move.
#[test]
fn submissions_after_a_timed_out_back_pressure_wait_are_refused() {
    let Some(ctx) = open_context_with_one_second_wait_bound_or_skip(
        "submissions_after_a_timed_out_back_pressure_wait_are_refused",
    ) else {
        return;
    };
    let (kernel, kernarg) = unexecuted_dispatch(&ctx);
    claim_every_queue_slot(&ctx);
    let blocked_before = ctx.blocked_time();

    let error = ctx
        .enqueue_block(&one_packet_block(&ctx, &kernel, &kernarg))
        .expect_err("the publisher's queue-space wait must time out");

    assert!(
        matches!(
            error,
            RocmError::QueueWaitTimeout(1, "upload back-pressure")
        ),
        "got {error:?}"
    );
    let blocked = ctx.blocked_time() - blocked_before;
    assert!(
        blocked >= std::time::Duration::from_secs(1),
        "the queue-space wait ran for its whole 1s bound and counts as blocked time, got {blocked:?}"
    );
    assert_eq!(ctx.timeouts.abandoned().len(), 1);
    assert_submissions_refused_without_touching_the_queue(&ctx, "back-pressure");
}

/// Claim every slot of the context's queue without publishing a packet: the read index stays at 0,
/// so the next submission's queue-space wait never succeeds and times out under
/// [`open_context_with_one_second_wait_bound_or_skip`].
fn claim_every_queue_slot(ctx: &RocmContext) {
    let queue_size = ctx.queue_layout().size as u64;
    // SAFETY: the context's live queue; the claimed slots keep INVALID headers, so the packet processor
    // never consumes them.
    unsafe {
        (ctx.hsa.funcs.hsa_queue_add_write_index_relaxed)(ctx.queue, queue_size);
    }
}

/// Card 602 SC-002: after a forced dispatch timeout, the kernel's code object and its argument
/// allocations (the kernarg and the data buffers it points at) are not released when their last
/// handles drop. The code object and one data buffer report to a counting `ResourceOwner` double
/// sharing the context's poison, which must record zero `destroy_executable` and zero frees; the
/// real kernarg and data allocation must stay live on the runtime's allocation counter. Letting
/// `HsacoModule`'s drop destroy its executable unconditionally turns it red (one executable event).
#[test]
fn dispatch_timeout_keeps_code_object_and_argument_allocations() {
    let Some(ctx) = open_context_with_one_second_wait_bound_or_skip(
        "dispatch_timeout_keeps_code_object_and_argument_allocations",
    ) else {
        return;
    };
    let (owner, events) = recording_owner(602);
    let module = mock_module(Arc::clone(&owner), ctx.timeouts.device_poison(), 0x602);
    let kernel = ctx.lookup_kernel(&module, "kernel").expect("lookup_kernel");
    let recorded_data =
        mock_buffer_sharing(0x6020, Arc::clone(&owner), ctx.timeouts.device_poison());
    let memory = ctx.hsa.memory.clone();
    let live_before = memory.total_live_bytes();
    let data = ctx
        .allocate_f32(64, BufferRole::Activation)
        .expect("allocate_f32");
    let kernarg = ctx
        .bind_kernarg(
            &kernel,
            &[
                KernargSlot::at_base(&data, 64),
                KernargSlot::at_base(&recorded_data, 1),
            ],
        )
        .expect("bind_kernarg");
    let live_with_arguments = memory.total_live_bytes();
    assert_eq!(
        live_with_arguments,
        live_before + data.byte_capacity() as u64 + kernel.kernarg_size() as u64,
        "exactly the new data and kernarg allocations must be live"
    );
    claim_every_queue_slot(&ctx);

    let error = ctx
        .dispatch(&kernel, &kernarg, &[], (1, 1, 1), (1, 1, 1))
        .expect_err("the dispatch must time out");
    assert!(
        matches!(error, RocmError::QueueWaitTimeout(1, _)),
        "got {error:?}"
    );
    // The executor propagates the error and drops its handles, as on any failed submission.
    drop(module);
    drop(kernarg);
    drop(data);
    drop(recorded_data);

    let releases: Vec<CleanupEvent> = recorded(&events).into_iter().filter(is_release).collect();
    assert_eq!(
        releases,
        vec![],
        "a timed-out dispatch's code object and argument buffers must not be released"
    );
    assert_eq!(
        memory.total_live_bytes(),
        live_with_arguments,
        "the kernarg and data allocations must stay live after their last handles drop"
    );
}

/// POOT-1206 SC-001: a [`KernelHandle`] shares its module, so dropping the caller's module handle does
/// not destroy the executable a handle's packets name by address; the last handle to drop does.
/// Mutation: make the handle store the raw `kernel_object` again (no `Arc` of the module); the first
/// release check then sees the executable destroyed while the handle lives (and the strong count is 1).
#[test]
fn a_kernel_handle_keeps_its_module_alive_after_the_caller_drops_it() {
    let Some(ctx) =
        open_context_or_skip("a_kernel_handle_keeps_its_module_alive_after_the_caller_drops_it")
    else {
        return;
    };
    let (owner, events) = recording_owner(1206);
    let module = mock_module(Arc::clone(&owner), ctx.timeouts.device_poison(), 0x1206);
    let kernel = ctx.lookup_kernel(&module, "kernel").expect("lookup_kernel");
    assert_eq!(
        Arc::strong_count(&module),
        2,
        "the handle must share the module"
    );

    drop(module);
    let releases: Vec<CleanupEvent> = recorded(&events).into_iter().filter(is_release).collect();
    assert_eq!(
        releases,
        vec![],
        "a live kernel handle must keep the code object loaded"
    );

    drop(kernel);
    let releases: Vec<CleanupEvent> = recorded(&events).into_iter().filter(is_release).collect();
    assert_eq!(
        releases,
        vec![CleanupEvent::Executable {
            runtime: 1206,
            handle: 0x1206,
        }],
        "the last handle drops the module and destroys its executable exactly once"
    );
}

/// POOT-1206 SC-002 (runtime half): a bound kernarg owns every data buffer it addresses, so the
/// caller dropping its own handle does not free the allocation; dropping the kernarg does.
/// Mutation: build the `BoundKernarg` without the buffer clones; the first live-bytes check sees the
/// allocation already freed.
#[test]
fn dropping_a_bound_buffer_keeps_its_allocation_until_the_kernarg_drops() {
    let Some(ctx) = open_context_or_skip(
        "dropping_a_bound_buffer_keeps_its_allocation_until_the_kernarg_drops",
    ) else {
        return;
    };
    let kernel = KernelHandle::for_test(0, 64, 0, 0, &[]);
    let memory = ctx.hsa.memory.clone();
    let live_before = memory.snapshot(BufferRole::Activation).live_bytes;
    let data = ctx
        .allocate_f32(64, BufferRole::Activation)
        .expect("allocate_f32");
    let data_bytes = data.byte_capacity() as u64;
    let bound = ctx
        .bind_kernarg(&kernel, &[KernargSlot::at_base(&data, 64)])
        .expect("bind_kernarg");

    drop(data);
    assert_eq!(
        memory.snapshot(BufferRole::Activation).live_bytes,
        live_before + data_bytes,
        "the bound kernarg must keep the dropped buffer's allocation live"
    );
    drop(bound);
    assert_eq!(
        memory.snapshot(BufferRole::Activation).live_bytes,
        live_before,
        "dropping the kernarg releases the allocation"
    );
}

/// POOT-1659: an enqueued batch owns what its packets address until the host has proven it complete. The
/// caller drops the kernarg, which is what an unloaded executable's recording holds, and every data buffer
/// while the batch is pending: nothing is freed before `synchronize`, whether or not the kernel has run, and
/// everything is freed by it. Mutation: build the batch's `Held` in `enqueue` with no block; the first
/// live-bytes check sees the three buffers already freed.
#[test]
fn an_enqueued_replay_keeps_its_buffers_until_the_host_completes_it() {
    let Some(ctx) =
        open_context_or_skip("an_enqueued_replay_keeps_its_buffers_until_the_host_completes_it")
    else {
        return;
    };
    let body = poot_kernel_ir::fixtures::add_kernel();
    let (module, compiled) = compile_and_load(&ctx, "add", &body);
    let add = ctx
        .lookup_kernel(&module, compiled.entry_point())
        .expect("lookup add");
    let memory = ctx.hsa.memory.clone();
    let live = || memory.snapshot(BufferRole::Activation).live_bytes;
    let live_before = live();
    let [a, b, out] = [(); 3].map(|()| {
        ctx.allocate_f32(4, BufferRole::Activation)
            .expect("allocate_f32")
    });
    let live_bound = live();
    assert_eq!(live_bound, live_before + 3 * 4 * 4);
    let kernarg = ctx
        .bind_kernarg(
            &add,
            &[
                KernargSlot::at_base(&a, 4),
                KernargSlot::at_base(&b, 4),
                KernargSlot::at_base(&out, 4),
            ],
        )
        .expect("bind add");
    let block = PacketBlock::new([prepared(
        &ctx,
        &add,
        &kernarg,
        &[ElementKind::F32; 3],
        (4, 1, 1),
        (4, 1, 1),
    )]);
    ctx.enqueue_block(&block).expect("enqueue");
    // The recording drops its block and kernarg, as an unloaded executable does.
    drop((block, kernarg));
    drop([a, b, out]);

    assert_eq!(
        live(),
        live_bound,
        "the pending batch must keep the dropped buffers' allocations live"
    );
    ctx.synchronize().expect("synchronize");
    assert_eq!(
        live(),
        live_before,
        "the completed batch releases the allocations"
    );
}

/// The async copies [`late_async_copy`] accepted and has not written yet, each `(dst, bytes)`.
static LATE_COPIES: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());

/// An `hsa_amd_memory_async_copy` that records the destination range without writing it, used on
/// a `HostWrite` context to verify host-visible kernargs never submit an async copy to zero or bind.
unsafe extern "C" fn late_async_copy(
    dst: *mut c_void,
    _dst_agent: bindings::hsa_agent_t,
    _src: *const c_void,
    _src_agent: bindings::hsa_agent_t,
    size: usize,
    _num_dep_signals: u32,
    _dep_signals: *const bindings::hsa_signal_t,
    _completion_signal: bindings::hsa_signal_t,
) -> bindings::hsa_status_t {
    LATE_COPIES.lock().unwrap().push((dst as usize, size));
    bindings::HSA_STATUS_SUCCESS
}

/// POOT-1659 / POOT-1673: a host-visible kernarg segment (`Pool::Fine` under `HostWrite`) is
/// zeroed and written on the host, never through `hsa_amd_memory_fill` (removed) or an async copy.
/// Intercepting `hsa_amd_memory_async_copy` records zero calls and the segment holds `written()`.
/// Mutation: route host-visible `zero_fill` into `zero_fill_dma`; the fake copy hangs/records a
/// copy instead of host zeroing.
#[test]
fn a_bound_kernarg_survives_a_zero_fill_that_lands_late() {
    let Some(mut ctx) = open_context_or_skip("a_bound_kernarg_survives_a_zero_fill") else {
        return;
    };
    assert_eq!(
        ctx.upload_strategy(),
        UploadStrategy::HostWrite,
        "the row is about the host-visible pool"
    );
    LATE_COPIES.lock().unwrap().clear();
    Arc::get_mut(&mut ctx.hsa)
        .expect("a context that has allocated nothing is its runtime's only owner")
        .hsa
        .funcs
        .hsa_amd_memory_async_copy = late_async_copy;
    let data = ctx
        .allocate_f32(4, BufferRole::Input)
        .expect("allocate the bound buffer");
    let kernel = KernelHandle::for_test(0, 64, 0, 0, &[]);

    let bound = ctx
        .bind_kernarg(&kernel, &[KernargSlot::at_base(&data, 4)])
        .expect("bind");
    assert!(
        LATE_COPIES.lock().unwrap().is_empty(),
        "host-visible allocation and kernarg bind must not submit an async copy"
    );

    // SAFETY: the segment is a live host-visible allocation of at least `written().len()` bytes, and
    // nothing runs on the device.
    let holds = unsafe {
        std::slice::from_raw_parts(
            bound.kernarg().alloc.as_ptr() as *const u8,
            bound.written().len(),
        )
    };
    assert_eq!(
        holds,
        bound.written(),
        "the kernarg segment must hold what bind_kernarg wrote"
    );
}

/// Card 602 SC-001: a DMA download whose copy is forced to time out (it waits on a gate signal that
/// is never decremented while the host waits) leaves the caller's buffer to the host. The staging
/// buffer is on the leak list; the caller then reuses its buffer, the test opens the gate so the
/// leaked copy really runs, and every caller byte must still hold what the host wrote while every
/// staging byte holds the device data. The caller's `Vec` stays allocated only so a regression shows
/// as a wrong value rather than heap corruption. DMA-ing straight into the caller's slice again
/// turns it red (the reused bytes are overwritten and the staging buffer holds no device data).
#[test]
fn timed_out_dma_download_leaves_the_caller_buffer_to_the_host() {
    let Some(ctx) = open_context_with_one_second_wait_bound_or_skip(
        "timed_out_dma_download_leaves_the_caller_buffer_to_the_host",
    ) else {
        return;
    };
    let device_bytes: Vec<u8> = (0..4096u32).map(|i| (i * 7 + 3) as u8).collect();
    let source = ctx.allocate_kernarg(device_bytes.len()).expect("allocate");
    ctx.write_raw_bytes(&source, 0, &device_bytes)
        .expect("fill source");
    let gate = create_signal(&ctx, 1);
    let mut caller = vec![0u8; device_bytes.len()];

    // SAFETY: `source` is a live allocation of `caller.len()` bytes and `caller` is writable for as
    // many.
    let error = unsafe {
        ctx.dma_download(
            source.alloc.as_ptr(),
            caller.as_mut_ptr(),
            caller.len(),
            &[gate],
        )
    }
    .expect_err("a copy gated on a never-decremented signal must time out");
    assert!(
        matches!(error, RocmError::QueueWaitTimeout(1, "dma_copy")),
        "got {error:?}"
    );
    // The caller reuses its buffer for other data.
    caller.fill(0x5a);

    let (completion, staging_host, staging_len) = {
        let abandoned = ctx.timeouts.abandoned();
        assert_eq!(abandoned.len(), 1);
        let staging = abandoned[0]
            .held
            .staging
            .as_ref()
            .expect("the timed-out copy's staging buffer must be on the leak list");
        (abandoned[0].signal, staging.host_ptr(), staging.len())
    };
    assert_eq!(staging_len, device_bytes.len());

    // Release the leaked copy and wait for it to land.
    // SAFETY: `gate` is a live signal this test created.
    unsafe {
        (ctx.hsa.funcs.hsa_signal_store_release)(gate, 0);
    }
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    // SAFETY: the leaked completion signal is never destroyed.
    while unsafe { (ctx.hsa.funcs.hsa_signal_load_relaxed)(completion) } >= 1 {
        assert!(
            std::time::Instant::now() < deadline,
            "the released copy must complete"
        );
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    std::sync::atomic::fence(Ordering::Acquire);

    let wrong_caller = caller.iter().filter(|&&b| b != 0x5a).count();
    assert_eq!(
        wrong_caller, 0,
        "{wrong_caller} caller bytes were written by the device after the timeout"
    );
    // SAFETY: the leaked staging buffer is never freed, holds `staging_len` initialized bytes, and the
    // copy into it has completed (acquire fence above).
    let staged = unsafe { std::slice::from_raw_parts(staging_host, staging_len) };
    assert_eq!(
        first_diff(staged, &device_bytes),
        None,
        "the leaked copy must land in the staging buffer"
    );
}

/// Card 602: the staged DMA path round-trips every byte. On this APU production uses host writes, so
/// this is the only device run of the upload ring's `ring_copy` and of `dma_download`; the upload is also checked through the
/// host-visible allocation, independently of the download.
#[test]
fn staged_dma_transfers_round_trip_every_byte() {
    let Some(ctx) = open_context_or_skip("staged_dma_transfers_round_trip_every_byte") else {
        return;
    };
    let bytes: Vec<u8> = (0..65_537u32).map(|i| (i * 31 + i / 256) as u8).collect();
    let buffer = ctx.allocate_kernarg(bytes.len()).expect("allocate");

    // SAFETY: `buffer` is a live allocation of `bytes.len()` bytes.
    unsafe { ctx.ring_copy(bytes.as_ptr(), buffer.alloc.as_ptr(), bytes.len()) }
        .expect("ring_copy");
    ctx.drain_uploads("test").expect("drain");
    if ctx.upload_strategy() == UploadStrategy::HostWrite {
        // SAFETY: under `HostWrite` the allocation is host-visible, `bytes.len()` bytes long, and fully
        // written by the completed upload.
        let resident =
            unsafe { std::slice::from_raw_parts(buffer.alloc.as_ptr() as *const u8, bytes.len()) };
        assert_eq!(first_diff(resident, &bytes), None, "uploaded bytes differ");
    }
    let mut back = vec![0u8; bytes.len()];
    // SAFETY: `buffer` holds `back.len()` bytes and `back` is writable for as many.
    unsafe { ctx.dma_download(buffer.alloc.as_ptr(), back.as_mut_ptr(), back.len(), &[]) }
        .expect("dma_download");
    assert_eq!(first_diff(&back, &bytes), None, "downloaded bytes differ");
    assert!(!ctx.is_poisoned());
}

/// POOT-1100 / POOT-1673: `allocate` hands back zeroed memory: a non-host-addressable allocation
/// is zeroed by signal-ordered `hsa_amd_memory_async_copy` from the context's read-only pinned
/// zero source, and a host-visible allocation is zeroed on the host (POOT-1659). Each round writes
/// a non-zero pattern over a whole buffer of each pool and frees it, so the next allocation of the
/// same size can land on the dirtied memory; every allocation, of an odd byte length too, must read
/// back all zero.
/// Mutation: make `zero_fill` return before `zero_fill_dma`, or before the host's `write_bytes`;
/// whether this goes red depends on the pool handing back dirtied memory (recorded in the
/// POOT-1100 report).
#[test]
fn allocate_returns_zeroed_device_memory_after_dirty_reuse() {
    let Some(ctx) = open_context_or_skip("allocate_returns_zeroed_device_memory_after_dirty_reuse")
    else {
        return;
    };
    for (storage, elems) in [
        (BufferStorage::i32(), 1 << 20),
        (BufferStorage::f16(), 1_000_003),
        (BufferStorage::i32(), 1),
    ] {
        for (role, round) in [BufferRole::Weight, BufferRole::Input]
            .into_iter()
            .flat_map(|role| (0..6).map(move |round| (role, round)))
        {
            let buffer = ctx.allocate(role, storage, elems).expect("allocate");
            let mut bytes = vec![0xFFu8; buffer.byte_capacity()];
            ctx.read_bytes(&buffer, &mut bytes).expect("read");
            assert_eq!(
                first_diff(&bytes, &vec![0u8; bytes.len()]),
                None,
                "{role:?} {storage:?} x {elems}, round {round}: a fresh allocation is zero"
            );
            write_host_bytes(&ctx, &buffer, 0, &vec![0xA5u8; bytes.len()])
                .expect("dirty the buffer");
            ctx.synchronize().expect("synchronize");
        }
    }
}

/// POOT-1100 review: a coarse write returns with its copies still in flight, so freeing the buffer and
/// allocating again at once must not let a stale copy overwrite the new allocation's zeros. Each round writes a
/// buffer of four ring chunks (so copies are queued behind one another), drops it with NO synchronize, allocates
/// the same size straight away and reads it back: all zero. `RocmAlloc` frees only after the ring's copies are
/// proven complete, and `zero_fill` drains the ring ranges it fills.
/// Mutation: make `HsaRuntimeOwner::await_uploads` return `true` without waiting and drop the drain in
/// `zero_fill`; a stale copy lands after the fill and a round reads back the pattern (recorded in the report).
#[test]
fn a_freed_buffer_with_copies_in_flight_does_not_dirty_the_next_allocation() {
    let Some(ctx) = open_context_or_skip(
        "a_freed_buffer_with_copies_in_flight_does_not_dirty_the_next_allocation",
    ) else {
        return;
    };
    let elems = 4 * UPLOAD_CHUNK_BYTES / 4;
    for round in 0..8 {
        let buffer = ctx
            .allocate(BufferRole::Weight, BufferStorage::i32(), elems)
            .expect("allocate");
        ctx.write_with(&buffer, 0, buffer.byte_capacity(), &mut |_, out| {
            out.fill(0xA5)
        })
        .expect("write");
        drop(buffer);
        let fresh = ctx
            .allocate(BufferRole::Weight, BufferStorage::i32(), elems)
            .expect("allocate again");
        let mut bytes = vec![0xFFu8; fresh.byte_capacity()];
        ctx.read_bytes(&fresh, &mut bytes).expect("read");
        assert_eq!(
            bytes.iter().position(|&b| b != 0),
            None,
            "round {round}: the reallocated buffer holds a stale copy"
        );
    }
}

/// POOT-1100 review: a ring slot is pinned at the size its first chunk asks for, not 64 MiB: a 100-byte write
/// pins 64 KiB, and a 1 MiB write grows the slot to 1 MiB, never to a whole chunk.
/// Mutation: make `slot_bytes` return `UPLOAD_CHUNK_BYTES`; the first assertion goes red.
#[test]
fn a_small_write_pins_a_small_ring_slot() {
    let Some(ctx) = open_context_or_skip("a_small_write_pins_a_small_ring_slot") else {
        return;
    };
    let buffer = ctx
        .allocate(BufferRole::Weight, BufferStorage::i32(), 1 << 20)
        .expect("allocate");
    write_host_bytes(&ctx, &buffer, 0, &[7u8; 100]).expect("write");
    ctx.drain_uploads("test").expect("drain");
    assert_eq!(ctx.lock_ring().pinned_bytes(), 64 << 10);
    write_host_bytes(&ctx, &buffer, 0, &vec![9u8; 1 << 20]).expect("write");
    ctx.drain_uploads("test").expect("drain");
    let pinned = ctx.lock_ring().pinned_bytes();
    assert!(
        (1 << 20..UPLOAD_CHUNK_BYTES).contains(&pinned),
        "pinned {pinned}"
    );
    let mut back = vec![0u8; 1 << 20];
    ctx.read_bytes(&buffer, &mut back).expect("read");
    assert!(back.iter().all(|&b| b == 9));
}

/// A completion signal that drops while the host is waiting must wake the wait promptly. On gfx1151
/// `hsa_signal_wait_scacquire` sleeps the full `timeout_hint` before re-reading the signal (measured
/// ~1.05s with a 1s hint, for both `BLOCKED` and `ACTIVE`), so a 1s hint made every ROCm dispatch
/// cost ~1s (olmo2 decode-curve TPOT ~2228ms = replay wait + argmax wait). Mutating the wait's hint
/// back to `1_000_000_000` makes this assert fail (elapsed ~1.05s, not the 50ms drop).
#[test]
fn wait_completion_bounded_wakes_when_signal_drops() {
    let Some(ctx) = open_context_or_skip("wait_completion_bounded_wakes_when_signal_drops") else {
        return;
    };

    let mut completion: bindings::hsa_signal_t = bindings::hsa_signal_t { handle: 0 };
    // SAFETY: zero consumers with a null list is allowed; `completion` is a valid out-pointer.
    let create_status =
        unsafe { (ctx.hsa.funcs.hsa_signal_create)(1, 0, std::ptr::null(), &mut completion) };
    check(create_status).expect("hsa_signal_create failed");

    let dropper = completion;
    // Copy the fn pointer so the thread does not borrow `ctx` (which must outlive it for Drop).
    let store_release: unsafe extern "C" fn(bindings::hsa_signal_t, i64) =
        ctx.hsa.funcs.hsa_signal_store_release;
    let drop_after = std::time::Duration::from_millis(50);
    let dropper_thread = std::thread::spawn(move || {
        std::thread::sleep(drop_after);
        // SAFETY: the signal stays live until the wait destroys it after this store completes it.
        unsafe {
            store_release(dropper, 0);
        }
    });

    let start = std::time::Instant::now();
    let result = ctx.wait_completion_bounded(completion, "test", Held::default());
    let elapsed = start.elapsed();
    dropper_thread.join().expect("dropper thread");

    match result {
        Ok(_) => {}
        other => {
            panic!("expected Ok(_) when the signal drops after {drop_after:?}, got {other:?}")
        }
    }
    assert!(
        elapsed < std::time::Duration::from_millis(500),
        "wait returned after {elapsed:?}; expected to wake when the signal dropped (~{drop_after:?}), \
         not after a full 1s timeout_hint (blocked-wait regression)"
    );
}

/// A tiny completed DMA readback must not cost a blocked-wait hint. `hsa_signal_wait_scacquire` on
/// this stack sleeps the full `timeout_hint` (1ms) even for a copy that finishes in microseconds, so
/// the 72 validation-lane reads of a granite-3.0-1b-a400m decode step cost ~75ms of sleeping
/// (POOT-1064). 200 four-byte downloads take >= 200ms through blocked waits; spinning on the signal
/// finishes them in a few ms. Setting `COMPLETION_SPIN_WINDOW` to zero makes this assert fail.
#[test]
fn small_dma_readbacks_do_not_pay_the_blocked_wait_hint() {
    let Some(ctx) = open_context_or_skip("small_dma_readbacks_do_not_pay_the_blocked_wait_hint")
    else {
        return;
    };
    let buffer = ctx.allocate_kernarg(4).expect("allocate");
    let mut word = [0u8; 4];
    const READS: u32 = 200;
    let start = std::time::Instant::now();
    for _ in 0..READS {
        // SAFETY: `buffer` holds 4 bytes and `word` is writable for 4.
        unsafe { ctx.dma_download(buffer.alloc.as_ptr(), word.as_mut_ptr(), word.len(), &[]) }
            .expect("dma_download");
    }
    let per_read = start.elapsed() / READS;
    assert!(
        per_read < std::time::Duration::from_micros(500),
        "a 4-byte DMA readback took {per_read:?} on average; a blocked wait sleeps its 1ms hint \
         even when the copy has already finished"
    );
}

/// The wait policy never reaches the blocked wait (which sleeps its whole hint on this stack) for a
/// signal that completes inside the spin window, and does fall back to it, and time out, past it.
/// Mutating `await_below_one` to call `blocked()` before polling makes the first assert fail.
#[test]
fn completion_wait_policy_spins_before_it_blocks() {
    let window = std::time::Duration::from_millis(50);
    let mut polls = 0;
    let done = await_below_one(
        std::time::Duration::from_secs(5),
        window,
        || {
            polls += 1;
            if polls < 4 { 1 } else { 0 }
        },
        || panic!("a signal that dropped inside the spin window must not reach the blocked wait"),
        || false,
    );
    assert_eq!(done, Awaited::Completed);
    assert_eq!(polls, 4);

    // Past the window (zero here) the blocked wait is used, and its value decides.
    let mut blocked_calls = 0;
    let done = await_below_one(
        std::time::Duration::from_secs(5),
        std::time::Duration::ZERO,
        || panic!("an expired spin window must not poll"),
        || {
            blocked_calls += 1;
            if blocked_calls < 3 { 1 } else { 0 }
        },
        || false,
    );
    assert_eq!(done, Awaited::Completed);
    assert_eq!(blocked_calls, 3);
}

/// A signal that never drops reports the timeout after the spin window and a few blocked waits, and a
/// zero timeout does not spin. The blocked wait aborts the test past a call bound, so deleting the
/// timeout check fails with this message instead of hanging.
#[test]
fn completion_wait_policy_times_out_on_a_signal_that_never_drops() {
    let mut blocked_calls = 0u32;
    let done = await_below_one(
        std::time::Duration::from_millis(30),
        std::time::Duration::from_millis(5),
        || 1,
        || {
            blocked_calls += 1;
            assert!(
                blocked_calls < 2_000,
                "the wait never timed out on a signal that does not drop"
            );
            std::thread::sleep(std::time::Duration::from_millis(1));
            1
        },
        || false,
    );
    assert_eq!(done, Awaited::TimedOut);
    assert!(
        blocked_calls >= 1,
        "the blocked wait must run after the spin window"
    );

    // The window is clamped by the timeout: a zero timeout reads the signal zero times.
    let done = await_below_one(
        std::time::Duration::ZERO,
        std::time::Duration::from_secs(60),
        || panic!("a zero timeout must not spin"),
        || 1,
        || false,
    );
    assert_eq!(done, Awaited::TimedOut);
}

/// A wait on a signal the device will never drop ends the moment the device reports a fault, long
/// before the timeout. Mutation: drop the `device_lost` checks from `await_below_one`; the wait runs
/// to the 60 s timeout and reports `TimedOut`.
#[test]
fn completion_wait_policy_stops_at_a_reported_device_fault() {
    let start = std::time::Instant::now();
    for window in [
        std::time::Duration::from_secs(60),
        std::time::Duration::ZERO,
    ] {
        let done = await_below_one(
            std::time::Duration::from_secs(60),
            window,
            || 1,
            || {
                std::thread::sleep(std::time::Duration::from_millis(1));
                1
            },
            || true,
        );
        assert_eq!(done, Awaited::DeviceLost);
    }
    assert!(start.elapsed() < std::time::Duration::from_secs(5));
}

/// Card 252 round 8: logs this box's `HSA_AGENT_INFO_QUEUE_MAX_SIZE` and whether
/// `enqueue_block`'s chunk of `queue_size/2` packets exceeds granitemoe-tiny's 209-AQL-per-step
/// batched decode graph. If `queue_size/2 > 209`, a decode step never spans more than one chunk here
/// (round 8 addendum).
#[test]
fn enqueue_block_chunk_size_vs_granitemoe_step_aql_count() {
    let Some(ctx) = open_context_or_skip("enqueue_block_chunk_size_vs_granitemoe_step_aql_count")
    else {
        return;
    };

    // SAFETY: same cast `enqueue_block` uses to read `q.size`, per the HSA spec v1.2 layout
    // `QueueLayout` documents.
    let q = ctx.queue_layout();
    let queue_size = q.size as u64;
    let chunk_size = (queue_size / 2).max(1);
    const GRANITEMOE_TINY_STEP_AQL_COUNT: u64 = 209; // from the AQL scan of this step.
    let spans_multiple_chunks = GRANITEMOE_TINY_STEP_AQL_COUNT > chunk_size;
    eprintln!(
        "poot-rocm-runtime: real HSA queue_size={queue_size} chunk_size(queue_size/2)={chunk_size} \
         granitemoe_tiny_step_aql_count={GRANITEMOE_TINY_STEP_AQL_COUNT} spans_multiple_chunks={spans_multiple_chunks}"
    );
    tracing::info!(
        queue_size,
        chunk_size,
        granitemoe_tiny_step_aql_count = GRANITEMOE_TINY_STEP_AQL_COUNT,
        spans_multiple_chunks,
        "poot-rocm-runtime: enqueue_block_chunk_size_vs_granitemoe_step_aql_count"
    );
    // No fixed assertion: this is a fact-finding probe. Sanity-check the size is plausible (HSA
    // requires a power-of-two queue size > 0).
    assert!(
        queue_size > 0,
        "queue_size was zero - broken queue creation?"
    );
    assert!(
        queue_size & (queue_size - 1) == 0,
        "queue_size {queue_size} is not a power of two - HSA spec violation?"
    );
}

/// Returns the byte offset of the first divergence between two byte slices, or `None` if
/// they are identical (including having equal length).
fn first_diff(a: &[u8], b: &[u8]) -> Option<usize> {
    if a.len() != b.len() {
        return Some(a.len().min(b.len()));
    }
    a.iter().zip(b.iter()).position(|(x, y)| x != y)
}

/// A model-free packet of an 8-wide launch in workgroups of 4 over a synthetic kernarg address: what record
/// encodes. A `RocmBuffer` cannot be built here at all (its `Drop` frees the allocation through a live
/// `ResourceOwner`), and a packet holds nothing but the address.
fn synthetic_packet(
    kernel: &KernelHandle,
    kernarg: *mut c_void,
) -> bindings::hsa_kernel_dispatch_packet_t {
    kernel_dispatch_packet(
        kernel,
        kernarg,
        DispatchGeometry::new((8, 1, 1), (4, 1, 1)).unwrap(),
    )
}

/// The packet record encodes carries the kernel's object and segment sizes, the launch geometry and the
/// kernarg address, with the header `INVALID` and no completion signal: publication sets both.
/// Mutation: encode `setup: 0` in `kernel_dispatch_packet`.
#[test]
fn a_prepared_packet_carries_its_launch_with_no_header_and_no_signal() {
    let kernel = KernelHandle::for_test(0x1111_2222_3333_4444, 16, 32, 64, &[]);
    let kernarg = 0x55u8 as *mut c_void;

    let packet = synthetic_packet(&kernel, kernarg);

    assert_eq!(packet.header, AQL_PACKET_HEADER_INVALID);
    assert_eq!(packet.completion_signal.handle, 0);
    assert_eq!(packet.kernel_object, kernel.kernel_object());
    assert_eq!(packet.group_segment_size, kernel.group_segment_size());
    assert_eq!(packet.private_segment_size, 256);
    assert_eq!(packet.setup, 1);
    assert_eq!(
        (
            packet.workgroup_size_x,
            packet.workgroup_size_y,
            packet.workgroup_size_z
        ),
        (4, 1, 1)
    );
    assert_eq!(
        (packet.grid_size_x, packet.grid_size_y, packet.grid_size_z),
        (8, 1, 1)
    );
    assert_eq!(packet.kernarg_address, kernarg);
}

/// A synthetic ring of `slots` free packets initialized the way `hsa_queue_create` and MEC packet
/// retirement leave free slots (`header: HSA_PACKET_TYPE_INVALID`), with a sentinel `reserved2` word so
/// a test sees exactly which slots a writer touched and which it left alone.
fn synthetic_ring(slots: usize) -> Vec<bindings::hsa_kernel_dispatch_packet_t> {
    vec![
        bindings::hsa_kernel_dispatch_packet_t {
            header: bindings::HSA_PACKET_TYPE_INVALID,
            setup: 0,
            workgroup_size_x: 0,
            workgroup_size_y: 0,
            workgroup_size_z: 0,
            reserved0: 0,
            grid_size_x: 0,
            grid_size_y: 0,
            grid_size_z: 0,
            private_segment_size: 0,
            group_segment_size: 0,
            kernel_object: 0,
            kernarg_address: std::ptr::null_mut(),
            reserved2: 0xDEAD_BEEF_CAFE_BABE,
            completion_signal: bindings::hsa_signal_t { handle: 0 },
        };
        slots
    ]
}

/// Card 617 SC-001 (behavior): the ring writer's `write_body` copies the prepared packet body into its
/// slot, adds the completion signal and leaves the header `INVALID` (`HSA_PACKET_TYPE_INVALID = 1`, never
/// `0` / `HSA_PACKET_TYPE_VENDOR_SPECIFIC`). Mutation: `write_body` writes the slot with the header it
/// publishes later (or with `0`).
#[test]
fn ring_writer_write_body_copies_the_prepared_packet() {
    let kernel = KernelHandle::for_test(0x1111_2222_3333_4444, 16, 32, 64, &[]);
    let mut ring = synthetic_ring(2);
    let kernarg_address = 0x55u8 as *mut c_void;
    let packets = [synthetic_packet(&kernel, kernarg_address)];
    let mut writer = AqlRingWriter {
        packets: &packets,
        completion: bindings::hsa_signal_t { handle: 7 },
        dispatch_signals: &[],
        ring: ring.as_mut_ptr(),
    };

    writer.write_body(0, 1, true);

    assert_eq!(
        ring[1].header,
        bindings::HSA_PACKET_TYPE_INVALID,
        "body writes must leave the header HSA_PACKET_TYPE_INVALID (1) until reverse header publication"
    );
    assert_eq!(ring[1].kernel_object, kernel.kernel_object());
    assert_eq!(ring[1].grid_size_x, 8);
    assert_eq!(ring[1].kernarg_address, kernarg_address);
    assert_eq!(ring[1].reserved2, 0);
    assert_eq!(ring[1].completion_signal.handle, 7);
    assert_eq!(
        ring[0].reserved2, 0xDEAD_BEEF_CAFE_BABE,
        "unrelated slots must stay untouched"
    );
}

/// Card 617 SC-003 (behavior): only the final packet carries the completion signal - `write_body`'s
/// own choice, invisible to the free-function test above, which passes its signal on every call.
/// Mutation observed red: `write_body` passes `completion` to non-final packets too.
#[test]
fn ring_writer_completion_signal_rides_only_the_final_packet() {
    let kernel = KernelHandle::for_test(0x1111_2222_3333_4444, 16, 32, 64, &[]);
    let mut ring = synthetic_ring(2);
    let packets = [
        synthetic_packet(&kernel, 0x55u8 as *mut c_void),
        synthetic_packet(&kernel, 0x66u8 as *mut c_void),
    ];
    let mut writer = AqlRingWriter {
        packets: &packets,
        completion: bindings::hsa_signal_t { handle: 7 },
        dispatch_signals: &[],
        ring: ring.as_mut_ptr(),
    };

    writer.write_body(0, 0, false);
    writer.write_body(1, 1, true);

    assert_eq!(
        ring[0].completion_signal.handle, 0,
        "a non-final packet must carry the null completion signal"
    );
    assert_eq!(
        ring[1].completion_signal.handle, 7,
        "the final packet must carry the completion signal"
    );
}

/// Card 522 SC-004: `RocmContext::device_caps` compares against a direct HSA query for every field HSA
/// can answer (the ISA-derived tensor-core family, the pool-size VRAM total, the workgroup and grid
/// limits, the group-segment size), and asserts the two a ROCm device does not have (the watchdog
/// budget and the card-095 RADV miscompile ceiling, both wgpu/RADV codegen-path defects this backend does
/// not share). Skips cleanly if ROCm is not installed.
#[test]
fn device_caps_matches_a_direct_hsa_query() {
    let Some(ctx) = open_context_or_skip("device_caps_matches_a_direct_hsa_query") else {
        return;
    };
    let caps = ctx.device_caps();

    // Fresh, independent HSA queries (not the context's own cached `isa_name`/`vram_total_bytes`
    // fields), against the same agent this context picked.
    // SAFETY: discovery contract: the context keeps its runtime initialized and `ctx.gpu_agent` is the
    // agent this context was built from.
    let isa = unsafe { agent_isa_name(&ctx.hsa.funcs, ctx.gpu_agent) }.expect("agent_isa_name");
    // gfx11 (this box's gfx1151) has declared bf16 and f16 WMMA fragments across 32 lanes; any other part
    // reports none until a lane map and a lowering exist.
    let gfx11 = isa.contains("gfx11");
    let gfx942 = isa.contains("gfx942");
    let units = caps
        .matrix_units
        .known()
        .expect("an HSA agent reports its matrix units from its ISA name");
    if gfx11 {
        use poot_target::{FragmentDtype, FragmentLayout, LaneMap};
        assert_eq!(
            units.iter().map(|c| c.dtype).collect::<Vec<_>>(),
            [FragmentDtype::Bf16, FragmentDtype::F16],
            "{isa}: gfx11 has bf16 and f16 WMMA fragments"
        );
        assert!(
            units
                .iter()
                .all(|c| c.layout == FragmentLayout::Declared(LaneMap::Rdna3)
                    && c.subgroup == 32
                    && c.shape == poot_target::FragmentShape::M16N16K16),
            "{isa}: the RDNA3 lane map is declared: {units:?}"
        );
    } else if gfx942 {
        use poot_target::{FragmentDtype, FragmentLayout, LaneMap};
        assert_eq!(
            units.iter().map(|c| c.dtype).collect::<Vec<_>>(),
            [FragmentDtype::Bf16, FragmentDtype::F16],
            "{isa}: gfx942 has bf16 and f16 MFMA fragments"
        );
        assert!(
            units
                .iter()
                .all(|c| c.layout == FragmentLayout::Declared(LaneMap::CdnaMfma)
                    && c.subgroup == 64
                    && c.shape == poot_target::FragmentShape::M16N16K16),
            "{isa}: the CDNA3 MFMA lane map is declared: {units:?}"
        );
    } else {
        assert!(
            units.is_empty(),
            "{isa}: no fragment lowering for this family: {units:?}"
        );
    }

    let budget = ctx
        .vram_budget_bytes()
        .expect("HSA_AMD_MEMORY_POOL_INFO_SIZE sum should return a value on this device");
    assert_eq!(
        caps.max_buffer_bytes, budget,
        "max_buffer_bytes must be the queried coarse-pool total, not a hardcoded ceiling"
    );

    // The launch limits are fresh HSA queries, not the vendor-scoped defaults: the workgroup and grid extents
    // from `hsa_agent_get_info` directly, and the workgroup memory from a second walk of the agent's regions.
    // (`a_live_agent_reports_the_limits_rocminfo_prints` compares them with `rocminfo`.)
    let (mut dims, mut size, mut grid) = ([0u16; 3], 0u32, [0u32; 3]);
    // SAFETY: WORKGROUP_MAX_DIM writes a `uint16_t[3]`, WORKGROUP_MAX_SIZE a `uint32_t` and GRID_MAX_DIM an
    // `hsa_dim3_t` into the locals; `ctx.gpu_agent` is this context's agent.
    unsafe {
        let get = ctx.hsa.funcs.hsa_agent_get_info;
        assert_eq!(get(ctx.gpu_agent, 7, dims.as_mut_ptr().cast()), 0);
        assert_eq!(get(ctx.gpu_agent, 8, (&raw mut size).cast()), 0);
        assert_eq!(get(ctx.gpu_agent, 9, grid.as_mut_ptr().cast()), 0);
    }
    assert_eq!(caps.max_workgroup_size, dims.map(u32::from));
    assert_eq!(caps.max_workgroup_invocations, size);
    assert_eq!(caps.max_grid, grid);
    // SAFETY: discovery contract (above).
    let limits = unsafe { crate::discovery::agent_limits(&ctx.hsa.funcs, ctx.gpu_agent) }
        .expect("the agent's group segment");
    assert_eq!(caps.lds_bytes, limits.group_segment_bytes);

    // Neither the display watchdog nor the card-095 tiled-GEMM miscompile is a ROCm/HSA defect.
    assert!(caps.watchdog_budget.is_none());
    assert!(caps.known_miscompiles.tiled_gemm_max_workgroups.is_none());
}

/// Compile `body` for `ctx`'s real device arch through the same production path every real caller uses
/// (`poot_codegen::compile` + `kernel_handle`), then load it (card 608).
fn compile_and_load(
    ctx: &RocmContext,
    name: &str,
    body: &poot_kernel_ir::Body,
) -> (Arc<HsacoModule>, poot_codegen::CompiledKernel) {
    let arch =
        poot_target::AmdArch::from_isa_name(ctx.isa_name(), ctx.wavefront()).unwrap_or_else(|e| {
            panic!(
                "{name}: could not classify device arch {:?}: {e}",
                ctx.isa_name()
            )
        });
    let target = poot_codegen::CodegenTarget::AmdGcn(arch);
    let dir = std::env::temp_dir().join(format!(
        "poot-rocm-runtime-sc-fixture-{}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).expect("create fixture artifact dir");
    let out = poot_codegen::artifact_path(&dir, name, target);
    let artifact = poot_codegen::compile_kernel(body, poot_target::Backend::AmdGcn(arch), &out)
        .unwrap_or_else(|e| panic!("compile {name}: {e}"));
    let kernel = poot_codegen::kernel_handle(body, &artifact).unwrap();
    let module = ctx
        .load_hsaco(&kernel)
        .unwrap_or_else(|e| panic!("load_hsaco {name}: {e}"));
    (module, kernel)
}

/// Bind an `add`-shaped kernarg: 3 `(ptr: u64, len: u64)` pairs (a, b, c), matching `add_kernel`'s
/// declaration order.
fn bind_add_kernarg(
    ctx: &RocmContext,
    kernel: &KernelHandle,
    a: &RocmBuffer,
    b: &RocmBuffer,
    c: &RocmBuffer,
) -> BoundKernarg {
    let len = |buffer: &RocmBuffer| buffer.elem_count() as u64;
    ctx.bind_kernarg(
        kernel,
        &[
            KernargSlot::at_base(a, len(a)),
            KernargSlot::at_base(b, len(b)),
            KernargSlot::at_base(c, len(c)),
        ],
    )
    .expect("bind add kernarg")
}

/// Card 608, SC-002 (ROCm, on the production dispatch path): a
/// real dispatch of the real `add` fixture through `RocmContext::dispatch` rejects a bound-buffer element
/// list that does not meet the compiled kernel's schema, before any submission - a same-length but
/// wrong-representation swap this check exists to catch. Mutation (recorded separately, not by this test):
/// short-circuit `check_element_schema` in `RocmContext::check_dispatch` to always `Ok`;
/// this row would then observe `Ok(())` from the bad-schema call instead of `Err(KernelArgs(..))`.
#[test]
fn dispatch_rejects_buffers_that_do_not_meet_the_compiled_schema() {
    let Some(ctx) =
        open_context_or_skip("dispatch_rejects_buffers_that_do_not_meet_the_compiled_schema")
    else {
        return;
    };
    let body = poot_kernel_ir::fixtures::add_kernel();
    let (_module, compiled) = compile_and_load(&ctx, "add", &body);
    let kernel = ctx
        .lookup_kernel(&_module, compiled.entry_point())
        .expect("lookup add");

    let a = ctx
        .upload_f32(&[1.0, 2.0, 3.0, 4.0], BufferRole::Input)
        .expect("upload a");
    let b = ctx
        .upload_f32(&[10.0, 20.0, 30.0, 40.0], BufferRole::Input)
        .expect("upload b");
    let c = ctx.allocate_f32(4, BufferRole::Output).expect("allocate c");
    let kernarg = bind_add_kernarg(&ctx, &kernel, &a, &b, &c);
    let grid = (4, 1, 1);
    let block = (4, 1, 1);

    // Red: schema declares 3 F32 args; a 2-element list (wrong count) must be refused before submission.
    let wrong_count = ctx.dispatch(
        &kernel,
        &kernarg,
        &[ElementKind::F32, ElementKind::F32],
        grid,
        block,
    );
    assert!(
        matches!(
            wrong_count,
            Err(RocmError::KernelArgs(poot_codegen::KernelArgError::Count {
                expected: 3,
                actual: 2,
            }))
        ),
        "got {wrong_count:?}"
    );

    // Red: a same-length but wrong-representation swap (F32 -> Bf16, a genuine width mismatch) at index 2.
    let wrong_kind = ctx.dispatch(
        &kernel,
        &kernarg,
        &[ElementKind::F32, ElementKind::F32, ElementKind::Bf16],
        grid,
        block,
    );
    assert!(
        matches!(
            wrong_kind,
            Err(RocmError::KernelArgs(
                poot_codegen::KernelArgError::ElementKind {
                    index: 2,
                    expected: ElementKind::F32,
                    actual: ElementKind::Bf16,
                }
            ))
        ),
        "got {wrong_kind:?}"
    );

    // Green: the real schema, dispatched, computes the real a+b on the device.
    ctx.dispatch(
        &kernel,
        &kernarg,
        &[ElementKind::F32, ElementKind::F32, ElementKind::F32],
        grid,
        block,
    )
    .expect("dispatch with the real schema must succeed");
    let mut got = [0.0f32; 4];
    ctx.download_f32(&c, &mut got).expect("download c");
    assert_eq!(got, [11.0, 22.0, 33.0, 44.0]);
}

/// Card 608, SC-003 (ROCm): the handle's entry point selects exactly one compiled
/// kernel. `load_hsaco` documents "one kernel per module" (ROCm has no artifact format this workspace
/// produces holding two kernels in one loadable module, so the literal "the module's first entry
/// runs" fixture does not apply here); instead this proves the same underlying claim SC-003 asks for -
/// dropping/mismatching the entry point does not let a caller silently run the wrong compiled code, it is
/// rejected by `lookup_kernel` - and that each of two distinct real fixture kernels, looked up under its
/// own entry point, dispatches and computes its own real result. Mutation (recorded separately): have
/// `lookup_kernel` skip `kernel_symbol_matches`; the mismatched lookup would then return `Ok` instead of
/// `Err`.
#[test]
fn lookup_kernel_rejects_a_mismatched_entry_point_and_dispatches_the_right_kernel() {
    let Some(ctx) = open_context_or_skip(
        "lookup_kernel_rejects_a_mismatched_entry_point_and_dispatches_the_right_kernel",
    ) else {
        return;
    };
    let (add_module, add_compiled) =
        compile_and_load(&ctx, "add", &poot_kernel_ir::fixtures::add_kernel());
    let (square_module, square_compiled) = compile_and_load(
        &ctx,
        "square",
        &poot_kernel_ir::test_support::square_kernel(),
    );

    // Red: add's module does not contain square's entry point (and vice versa) - rejected, not
    // silently substituted.
    let mismatched = ctx.lookup_kernel(&add_module, square_compiled.entry_point());
    assert!(
        matches!(mismatched, Err(RocmError::KernelSymbolMismatch { .. })),
        "got {mismatched:?}"
    );
    let mismatched_reverse = ctx.lookup_kernel(&square_module, add_compiled.entry_point());
    assert!(
        matches!(
            mismatched_reverse,
            Err(RocmError::KernelSymbolMismatch { .. })
        ),
        "got {mismatched_reverse:?}"
    );

    // Green: each kernel's own entry point resolves and dispatches its own real compiled code.
    let add_kernel = ctx
        .lookup_kernel(&add_module, add_compiled.entry_point())
        .expect("lookup add under its own entry point");
    let a = ctx
        .upload_f32(&[1.0, 2.0, 3.0], BufferRole::Input)
        .expect("upload a");
    let b = ctx
        .upload_f32(&[10.0, 20.0, 30.0], BufferRole::Input)
        .expect("upload b");
    let c = ctx.allocate_f32(3, BufferRole::Output).expect("allocate c");
    let add_kernarg = bind_add_kernarg(&ctx, &add_kernel, &a, &b, &c);
    ctx.dispatch(
        &add_kernel,
        &add_kernarg,
        &[ElementKind::F32, ElementKind::F32, ElementKind::F32],
        (3, 1, 1),
        (3, 1, 1),
    )
    .expect("dispatch add");
    let mut got_c = [0.0f32; 3];
    ctx.download_f32(&c, &mut got_c).expect("download c");
    assert_eq!(got_c, [11.0, 22.0, 33.0]);

    let square_kernel = ctx
        .lookup_kernel(&square_module, square_compiled.entry_point())
        .expect("lookup square under its own entry point");
    let x = ctx
        .upload_f32(&[2.0, 3.0, 4.0], BufferRole::Input)
        .expect("upload x");
    let y = ctx.allocate_f32(3, BufferRole::Output).expect("allocate y");
    let square_kernarg = ctx
        .bind_kernarg(
            &square_kernel,
            &[
                KernargSlot::at_base(&x, x.elem_count() as u64),
                KernargSlot::at_base(&y, y.elem_count() as u64),
            ],
        )
        .expect("bind square kernarg");
    ctx.dispatch(
        &square_kernel,
        &square_kernarg,
        &[ElementKind::F32, ElementKind::F32],
        (3, 1, 1),
        (3, 1, 1),
    )
    .expect("dispatch square");
    let mut got_y = [0.0f32; 3];
    ctx.download_f32(&y, &mut got_y).expect("download y");
    assert_eq!(got_y, [4.0, 9.0, 16.0]);
}

// --- card 628: BinaryOpNoContract on real ROCm/HSA hardware ------------------------------------------

/// `n` `(a, b, c, d)` rows where `a*b - c*d` computed with two separate f32 roundings differs from the
/// same expression with the second multiply and the subtract fused into one rounding step - i.e.
/// genuinely FMA-sensitive rows, found by a small deterministic search (splitmix64). Mirrors
/// `poot-wgpu-runtime`'s `no_contract_tests::fma_sensitive_rows` (kept crate-local rather than shared, matching
/// this file's existing self-contained-fixture style).
fn no_contract_fma_sensitive_rows(n: usize) -> Vec<(f32, f32, f32, f32)> {
    let mut state = 0x2545_F491_4F6C_DD1Du64;
    let mut next_unit = || {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        0.5 + ((z >> 40) as f32 / (1u32 << 24) as f32) * 1.5
    };
    let mut rows = Vec::with_capacity(n);
    while rows.len() < n {
        let (a, b, c, d) = (next_unit(), next_unit(), next_unit(), next_unit());
        let unfused = (a * b) - (c * d);
        let fused = (-c).mul_add(d, a * b);
        if unfused.to_bits() != fused.to_bits() {
            rows.push((a, b, c, d));
        }
    }
    rows
}

/// Dispatch `no_contract_probe_kernel(marked)` on real ROCm/HSA hardware over `rows`, returning the
/// downloaded `out` buffer.
fn dispatch_no_contract_probe(
    ctx: &RocmContext,
    marked: bool,
    rows: &[(f32, f32, f32, f32)],
) -> Vec<f32> {
    let tag = if marked { "marked" } else { "unmarked" };
    let (module, compiled) = compile_and_load(
        ctx,
        &format!("no_contract_{tag}"),
        &poot_kernel_ir::test_support::no_contract_probe_kernel(marked),
    );
    let kernel = ctx
        .lookup_kernel(&module, compiled.entry_point())
        .unwrap_or_else(|e| panic!("lookup no_contract_{tag}: {e}"));
    let a: Vec<f32> = rows.iter().map(|r| r.0).collect();
    let b: Vec<f32> = rows.iter().map(|r| r.1).collect();
    let c: Vec<f32> = rows.iter().map(|r| r.2).collect();
    let d: Vec<f32> = rows.iter().map(|r| r.3).collect();
    let a_buf = ctx.upload_f32(&a, BufferRole::Input).expect("upload a");
    let b_buf = ctx.upload_f32(&b, BufferRole::Input).expect("upload b");
    let c_buf = ctx.upload_f32(&c, BufferRole::Input).expect("upload c");
    let d_buf = ctx.upload_f32(&d, BufferRole::Input).expect("upload d");
    let out_buf = ctx
        .allocate_f32(rows.len(), BufferRole::Output)
        .expect("allocate out");
    // `no_contract_probe_kernel`'s declaration order: a, b, c, d, out.
    let kernarg = ctx
        .bind_kernarg(
            &kernel,
            &[&a_buf, &b_buf, &c_buf, &d_buf, &out_buf]
                .map(|buffer| KernargSlot::at_base(buffer, buffer.elem_count() as u64)),
        )
        .expect("bind no_contract_probe kernarg");
    let n = rows.len() as u32;
    ctx.dispatch(
        &kernel,
        &kernarg,
        &[
            ElementKind::F32,
            ElementKind::F32,
            ElementKind::F32,
            ElementKind::F32,
            ElementKind::F32,
        ],
        (n, 1, 1),
        (n, 1, 1),
    )
    .unwrap_or_else(|e| panic!("dispatch no_contract_{tag}: {e}"));
    let mut got = vec![0.0f32; rows.len()];
    ctx.download_f32(&out_buf, &mut got)
        .unwrap_or_else(|e| panic!("download no_contract_{tag}: {e}"));
    got
}

/// Card 628: the AMDGCN counterpart of `poot-wgpu-runtime`'s `no_contract_tests` (RADV/ACO) -
/// the marked packed-dequant-style `a*b - c*d` kernel dispatched on real ROCm/HSA hardware (gfx1151),
/// checked against the unfused scalar reference bit for bit on FMA-sensitive rows. AMDGCN's compiled HSACO
/// is the device's final ISA (ahead-of-time, no further JIT), so a passing dispatch is a complete
/// real-hardware proof the constrained-intrinsic mechanism (`emit_binop_no_contract`'s Nvptx/AmdGcn branch)
/// actually blocks contraction on real LLVM-AMDGPU-backend-compiled code, not just in the disassembly-text
/// check in `poot-codegen/tests/no_contract.rs`.
///
/// Mutation (performed manually against real hardware for the card 628 report, not left in the tree -
/// `emit_binop`'s plain float Add/Sub/Mul path on AmdGcn gained an unconditional `contract` flag,
/// simulating an adversarial/future-default producer): this row stayed green (the marked subtract's
/// constrained intrinsic - a `STRICT_FSUB` DAG node, not the `ISD::FSUB` the FMA-combine pass matches on -
/// refused to fuse with the now-contract-eligible multiply feeding it), while
/// [`no_contract_unmarked_probe_matches_the_unfused_reference_on_amdgcn_today`] went red under the same
/// mutation (see its own doc comment) - real-ISA proof the marker is what's protecting this row, not
/// AMDGCN's today-happens-to-be-safe default.
#[test]
fn no_contract_marker_matches_unfused_reference_on_fma_sensitive_rows() {
    let Some(ctx) =
        open_context_or_skip("no_contract_marker_matches_unfused_reference_on_fma_sensitive_rows")
    else {
        return;
    };
    let rows = no_contract_fma_sensitive_rows(64);
    let want: Vec<f32> = rows.iter().map(|&(a, b, c, d)| a * b - c * d).collect();
    let got = dispatch_no_contract_probe(&ctx, true, &rows);
    assert_eq!(
        got, want,
        "the NoContraction-marked AMDGCN kernel diverged from the unfused scalar reference on an \
         FMA-sensitive row - the AMDGPU backend contracted the marked subtract with a producing multiply \
         despite the constrained intrinsic"
    );
}

/// Green today (unlike RADV/ACO): with `no_contract_probe_kernel(false)` (the unmarked body, compiled via
/// the same production `emit_binop`/`binop_inst` path every other kernel uses), this row does not diverge,
/// because the AMDGPU backend does not spontaneously form an FMA without an explicit `contract` fast-math
/// flag present on *both* the producing multiply and the consuming subtract (checked directly against this
/// box's toolchain: a plain, unflagged `fmul`+`fsub` pair stays two instructions on gfx1151; a
/// `contract`-flagged *consumer* alone, producer left plain, still does not fuse either - only flagging
/// both fuses it into `s_fmac_f32`).
///
/// Mutation (performed manually against real hardware for the card 628 report, not left in the tree):
/// `emit_binop` gained an unconditional `contract` flag for every plain float Add/Sub/Mul on AmdGcn,
/// giving the producing multiply the flag it's missing today. Result: RED - this row's dispatch diverged
/// from the unfused reference on most of the 64 rows (`s_fmac_f32` now formed), confirming the
/// contraction risk is real for this backend too, not merely theoretical, once a producer is contract-eligible -
/// e.g. row 0 read back `0.38405302` fused vs `0.3840531` unfused. Restored (fresh
/// `POOT_KERNEL_CACHE_DIR`, confirmed green again) before commit.
#[test]
fn no_contract_unmarked_probe_matches_the_unfused_reference_on_amdgcn_today() {
    let Some(ctx) = open_context_or_skip(
        "no_contract_unmarked_probe_matches_the_unfused_reference_on_amdgcn_today",
    ) else {
        return;
    };
    let rows = no_contract_fma_sensitive_rows(64);
    let want: Vec<f32> = rows.iter().map(|&(a, b, c, d)| a * b - c * d).collect();
    let got = dispatch_no_contract_probe(&ctx, false, &rows);
    assert_eq!(
        got, want,
        "the unmarked AMDGCN kernel diverged from the unfused reference: this backend's default just \
         started contracting without a `contract` flag present - re-check emit_binop_no_contract's \
         Nvptx/AmdGcn branch is still needed and still sufficient"
    );
}

/// Card 547a SC-001: `Weight`/`Activation` allocations read on the coarse-pool counters, at runtime
/// level - `RocmBuffer::pool()`, the per-allocation record `Pool::for_role` set at allocation time and
/// every role-aware write/read (`upload_bytes_role_aware`/`download_bytes_role_aware`) dispatches on.
///
/// An independent hardware cross-check was tried first (HSA's device-wide `MEMORY_AVAIL` query) and
/// found non-discriminating on this box: Strix Halo is a unified-memory APU where both pools alias the
/// same physical GTT, so a `Fine`-pool allocation moves `MEMORY_AVAIL` by the same amount a
/// `Coarse`-pool one would (measured: a 64 MiB `Activation` allocation moved it by the full 64 MiB even
/// with the mutation below applied, routing `Activation` to `Fine`), which is why no live "used" query
/// survives. `pool()` is this crate's own runtime-level record of which
/// allocator a buffer actually used, independent of `BufferRole`'s pool-agnostic byte counter in
/// `MemoryCounters` (SC-004/SC-005's counters stay correct regardless of pool).
///
/// Mutation (recorded here, applied by hand against real hardware, never left in the tree): in
/// `Pool::for_role` (`crates/poot-rocm-runtime/src/buffer.rs`), changed
/// `BufferRole::Weight | BufferRole::Activation | BufferRole::State => Self::Coarse` to route
/// `BufferRole::Activation` to `Self::Fine` instead. Result: RED -
/// `assert_eq!(activation.pool(), Pool::Coarse)` panicked ("assertion `left == right` failed... left:
/// Fine, right: Coarse"). Reverted: GREEN.
#[test]
fn weight_and_activation_allocations_use_the_coarse_pool() {
    let Some(ctx) = open_context_or_skip("weight_and_activation_allocations_use_the_coarse_pool")
    else {
        return;
    };
    let weight = ctx
        .allocate_zeroed("test", 4, BufferStorage::f32(), BufferRole::Weight)
        .expect("weight allocation");
    let activation = ctx
        .allocate_zeroed("test", 4, BufferStorage::f32(), BufferRole::Activation)
        .expect("activation allocation");
    let input = ctx
        .allocate_zeroed("test", 4, BufferStorage::f32(), BufferRole::Input)
        .expect("input allocation");
    assert_eq!(
        weight.pool(),
        Pool::Coarse,
        "Weight must allocate from the coarse pool"
    );
    assert_eq!(
        activation.pool(),
        Pool::Coarse,
        "Activation must allocate from the coarse pool"
    );
    assert_eq!(
        input.pool(),
        Pool::Fine,
        "Input (a fine-pool role) must not move to the coarse pool"
    );
}

/// Card 547a SC-003: a BF16 buffer written and read through the storage-typed primitives
/// (`allocate_zeroed`/`write_bytes`/`read_bytes`) round-trips bit for bit, with exactly `elems * 2`
/// bytes read - never a 4-byte-lane read that would silently return garbage or truncate.
///
/// Mutation (recorded here, applied by hand against real hardware, never left in the tree): in this
/// test, requested `elems * 4` bytes (as if every element were a 4-byte f32 lane) instead of `elems *
/// 2`. Result: RED - `read_bytes` panicked before any native copy:
/// `RangeOutOfBounds { op: "read_bytes", byte_offset: 0, byte_end: 68, byte_capacity: 34 }` (17
/// elements: `34 = 17*2` is the real BF16 capacity, `68 = 17*4` the wrongly-doubled request). Reverted:
/// GREEN, exact bit-for-bit round trip at the true `elems * 2` byte count.
#[test]
fn bf16_round_trips_through_the_storage_typed_primitives_with_exactly_elems_times_2_bytes() {
    let Some(ctx) = open_context_or_skip(
        "bf16_round_trips_through_the_storage_typed_primitives_with_exactly_elems_times_2_bytes",
    ) else {
        return;
    };
    let elems = 17; // odd count: a 4-byte-lane mutation would desync the tail element.
    let want_bits: Vec<u16> = (0..elems as u16).map(|i| 0x3F00 + i).collect();
    let bytes: Vec<u8> = want_bits.iter().flat_map(|b| b.to_le_bytes()).collect();
    assert_eq!(bytes.len(), elems * 2, "fixture bytes must be elems * 2");

    let buf = ctx
        .allocate_zeroed("test", elems, BufferStorage::bf16(), BufferRole::Activation)
        .expect("bf16 allocation");
    write_host_bytes(&ctx, &buf, 0, &bytes).expect("write_with");

    let mut got = vec![0u8; elems * 2];
    ctx.read_bytes(&buf, &mut got).expect("read_bytes");
    assert_eq!(
        got.len(),
        elems * 2,
        "read_bytes must read exactly elems * 2 bytes for a bf16 buffer"
    );
    assert_eq!(
        got, bytes,
        "bf16 storage-typed round trip must be bit-exact"
    );
    let got_bits: Vec<u16> = got
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect();
    assert_eq!(got_bits, want_bits);
}

/// Card 547a: `RocmContext::memory()` (the public, context-owned view of the one memory
/// service - not a test-owned `MemoryCounters` handed to mock pointers) must actually reach zero once
/// every allocation it reports has dropped. Every other ROCm test that reads `ctx.memory()` only
/// asserts retention (SC-004's "poisoned/pending" half, e.g.
/// `dispatch_timeout_keeps_code_object_and_argument_allocations`); this is SC-002/SC-004's "ordinary
/// completed unload releases them" half on the real context, not a mock.
///
/// Mutation (recorded here, applied by hand against real hardware, never left in the tree; card 547a): in `RocmAlloc`'s `Drop` impl (`crates/poot-rocm-runtime/src/buffer.rs`), moved the
/// `unsafe { std::mem::ManuallyDrop::drop(&mut self.guard) }` call to run only when `self.ptr == 0`
/// (i.e. never, for a real allocation) instead of unconditionally on the non-poisoned path. Result:
/// RED - `ctx.memory()'s Activation role must read zero live bytes once every allocation it
/// references has dropped: got 320` (the two buffers' 64 + 256 bytes stayed charged after both
/// `RocmBuffer`s dropped). Reverted: GREEN.
#[test]
fn rocm_context_memory_returns_to_zero_after_every_allocation_drops() {
    let Some(ctx) =
        open_context_or_skip("rocm_context_memory_returns_to_zero_after_every_allocation_drops")
    else {
        return;
    };
    let before = ctx
        .memory()
        .into_iter()
        .find(|&(role, _)| role == BufferRole::Activation)
        .map(|(_, snap)| snap.live_bytes)
        .unwrap_or(0);

    let a = ctx
        .allocate_zeroed("test_a", 16, BufferStorage::f32(), BufferRole::Activation)
        .expect("allocate a");
    let b = ctx
        .allocate_zeroed("test_b", 64, BufferStorage::f32(), BufferRole::Activation)
        .expect("allocate b");
    let during = ctx
        .memory()
        .into_iter()
        .find(|&(role, _)| role == BufferRole::Activation)
        .map(|(_, snap)| snap.live_bytes)
        .unwrap_or(0);
    assert_eq!(
        during,
        before + a.byte_capacity() as u64 + b.byte_capacity() as u64,
        "both live allocations must be charged while held"
    );

    drop(a);
    drop(b);
    let after = ctx
        .memory()
        .into_iter()
        .find(|&(role, _)| role == BufferRole::Activation)
        .map(|(_, snap)| snap.live_bytes)
        .unwrap_or(0);
    assert_eq!(
        after, before,
        "ctx.memory()'s Activation role must read zero live bytes once every allocation it \
         references has dropped: got {after}"
    );
}

// ---------------------------------------------------------------------------------------------
// POOT-1039: typed dispatch-geometry validation.
// ---------------------------------------------------------------------------------------------

/// SC-001 (table): every geometry no well-formed AQL packet can carry is refused with its own typed
/// violation, and the boundary geometries a real kernel uses are accepted. Mutation observed red: drop
/// the `value == 0` grid check in `DispatchGeometry::new`; the first `ZeroGrid` row then gets `Ok`.
/// `DispatchGeometry` is the only way to a packet body, so validation cannot be skipped by call order.
#[test]
fn dispatch_geometry_table_refuses_each_malformed_shape_with_its_own_violation() {
    use DispatchAxis::{X, Y, Z};
    use DispatchGeometryViolation as V;
    let limit = poot_target::AMDGPU_MAX_WORKGROUP_INVOCATIONS;
    type Dims = (u32, u32, u32);
    let rows: [(Dims, Dims, Result<(), V>); 14] = [
        ((1, 1, 1), (1, 1, 1), Ok(())),
        ((u32::MAX, 1, 1), (limit, 1, 1), Ok(())),
        ((64, 64, 64), (32, 32, 1), Ok(())),
        ((8, 8, 8), (4, 4, 64), Ok(())),
        ((0, 1, 1), (64, 1, 1), Err(V::ZeroGrid { axis: X })),
        ((1, 0, 1), (64, 1, 1), Err(V::ZeroGrid { axis: Y })),
        ((1, 1, 0), (64, 1, 1), Err(V::ZeroGrid { axis: Z })),
        ((1, 1, 1), (0, 1, 1), Err(V::ZeroBlock { axis: X })),
        ((1, 1, 1), (1, 0, 1), Err(V::ZeroBlock { axis: Y })),
        ((1, 1, 1), (1, 1, 0), Err(V::ZeroBlock { axis: Z })),
        (
            (1, 1, 1),
            (limit + 1, 1, 1),
            Err(V::BlockAxisTooLarge {
                axis: X,
                value: limit + 1,
                max: limit,
            }),
        ),
        (
            (1, 1, 1),
            (1, 70_000, 1),
            Err(V::BlockAxisTooLarge {
                axis: Y,
                value: 70_000,
                max: limit,
            }),
        ),
        (
            (1, 1, 1),
            (32, 32, 2),
            Err(V::BlockInvocationsTooLarge {
                invocations: 2048,
                max: limit,
            }),
        ),
        (
            (1, 1, 1),
            (1024, 1024, 1024),
            Err(V::BlockInvocationsTooLarge {
                invocations: 1 << 30,
                max: limit,
            }),
        ),
    ];
    for (grid, block, want) in rows {
        assert_eq!(
            DispatchGeometry::new(grid, block).map(|_| ()),
            want,
            "grid {grid:?} workgroup {block:?}"
        );
    }
}

/// SC-001 (production entry, live device): `dispatch` and `prepare_dispatch` refuse a zero-sized
/// workgroup and a zero grid with `InvalidDispatchGeometry` naming the kernel, and reserve no ring slot:
/// a refused dispatch has no packet to put in a block. Mutation: skip `DispatchGeometry::new`'s refusal in
/// `RocmContext::check_dispatch`; `dispatch` then publishes the packet and this row sees a queue fault or
/// `Ok` instead of `InvalidDispatchGeometry`.
#[test]
fn dispatch_refuses_malformed_geometry_before_reserving_a_slot() {
    let Some(ctx) =
        open_context_or_skip("dispatch_refuses_malformed_geometry_before_reserving_a_slot")
    else {
        return;
    };
    let (kernel, kernarg) = unexecuted_dispatch(&ctx);
    let write_index_before = write_index(&ctx);

    let single = ctx.dispatch(&kernel, &kernarg, &[], (1, 1, 1), (0, 1, 1));
    assert!(
        matches!(
            single,
            Err(RocmError::InvalidDispatchGeometry {
                op: "dispatch",
                violation: DispatchGeometryViolation::ZeroBlock {
                    axis: DispatchAxis::X
                },
                ..
            })
        ),
        "got {single:?}"
    );

    let recorded = ctx
        .prepare_dispatch(&kernel, &kernarg, &[], (1, 0, 1), (1, 1, 1))
        .map(drop);
    assert!(
        matches!(
            recorded,
            Err(RocmError::InvalidDispatchGeometry {
                op: "prepare_dispatch",
                violation: DispatchGeometryViolation::ZeroGrid {
                    axis: DispatchAxis::Y
                },
                ..
            })
        ),
        "got {recorded:?}"
    );
    assert_eq!(
        write_index(&ctx),
        write_index_before,
        "a refused geometry must not reserve a queue slot"
    );
    assert!(!ctx.is_poisoned(), "a refused geometry must not poison");
}

/// POOT-1074: a write at a non-zero byte offset lands there and leaves its neighbours intact; an offset
/// outside the buffer and an overflowing one are typed refusals that write nothing.
/// Mutation: ignore `range.byte_offset` in `RocmContext::write_with`; the neighbour check goes red.
#[test]
fn a_write_at_an_offset_leaves_its_neighbours_intact_and_bad_ranges_are_typed() {
    let Some(ctx) = open_context_or_skip(
        "a_write_at_an_offset_leaves_its_neighbours_intact_and_bad_ranges_are_typed",
    ) else {
        return;
    };
    let words =
        |values: &[f32]| -> Vec<u8> { values.iter().flat_map(|v| v.to_le_bytes()).collect() };
    let buf = ctx
        .allocate_zeroed("test", 4, BufferStorage::f32(), BufferRole::State)
        .expect("allocation");
    write_host_bytes(&ctx, &buf, 0, &words(&[1.0, 2.0, 3.0, 4.0])).unwrap();
    write_host_bytes(&ctx, &buf, 4, &words(&[9.0, 9.0])).unwrap();
    let mut got = vec![0u8; 16];
    ctx.read_bytes(&buf, &mut got).unwrap();
    assert_eq!(got, words(&[1.0, 9.0, 9.0, 4.0]), "only bytes 4..12 change");
    for (offset, len) in [(16, 4), (12, 8), (usize::MAX, 4)] {
        let error = write_host_bytes(&ctx, &buf, offset, &vec![0u8; len]).unwrap_err();
        assert!(
            matches!(
                error,
                RocmError::RangeOutOfBounds { .. } | RocmError::RangeOverflow { .. }
            ),
            "offset {offset} len {len}: {error:?}"
        );
    }
    ctx.read_bytes(&buf, &mut got).unwrap();
    assert_eq!(
        got,
        words(&[1.0, 9.0, 9.0, 4.0]),
        "refused writes change nothing"
    );
}

/// POOT-1079: system-timestamp ticks convert with the reported frequency. Mutation: have
/// `ticks_to_duration` ignore `ticks_per_second` (return `ticks` as nanoseconds); the 100 MHz row
/// reads 250 ns instead of 2.5 us and goes red.
#[test]
fn profiling_ticks_convert_with_the_system_timestamp_frequency() {
    use std::time::Duration;
    assert_eq!(
        ticks_to_duration(250, 100_000_000),
        Duration::from_nanos(2_500)
    );
    assert_eq!(ticks_to_duration(1, 1_000_000_000), Duration::from_nanos(1));
    // Ten days of 100 MHz ticks: the intermediate product exceeds `u64`.
    let ten_days = 10 * 86_400 * 100_000_000u64;
    assert_eq!(
        ticks_to_duration(ten_days, 100_000_000),
        Duration::from_secs(10 * 86_400)
    );
}

/// POOT-1079: a timed batch's earlier packets carry their own completion signals and the final packet
/// the batch's; an untimed batch leaves the earlier ones null. Mutation: have `write_body` always hand
/// non-final packets the null signal; the timed rows go red.
#[test]
fn ring_writer_gives_each_timed_packet_its_own_completion_signal() {
    let kernel = KernelHandle::for_test(0x1111_2222_3333_4444, 16, 32, 64, &[]);
    let packets = [synthetic_packet(&kernel, 0x55u8 as *mut c_void); 3];
    let signals = [
        bindings::hsa_signal_t { handle: 11 },
        bindings::hsa_signal_t { handle: 12 },
    ];
    let mut ring = synthetic_ring(3);
    let mut timed = AqlRingWriter {
        packets: &packets,
        completion: bindings::hsa_signal_t { handle: 13 },
        dispatch_signals: &signals,
        ring: ring.as_mut_ptr(),
    };
    for packet in 0..3 {
        timed.write_body(packet, packet as u64, packet == 2);
    }
    let handles: Vec<u64> = ring.iter().map(|p| p.completion_signal.handle).collect();
    assert_eq!(handles, [11, 12, 13]);

    let mut ring = synthetic_ring(3);
    let mut untimed = AqlRingWriter {
        packets: &packets,
        completion: bindings::hsa_signal_t { handle: 13 },
        dispatch_signals: &[],
        ring: ring.as_mut_ptr(),
    };
    for packet in 0..3 {
        untimed.write_body(packet, packet as u64, packet == 2);
    }
    let handles: Vec<u64> = ring.iter().map(|p| p.completion_signal.handle).collect();
    assert_eq!(handles, [0, 0, 13]);
}

/// Write `bytes` at `offset` of `buf` through the context's one write primitive, `write_with` (a test helper:
/// the contexts have no slice-taking write of their own).
fn write_host_bytes(
    ctx: &RocmContext,
    buf: &RocmBuffer,
    offset: usize,
    bytes: &[u8],
) -> Result<(), RocmError> {
    ctx.write_with(buf, offset, bytes.len(), &mut |range, out| {
        out.copy_from_slice(&bytes[range.start - offset..range.end - offset]);
    })
}

/// A device address in a page no allocation maps.
const UNMAPPED: u64 = 0x0000_1000_0000_0000;

/// Dispatch the real `add` fixture with an output pointer into a page no allocation maps, so the first
/// store takes a GPU memory fault whatever else the process has mapped (a wild store through a mapped
/// address would corrupt it instead of faulting). The pointer comes from a mock allocation whose owner
/// frees nothing.
fn dispatch_out_of_bounds_store(ctx: &RocmContext) -> Result<(), RocmError> {
    let body = poot_kernel_ir::fixtures::add_kernel();
    let (module, compiled) = compile_and_load(ctx, "add", &body);
    let kernel = ctx
        .lookup_kernel(&module, compiled.entry_point())
        .expect("lookup add");
    let a = ctx
        .upload_f32(&[1.0; 4], BufferRole::Input)
        .expect("upload a");
    let b = ctx
        .upload_f32(&[1.0; 4], BufferRole::Input)
        .expect("upload b");
    let (owner, _events) = recording_owner(1);
    let wild = mock_buffer(UNMAPPED as usize, owner);
    let kernarg = ctx
        .bind_kernarg(
            &kernel,
            &[
                KernargSlot::at_base(&a, 4),
                KernargSlot::at_base(&b, 4),
                KernargSlot::at_base(&wild, 4),
            ],
        )
        .expect("bind kernarg");
    ctx.dispatch(
        &kernel,
        &kernarg,
        &[ElementKind::F32, ElementKind::F32, ElementKind::F32],
        (4, 1, 1),
        (4, 1, 1),
    )
}

/// SC-001 (memory fault half): a kernel that stores through an unmapped pointer takes a GPU memory
/// fault. The process survives, the dispatch returns the typed `DeviceLost` with what the GPU
/// reported, and the poisoned context refuses a later call with the same loss. Mutation: skip
/// `watch_agent_faults` in `RocmContext::new_with_options`; ROCr aborts the process on the fault (red: SIGABRT, "Memory
/// access fault by GPU node-1"). The queue-error half is
/// `an_invalid_aql_packet_inactivates_the_queue_into_a_typed_fault`.
#[test]
fn an_out_of_bounds_store_is_a_typed_device_lost_and_poisons_the_context() {
    let Some(ctx) = open_context_or_skip("an_out_of_bounds_store_is_a_typed_device_lost") else {
        return;
    };
    let lost = dispatch_out_of_bounds_store(&ctx);
    let Err(RocmError::DeviceLost {
        fault: DeviceFault::MemoryFault { .. },
        in_flight,
    }) = lost
    else {
        panic!("got {lost:?}");
    };
    // The report names the kernel and the slot whose buffer the fault landed in (its output, slot 2).
    assert_eq!(in_flight.dispatches, 1, "{in_flight}");
    assert!(in_flight.changed_kernargs.is_empty(), "{in_flight}");
    assert_eq!(in_flight.unread_kernargs, 0, "{in_flight}");
    let [bound] = in_flight.bound_fault_page.as_slice() else {
        panic!("one buffer covers the faulting page: {in_flight}");
    };
    assert_eq!((bound.slot, bound.buffer), (2, UNMAPPED), "{in_flight}");
    assert!(in_flight.kernels.contains(&bound.kernel), "{in_flight}");
    assert!(ctx.is_poisoned());
    let next = ctx.synchronize();
    let Err(RocmError::DeviceLost {
        in_flight: again, ..
    }) = next
    else {
        panic!("the step after a lost device must name the loss again, got {next:?}");
    };
    assert_eq!(again, in_flight);
}

/// POOT-1659: a lost device reports an unfinished dispatch whose kernarg segment no longer holds what was
/// bound. The row zeroes the first input's pointer after binding, so the kernel reads through a null pointer:
/// the fault is in page 0 and the report names the word. The fault is recorded before the host's next call,
/// and that call still reports the loss. Mutations: compare the segment with itself in
/// `InFlightReport::record`: the changed kernarg is missing. Answer `ContextPoisoned` from
/// `RocmContext::refusal` whatever fault is recorded: the loss is reported without its fault.
#[test]
fn a_lost_device_reports_a_kernarg_that_changed_after_it_was_bound() {
    let Some(ctx) = open_context_or_skip("a_lost_device_reports_a_changed_kernarg") else {
        return;
    };
    let body = poot_kernel_ir::fixtures::add_kernel();
    let (module, compiled) = compile_and_load(&ctx, "add", &body);
    let kernel = ctx
        .lookup_kernel(&module, compiled.entry_point())
        .expect("lookup add");
    let [a, b, out] = [(); 3].map(|()| {
        ctx.upload_f32(&[1.0; 4], BufferRole::Input)
            .expect("upload")
    });
    let kernarg = ctx
        .bind_kernarg(
            &kernel,
            &[
                KernargSlot::at_base(&a, 4),
                KernargSlot::at_base(&b, 4),
                KernargSlot::at_base(&out, 4),
            ],
        )
        .expect("bind kernarg");
    ctx.write_raw_bytes(kernarg.kernarg(), 0, &0u64.to_le_bytes())
        .expect("overwrite the first pointer");
    ctx.enqueue_block(&PacketBlock::new([prepared(
        &ctx,
        &kernel,
        &kernarg,
        &[ElementKind::F32, ElementKind::F32, ElementKind::F32],
        (4, 1, 1),
        (4, 1, 1),
    )]))
    .expect("enqueue");
    // The fault arrives on an HSA thread: the host's next call is made only once it has.
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    while !ctx.is_poisoned() {
        assert!(
            std::time::Instant::now() < deadline,
            "no fault was reported"
        );
        std::thread::yield_now();
    }
    let lost = ctx.synchronize();
    let Err(RocmError::DeviceLost {
        fault: DeviceFault::MemoryFault { address, .. },
        in_flight,
    }) = lost
    else {
        panic!("got {lost:?}");
    };
    eprintln!("fault at {address:#x}: {in_flight}");
    assert_eq!(address, 0, "{in_flight}");
    let [changed] = in_flight.changed_kernargs.as_slice() else {
        panic!("one kernarg changed: {in_flight}");
    };
    assert_eq!(
        (changed.offset, changed.wrote, changed.holds),
        (0, a.device_ptr(), 0),
        "{in_flight}"
    );
    assert!(in_flight.bound_fault_page.is_empty(), "{in_flight}");
}

/// The queue error callback ROCr calls for an inactivated queue records the status and poisons.
/// Mutation: make `queue_error_callback` a no-op; the context stays healthy (red).
#[test]
fn the_queue_error_callback_records_the_fault_and_poisons() {
    let mut leaks = TimeoutLeaks::default();
    let data = leaks.arm_queue_callback();
    assert!(!leaks.is_poisoned());
    // SAFETY: `data` is the pointer `arm_queue_callback` produced and the queue is not real.
    unsafe {
        crate::queue::queue_error_callback(0x1009, std::ptr::null_mut(), data);
    }
    assert!(leaks.is_poisoned());
    assert_eq!(
        leaks.fault(),
        Some(DeviceFault::QueueError(crate::HsaStatus { code: 0x1009 }))
    );
}

/// SC-001 (queue error half): a malformed AQL packet (an undefined packet type) makes ROCr inactivate
/// the queue and report `HSA_STATUS_ERROR_INVALID_PACKET_FORMAT` to the queue error callback. The
/// process survives and the context records the fault and poisons. Mutation: pass `None` instead of
/// `Some(queue_error_callback)` to `hsa_queue_create`; ROCr's default handler aborts the process
/// (red: SIGABRT, "Queue at ... inactivated due to async error").
#[test]
fn an_invalid_aql_packet_inactivates_the_queue_into_a_typed_fault() {
    let Some(ctx) = open_context_or_skip("an_invalid_aql_packet_inactivates_the_queue") else {
        return;
    };
    // SAFETY: `ctx.queue` is the context's live queue; the packet slot is reserved with the write index
    // before it is written, and the header is stored last, as the AQL protocol requires.
    unsafe {
        let layout = &*(ctx.queue as *const crate::queue::QueueLayout);
        let index = (ctx.hsa.funcs.hsa_queue_add_write_index_acq_rel)(ctx.queue, 1);
        let slot =
            (layout.base_address as *mut u8).add((index % u64::from(layout.size)) as usize * 64);
        std::ptr::write_bytes(slot, 0, 64);
        // Packet type 7 is not an AQL packet type.
        std::ptr::write_volatile(slot as *mut u16, 7);
        (ctx.hsa.funcs.hsa_signal_store_release)(layout.doorbell_signal, index as i64);
    }
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    let fault = loop {
        if let Some(fault) = ctx.timeouts.fault() {
            break fault;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "the queue error callback never fired"
        );
        std::thread::sleep(std::time::Duration::from_millis(5));
    };
    assert!(matches!(fault, DeviceFault::QueueError(_)), "got {fault:?}");
    assert!(ctx.is_poisoned());
    let next = ctx.synchronize();
    assert!(
        matches!(&next, Err(RocmError::DeviceLost { fault: named, .. }) if *named == fault),
        "got {next:?}"
    );
}

/// The status the report rows deliver as a queue error.
const QUEUE_FAULT: u32 = 0x1009;

/// Report a queue error to the context behind `poison`, through the callback ROCr calls for one.
fn report_queue_error(poison: &DevicePoison) {
    // The data holds one reference to the poison state, which the test never gives back.
    let data = poison.queue_callback_data();
    // SAFETY: `data` came from `queue_callback_data` and its reference is never released; the callback
    // does not read the queue pointer.
    unsafe {
        crate::queue::queue_error_callback(QUEUE_FAULT, std::ptr::null_mut(), data);
    }
}

/// [`report_queue_error`] on another thread, as soon as `inside_the_wait` says the caller's thread has
/// reached the wait the row is about.
fn report_queue_error_when(
    ctx: &RocmContext,
    inside_the_wait: impl Fn() -> bool + Send + 'static,
) -> std::thread::JoinHandle<()> {
    let poison = ctx.timeouts.device_poison();
    std::thread::spawn(move || {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(20);
        while !inside_the_wait() {
            assert!(
                std::time::Instant::now() < deadline,
                "the wait was never reached"
            );
            std::thread::yield_now();
        }
        report_queue_error(&poison);
    })
}

/// The report of a loss to [`QUEUE_FAULT`].
fn queue_loss(refused: Result<(), RocmError>) -> Box<InFlightReport> {
    let Err(RocmError::DeviceLost { fault, in_flight }) = refused else {
        panic!("got {refused:?}");
    };
    assert_eq!(
        fault,
        DeviceFault::QueueError(crate::HsaStatus { code: QUEUE_FAULT })
    );
    in_flight
}

/// An event capture for the rows that hold a log line. The visitor formats every field as
/// `name=value` through `Debug` (a `%` field's wrapper prints its `Display`), so the assertion reads the
/// same text a lane log would.
#[derive(Clone, Default)]
struct EventCapture(Arc<Mutex<Vec<String>>>);

struct EventFields<'a>(&'a mut String);

impl tracing::field::Visit for EventFields<'_> {
    fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
        use std::fmt::Write;
        let _ = write!(self.0, "{}={value:?} ", field.name());
    }
}

impl tracing::Subscriber for EventCapture {
    fn enabled(&self, _metadata: &tracing::Metadata<'_>) -> bool {
        true
    }

    fn new_span(&self, _span: &tracing::span::Attributes<'_>) -> tracing::span::Id {
        tracing::span::Id::from_u64(1)
    }

    fn record(&self, _span: &tracing::span::Id, _values: &tracing::span::Record<'_>) {}

    fn record_follows_from(&self, _span: &tracing::span::Id, _follows: &tracing::span::Id) {}

    fn enter(&self, _span: &tracing::span::Id) {}

    fn exit(&self, _span: &tracing::span::Id) {}

    fn event(&self, event: &tracing::Event<'_>) {
        let mut fields = String::new();
        event.record(&mut EventFields(&mut fields));
        self.0
            .lock()
            .unwrap()
            .push(format!("{} {fields}", event.metadata().level()));
    }
}

/// POOT-1659: the report of a lost device is logged where it is built, not where the error is returned,
/// so a caller that discards the error still leaves the loss in the lane log. This row drops the error,
/// as the context's own `Drop` does, and reads the captured line. Mutation: delete the `tracing::error!`
/// in `RocmContext::device_lost`; nothing is captured.
#[test]
fn a_lost_device_is_logged_with_its_report_even_when_the_error_is_dropped() {
    let session = fake_hsa::FakeSession::start(fake_hsa::CopyPlan::Deferred { polls: 0 }, []);
    let ctx = session.context(MemoryDomain::Local);
    let capture = EventCapture::default();
    let captured = Arc::clone(&capture.0);
    tracing::subscriber::with_default(capture, || {
        report_queue_error(&ctx.timeouts.device_poison());
        // The error is dropped, as a `Drop` that cannot report it does.
        drop(ctx.refusal("a call that dropped its error"));
    });
    let lines = captured.lock().unwrap();
    assert!(
        lines.iter().any(|line| line.starts_with("ERROR")
            && line.contains("the GPU device was lost")
            && line.contains("queue error")
            && line.contains("0 dispatches not proven complete")),
        "the loss was not logged: {lines:?}"
    );
}

/// POOT-1659: a fault arrives on an HSA thread and can land with no batch pending (after a wait
/// succeeded, or among upload copies). Every call the context then refuses names it, however many asked
/// before, and a report that compared no segment says nothing about segments. Mutations: in
/// `RocmContext::refusal`, build the loss only while a batch is pending, and answer `ContextPoisoned`
/// otherwise (the first call is red). Print the "no readable kernarg differs" clause whenever no segment
/// differs.
#[test]
fn a_fault_with_nothing_pending_is_named_by_every_refused_call() {
    let Some(ctx) = open_context_or_skip("a_fault_with_nothing_pending_is_named") else {
        return;
    };
    let (kernel, kernarg) = unexecuted_dispatch(&ctx);
    let block = one_packet_block(&ctx, &kernel, &kernarg);
    report_queue_error(&ctx.timeouts.device_poison());
    let write_index_before = write_index(&ctx);

    for refused in [
        ctx.synchronize(),
        ctx.synchronize(),
        ctx.dispatch(&kernel, &kernarg, &[], (1, 1, 1), (1, 1, 1)),
        ctx.enqueue_block(&block).map(drop),
    ] {
        let in_flight = queue_loss(refused);
        assert_eq!(in_flight.dispatches, 0, "{in_flight}");
        assert!(
            !in_flight.to_string().contains("kernarg"),
            "no segment was compared: {in_flight}"
        );
    }
    assert_eq!(
        write_index(&ctx),
        write_index_before,
        "a refused submission must not reserve a queue slot"
    );
}

/// POOT-1659: a loss that ends the wait for several pending batches is reported over all of them, built
/// once they are all abandoned. Two real batches sit behind a stalled queue slot; the fault is delivered
/// once the host is in the batch wait. Mutation: in `complete_pending`, give up on the newest batch alone
/// and abandon the earlier ones after the error is built; the report counts 1 dispatch, not 3.
#[test]
fn a_loss_while_waiting_reports_every_pending_submission() {
    let Some(ctx) = open_context_with_wait_bound_or_skip(
        "a_loss_while_waiting_reports_every_pending_submission",
        std::time::Duration::from_secs(30),
    ) else {
        return;
    };
    stall_the_queue(&ctx);
    let (kernel, kernarg) = unexecuted_dispatch(&ctx);
    let packet = prepared(&ctx, &kernel, &kernarg, &[], (1, 1, 1), (1, 1, 1));
    ctx.enqueue_block(&PacketBlock::new([packet.clone(), packet.clone()]))
        .expect("enqueue the older batch");
    ctx.enqueue_block(&PacketBlock::new([packet]))
        .expect("enqueue the newer batch");
    let waits = ctx.batch_waits();
    let reporter = report_queue_error_when(&ctx, move || waits.load(Ordering::SeqCst) == 1);

    let lost = ctx.synchronize();

    reporter.join().expect("report the fault");
    let in_flight = queue_loss(lost);
    assert_eq!(in_flight.dispatches, 3, "{in_flight}");
    assert_eq!(ctx.timeouts.abandoned().len(), 2);
}

/// POOT-1659: a loss that ends the publication of a chunked batch reports the whole batch: its first
/// chunk is published and may be running. A batch as long as the ring publishes its first half behind a
/// stalled slot and has no room for the second; the fault is delivered once both halves are reserved.
/// Mutation: in `enqueue`, abandon a batch that failed to publish without its block; the report counts 0
/// dispatches.
#[test]
fn a_loss_while_publishing_in_chunks_reports_every_dispatch() {
    let Some(ctx) = open_context_with_wait_bound_or_skip(
        "a_loss_while_publishing_in_chunks_reports_every_dispatch",
        std::time::Duration::from_secs(30),
    ) else {
        return;
    };
    let ring = ctx.queue_layout().size as usize;
    stall_the_queue(&ctx);
    let (kernel, kernarg) = unexecuted_dispatch(&ctx);
    let packet = prepared(&ctx, &kernel, &kernarg, &[], (1, 1, 1), (1, 1, 1));
    let batch = PacketBlock::new(vec![packet; ring]);
    let queue = ctx.queue as usize;
    let add_write_index = ctx.hsa.funcs.hsa_queue_add_write_index_relaxed;
    let both_chunks_reserved = write_index(&ctx) + ring as u64;
    let reporter = report_queue_error_when(&ctx, move || {
        // SAFETY: `queue` is the context's queue, alive until after this thread is joined; adding 0
        // only reads the index, which any thread may do.
        let reserved = unsafe { add_write_index(queue as *const _, 0) };
        reserved >= both_chunks_reserved
    });

    let lost = ctx.enqueue_block(&batch).map(drop);

    reporter.join().expect("report the fault");
    let in_flight = queue_loss(lost);
    assert_eq!(in_flight.dispatches, ring, "{in_flight}");
    assert_eq!(ctx.timeouts.abandoned().len(), 1);
}

/// POOT-1659: a report lists each differing segment and each `(kernel, slot, buffer)` on the faulting
/// page once, however many dispatches bind it, and says how many it left out. Nine `add` kernargs, each
/// with its first pointer zeroed, are replayed twice behind a stalled slot, and one dispatch binds the
/// output buffer in nine slots. The fault is recorded as the system event handler records one, in the
/// output buffer's page. The list bounds the report's `Debug` text too, which is what an `unwrap` panic
/// prints: the ninth segment is nowhere in it. Mutations: drop either `seen` check of
/// `add_changed_kernarg` or `add_fault_page_binding`; drop either count of the entries past the list; keep
/// the builder's sets in `InFlightReport`.
#[test]
fn a_long_report_lists_each_finding_once_and_counts_the_rest() {
    let Some(ctx) = open_context_or_skip("a_long_report_lists_each_finding_once") else {
        return;
    };
    let body = poot_kernel_ir::fixtures::add_kernel();
    let (module, compiled) = compile_and_load(&ctx, "add", &body);
    let add = ctx
        .lookup_kernel(&module, compiled.entry_point())
        .expect("lookup add");
    let [a, b, out] = [(); 3].map(|()| {
        ctx.upload_f32(&[1.0; 4], BufferRole::Input)
            .expect("upload")
    });
    let kernargs: Vec<BoundKernarg> = (0..9)
        .map(|_| {
            let kernarg = ctx
                .bind_kernarg(
                    &add,
                    &[
                        KernargSlot::at_base(&a, 4),
                        KernargSlot::at_base(&b, 4),
                        KernargSlot::at_base(&out, 4),
                    ],
                )
                .expect("bind add");
            ctx.write_raw_bytes(kernarg.kernarg(), 0, &0u64.to_le_bytes())
                .expect("overwrite the first pointer");
            kernarg
        })
        .collect();
    let adds = PacketBlock::new(kernargs.iter().map(|kernarg| {
        prepared(
            &ctx,
            &add,
            kernarg,
            &[ElementKind::F32; 3],
            (4, 1, 1),
            (4, 1, 1),
        )
    }));
    let unlisted_segment = kernargs[8].kernarg().device_ptr().to_string();
    let wide = KernelHandle::for_test(0, 9 * 16, 0, 0, &[]);
    let wide_kernarg = ctx
        .bind_kernarg(&wide, &[KernargSlot::at_base(&out, 4); 9])
        .expect("bind the nine-slot kernarg");
    stall_the_queue(&ctx);
    for _ in 0..2 {
        ctx.enqueue_block(&adds).expect("enqueue the recording");
    }
    ctx.enqueue_block(&one_packet_block(&ctx, &wide, &wide_kernarg))
        .expect("enqueue the nine-slot dispatch");
    ctx.timeouts
        .device_poison()
        .downgrade()
        .upgrade()
        .expect("the context holds the poison state")
        .lose(DeviceFault::MemoryFault {
            address: out.device_ptr(),
            reason_mask: 0,
        });

    let lost = ctx.synchronize();

    let Err(RocmError::DeviceLost { in_flight, .. }) = lost else {
        panic!("got {lost:?}");
    };
    assert_eq!(in_flight.dispatches, 19, "{in_flight}");
    assert_eq!(
        (
            in_flight.changed_kernargs.len(),
            in_flight.unlisted_changed_kernargs
        ),
        (8, 1),
        "nine segments differ: {in_flight}"
    );
    let listed: Vec<(&str, usize)> = in_flight
        .bound_fault_page
        .iter()
        .map(|binding| (binding.kernel.as_str(), binding.slot))
        .collect();
    let expected: Vec<(&str, usize)> = std::iter::once(("add.kd", 2))
        .chain((0..7).map(|slot| ("kernel.kd", slot)))
        .collect();
    assert_eq!(listed, expected, "{in_flight}");
    assert_eq!(in_flight.unlisted_fault_page_bindings, 2, "{in_flight}");
    let text = in_flight.to_string();
    for clause in [
        "; 1 more differing kernarg segments not listed",
        "; 2 more bindings of the fault page not listed",
    ] {
        assert!(text.contains(clause), "{clause:?} is missing from {text}");
    }
    let debug = format!("{in_flight:?}");
    assert!(
        !debug.contains(&unlisted_segment),
        "the unlisted segment {unlisted_segment} is printed in {debug}"
    );
}

/// SC-d (ROCm): the integer `Rvalue::VectorLoad` fixtures, compiled for the live device through the production path
/// and dispatched, read what scalar loads of the same words read. The first fixture is one `u32x4` load per thread;
/// the second reads one param as `u32x4`, `u32x2` and scalar. Mutation (kept out of the tree): in
/// `emit_vector_load`'s pointer arm, load `<2 x i32>` at the element index and again at the index plus one in place
/// of the `<4 x i32>`; the lanes of every other word are wrong and this row goes red.
#[test]
fn u32x4_vector_load_matches_scalar_loads_on_rocm() {
    let Some(ctx) = open_context_or_skip("u32x4_vector_load_matches_scalar_loads_on_rocm") else {
        return;
    };
    for case in poot_kernel_ir::test_support::vector_load_cases() {
        let name = case.body.name.clone();
        let (module, compiled) = compile_and_load(&ctx, &name, &case.body);
        let kernel = ctx
            .lookup_kernel(&module, compiled.entry_point())
            .unwrap_or_else(|e| panic!("lookup {name}: {e}"));
        let input = ctx
            .allocate(BufferRole::Input, BufferStorage::i32(), case.input.len())
            .expect("allocate input");
        let bytes: Vec<u8> = case.input.iter().flat_map(|w| w.to_le_bytes()).collect();
        write_host_bytes(&ctx, &input, 0, &bytes).expect("write input");
        let output = ctx
            .allocate(BufferRole::Output, BufferStorage::i32(), case.want.len())
            .expect("allocate output");
        let kernarg = ctx
            .bind_kernarg(
                &kernel,
                &[
                    KernargSlot::at_base(&input, case.input.len() as u64),
                    KernargSlot::at_base(&output, case.want.len() as u64),
                ],
            )
            .expect("bind kernarg");
        let threads = poot_kernel_ir::test_support::VECTOR_LOAD_THREADS;
        ctx.dispatch(
            &kernel,
            &kernarg,
            &[ElementKind::I32, ElementKind::I32],
            (threads, 1, 1),
            (threads, 1, 1),
        )
        .unwrap_or_else(|e| panic!("{name}: {e}"));
        let mut raw = vec![0u8; case.want.len() * 4];
        ctx.read_bytes(&output, &mut raw).expect("read output");
        let got: Vec<u32> = raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|word| u32::from_le_bytes(*word))
            .collect();
        assert_eq!(got, case.want, "{name}");
    }
}

/// SC-4 (ROCm): the `Rvalue::SubgroupShuffleXor` fixtures, compiled for the live device through the production path
/// and dispatched at 128 lanes, store what the interpreter does: lane `LocalX` receives the value of lane
/// `LocalX ^ mask` (`ds_bpermute` at the wave lane id xor the mask). Mutation (kept out of the tree): in
/// `emit_subgroup_shuffle_xor`'s AMDGPU arm, take the source lane `lane ^ (mask << 1)`; every received value is the
/// wrong lane's and this row goes red.
#[test]
fn subgroup_shuffle_xor_matches_the_interpreter_on_rocm() {
    use poot_kernel_ir::Ty;
    use poot_kernel_ir::test_support::{
        SHUFFLE_MASKS, subgroup_shuffle_xor_expected, subgroup_shuffle_xor_kernel,
    };
    const THREADS: u32 = 512;
    const WORKGROUP: u32 = 128;
    let Some(ctx) = open_context_or_skip("subgroup_shuffle_xor_matches_the_interpreter_on_rocm")
    else {
        return;
    };
    for ty in [Ty::U32, Ty::F32] {
        let body = subgroup_shuffle_xor_kernel(ty.clone(), WORKGROUP);
        let name = body.name.clone();
        let (module, compiled) = compile_and_load(&ctx, &name, &body);
        let kernel = ctx
            .lookup_kernel(&module, compiled.entry_point())
            .unwrap_or_else(|e| panic!("lookup {name}: {e}"));
        let words = THREADS as usize * SHUFFLE_MASKS.len();
        let (storage, element) = match ty {
            Ty::U32 => (BufferStorage::i32(), ElementKind::I32),
            _ => (BufferStorage::f32(), ElementKind::F32),
        };
        let output = ctx
            .allocate(BufferRole::Output, storage, words)
            .expect("allocate output");
        let kernarg = ctx
            .bind_kernarg(&kernel, &[KernargSlot::at_base(&output, words as u64)])
            .expect("bind kernarg");
        ctx.dispatch(
            &kernel,
            &kernarg,
            &[element],
            (THREADS, 1, 1),
            (WORKGROUP, 1, 1),
        )
        .unwrap_or_else(|e| panic!("{name}: {e}"));
        let mut raw = vec![0u8; words * 4];
        ctx.read_bytes(&output, &mut raw).expect("read output");
        let got: Vec<u32> = raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|word| u32::from_le_bytes(*word))
            .collect();
        assert_eq!(got, subgroup_shuffle_xor_expected(&ty, THREADS), "{name}");
    }
}

/// POOT-1673: `await_below_one` treats `0` as `Completed` and any negative value as
/// `SignaledError(value)` on both the spin-poll and blocked-wait paths, matching `hsa_ext_amd.h`'s
/// asynchronous error contract for `hsa_amd_memory_async_copy`. Mutation: revert `value == 0` /
/// `value < 0` to `value < 1`; both assertions read `Awaited::Completed` and go red.
#[test]
fn completion_wait_policy_reports_negative_signal_as_error() {
    let spin_err = await_below_one(
        std::time::Duration::from_secs(5),
        std::time::Duration::from_millis(50),
        || -1,
        || panic!("a negative signal seen during spinning must not reach the blocked wait"),
        || false,
    );
    assert_eq!(spin_err, Awaited::SignaledError(-1));

    let blocked_err = await_below_one(
        std::time::Duration::from_secs(5),
        std::time::Duration::ZERO,
        || panic!("an expired spin window must not poll"),
        || -3,
        || false,
    );
    assert_eq!(blocked_err, Awaited::SignaledError(-3));
}

/// POOT-1673: AQL packet publication sets `SCACQUIRE = SYSTEM` on the first packet of a batch and
/// `SCRELEASE = SYSTEM` on the last packet so host writes and `hsa_amd_memory_async_copy` transfers
/// (which may run on SDMA outside GPU cache coherency per `hsa_ext_amd.h`) are visible across
/// batch boundaries, while interior packet edges stay at `AGENT` scope. Mutation: publish every
/// packet with `AGENT` acquire and release scope; the boundary assertions go red.
#[test]
fn ring_writer_sets_system_scope_fences_at_batch_boundaries() {
    let acquire_scope =
        |header: u16| (header >> bindings::HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE) & 0x3;
    let release_scope =
        |header: u16| (header >> bindings::HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE) & 0x3;
    let barrier = |header: u16| (header >> bindings::HSA_PACKET_HEADER_BARRIER) & 0x1;

    let kernel = KernelHandle::for_test(0x1111_2222_3333_4444, 16, 32, 64, &[]);

    // Single-packet batch: packet 0 is both first and last -> SYSTEM acquire and SYSTEM release.
    let single = [synthetic_packet(&kernel, 0x55u8 as *mut c_void)];
    let mut ring = synthetic_ring(1);
    let mut writer = AqlRingWriter {
        packets: &single,
        completion: bindings::hsa_signal_t { handle: 7 },
        dispatch_signals: &[],
        ring: ring.as_mut_ptr(),
    };
    writer.write_body(0, 0, true);
    writer.publish_header(0, 0);
    assert_eq!(barrier(ring[0].header), 1);
    assert_eq!(
        acquire_scope(ring[0].header),
        bindings::HSA_FENCE_SCOPE_SYSTEM
    );
    assert_eq!(
        release_scope(ring[0].header),
        bindings::HSA_FENCE_SCOPE_SYSTEM
    );

    // Three-packet batch: SYSTEM acquire on 0, AGENT inside, SYSTEM release on 2.
    let triple = [synthetic_packet(&kernel, 0x55u8 as *mut c_void); 3];
    let mut ring = synthetic_ring(3);
    let mut writer = AqlRingWriter {
        packets: &triple,
        completion: bindings::hsa_signal_t { handle: 9 },
        dispatch_signals: &[],
        ring: ring.as_mut_ptr(),
    };
    for i in 0..3 {
        writer.write_body(i, i as u64, i == 2);
        writer.publish_header(i, i as u64);
    }
    assert_eq!(
        (acquire_scope(ring[0].header), release_scope(ring[0].header)),
        (
            bindings::HSA_FENCE_SCOPE_SYSTEM,
            bindings::HSA_FENCE_SCOPE_AGENT
        )
    );
    assert_eq!(
        (acquire_scope(ring[1].header), release_scope(ring[1].header)),
        (
            bindings::HSA_FENCE_SCOPE_AGENT,
            bindings::HSA_FENCE_SCOPE_AGENT
        )
    );
    assert_eq!(
        (acquire_scope(ring[2].header), release_scope(ring[2].header)),
        (
            bindings::HSA_FENCE_SCOPE_AGENT,
            bindings::HSA_FENCE_SCOPE_SYSTEM
        )
    );
}

/// POOT-1673 Acceptance 1 (model-free): for allocations the host cannot address (both `Pool::Coarse`
/// and `Pool::Fine` under `UploadStrategy::Dma`, e.g. a discrete GPU's kernarg pool), a zero-fill
/// copy that completes late (after several signal polls) MUST be proven complete before `allocate`
/// returns, leaving zero pending copies and all-zero memory before any subsequent write or first
/// use, including multi-chunk allocations larger than `ZERO_CHUNK_BYTES * 4`.
/// Mutation: return from `zero_fill_dma` without awaiting `in_flight` signals; the pool allocation
/// still holds dirty `0xA5` bytes and pending copies remain in flight (red).
#[test]
fn non_host_addressable_allocation_waits_for_late_zero_copy_before_first_use() {
    let session = fake_hsa::FakeSession::start(fake_hsa::CopyPlan::Deferred { polls: 5 }, []);
    let ctx = session.context(MemoryDomain::Local);
    assert_eq!(ctx.upload_strategy(), UploadStrategy::Dma);

    // 1. Coarse pool allocation: dirty 0xA5 memory must be fully zeroed and have 0 pending copies
    //    the instant `allocate` returns.
    let activation = ctx
        .allocate(BufferRole::Activation, BufferStorage::i32(), 64)
        .expect("coarse allocate");
    session.with_state(|state| {
        assert_eq!(
            state.pending_copy_count(),
            0,
            "zero_fill must not return while a zero copy is still pending"
        );
        let bytes = state
            .allocation_bytes(activation.alloc.ptr)
            .expect("coarse allocation live");
        assert!(
            bytes.iter().all(|&b| b == 0),
            "coarse allocation must already be all zero on return (first non-zero: {:?})",
            bytes.iter().position(|&b| b != 0)
        );
    });

    // 2. Non-host-addressable fine pool (`Pool::Fine` under `UploadStrategy::Dma`, discrete GPU
    //    kernarg): zeroing completes before `bind_kernarg` submits its pointer copy, so no late
    //    zero can clobber the bound pointers.
    let kernel = KernelHandle::for_test(0, 64, 0, 0, &[]);
    let bound = ctx
        .bind_kernarg(&kernel, &[KernargSlot::at_base(&activation, 64)])
        .expect("bind_kernarg under Dma");
    ctx.drain_uploads("test").expect("drain kernarg write");
    session.with_state(|state| {
        assert_eq!(state.pending_copy_count(), 0);
        let bytes = state
            .allocation_bytes(bound.kernarg().alloc.ptr)
            .expect("kernarg live");
        assert_eq!(
            &bytes[..bound.written().len()],
            bound.written(),
            "bound kernarg pointers must not be clobbered by a late zero fill"
        );
        assert!(
            bytes[bound.written().len()..].iter().all(|&b| b == 0),
            "kernarg tail beyond written slots must be zero"
        );
    });

    // 3. Multi-chunk allocation exceeding `ZERO_CHUNK_BYTES * 4` (pipelining + odd final chunk).
    let multi_bytes = crate::upload::ZERO_CHUNK_BYTES * 5 + 12;
    let large = ctx
        .allocate(BufferRole::State, BufferStorage::i32(), multi_bytes / 4)
        .expect("multi-chunk allocate");
    session.with_state(|state| {
        assert_eq!(state.pending_copy_count(), 0);
        let bytes = state
            .allocation_bytes(large.alloc.ptr)
            .expect("large allocation live");
        assert!(
            bytes.iter().all(|&b| b == 0),
            "every chunk of a multi-chunk allocation must be zeroed before return"
        );
    });

    drop((large, bound, activation, ctx));
}

/// POOT-1673 Acceptance 2 (model-free, synchronous copy error): when `hsa_amd_memory_async_copy`
/// returns `HSA_STATUS_ERROR` (`0x1000`), `allocate` fails with that exact typed cause and does
/// NOT free/recycle the backing allocation, does NOT destroy the uncertain signal, and does NOT
/// unlock the pinned zero source, for both `Pool::Coarse` and `Pool::Fine` under `Dma`.
/// Mutation: destroy `signal` in `dma_copy_begin` and do not abandon/poison on non-success copy
/// status; `hsa_amd_memory_pool_free` is called immediately (memory recycled) and the row goes red.
#[test]
fn a_synchronous_zero_copy_error_fails_allocation_with_cause_and_quarantines_memory() {
    for role in [BufferRole::Activation, BufferRole::Meta] {
        let session =
            fake_hsa::FakeSession::start(fake_hsa::CopyPlan::SyncError { status: 0x1000 }, []);
        let ctx = session.context(MemoryDomain::Local);
        let err = ctx
            .allocate(role, BufferStorage::i32(), 64)
            .err()
            .expect("failing zero copy must fail the allocation");
        assert!(
            matches!(err, RocmError::Driver(HsaStatus { code: 0x1000 })),
            "{role:?}: expected Driver(0x1000), got {err:?}"
        );
        assert!(
            ctx.is_poisoned(),
            "{role:?}: uncertain copy failure must poison the context"
        );
        assert_eq!(
            ctx.hsa.memory.total_live_bytes(),
            256,
            "{role:?}: quarantined allocation must stay charged as live"
        );
        session.with_state(|state| {
            assert_eq!(state.allocated_ptrs.len(), 1);
            assert!(
                state.freed_ptrs.is_empty(),
                "{role:?}: memory that a failed fill may still write must never be freed/recycled"
            );
            assert!(
                state.destroyed_signals.is_empty(),
                "{role:?}: signal of an uncertain copy must not be destroyed"
            );
            assert!(
                state.unlocked_ptrs.is_empty(),
                "{role:?}: pinned zero source of an uncertain copy must not be unlocked"
            );
        });
        // A later non-host-addressable allocation is refused before allocating fresh VRAM.
        let refused = ctx.allocate(role, BufferStorage::i32(), 64).err();
        assert!(
            matches!(refused, Some(RocmError::ContextPoisoned { op: "allocate" })),
            "{role:?}: later allocation on poisoned context must be refused, got {refused:?}"
        );
        session.with_state(|state| {
            assert_eq!(
                state.allocated_ptrs.len(),
                1,
                "refused allocation must not call hsa_amd_memory_pool_allocate"
            );
        });
        drop(ctx);
        session.with_state(|state| {
            assert!(
                state.freed_ptrs.is_empty(),
                "{role:?}: dropping the poisoned context must not free the quarantined allocation"
            );
            assert!(
                state.unlocked_ptrs.is_empty(),
                "{role:?}: dropping the poisoned context must not unlock the abandoned zero source"
            );
        });
    }

    // Multi-chunk failure: chunk 0 is still in flight when chunk 1 fails synchronously with 0x1000;
    // both signals, the shared zero source and the backing allocation must be quarantined.
    let session = fake_hsa::FakeSession::start(
        fake_hsa::CopyPlan::Deferred { polls: 5 },
        [
            fake_hsa::CopyPlan::Deferred { polls: 5 },
            fake_hsa::CopyPlan::SyncError { status: 0x1000 },
        ],
    );
    let ctx = session.context(MemoryDomain::Local);
    let two_chunks_elems = (crate::upload::ZERO_CHUNK_BYTES + 64) / 4;
    let err = ctx
        .allocate(
            BufferRole::Activation,
            BufferStorage::i32(),
            two_chunks_elems,
        )
        .err()
        .expect("second chunk 0x1000 must fail the allocation");
    assert!(matches!(err, RocmError::Driver(HsaStatus { code: 0x1000 })));
    assert!(ctx.is_poisoned());
    assert_eq!(
        ctx.hsa.memory.total_live_bytes(),
        (two_chunks_elems * 4) as u64
    );
    session.with_state(|state| {
        assert_eq!(state.copy_calls, 2);
        assert!(state.freed_ptrs.is_empty());
        assert!(state.destroyed_signals.is_empty());
        assert!(state.unlocked_ptrs.is_empty());
    });
    drop(ctx);
}

/// POOT-1673 Acceptance 2 (model-free, asynchronous negative-signal error): when
/// `hsa_amd_memory_async_copy` reports an asynchronous error by setting `completion_signal` to a
/// negative value (`hsa_ext_amd.h`), `allocate` fails with `RocmError::AsyncSignalError` and
/// quarantines the backing allocation, signal and zero source instead of treating `< 1` as success
/// or recycling the memory.
/// Mutation: treat any signal value `< 1` as `Awaited::Completed` in `await_below_one`; `allocate`
/// returns `Ok(buf)` with dirty `0xA5` bytes and this row goes red.
#[test]
fn an_asynchronous_negative_signal_fails_allocation_with_cause_and_quarantines_memory() {
    let session = fake_hsa::FakeSession::start(
        fake_hsa::CopyPlan::AsyncError {
            polls: 3,
            signal_value: -1,
        },
        [],
    );
    let ctx = session.context(MemoryDomain::Local);
    let err = ctx
        .allocate(BufferRole::State, BufferStorage::i32(), 64)
        .err()
        .expect("negative async signal must fail the allocation");
    assert!(
        matches!(
            err,
            RocmError::AsyncSignalError {
                op: "zero_fill",
                signal_value: -1
            }
        ),
        "expected AsyncSignalError(-1), got {err:?}"
    );
    assert!(ctx.is_poisoned());
    assert_eq!(ctx.hsa.memory.total_live_bytes(), 256);
    session.with_state(|state| {
        assert_eq!(state.allocated_ptrs.len(), 1);
        assert!(
            state.freed_ptrs.is_empty(),
            "memory whose zero copy reported an async error must not be freed"
        );
        assert!(
            state.destroyed_signals.is_empty(),
            "errored completion signal must not be destroyed"
        );
        assert!(
            state.unlocked_ptrs.is_empty(),
            "pinned zero source must not be unlocked after an async copy error"
        );
    });
    drop(ctx);
}

/// POOT-1673 async-copy audit (model-free): every other `hsa_amd_memory_async_copy` path
/// (`ring_write` + `drain_uploads` and `dma_download` -> `dma_copy`) treats both synchronous copy
/// errors and negative completion signals as failures, poisons the context, and prevents the
/// destination/source buffer and staging memory from being freed while a copy may still run.
#[test]
fn a_failing_async_copy_fails_ring_write_and_dma_download_without_freeing_memory() {
    // 1. `ring_write` synchronous copy error (`0x1000`):
    {
        let session = fake_hsa::FakeSession::start(
            fake_hsa::CopyPlan::Deferred { polls: 1 },
            [
                fake_hsa::CopyPlan::Deferred { polls: 1 }, // allocate zero_fill
                fake_hsa::CopyPlan::SyncError { status: 0x1000 }, // ring_write
            ],
        );
        let ctx = session.context(MemoryDomain::Local);
        let buf = ctx
            .allocate(BufferRole::Weight, BufferStorage::i32(), 16)
            .expect("allocate");
        let err =
            write_host_bytes(&ctx, &buf, 0, &[1u8; 64]).expect_err("failing ring_write must fail");
        assert!(matches!(err, RocmError::Driver(HsaStatus { code: 0x1000 })));
        assert!(ctx.is_poisoned());
        drop(buf);
        session.with_state(|state| {
            assert!(
                state.freed_ptrs.is_empty(),
                "dropping destination buffer after failed ring_write must not free it"
            );
        });
        drop(ctx);
    }

    // 2. `ring_write` asynchronous negative signal (`-2`) observed on `drain_uploads`:
    {
        let session = fake_hsa::FakeSession::start(
            fake_hsa::CopyPlan::Deferred { polls: 1 },
            [
                fake_hsa::CopyPlan::Deferred { polls: 1 }, // allocate zero_fill
                fake_hsa::CopyPlan::AsyncError {
                    polls: 2,
                    signal_value: -2,
                }, // ring_write
            ],
        );
        let ctx = session.context(MemoryDomain::Local);
        let buf = ctx
            .allocate(BufferRole::Weight, BufferStorage::i32(), 16)
            .expect("allocate");
        write_host_bytes(&ctx, &buf, 0, &[2u8; 64]).expect("ring_write submits");
        let err = ctx
            .drain_uploads("test")
            .expect_err("negative async copy signal must fail drain_uploads");
        assert!(matches!(
            err,
            RocmError::AsyncSignalError {
                op: "test",
                signal_value: -2
            }
        ));
        assert!(ctx.is_poisoned());
        drop(buf);
        session.with_state(|state| {
            assert!(
                state.freed_ptrs.is_empty(),
                "dropping destination buffer after negative async copy signal must not free it"
            );
        });
        drop(ctx);
    }

    // 3. `dma_download` (`read_bytes`) asynchronous negative signal (`-5`):
    {
        let session = fake_hsa::FakeSession::start(
            fake_hsa::CopyPlan::Deferred { polls: 1 },
            [
                fake_hsa::CopyPlan::Deferred { polls: 1 }, // allocate zero_fill
                fake_hsa::CopyPlan::AsyncError {
                    polls: 2,
                    signal_value: -5,
                }, // dma_download
            ],
        );
        let ctx = session.context(MemoryDomain::Local);
        let buf = ctx
            .allocate(BufferRole::Weight, BufferStorage::i32(), 16)
            .expect("allocate");
        let mut out = [0xEEu8; 64];
        let err = ctx
            .read_bytes(&buf, &mut out)
            .expect_err("negative signal must fail read_bytes");
        assert!(matches!(
            err,
            RocmError::AsyncSignalError {
                op: "dma_copy",
                signal_value: -5
            }
        ));
        assert!(
            out.iter().all(|&b| b == 0xEE),
            "caller read buffer must remain untouched on failed dma_download"
        );
        assert!(ctx.is_poisoned());
        drop(buf);
        session.with_state(|state| {
            assert!(
                state.freed_ptrs.is_empty(),
                "dropping source buffer after negative dma_download signal must not free it"
            );
        });
        drop(ctx);
    }
}

/// An `hsa_amd_memory_async_copy` that always fails with `HSA_STATUS_ERROR` (`0x1000`), for the
/// live-device quarantine test.
unsafe extern "C" fn failing_async_copy(
    _dst: *mut c_void,
    _dst_agent: bindings::hsa_agent_t,
    _src: *const c_void,
    _src_agent: bindings::hsa_agent_t,
    _size: usize,
    _num_dep_signals: u32,
    _dep_signals: *const bindings::hsa_signal_t,
    _completion_signal: bindings::hsa_signal_t,
) -> bindings::hsa_status_t {
    0x1000
}

/// POOT-1673 Acceptance 2 (live ROCm): on a live `RocmContext`, a failing zero copy (`0x1000`) on a
/// coarse-pool allocation fails `allocate` with `RocmError::Driver(HsaStatus { code: 0x1000 })`,
/// poisons the context, and leaves the allocated bytes charged as live (never freed back to the
/// HSA pool).
#[test]
fn a_coarse_allocation_failing_zero_copy_preserves_cause_and_never_recycles_memory() {
    let Some(mut ctx) = open_context_or_skip(
        "a_coarse_allocation_failing_zero_copy_preserves_cause_and_never_recycles_memory",
    ) else {
        return;
    };
    Arc::get_mut(&mut ctx.hsa)
        .expect("a context that has allocated nothing is its runtime's only owner")
        .hsa
        .funcs
        .hsa_amd_memory_async_copy = failing_async_copy;
    let err = ctx
        .allocate(BufferRole::Activation, BufferStorage::i32(), 64)
        .err()
        .expect("failing zero copy must fail coarse allocation");
    assert!(
        matches!(err, RocmError::Driver(HsaStatus { code: 0x1000 })),
        "expected Driver(0x1000), got {err:?}"
    );
    assert!(ctx.is_poisoned());
    assert_eq!(
        ctx.hsa.memory.total_live_bytes(),
        256,
        "failed coarse allocation must remain quarantined (live) and not be freed back to the pool"
    );
}

/// POOT-1748 (P2-01, SC-001): `RocmContext::write_with` on a host-mapped fine-pool allocation
/// synchronizes the queue before invoking `fill` and refuses re-entrant writes/reads on the same
/// allocation (including via cloned handles) with `RocmError::ReentrantBufferAccess`. A panic
/// inside `fill` releases the borrow guard cleanly so later writes succeed.
///
/// Mutation 1: remove `self.synchronize()?` from `write_with`'s host-mapped branch -> `queue_read_polls`
/// is 0 when `fill` runs and the sync assertion goes red.
/// Mutation 2: remove `try_lock_host_write` -> re-entrant `write_with` succeeds (creating aliasing
/// `&mut [u8]`) instead of returning `Err(ReentrantBufferAccess)` and the guard assertion goes red.
#[test]
fn host_mapped_write_with_synchronizes_and_refuses_reentrant_aliasing() {
    let session = fake_hsa::FakeSession::start(fake_hsa::CopyPlan::Deferred { polls: 0 }, []);
    let ctx = session.context(MemoryDomain::Host);
    assert_eq!(ctx.upload_strategy(), UploadStrategy::HostWrite);
    let buf = ctx
        .allocate(BufferRole::Input, BufferStorage::f32(), 4)
        .expect("allocate fine-pool buffer");
    let cloned = buf.clone();

    let mut observed_polls_before_fill = 0usize;
    let mut reentrant_same = None;
    let mut reentrant_clone = None;
    let mut reentrant_read = None;

    ctx.write_with(&buf, 0, 16, &mut |_range, out| {
        observed_polls_before_fill = session.with_state(|state| state.queue_read_polls);
        reentrant_same = Some(ctx.write_with(&buf, 0, 16, &mut |_, inner| inner.fill(0xAA)));
        reentrant_clone = Some(ctx.write_with(&cloned, 0, 16, &mut |_, inner| inner.fill(0xBB)));
        let mut scratch = [0u8; 16];
        reentrant_read = Some(ctx.read_bytes(&buf, &mut scratch));
        out.fill(0x42);
    })
    .expect("outer host-mapped write_with succeeds");

    assert!(
        observed_polls_before_fill >= 1,
        "host-mapped write_with must synchronize the queue before calling fill"
    );
    assert!(
        matches!(
            reentrant_same,
            Some(Err(RocmError::ReentrantBufferAccess { op: "write_with" }))
        ),
        "re-entrant write_with on the same handle must be refused: {reentrant_same:?}"
    );
    assert!(
        matches!(
            reentrant_clone,
            Some(Err(RocmError::ReentrantBufferAccess { op: "write_with" }))
        ),
        "re-entrant write_with on a cloned handle must be refused: {reentrant_clone:?}"
    );
    assert!(
        matches!(
            reentrant_read,
            Some(Err(RocmError::ReentrantBufferAccess { op: "read_bytes" }))
        ),
        "re-entrant read_bytes during active write_with must be refused: {reentrant_read:?}"
    );

    let mut read_back = [0u8; 16];
    ctx.read_bytes(&buf, &mut read_back)
        .expect("read_bytes after write_with");
    assert_eq!(read_back, [0x42; 16]);

    // A panic inside `fill` must release the RAII write guard so a subsequent write succeeds.
    let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = ctx.write_with(&buf, 0, 16, &mut |_, _| {
            panic!("simulated fill failure");
        });
    }));
    assert!(panicked.is_err());

    ctx.write_with(&buf, 0, 16, &mut |_, out| out.fill(0x99))
        .expect("guard must be released after panic unwind");
    ctx.read_bytes(&buf, &mut read_back)
        .expect("read_bytes after recovery");
    assert_eq!(read_back, [0x99; 16]);
}

/// POOT-1748 (P2-06, SC-003): an early `?` return after `hsa_queue_create` (such as a failing
/// `agent_limits` query) must destroy the live queue BEFORE `TimeoutLeaks::drop` releases
/// `callback_data`'s `Arc<PoisonState>`, so the queue can never hold a dangling callback pointer.
///
/// Mutation: omit `QueueInitGuard` in `run_with_guarded_queue` (or disarm it before `after_create`);
/// the early error skips `destroy_queue` while `PoisonState` drops to strong count 0 and this row
/// goes red.
#[test]
fn early_init_error_destroys_queue_before_releasing_callback_state() {
    let timeouts = TimeoutLeaks::default();
    let weak_poison = timeouts.device_poison().downgrade();
    let sentinel = std::ptr::NonNull::<hsa_queue_t>::dangling().as_ptr();
    let destroyed = std::cell::Cell::new(0usize);
    let strong_during_destroy = std::cell::Cell::new(0usize);

    let err = crate::transfer::run_with_guarded_queue(
        timeouts,
        |_callback_data| Ok(sentinel),
        |queue| {
            assert_eq!(queue, sentinel);
            strong_during_destroy.set(weak_poison.strong_count());
            destroyed.set(destroyed.get() + 1);
        },
        |_queue| -> Result<(), RocmError> {
            Err(RocmError::AgentEnum(
                MissingAgentResource::GroupSegmentRegion,
            ))
        },
    )
    .err()
    .expect("failing post-create step must return an error");

    assert!(matches!(
        err,
        RocmError::AgentEnum(MissingAgentResource::GroupSegmentRegion)
    ));
    assert_eq!(
        destroyed.get(),
        1,
        "early error after queue creation must destroy the queue exactly once"
    );
    assert!(
        strong_during_destroy.get() >= 1,
        "PoisonState must stay alive while the queue is destroyed (observed strong_count={})",
        strong_during_destroy.get()
    );
    assert_eq!(
        weak_poison.strong_count(),
        0,
        "TimeoutLeaks must release callback_data once the queue is destroyed"
    );
}

/// POOT-1748 (P2-26, SC-003): when `ResourceOwner::free_memory` intentionally leaks an allocation
/// (returning `false` because `await_uploads()` failed), `RocmAlloc::drop` must NOT drop its
/// `AllocGuard`, keeping leaked VRAM charged in `MemoryCounters`.
///
/// Mutation: ignore the `bool` returned by `free_memory` in `RocmAlloc::drop` and unconditionally
/// drop `self.guard`; `live_bytes` drops to 0 on the leaked allocation and this row goes red.
#[test]
fn leaked_free_memory_keeps_alloc_guard_charged_as_live() {
    struct ConfigurableOwner {
        free_succeeds: bool,
        free_calls: Arc<std::sync::atomic::AtomicUsize>,
    }

    impl ResourceOwner for ConfigurableOwner {
        fn free_memory(&self, _ptr: *mut c_void) -> bool {
            self.free_calls.fetch_add(1, Ordering::Relaxed);
            self.free_succeeds
        }
        fn destroy_reader(&self, _reader: bindings::hsa_code_object_reader_t) {}
        fn destroy_executable(&self, _executable: bindings::hsa_executable_t) {}
    }

    for free_succeeds in [false, true] {
        let free_calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let owner: Arc<dyn ResourceOwner> = Arc::new(ConfigurableOwner {
            free_succeeds,
            free_calls: Arc::clone(&free_calls),
        });
        let memory = MemoryCounters::new();
        let buffer = mock_buffer_sharing_with(0x1234, owner, DevicePoison::default(), &memory);
        assert_eq!(memory.snapshot(BufferRole::Activation).live_bytes, 4);
        drop(buffer);
        assert_eq!(free_calls.load(Ordering::Relaxed), 1);
        let expected_live = if free_succeeds { 0 } else { 4 };
        assert_eq!(
            memory.snapshot(BufferRole::Activation).live_bytes,
            expected_live,
            "free_succeeds={free_succeeds}"
        );
    }
}

/// POOT-1659 (model-free): a timeout observed during `RocmContext::drop` (either in
/// `complete_pending("drop")` or in `drain_uploads("drop")`) must emit an `ERROR` tracing line
/// carrying the in-flight diagnostic report (dispatches not proven complete, kernels, changed
/// kernargs) instead of being discarded silently. A drop-time `DeviceFault` logs once (not
/// duplicated by `log_drop_failure`), and a healthy drop logs no error.
///
/// Mutation: remove `self.log_drop_failure(...)` from `Drop for RocmContext`; the drop-timeout
/// assertions capture zero error lines and go red.
#[test]
fn a_timeout_at_context_drop_logs_the_in_flight_report() {
    // 1. Pending kernel batch with a mutated kernarg timing out in `complete_pending("drop")`.
    {
        let session = fake_hsa::FakeSession::start(fake_hsa::CopyPlan::Deferred { polls: 0 }, []);
        let mut ctx = session.context(MemoryDomain::Host);
        ctx.wait_timeout = std::time::Duration::ZERO;

        let kernel = KernelHandle::for_test(0, 32, 0, 0, &[]);
        let a = ctx
            .allocate_f32(4, BufferRole::Input)
            .expect("allocate fine input a");
        let b = ctx
            .allocate_f32(4, BufferRole::Input)
            .expect("allocate fine input b");
        let kernarg = ctx
            .bind_kernarg(
                &kernel,
                &[KernargSlot::at_base(&a, 4), KernargSlot::at_base(&b, 4)],
            )
            .expect("bind kernarg");
        let expected_bound = format!("{:#x}", a.device_ptr());
        ctx.write_raw_bytes(kernarg.kernarg(), 0, &0u64.to_le_bytes())
            .expect("overwrite first pointer with zero");

        let packet = prepared(&ctx, &kernel, &kernarg, &[], (1, 1, 1), (1, 1, 1));
        let signal = session.with_state(|state| state.create_signal(1));
        ctx.lock_pending().push(PendingSubmission {
            signal,
            held: Held {
                block: Some(PacketBlock::new([packet.clone(), packet])),
                ..Held::default()
            },
        });

        let capture = EventCapture::default();
        let captured = Arc::clone(&capture.0);
        tracing::subscriber::with_default(capture, || {
            drop(ctx);
        });

        let lines = captured.lock().unwrap();
        assert_eq!(lines.len(), 1, "expected one drop-timeout log: {lines:?}");
        let line = &lines[0];
        assert!(
            line.starts_with("ERROR")
                && line.contains("stage=\"complete_pending\"")
                && line.contains("GPU queue wait timed out")
                && line.contains("(drop)")
                && line.contains("2 dispatches not proven complete")
                && line.contains("kernel.kd")
                && line.contains(&format!(
                    "differs at byte 0: bound {expected_bound}, holds 0x0"
                )),
            "drop timeout report missing diagnostic details: {line}"
        );
        drop((kernarg, a, b));
        session.with_state(|state| {
            assert!(
                state.destroyed_queues.is_empty(),
                "timed-out drop must leak the queue"
            );
            assert!(
                state.destroyed_signals.is_empty(),
                "timed-out batch signal must not be destroyed"
            );
            assert!(
                state.freed_ptrs.is_empty(),
                "allocations of a timed-out context must stay leaked"
            );
        });
    }

    // 2. In-flight DMA upload timing out in `drain_uploads("drop")`.
    {
        let session = fake_hsa::FakeSession::start(
            fake_hsa::CopyPlan::NeverCompletes,
            [
                fake_hsa::CopyPlan::Deferred { polls: 0 }, // allocate zero_fill
                fake_hsa::CopyPlan::NeverCompletes,        // ring_write upload
            ],
        );
        let mut ctx = session.context(MemoryDomain::Local);
        ctx.wait_timeout = std::time::Duration::ZERO;
        let buf = ctx
            .allocate(BufferRole::Weight, BufferStorage::i32(), 16)
            .expect("allocate coarse buffer");
        write_host_bytes(&ctx, &buf, 0, &[7u8; 64]).expect("ring_write enqueues upload");

        let capture = EventCapture::default();
        let captured = Arc::clone(&capture.0);
        tracing::subscriber::with_default(capture, || {
            drop(ctx);
        });

        let lines = captured.lock().unwrap();
        assert_eq!(
            lines.len(),
            1,
            "expected one drop-timeout log for drain_uploads: {lines:?}"
        );
        let line = &lines[0];
        assert!(
            line.starts_with("ERROR")
                && line.contains("stage=\"drain_uploads\"")
                && line.contains("GPU queue wait timed out")
                && line.contains("(drop)")
                && line.contains("0 dispatches not proven complete"),
            "upload drop timeout report missing expected fields: {line}"
        );
        drop(buf);
        session.with_state(|state| {
            assert!(
                state.destroyed_queues.is_empty(),
                "timed-out upload drop must leak the queue"
            );
            assert_eq!(
                state.locked_count(),
                1,
                "timed-out upload drop must keep the in-flight upload staging buffer locked"
            );
            assert!(
                state.freed_ptrs.is_empty(),
                "timed-out upload drop must not free destination buffer"
            );
        });
    }

    // 3. A `DeviceFault` seen during `complete_pending("drop")` logs once via `device_lost`
    //    and is not duplicated by `log_drop_failure`.
    {
        let session = fake_hsa::FakeSession::start(fake_hsa::CopyPlan::Deferred { polls: 0 }, []);
        let mut ctx = session.context(MemoryDomain::Host);
        ctx.wait_timeout = std::time::Duration::ZERO;
        let callback_data = ctx.timeouts.arm_queue_callback();
        let kernel = KernelHandle::for_test(0, 16, 0, 0, &[]);
        let a = ctx
            .allocate_f32(4, BufferRole::Input)
            .expect("allocate input");
        let kernarg = ctx
            .bind_kernarg(&kernel, &[KernargSlot::at_base(&a, 4)])
            .expect("bind kernarg");
        let packet = prepared(&ctx, &kernel, &kernarg, &[], (1, 1, 1), (1, 1, 1));
        let signal = session.with_state(|state| {
            state.inject_queue_fault_on_signal_poll(QUEUE_FAULT, callback_data);
            state.create_signal(1)
        });
        ctx.lock_pending().push(PendingSubmission {
            signal,
            held: Held {
                block: Some(PacketBlock::new([packet])),
                ..Held::default()
            },
        });

        let capture = EventCapture::default();
        let captured = Arc::clone(&capture.0);
        tracing::subscriber::with_default(capture, || {
            drop(ctx);
        });

        let lines = captured.lock().unwrap();
        assert_eq!(
            lines.len(),
            1,
            "DeviceLost at drop must log once, not twice: {lines:?}"
        );
        assert!(
            lines[0].starts_with("ERROR")
                && lines[0].contains("the GPU device was lost")
                && lines[0].contains("1 dispatches not proven complete"),
            "unexpected drop fault log: {lines:?}"
        );
        drop((kernarg, a));
    }

    // 4. Healthy drop (completed batch signal == 0) logs zero errors and destroys queue + signal.
    {
        let session = fake_hsa::FakeSession::start(fake_hsa::CopyPlan::Deferred { polls: 0 }, []);
        let ctx = session.context(MemoryDomain::Host);
        let signal = session.with_state(|state| state.create_signal(0));
        ctx.lock_pending().push(PendingSubmission {
            signal,
            held: Held::default(),
        });

        let capture = EventCapture::default();
        let captured = Arc::clone(&capture.0);
        tracing::subscriber::with_default(capture, || {
            drop(ctx);
        });

        let lines = captured.lock().unwrap();
        assert!(
            lines.is_empty(),
            "healthy drop must not emit error logs: {lines:?}"
        );
        session.with_state(|state| {
            assert_eq!(state.destroyed_queues.len(), 1);
            assert_eq!(state.destroyed_signals, vec![signal.handle]);
        });
    }
}

/// POOT-1659 item B (model-free): `InFlightBuilder` keeps its dedup sets out of the public
/// `InFlightReport`, deduplicates repeated changed kernargs and fault-page bindings, caps each
/// list at `LISTED` (8) with accurate unlisted counts, and keeps `Debug` output bounded and free
/// of builder dedup state or unlisted segment addresses.
///
/// Mutation: move `changed_seen` or `fault_page_seen` onto `InFlightReport`; the `Debug` output
/// prints the set name and the ninth unlisted segment's address and this row goes red.
#[test]
fn in_flight_report_deduplicates_caps_and_omits_dedup_sets_from_debug() {
    let session = fake_hsa::FakeSession::start(fake_hsa::CopyPlan::Deferred { polls: 0 }, []);
    let ctx = session.context(MemoryDomain::Host);
    let kernel = KernelHandle::for_test(0, 9 * 16, 0, 0, &[]);
    // Distinct 4 KiB pages so only `out` covers the faulting page regardless of allocator layout.
    let (owner, _events) = recording_owner(1);
    let a = mock_buffer(0x10_0000, Arc::clone(&owner));
    let out = mock_buffer(0x20_0000, owner);

    let kernargs: Vec<BoundKernarg> = (0..9)
        .map(|_| {
            let bound = ctx
                .bind_kernarg(
                    &kernel,
                    &[KernargSlot::at_base(&a, 4), KernargSlot::at_base(&out, 4)],
                )
                .expect("bind kernarg");
            ctx.write_raw_bytes(bound.kernarg(), 0, &0u64.to_le_bytes())
                .expect("corrupt slot 0 pointer");
            bound
        })
        .collect();
    let unlisted_segment = kernargs[8].kernarg().device_ptr().to_string();
    let wide = ctx
        .bind_kernarg(&kernel, &[KernargSlot::at_base(&out, 4); 9])
        .expect("bind 9-slot kernarg on fault page");

    let fault = Some(DeviceFault::MemoryFault {
        address: out.device_ptr(),
        reason_mask: 0x3,
    });
    let mut builder = InFlightBuilder::default();
    // Replay all 9 changed segments twice to exercise changed_seen deduplication.
    for _ in 0..2 {
        for bound in &kernargs {
            builder.record(&ctx, fault, &kernel, bound);
        }
    }
    // Record the 9-slot binding twice to exercise fault_page_seen deduplication.
    builder.record(&ctx, fault, &kernel, &wide);
    builder.record(&ctx, fault, &kernel, &wide);

    let report = builder.finish();
    assert_eq!(report.dispatches, 20, "{report}");
    assert_eq!(report.unread_kernargs, 0, "{report}");
    assert_eq!(report.changed_kernargs.len(), 8, "{report}");
    assert_eq!(report.unlisted_changed_kernargs, 1, "{report}");
    assert_eq!(report.bound_fault_page.len(), 8, "{report}");
    assert_eq!(report.unlisted_fault_page_bindings, 1, "{report}");

    let display = report.to_string();
    assert!(
        display.contains("; 1 more differing kernarg segments not listed"),
        "{display}"
    );
    assert!(
        display.contains("; 1 more bindings of the fault page not listed"),
        "{display}"
    );

    let debug = format!("{report:?}");
    for forbidden in ["changed_seen", "fault_page_seen", unlisted_segment.as_str()] {
        assert!(
            !debug.contains(forbidden),
            "forbidden token {forbidden:?} leaked into InFlightReport Debug: {debug}"
        );
    }
}

/// POOT-1659 item C (model-free): once a ring upload slot transitions to `SlotState::Abandoned`,
/// settling that slot refuses via `RocmContext::refusal(tag)` - returning `ContextPoisoned` when
/// abandoned by a timeout and `DeviceLost` (with a logged report) when abandoned by a device
/// fault - without allocating or pinning fresh staging memory.
///
/// Mutation: return `Err(RocmError::ContextPoisoned { op: tag })` unconditionally in
/// `settled_slot`'s `SlotState::Abandoned` arm; the device-fault branch gets `ContextPoisoned`
/// instead of `DeviceLost` and goes red.
#[test]
fn an_abandoned_upload_slot_refuses_with_device_lost_or_context_poisoned() {
    // 1. Timeout abandons slot 0 -> settling slot 0 refuses with `ContextPoisoned`.
    {
        let session = fake_hsa::FakeSession::start(
            fake_hsa::CopyPlan::NeverCompletes,
            [
                fake_hsa::CopyPlan::Deferred { polls: 0 }, // allocate zero_fill
                fake_hsa::CopyPlan::NeverCompletes,        // ring_write into slot 0
            ],
        );
        let mut ctx = session.context(MemoryDomain::Local);
        ctx.wait_timeout = std::time::Duration::ZERO;
        let buf = ctx
            .allocate(BufferRole::Weight, BufferStorage::i32(), 16)
            .expect("allocate coarse buffer");
        write_host_bytes(&ctx, &buf, 0, &[3u8; 64]).expect("ring_write submits into slot 0");

        let drained = ctx
            .drain_uploads("timeout_drain")
            .expect_err("stuck upload must time out");
        assert!(matches!(
            drained,
            RocmError::QueueWaitTimeout(0, "timeout_drain")
        ));
        assert!(ctx.lock_ring().is_abandoned(0));

        let locks_before = session.with_state(|state| state.lock_calls);
        let refused = ctx
            .settle_upload_slot_for_test(0, 64, "abandoned_slot_timeout")
            .expect_err("abandoned slot must refuse");
        assert!(
            matches!(
                refused,
                RocmError::ContextPoisoned {
                    op: "abandoned_slot_timeout"
                }
            ),
            "expected ContextPoisoned, got {refused:?}"
        );
        assert!(ctx.lock_ring().is_abandoned(0));
        assert_eq!(
            session.with_state(|state| state.lock_calls),
            locks_before,
            "refusing an abandoned slot must not pin new staging memory"
        );
        let ring_refused = write_host_bytes(&ctx, &buf, 0, &[4u8; 64])
            .expect_err("later ring_write on timeout-poisoned context must refuse");
        assert!(matches!(
            ring_refused,
            RocmError::ContextPoisoned { op: "ring_write" }
        ));
        drop((buf, ctx));
    }

    // 2. Device fault abandons slot 0 -> settling slot 0 refuses with `DeviceLost` (and logs).
    {
        let session = fake_hsa::FakeSession::start(
            fake_hsa::CopyPlan::NeverCompletes,
            [
                fake_hsa::CopyPlan::Deferred { polls: 0 }, // allocate zero_fill
                fake_hsa::CopyPlan::NeverCompletes,        // ring_write into slot 0
            ],
        );
        let mut ctx = session.context(MemoryDomain::Local);
        ctx.wait_timeout = std::time::Duration::from_secs(2);
        let callback_data = ctx.timeouts.arm_queue_callback();
        let buf = ctx
            .allocate(BufferRole::Weight, BufferStorage::i32(), 16)
            .expect("allocate coarse buffer");
        write_host_bytes(&ctx, &buf, 0, &[5u8; 64]).expect("ring_write submits into slot 0");

        session.with_state(|state| {
            state.inject_queue_fault_on_signal_poll(QUEUE_FAULT, callback_data);
        });
        let drained = ctx
            .drain_uploads("fault_drain")
            .expect_err("fault during upload wait must return DeviceLost");
        assert!(matches!(
            drained,
            RocmError::DeviceLost {
                fault: DeviceFault::QueueError(HsaStatus { code: QUEUE_FAULT }),
                ..
            }
        ));
        assert!(ctx.lock_ring().is_abandoned(0));

        let locks_before = session.with_state(|state| state.lock_calls);
        let capture = EventCapture::default();
        let captured = Arc::clone(&capture.0);
        let refused = tracing::subscriber::with_default(capture, || {
            ctx.settle_upload_slot_for_test(0, 64, "abandoned_slot_fault")
        })
        .expect_err("abandoned slot on a faulted context must refuse with DeviceLost");
        assert!(
            matches!(
                refused,
                RocmError::DeviceLost {
                    fault: DeviceFault::QueueError(HsaStatus { code: QUEUE_FAULT }),
                    ..
                }
            ),
            "expected DeviceLost on abandoned slot after fault, got {refused:?}"
        );
        assert!(ctx.lock_ring().is_abandoned(0));
        assert_eq!(
            session.with_state(|state| state.lock_calls),
            locks_before,
            "refusing an abandoned slot must not pin new staging memory"
        );
        let lines = captured.lock().unwrap();
        assert!(
            lines
                .iter()
                .any(|line| line.starts_with("ERROR") && line.contains("the GPU device was lost")),
            "abandoned-slot DeviceLost refusal was not logged: {lines:?}"
        );
        drop((buf, ctx));
    }
}

/// POOT-1659 item C (model-free): when a device fault lands during `synchronize`'s read-index poll
/// right as `read >= write_at_submit`, `synchronize()` succeeds (`Ok(())`), `is_poisoned()` is
/// `true`, and `abort_drain()` (the runtime entry `RocmDevice::abort` calls) surfaces
/// `RocmError::DeviceLost` (never `Ok(())` or `ContextPoisoned`) and logs the diagnostic report.
///
/// Mutation: drop `self.ensure_not_poisoned("abort")` from `RocmContext::abort_drain` (or return
/// `ContextPoisoned` from `RocmContext::refusal` whenever no batch is pending); `abort_drain()`
/// returns `Ok(())` / loses the `DeviceFault` and goes red.
#[test]
fn a_fault_during_a_successful_synchronize_drain_is_reported_by_ensure_not_poisoned() {
    let session = fake_hsa::FakeSession::start(fake_hsa::CopyPlan::Deferred { polls: 0 }, []);
    let mut ctx = session.context(MemoryDomain::Host);
    let callback_data = ctx.timeouts.arm_queue_callback();
    let signal = session.with_state(|state| {
        state.inject_queue_fault_on_read_poll(QUEUE_FAULT, callback_data);
        state.create_signal(0)
    });
    ctx.lock_pending().push(PendingSubmission {
        signal,
        held: Held::default(),
    });

    let capture = EventCapture::default();
    let captured = Arc::clone(&capture.0);
    let refused = tracing::subscriber::with_default(capture, || ctx.abort_drain());
    assert_eq!(
        session.with_state(|state| state.queue_read_polls),
        1,
        "abort_drain must run the synchronize drain before checking post-drain poison"
    );
    assert!(
        ctx.is_poisoned(),
        "fault injected during read-index poll must poison the context"
    );

    let in_flight = queue_loss(refused);
    assert_eq!(in_flight.dispatches, 0, "{in_flight}");
    let lines = captured.lock().unwrap();
    assert!(
        lines.iter().any(|line| line.starts_with("ERROR")
            && line.contains("the GPU device was lost")
            && line.contains("queue error")),
        "post-drain DeviceLost report was not logged: {lines:?}"
    );
    drop(ctx);
}

/// POOT-1659: KFD/MES evicts and restores a process's user queues across memory unmaps (including
/// ROCr's asynchronous background scratch-reclaim unmap on an idle sibling queue, or any pinned
/// staging unlock or pool free), reloading `WPTR` from `amd_queue.write_dispatch_id` before
/// `ring_doorbell` runs. If `write_body` overwrites a reserved slot's `HSA_PACKET_TYPE_INVALID` (1)
/// header with `0` (`HSA_PACKET_TYPE_VENDOR_SPECIFIC`), MEC consumes the unpublished slot during
/// the body-write window and faults with `HSA_STATUS_ERROR_INVALID_PACKET_FORMAT` (`0x1009`) /
/// `Illegal opcode in command stream`.
///
/// Mutation: set `AQL_PACKET_HEADER_INVALID = 0` and overwrite bytes `0..64` in
/// `AqlRingWriter::write_body`; `ctx.synchronize()` fails with `DeviceLost` (`QueueError 0x1009`).
#[test]
fn kfd_queue_restore_between_body_write_and_header_publication_executes_cleanly() {
    struct EvictAfterBodies<'a> {
        inner: LiveAqlChunkSink<'a>,
    }

    impl crate::publication::AqlChunkSink for EvictAfterBodies<'_> {
        type Error = crate::context::WaitFailure;

        fn reserve(&mut self, packet_count: usize) -> Result<u64, Self::Error> {
            self.inner.reserve(packet_count)
        }

        fn wait_for_space(
            &mut self,
            write_index: u64,
            packet_count: usize,
            queue_size: u64,
        ) -> Result<(), Self::Error> {
            self.inner
                .wait_for_space(write_index, packet_count, queue_size)
        }

        fn write_body(
            &mut self,
            packet_index: usize,
            slot_index: u64,
            is_final_packet: bool,
        ) -> Result<(), Self::Error> {
            self.inner
                .write_body(packet_index, slot_index, is_final_packet)?;
            if is_final_packet {
                // Opening and closing a sibling `RocmContext` runs KFD queue creation, pinned
                // staging lock/unlock, an AQL `HSA_PACKET_TYPE_BARRIER_AND` round-trip on the MEC
                // and queue destruction while this queue's write index is ahead of its read index
                // and no packet header has been published yet - with zero wall-clock sleep.
                drop(RocmContext::new().expect("open and close sibling context"));
            }
            Ok(())
        }

        fn fence_bodies(&mut self) {
            self.inner.fence_bodies();
        }

        fn publish_header(
            &mut self,
            packet_index: usize,
            slot_index: u64,
        ) -> Result<(), Self::Error> {
            self.inner.publish_header(packet_index, slot_index)
        }

        fn ring_doorbell(&mut self, packet_index: u64) -> Result<(), Self::Error> {
            self.inner.ring_doorbell(packet_index)
        }
    }

    let Some(mut ctx) = open_context_with_wait_bound_or_skip(
        "kfd_queue_restore_between_body_write_and_header_publication_executes_cleanly",
        std::time::Duration::from_secs(10),
    ) else {
        return;
    };
    let body = poot_kernel_ir::fixtures::add_kernel();
    let (module, compiled) = compile_and_load(&ctx, "add", &body);
    let add = ctx
        .lookup_kernel(&module, compiled.entry_point())
        .expect("lookup add");

    let a = ctx
        .upload_f32(&[10.0, 20.0, 30.0, 40.0], BufferRole::Input)
        .expect("upload a");
    let b = ctx
        .upload_f32(&[1.0, 2.0, 3.0, 4.0], BufferRole::Input)
        .expect("upload b");
    let mid = ctx
        .allocate_f32(4, BufferRole::Activation)
        .expect("alloc mid");
    let out = ctx.allocate_f32(4, BufferRole::Output).expect("alloc out");

    let ka_mid = ctx
        .bind_kernarg(
            &add,
            &[
                KernargSlot::at_base(&a, 4),
                KernargSlot::at_base(&b, 4),
                KernargSlot::at_base(&mid, 4),
            ],
        )
        .expect("bind mid");
    let ka_out = ctx
        .bind_kernarg(
            &add,
            &[
                KernargSlot::at_base(&mid, 4),
                KernargSlot::at_base(&b, 4),
                KernargSlot::at_base(&out, 4),
            ],
        )
        .expect("bind out");

    let elems = [ElementKind::F32; 3];
    let mut prev_callback_data: Option<*mut c_void> = None;
    // Test both leading 2D (`setup = 2`) and leading 1D (`setup = 1`) unpublished batches on a
    // freshly created queue (before its first doorbell ring, when `doorbell_signal` still holds
    // ROCr's initial `u64::MAX` sentinel - the exact queue state during `calibrate` at context open
    // and before the first submission).
    for leading_grid in [(4, 2, 1), (4, 1, 1)] {
        assert!(!ctx.is_poisoned(), "context unexpectedly poisoned");
        let size = ctx.queue_layout().size;
        let prev_queue = std::mem::replace(&mut ctx.queue, std::ptr::null_mut());
        // SAFETY: `prev_queue` was drained and idle. Destroying it before creating `fresh_queue`
        // recycles its KFD doorbell aperture slot, matching sequential context open/close across
        // test rows in a process.
        unsafe {
            check((ctx.hsa.funcs.hsa_queue_destroy)(prev_queue)).expect("destroy previous queue");
            if let Some(cb) = prev_callback_data.take() {
                drop(Arc::from_raw(cb.cast::<crate::context::PoisonState>()));
            }
        }
        let callback_data = ctx.timeouts.device_poison().queue_callback_data();
        let mut fresh_queue: *mut hsa_queue_t = std::ptr::null_mut();
        // SAFETY: `ctx.gpu_agent` belongs to the initialized runtime; `callback_data` owns one
        // `Arc<PoisonState>` reference released only after `fresh_queue` is destroyed (or leaked if
        // a queue error poisons the context and aborts the test).
        unsafe {
            check((ctx.hsa.funcs.hsa_queue_create)(
                ctx.gpu_agent,
                size,
                crate::bindings::HSA_QUEUE_TYPE_MULTI,
                Some(crate::queue::queue_error_callback),
                callback_data,
                0,
                0,
                &mut fresh_queue,
            ))
            .expect("create fresh queue");
        }
        prev_callback_data = Some(callback_data);
        ctx.queue = fresh_queue;

        let p0 = ctx
            .prepare_dispatch(&add, &ka_mid, &elems, leading_grid, (4, 1, 1))
            .expect("prepare p0");
        let p1 = ctx
            .prepare_dispatch(&add, &ka_out, &elems, (4, 1, 1), (4, 1, 1))
            .expect("prepare p1");
        let block = PacketBlock::new([p0, p1]);

        ctx.drain_uploads("test").expect("drain uploads");
        let mut completion = crate::bindings::hsa_signal_t { handle: 0 };
        // SAFETY: zero consumers with null list is valid; `completion` is a valid out-pointer.
        unsafe {
            check((ctx.hsa.funcs.hsa_signal_create)(
                1,
                0,
                std::ptr::null(),
                &mut completion,
            ))
            .expect("create completion signal");
        }
        let q = ctx.queue_layout();
        let mut sink = EvictAfterBodies {
            inner: LiveAqlChunkSink {
                context: &ctx,
                queue: ctx.queue,
                doorbell: q.doorbell_signal,
                writer: AqlRingWriter {
                    packets: block.packets(),
                    completion,
                    dispatch_signals: &[],
                    ring: q.base_address.cast(),
                },
            },
        };
        let published =
            crate::publication::publish_chunks(block.len(), u64::from(q.size), &mut sink);
        ctx.lock_pending().push(PendingSubmission {
            signal: completion,
            held: Held {
                block: Some(block),
                ..Held::default()
            },
        });
        published.expect("publish chunks across KFD queue restore");
        ctx.synchronize()
            .expect("synchronize batch across KFD queue restore");

        let mut got = [0.0f32; 4];
        ctx.download_f32(&out, &mut got).expect("download out");
        assert_eq!(got, [12.0, 24.0, 36.0, 48.0], "grid {leading_grid:?}");
    }
    assert!(!ctx.is_poisoned(), "context unexpectedly poisoned");
    drop((ka_mid, ka_out, a, b, mid, out, module, ctx));
    if let Some(cb) = prev_callback_data.take() {
        // SAFETY: `drop(..., ctx)` above destroyed the final `fresh_queue` without poison.
        unsafe {
            drop(Arc::from_raw(cb.cast::<crate::context::PoisonState>()));
        }
    }
}

/// POOT-1659 (model-free): `AQL_PACKET_HEADER_INVALID` is `HSA_PACKET_TYPE_INVALID` (`1`, never `0` /
/// `HSA_PACKET_TYPE_VENDOR_SPECIFIC`), `write_body` leaves bytes `0..4` (`header` and `setup`) completely
/// untouched while copying bytes `4..64`, and `publish_header` atomically publishes the full 32-bit
/// `header | (setup << 16)` word for both kernel-dispatch and barrier-AND packets.
///
/// Mutations:
/// 1. Set `AQL_PACKET_HEADER_INVALID = 0`; the `HSA_PACKET_TYPE_INVALID` assertion fails.
/// 2. Copy all 64 bytes (`0..64`) in `write_aql_packet_body`; the pre-publication `setup == 0xBEEF`
///    sentinel assertion fails.
/// 3. Store only the 16-bit `header` half in `publish_aql_full_header`; `ring[0].setup` stays
///    `0xBEEF` instead of `2` (2D) / `3` (3D) and `barrier.reserved0` stays `0xBEEF` instead of `0`.
#[test]
fn ring_writer_leaves_full_header_untouched_until_atomic_32bit_publication() {
    assert_eq!(
        AQL_PACKET_HEADER_INVALID,
        crate::bindings::HSA_PACKET_TYPE_INVALID
    );
    assert_eq!(AQL_PACKET_HEADER_INVALID, 1);

    let kernel = KernelHandle::for_test(0x1111_2222_3333_4444, 16, 32, 64, &[]);
    let packet_2d = kernel_dispatch_packet(
        &kernel,
        0x80u8 as *mut c_void,
        DispatchGeometry::new((8, 4, 1), (4, 2, 1)).unwrap(),
    );
    let packet_3d = kernel_dispatch_packet(
        &kernel,
        0x90u8 as *mut c_void,
        DispatchGeometry::new((8, 4, 2), (4, 2, 2)).unwrap(),
    );
    assert_eq!(packet_2d.header, crate::bindings::HSA_PACKET_TYPE_INVALID);
    assert_eq!(packet_2d.setup, 2);
    assert_eq!(packet_3d.setup, 3);

    let mut ring = synthetic_ring(2);
    ring[0].setup = 0xBEEF;
    ring[1].setup = 0xCAFE;
    let packets = [packet_2d, packet_3d];
    let mut writer = AqlRingWriter {
        packets: &packets,
        completion: crate::bindings::hsa_signal_t { handle: 42 },
        dispatch_signals: &[],
        ring: ring.as_mut_ptr(),
    };

    writer.write_body(0, 0, false);
    writer.write_body(1, 1, true);
    assert_eq!(ring[0].header, crate::bindings::HSA_PACKET_TYPE_INVALID);
    assert_eq!(
        ring[0].setup, 0xBEEF,
        "write_body must not touch bytes 0..4 before publish_header"
    );
    assert_eq!(ring[1].header, crate::bindings::HSA_PACKET_TYPE_INVALID);
    assert_eq!(
        ring[1].setup, 0xCAFE,
        "write_body must not touch bytes 0..4 before publish_header"
    );
    assert_eq!((ring[0].grid_size_x, ring[0].grid_size_y), (8, 4));
    assert_eq!(
        (
            ring[1].grid_size_x,
            ring[1].grid_size_y,
            ring[1].grid_size_z
        ),
        (8, 4, 2)
    );
    assert_eq!(ring[1].completion_signal.handle, 42);

    writer.fence_bodies();
    writer.publish_header(1, 1);
    writer.publish_header(0, 0);
    assert_eq!(ring[0].header, crate::aql::dispatch_packet_header(0, 2));
    assert_eq!(ring[0].setup, 2);
    assert_eq!(ring[1].header, crate::aql::dispatch_packet_header(1, 2));
    assert_eq!(ring[1].setup, 3);

    // Barrier-AND helper path used by open-time link calibration.
    let mut barrier_slot = crate::bindings::hsa_barrier_and_packet_t {
        header: crate::bindings::HSA_PACKET_TYPE_INVALID,
        reserved0: 0xBEEF,
        reserved1: 0x1234_5678,
        dep_signal: [crate::bindings::hsa_signal_t { handle: 99 }; 5],
        reserved2: 0xAAAA_BBBB_CCCC_DDDD,
        completion_signal: crate::bindings::hsa_signal_t { handle: 0 },
    };
    let barrier_packet = crate::bindings::hsa_barrier_and_packet_t {
        header: AQL_PACKET_HEADER_INVALID,
        reserved0: 0,
        reserved1: 0,
        dep_signal: [crate::bindings::hsa_signal_t { handle: 0 }; 5],
        reserved2: 0,
        completion_signal: crate::bindings::hsa_signal_t { handle: 77 },
    };
    let barrier_header = crate::bindings::HSA_PACKET_TYPE_BARRIER_AND
        | (1u16 << crate::bindings::HSA_PACKET_HEADER_BARRIER);
    // SAFETY: `barrier_slot` is a local 64-byte aligned barrier packet.
    unsafe {
        crate::aql::write_aql_packet_body(&raw mut barrier_slot, &barrier_packet);
    }
    assert_eq!(
        barrier_slot.header,
        crate::bindings::HSA_PACKET_TYPE_INVALID
    );
    assert_eq!(barrier_slot.reserved0, 0xBEEF);
    assert_eq!(barrier_slot.reserved1, 0);
    assert_eq!(barrier_slot.completion_signal.handle, 77);
    crate::aql::aql_store_fence();
    // SAFETY: `barrier_slot` body was written and fenced above.
    unsafe {
        crate::aql::publish_aql_full_header(&raw mut barrier_slot, barrier_header, 0);
    }
    assert_eq!(barrier_slot.header, barrier_header);
    assert_eq!(barrier_slot.reserved0, 0);
}

/// POOT-1659 (model-free): `find_kd_offsets` includes `symbol.address() - section.address()` when a
/// `.kd` kernel descriptor sits after preceding constants in `.rodata`, rather than returning the
/// start of `.rodata` (which would patch constant bytes instead of `kernel_code_properties`).
///
/// Mutation: ignore `s.address() - section.address()` in `find_kd_offsets`; this test gets `0x100`
/// instead of `0x140` and fails.
#[test]
fn find_kd_offsets_adds_symbol_offset_within_section() {
    let mut elf = vec![0u8; 0x300];
    // Minimal 64-bit little-endian ELF with `.shstrtab` (idx 1), `.strtab` (idx 2), `.rodata` (idx 3),
    // and `.symtab` (idx 4), placing `add.kd` at virtual address `0x1040` inside `.rodata` (`sh_addr =
    // 0x1000`, `sh_offset = 0x100`, `sh_size = 0x80`) -> expected file offset `0x140`.
    elf[0..4].copy_from_slice(b"\x7fELF");
    elf[4] = 2; // ELFCLASS64
    elf[5] = 1; // ELFDATA2LSB
    elf[6] = 1; // EV_CURRENT
    elf[16..18].copy_from_slice(&3u16.to_le_bytes()); // ET_DYN
    elf[18..20].copy_from_slice(&224u16.to_le_bytes()); // EM_AMDGPU
    elf[20..24].copy_from_slice(&1u32.to_le_bytes()); // EV_CURRENT
    let shoff: u64 = 0x1c0;
    elf[40..48].copy_from_slice(&shoff.to_le_bytes());
    elf[52..54].copy_from_slice(&64u16.to_le_bytes()); // e_ehsize
    elf[58..60].copy_from_slice(&64u16.to_le_bytes()); // e_shentsize
    elf[60..62].copy_from_slice(&5u16.to_le_bytes()); // e_shnum
    elf[62..64].copy_from_slice(&1u16.to_le_bytes()); // e_shstrndx

    let shstr = b"\0.shstrtab\0.strtab\0.rodata\0.symtab\0";
    elf[0x40..0x40 + shstr.len()].copy_from_slice(shstr);
    let strtab = b"\0add.kd\0";
    elf[0x80..0x80 + strtab.len()].copy_from_slice(strtab);

    // Elf64_Sym entries at 0x180 (2 entries * 24 bytes = 48 bytes): null sym + `add.kd`.
    let sym = 0x180 + 24;
    elf[sym..sym + 4].copy_from_slice(&1u32.to_le_bytes()); // st_name = "add.kd"
    elf[sym + 4] = 0x11; // STB_GLOBAL | STT_OBJECT
    elf[sym + 6..sym + 8].copy_from_slice(&3u16.to_le_bytes()); // st_shndx = .rodata (3)
    elf[sym + 8..sym + 16].copy_from_slice(&0x1040u64.to_le_bytes()); // st_value = 0x1040
    elf[sym + 16..sym + 24].copy_from_slice(&64u64.to_le_bytes()); // st_size = 64

    let mut write_shdr = |idx: usize,
                          name: u32,
                          ty: u32,
                          addr: u64,
                          offset: u64,
                          size: u64,
                          link: u32,
                          entsize: u64| {
        let base = shoff as usize + idx * 64;
        elf[base..base + 4].copy_from_slice(&name.to_le_bytes());
        elf[base + 4..base + 8].copy_from_slice(&ty.to_le_bytes());
        elf[base + 16..base + 24].copy_from_slice(&addr.to_le_bytes());
        elf[base + 24..base + 32].copy_from_slice(&offset.to_le_bytes());
        elf[base + 32..base + 40].copy_from_slice(&size.to_le_bytes());
        elf[base + 40..base + 44].copy_from_slice(&link.to_le_bytes());
        elf[base + 56..base + 64].copy_from_slice(&entsize.to_le_bytes());
    };
    write_shdr(1, 1, 3, 0, 0x40, shstr.len() as u64, 0, 0); // .shstrtab (SHT_STRTAB)
    write_shdr(2, 11, 3, 0, 0x80, strtab.len() as u64, 0, 0); // .strtab (SHT_STRTAB)
    write_shdr(3, 19, 1, 0x1000, 0x100, 0x80, 0, 0); // .rodata (SHT_PROGBITS)
    write_shdr(4, 27, 2, 0, 0x180, 48, 2, 24); // .symtab (SHT_SYMTAB, link = .strtab)

    assert_eq!(
        crate::hsaco::find_kd_offsets(&elf),
        vec![("add.kd".to_string(), 0x140)]
    );
}

/// POOT-1070: model-free check that `RocmContext::dispatch_cooperative` refuses unsupported
/// agents, invalid geometry, and over-resident grids before touching any queue. Mutation: skip the
/// `requested_blocks > u64::from(max_blocks)` guard in `dispatch_cooperative`; the `641` grid is
/// no longer refused as `CooperativeExceedsCoResidency`.
#[test]
fn rocm_dispatch_cooperative_refuses_over_resident_and_unsupported_before_queue() {
    let session = fake_hsa::FakeSession::start(fake_hsa::CopyPlan::Deferred { polls: 0 }, []);
    let mut ctx = session.context(MemoryDomain::Host);
    let schema = [poot_codegen::ArgSchema::new(
        ElementKind::I32,
        poot_target::ArgAccess::Write,
    )];
    let kernel = KernelHandle::for_test(0x1234, 16, 0, 0, &schema);
    let buf = ctx
        .allocate(BufferRole::Output, BufferStorage::i32(), 4)
        .expect("alloc");
    let kernarg = ctx
        .bind_kernarg(&kernel, &[KernargSlot::at_base(&buf, 4)])
        .expect("bind kernarg");

    let (cus, blocks_per_cu) = ctx
        .cooperative_occupancy(&kernel, [64, 1, 1])
        .expect("fake gfx1151 supports cooperative queues");
    assert_eq!((cus, blocks_per_cu), (40, 16));
    let over = cus * blocks_per_cu + 1;

    let refused = ctx.dispatch_cooperative(
        &kernel,
        &kernarg,
        &[ElementKind::I32],
        [over, 1, 1],
        [64, 1, 1],
    );
    assert!(
        matches!(
            refused,
            Err(RocmError::CooperativeExceedsCoResidency {
                requested_blocks: 641,
                max_blocks: 640,
                compute_units: 40,
                blocks_per_cu: 16,
            })
        ),
        "expected CooperativeExceedsCoResidency, got {refused:?}"
    );
    assert!(
        ctx.cooperative_queue.get().is_null(),
        "over-resident refusal must happen before any cooperative queue is created"
    );

    let zero_axis = ctx.dispatch_cooperative(
        &kernel,
        &kernarg,
        &[ElementKind::I32],
        [0, 1, 1],
        [64, 1, 1],
    );
    assert!(matches!(
        zero_axis,
        Err(RocmError::CooperativeInvalidGeometry { .. })
    ));

    ctx.cooperative_queues = false;
    assert_eq!(
        ctx.device_caps().cooperative_launch,
        poot_target::CooperativeLaunch::Unsupported
    );
    let unsupported = ctx.dispatch_cooperative(
        &kernel,
        &kernarg,
        &[ElementKind::I32],
        [1, 1, 1],
        [64, 1, 1],
    );
    assert!(matches!(
        unsupported,
        Err(RocmError::CooperativeUnsupported)
    ));
}
