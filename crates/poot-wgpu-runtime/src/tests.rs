use super::WgpuError;
use poot_target::BufferStorage;

/// The body of `poot-graph-plan`'s committed probe asset `name`. The planner embeds it and ranks above this
/// crate, so the rows read the running checkout's file; a file of another package is never compiled in
/// (POOT-1700).
fn probe_body(name: &str) -> poot_kernel_ir::Body {
    let path = poot_test_util::repo_root()
        .join("crates/poot-graph-plan/assets")
        .join(format!("{name}.kir.json"));
    let json = std::fs::read_to_string(&path)
        .unwrap_or_else(|error| panic!("read {}: {error}", path.display()));
    serde_json::from_str(&json).unwrap_or_else(|error| panic!("{}: {error}", path.display()))
}

#[test]
fn flush_uploads_completes_pending_bytes_without_a_later_submit_gpu() {
    use crate::WgpuContext;
    use poot_runtime_common::DeviceBackend;
    use poot_runtime_common::device_skip::open_or_skip;
    use std::time::Duration;

    let Some(ctx) = open_or_skip(DeviceBackend::Wgpu, WgpuContext::new()) else {
        return;
    };
    let a: Vec<u8> = (0..256).map(|i| (i % 127 + 1) as u8).collect();
    let b: Vec<u8> = a.iter().map(|v| v + 128).collect();
    let buffer = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("pending-upload-witness"),
        size: a.len() as u64,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    // Native fixture setup and mapping are outside the helper's counter bracket. This read never
    // submits: a normal Context download would flush a missing upload and hide the omission.
    let read_without_submit = || {
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        buffer
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                tx.send(result).unwrap();
            });
        ctx.device
            .poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: Some(Duration::from_secs(10)),
            })
            .expect("finite mapping poll");
        rx.recv_timeout(Duration::from_secs(10))
            .expect("mapping callback deadline")
            .expect("mapping succeeded");
        let bytes = buffer
            .slice(..)
            .get_mapped_range()
            .expect("the staging buffer is mapped")
            .to_vec();
        buffer.unmap();
        bytes
    };
    ctx.queue.write_buffer(&buffer, 0, &a);
    ctx.queue.submit([]);
    assert_eq!(read_without_submit(), a, "settled nonzero A");

    ctx.queue.write_buffer(&buffer, 0, &b);
    let counters = ctx.counters();
    let before = counters.snapshot();
    ctx.flush_uploads_and_wait().unwrap();
    let after = counters.snapshot();
    let got = read_without_submit();
    eprintln!(
        "pending upload A[0..8]={:?}, B={:?}, got={:?}",
        &a[..8],
        &b[..8],
        &got[..8]
    );
    assert_eq!(
        got, b,
        "every pending B byte must be visible without another submit"
    );
    let mut expected = before;
    expected.native_submits += 1;
    expected.waits += 1;
    assert_eq!(after, expected, "only one native upload submit and wait");
}

mod segment_layout_tests {
    use super::WgpuError;
    use crate::buffer::test_only::segment_byte_layout;

    #[test]
    fn segment_layout_is_contiguous_in_request_order() {
        let (offsets, total) = segment_byte_layout([(2, 2), (0, 5), (3, 8)]).unwrap();
        assert_eq!(offsets, vec![0, 8, 8]);
        assert_eq!(total, 20);
    }

    #[test]
    fn segment_layout_rejects_overlong_segment() {
        assert!(matches!(
            segment_byte_layout([(1, 1), (5, 4)]),
            Err(WgpuError::SegmentLength {
                segment: 1,
                requested: 5,
                available: 4
            })
        ));
    }
}

/// Card 531c: `submit_cached` has no per-dispatch sync of its own, so a fault it raises
/// must still surface at the resident path's next real sync point (`WgpuContext::download_f32`), not be
/// silently swallowed the way it was before this fix (confirmed empirically:
/// `submit_once` on a faulting input returned `Ok(())`, `out` held robust-buffer-access garbage).
mod pending_fault_tests {
    use crate::buffer::test_only::BufferSegment;
    use crate::{WgpuContext, WgpuError};
    use poot_codegen::CompiledKernel;
    use poot_kernel_ir::Body;

    /// Compile the committed `assert_trap.kir.json` probe (card 531c: `out[i] =
    /// data[idx[i]]`, a real rustc-inserted bounds check, not a hand-built `Body`) to SpirV.
    fn compile_assert_trap_spirv() -> (CompiledKernel, Body) {
        let body = super::probe_body("assert_trap");
        let dir = std::env::temp_dir().join("poot-wgpu-runtime-pending-fault-probe");
        std::fs::create_dir_all(&dir).unwrap();
        let out = poot_codegen::artifact_path(
            &dir,
            "assert_trap_pending_fault",
            poot_codegen::CodegenTarget::SpirvVulkan,
        );
        let artifact = poot_codegen::compile_kernel(&body, poot_target::Backend::SpirvVulkan, &out)
            .expect("assert_trap must compile to SpirV");
        let kernel = poot_codegen::kernel_handle(&body, &artifact).unwrap();
        (kernel, body)
    }

    /// GREEN: every `idx[i]` in range, no lane traps, `submit_once` + the following `download_f32` both
    /// succeed and `out[i] == data[idx[i]]`. RED (mutation: `idx[2] = data.len()`, one past the end):
    /// lane 2's bounds check fails; `submit_once` itself still returns `Ok` (it never syncs), but the
    /// following `download_f32` must return `Err(KernelAssertFailed)` instead of `Ok` with garbage.
    /// Mutation that removes the step-sync check (e.g. drop `download_f32`'s call to
    /// `stage_pending_faults`/`check_staged_faults`) makes this red: `download_f32` returns `Ok`.
    #[test]
    fn submit_once_fault_surfaces_at_the_next_download() {
        let (spv, body) = compile_assert_trap_spirv();
        assert!(
            body.has_trap(),
            "assert_trap's data[idx[i]] bounds check must compile to a real Trap"
        );
        let Some(ctx) = poot_runtime_common::device_skip::open_or_skip(
            poot_runtime_common::DeviceBackend::Wgpu,
            WgpuContext::new(),
        ) else {
            return;
        };

        // Green: every idx in range.
        let idx_ok = ctx.upload_u32(&[3u32, 0, 2, 1]);
        let data = ctx.upload_f32(&[10.0f32, 20.0, 30.0, 40.0]);
        let out_ok = ctx.alloc_f32(4);
        ctx.submit_once(
            "assert_trap_ok",
            &spv,
            [64, 1, 1],
            [4, 1, 1],
            &[&idx_ok, &data],
            &out_ok,
        )
        .expect("submit_once never syncs, so it always returns Ok on its own");
        let got = ctx
            .download_f32(&out_ok)
            .expect("in-range indices must not fault");
        assert_eq!(
            got,
            [40.0, 10.0, 30.0, 20.0],
            "assert_trap must compute out[i] = data[idx[i]] when every index is in range"
        );

        // Red (data, not code). MUTATION (card 531c): idx[2] = data.len() (one past the
        // end) forces lane 2's bounds-check Assert to fail.
        let idx_bad = ctx.upload_u32(&[3u32, 0, 4, 1]);
        let out_bad = ctx.alloc_f32(4);
        ctx.submit_once(
            "assert_trap_fault",
            &spv,
            [64, 1, 1],
            [4, 1, 1],
            &[&idx_bad, &data],
            &out_bad,
        )
        .expect("submit_once never syncs, so it always returns Ok even for a faulting input");
        let err = ctx.download_f32(&out_bad).expect_err(
            "idx[2] == 4 is out of range for a 4-element data buffer; the resident path's next sync must \
             report the fault, not silently return the faulting lane's garbage",
        );
        let WgpuError::KernelAssertFailed { kernel, code } = err else {
            panic!("expected KernelAssertFailed, got {err:?}");
        };
        assert_eq!(kernel, "assert_trap_fault");
        assert_ne!(
            code, 0,
            "a fired trap's code is never the 0 sentinel (no-fault)"
        );
        eprintln!(
            "card 531c proven: a submit_once fault surfaces at the next download_f32 \
             (code {code})"
        );
    }

    /// `submit_cached`'s error-word buffer is reused across every step, so it must be re-zeroed and
    /// re-registered on every call - built once here (`build_cached_dispatch`), then re-submitted 3
    /// times over the SAME `CachedDispatch`/buffers with different index content
    /// (`WgpuContext::write_u32`), proving both halves: a step-2 fault is caught, and it does not haunt
    /// step 3 once the input is back in range.
    #[test]
    fn submit_cached_error_word_is_rezeroed_and_rechecked_every_step() {
        let (spv, body) = compile_assert_trap_spirv();
        assert!(body.has_trap());
        let Some(ctx) = poot_runtime_common::device_skip::open_or_skip(
            poot_runtime_common::DeviceBackend::Wgpu,
            WgpuContext::new(),
        ) else {
            return;
        };

        // Rewritten in place between steps (`WgpuContext::write_u32`), so it needs `upload_u32_writable`
        // (COPY_DST), not the plain `upload_u32`.
        let idx = ctx.upload_u32_writable(&[3u32, 0, 2, 1]);
        let data = ctx.upload_f32(&[10.0f32, 20.0, 30.0, 40.0]);
        let out = ctx.alloc_f32(4);
        let cached = ctx
            .build_cached_dispatch(
                crate::CachedDispatchRequest {
                    label: "assert_trap_cached",
                    key: "assert_trap_cached_key",
                    kernel: &spv,
                    workgroup: [64, 1, 1],
                    threads: [4, 1, 1],
                },
                &[
                    crate::WgpuKernelArg::at_base(&idx, idx.elem_count()),
                    crate::WgpuKernelArg::at_base(&data, data.elem_count()),
                ],
                crate::WgpuKernelArg::at_base(&out, out.elem_count()),
            )
            .expect("build_cached_dispatch");

        // Step 1: clean.
        ctx.submit_cached(&[&cached])
            .expect("submit_cached never syncs on its own");
        let got1 = ctx
            .download_f32(&out)
            .expect("step 1: in-range indices must not fault");
        assert_eq!(got1, [40.0, 10.0, 30.0, 20.0]);

        // Step 2. MUTATION (card 531c): idx[2] = data.len() (one past the end), reusing
        // the SAME CachedDispatch/error buffer as step 1.
        ctx.write_u32(&idx, &[3u32, 0, 4, 1]).unwrap();
        ctx.submit_cached(&[&cached])
            .expect("submit_cached never syncs on its own");
        let pending = ctx.pending_faults.borrow();
        assert_eq!(pending.len(), 1);
        assert_eq!(&*pending[0].label, "assert_trap_cached");
        let fault_storage = pending[0].storage.clone();
        drop(pending);
        ctx.flush_uploads_and_wait().unwrap();
        let pending = ctx.pending_faults.borrow();
        assert_eq!(
            pending.len(),
            1,
            "upload completion must retain the pending fault"
        );
        assert_eq!(&*pending[0].label, "assert_trap_cached");
        assert_eq!(pending[0].storage, fault_storage);
        drop(pending);
        let err = ctx.download_f32(&out).expect_err(
            "step 2: idx[2] == 4 is out of range; the reused error buffer must still fault",
        );
        assert!(
            matches!(err, WgpuError::KernelAssertFailed { ref kernel, code: 2 }
            if kernel == "assert_trap_cached"),
            "expected labeled KernelAssertFailed code 2, got {err:?}"
        );

        // Step 3: back in range, same CachedDispatch. If the error word were not re-zeroed before this
        // step's dispatch, step 2's stale nonzero code would still be sitting there and this would fault
        // again even though nothing is wrong with step 3's input.
        ctx.write_u32(&idx, &[3u32, 0, 2, 1]).unwrap();
        ctx.submit_cached(&[&cached])
            .expect("submit_cached never syncs on its own");
        let got3 = ctx.download_f32(&out).expect(
            "step 3: the error word must be re-zeroed every step; a stale code from step 2 must not \
             resurface once the input is back in range",
        );
        assert_eq!(got3, [40.0, 10.0, 30.0, 20.0]);
        eprintln!(
            "card 531c proven: submit_cached re-zeroes and re-checks its error word \
             every step (clean -> fault -> clean over the same CachedDispatch)"
        );
    }

    /// Card 547a SC-005: a warm decode's direct result/validation staging increments the one memory
    /// service's physical allocation count/bytes under `BufferRole::Staging`, even though
    /// `alloc_f32`/`buffer_allocs()` (the existing `alloc_f32`-only counter) and the dispatch count are
    /// unchanged - these were never `alloc_storage` calls and so were invisible to `MemoryCounters`
    /// before this card. Review F2 widened this from only the length/error-word buffers
    /// `build_cached_dispatch` bakes into its `bind_group` to every direct-allocation producer the
    /// card's Scope names: `submit_cached`'s pending-fault error-word staging (`stage_pending_faults`),
    /// `download_f32`'s and `read_bytes`'s and `download_segments_u32`'s own readback staging buffer -
    /// each call must bump the Staging count again, not just the one at build time.
    ///
    /// Mutation (recorded here, applied by hand, never left in the tree; card 547a): in
    /// `WgpuContext::download_f32`/`download_segments_u32`/`read_bytes`
    /// (`crates/poot-wgpu-runtime/src/context/readback.rs`), commented out each function's
    /// `let _staging_guard = self.tag_alloc(BufferRole::Staging, ...);` line, and in
    /// `WgpuContext::stage_pending_faults` (`crates/poot-wgpu-runtime/src/context/dispatch.rs`), changed `let
    /// guard = self.tag_alloc(BufferRole::Staging, 4);` to charge a fresh, disconnected
    /// `MemoryCounters::new()` instead. Result: RED - `staging_after_download.allocations >
    /// staging_after_build.allocations` failed ("download_f32's own readback staging buffer, plus the
    /// pending-fault error-word staging stage_pending_faults creates, must both be charged: before=1,
    /// after=1"), and the two assertions that follow it (`read_bytes`, `download_segments_u32`) failed
    /// the same way. Reverted: GREEN.
    #[test]
    fn warm_decode_staging_allocation_increments_the_memory_service_independent_of_alloc_f32() {
        let (spv, body) = compile_assert_trap_spirv();
        assert!(body.has_trap());
        let Some(ctx) = poot_runtime_common::device_skip::open_or_skip(
            poot_runtime_common::DeviceBackend::Wgpu,
            WgpuContext::new(),
        ) else {
            return;
        };
        let idx = ctx.upload_u32_writable(&[3u32, 0, 2, 1]);
        let data = ctx.upload_f32(&[10.0f32, 20.0, 30.0, 40.0]);
        let out = ctx.alloc_f32(4);

        let staging_snapshot = |ctx: &WgpuContext| -> poot_runtime_common::MemoryCounterSnapshot {
            ctx.memory()
                .into_iter()
                .find(|&(role, _)| role == poot_runtime_common::BufferRole::Staging)
                .map(|(_, snap)| snap)
                .unwrap_or_default()
        };

        let buffer_allocs_before = ctx.buffer_allocs();
        let staging_before = staging_snapshot(&ctx);

        let cached = ctx
            .build_cached_dispatch(
                crate::CachedDispatchRequest {
                    label: "warm_decode_staging",
                    key: "warm_decode_staging_key",
                    kernel: &spv,
                    workgroup: [64, 1, 1],
                    threads: [4, 1, 1],
                },
                &[
                    crate::WgpuKernelArg::at_base(&idx, idx.elem_count()),
                    crate::WgpuKernelArg::at_base(&data, data.elem_count()),
                ],
                crate::WgpuKernelArg::at_base(&out, out.elem_count()),
            )
            .expect("build_cached_dispatch");

        let buffer_allocs_after = ctx.buffer_allocs();
        let staging_after_build = staging_snapshot(&ctx);

        assert_eq!(
            buffer_allocs_after, buffer_allocs_before,
            "the length/error-word buffers are not alloc_f32 calls, so buffer_allocs() must be unchanged"
        );
        assert!(
            staging_after_build.allocations > staging_before.allocations,
            "staging allocation count must increase: before={}, after={}",
            staging_before.allocations,
            staging_after_build.allocations
        );
        assert!(
            staging_after_build.live_bytes > staging_before.live_bytes,
            "staging live bytes must increase: before={}, after={}",
            staging_before.live_bytes,
            staging_after_build.live_bytes
        );

        // F2: `submit_cached` registers the error-word buffer as a pending fault on every call (every
        // index here stays in range, so nothing actually traps); the following `download_f32` is the
        // step-boundary sync that drains it through `stage_pending_faults`, charging its own
        // per-fault Staging buffer on top of `download_f32`'s own readback staging buffer.
        ctx.submit_cached(&[&cached])
            .expect("submit_cached never syncs on its own");
        let got = ctx
            .download_f32(&out)
            .expect("in-range indices must not fault");
        assert_eq!(got, [40.0, 10.0, 30.0, 20.0]);
        let staging_after_download = staging_snapshot(&ctx);
        assert!(
            staging_after_download.allocations > staging_after_build.allocations,
            "download_f32's own readback staging buffer, plus the pending-fault error-word staging \
             stage_pending_faults creates, must both be charged: before={}, after={}",
            staging_after_build.allocations,
            staging_after_download.allocations
        );

        // F2: `read_bytes`'s own readback staging buffer.
        let mut raw = [0u8; 16];
        ctx.read_bytes(&out, &mut raw).expect("read_bytes");
        let staging_after_read_bytes = staging_snapshot(&ctx);
        assert!(
            staging_after_read_bytes.allocations > staging_after_download.allocations,
            "read_bytes's own readback staging buffer must be charged: before={}, after={}",
            staging_after_download.allocations,
            staging_after_read_bytes.allocations
        );

        // F2: `download_segments_u32`'s own concatenated readback staging buffer.
        let _ = ctx
            .download_segments_u32(&[BufferSegment {
                buffer: &idx,
                words: 4,
            }])
            .expect("download_segments_u32");
        let staging_after_segments = staging_snapshot(&ctx);
        assert!(
            staging_after_segments.allocations > staging_after_read_bytes.allocations,
            "download_segments_u32's own readback staging buffer must be charged: before={}, after={}",
            staging_after_read_bytes.allocations,
            staging_after_segments.allocations
        );
    }
}

/// Card 527 review G1: `write_f32`/`write_i32`/`write_u32` are release-checked, `Result`-returning copy
/// entry points, not a panic (round 1's mistake) and not silently unchecked (round 2's
/// mistake, this round's fix). Each test drives the real public API - `WgpuContext::upload_i32_writable` +
/// `WgpuBuffer::with_storage` + `WgpuContext::write_f32` - no forged private field. Needs a real device
/// only to obtain a `wgpu::Buffer` handle; the check itself is host-side bookkeeping.
mod storage_checked_write_tests {

    use crate::WgpuContext;
    use crate::WgpuError;
    use poot_runtime_common::DeviceBackend;
    use poot_runtime_common::device_skip::open_or_skip;
    use poot_target::BufferStorage;

    /// A write into a buffer whose recorded storage genuinely disagrees (never retagged) is refused.
    ///
    /// Mutation (recorded here, never left in the tree; card 527 review G1): removing
    /// `checked_storage(...)?;` from `write_f32` (`crates/poot-wgpu-runtime/src/context/one_shot.rs`) turns
    /// this test red in a release build: the i32-tagged buffer accepts the f32 write silently instead of
    /// being refused. `cargo nextest run --release -p poot-wgpu-runtime
    /// write_into_a_genuinely_mismatched_buffer_is_refused` -> FAILED (`expect_err` sees `Ok`); reverted
    /// -> passes.
    #[test]
    fn write_into_a_genuinely_mismatched_buffer_is_refused() {
        let Some(ctx) = open_or_skip(DeviceBackend::Wgpu, WgpuContext::new()) else {
            return;
        };
        let buf = ctx.upload_i32_writable(&[0, 0, 0, 0]);
        let error = ctx
            .write_f32(&buf, &[1.0, 2.0, 3.0, 4.0])
            .expect_err("an i32-tagged buffer must not accept an f32 write");
        assert!(matches!(
            error,
            WgpuError::RepresentationMismatch {
                op: "write_f32",
                ..
            }
        ));
    }

    /// A buffer retagged to the write's storage (card 527 review G1) accepts the write cleanly - the
    /// check is not vacuously always-failing, and a legitimate lane flip is not blocked.
    #[test]
    fn write_into_a_buffer_retagged_to_match_binds_cleanly() {
        let Some(ctx) = open_or_skip(DeviceBackend::Wgpu, WgpuContext::new()) else {
            return;
        };
        let buf = ctx
            .upload_i32_writable(&[0, 0, 0, 0])
            .with_storage(BufferStorage::f32());
        ctx.write_f32(&buf, &[1.0, 2.0, 3.0, 4.0])
            .expect("a buffer retagged to f32 must accept an f32 write");
    }
}

/// GP (spec 007): a profiled context records a dispatch with positive host wall, byte counts, and
/// (when the adapter has TIMESTAMP_QUERY) a positive device time. The result matches the unprofiled path.
/// In-crate (not `tests/`) because it drives `WgpuContext::timestamps_available`, `pub(crate)` only.
mod profiled_dispatch_tests {
    use crate::WgpuContext;
    use poot_codegen::CompiledKernel;
    use poot_runtime_common::DeviceBackend;
    use poot_runtime_common::device_skip::{open_or_skip, skip_unsupported};

    fn spv_for(body: &poot_kernel_ir::Body, name: &str) -> CompiledKernel {
        let dir = std::env::temp_dir().join("poot-wgpu-runtime-test");
        std::fs::create_dir_all(&dir).unwrap();
        let out = poot_codegen::artifact_path(&dir, name, poot_codegen::CodegenTarget::SpirvVulkan);
        let artifact = poot_codegen::compile_kernel(body, poot_target::Backend::SpirvVulkan, &out)
            .expect("compile spirv");
        poot_codegen::kernel_handle(body, &artifact).unwrap()
    }

    #[test]
    fn profiled_dispatch_records_stats() {
        let Some(ctx) = open_or_skip(DeviceBackend::Wgpu, WgpuContext::new_with_device_timing(64))
        else {
            return;
        };
        let spv = spv_for(&poot_kernel_ir::fixtures::add_kernel(), "add");
        let a = ctx.upload_f32(&[1.0, 2.0, 3.0, 4.0, 5.0]);
        let b = ctx.upload_f32(&[10.0, 20.0, 30.0, 40.0, 50.0]);
        let out = ctx.alloc_f32(5);
        let dispatch = ctx
            .build_cached_dispatch(
                crate::CachedDispatchRequest {
                    label: "add",
                    key: "add",
                    kernel: &spv,
                    workgroup: [64, 1, 1],
                    threads: [5, 1, 1],
                },
                &[
                    crate::WgpuKernelArg::at_base(&a, 5),
                    crate::WgpuKernelArg::at_base(&b, 5),
                ],
                crate::WgpuKernelArg::at_base(&out, 5),
            )
            .expect("build cached dispatch");
        ctx.submit_cached(&[&dispatch]).expect("submit");
        assert_eq!(
            ctx.download_f32(&out).unwrap(),
            [11.0, 22.0, 33.0, 44.0, 55.0]
        );

        if ctx.timestamps_available() {
            let timing = ctx
                .drain_device_timing()
                .expect("drain_device_timing reports no fault")
                .expect("timestamps available but drain_device_timing reported nothing");
            assert_eq!(timing.per_dispatch.len(), 1, "one dispatch recorded");
            assert!(timing.sum.as_nanos() > 0, "positive device time");
            eprintln!("device time: {:?}", timing.sum);
        } else {
            eprintln!("TIMESTAMP_QUERY unavailable; no device time recorded (FR-005)");
        }
    }

    /// Card 547a: the Card 552 typed device-timing path's per-batch timestamp
    /// resolve/read buffers (`WgpuContext::submit_encoded`'s `query_set`/`ts_guard`, built only when
    /// `TIMESTAMP_QUERY` is available and device timing is on) must be visible to `MemoryCounters`
    /// under `BufferRole::Staging`, not only `alloc_f32`. Skips cleanly when the adapter has no
    /// `TIMESTAMP_QUERY` (`query_set` then always stays `None` and charges nothing, which is
    /// correct, not a gap to test here).
    ///
    /// Mutation (recorded here, applied by hand, never left in the tree; card 547a): in
    /// `WgpuContext::submit_encoded` (`crates/poot-wgpu-runtime/src/context/dispatch.rs`), changed `let guard
    /// = self.tag_alloc(BufferRole::Staging, (bytes * 2) as usize);` to charge a fresh, disconnected
    /// `MemoryCounters::new()` instead. Result: RED - "the typed device-timing path's timestamp
    /// buffers must be charged under BufferRole::Staging: before=0, after=0" (no increase).
    /// Reverted: GREEN.
    #[test]
    fn device_timed_batch_charges_its_timestamp_buffers_as_staging() {
        let Some(ctx) = open_or_skip(DeviceBackend::Wgpu, WgpuContext::new_with_device_timing(64))
        else {
            return;
        };
        if !ctx.timestamps_available() {
            skip_unsupported(DeviceBackend::Wgpu, "TIMESTAMP_QUERY (FR-005)");
            return;
        }
        let spv = spv_for(&poot_kernel_ir::fixtures::add_kernel(), "add_ts_staging");
        let a = ctx.upload_f32(&[1.0, 2.0, 3.0, 4.0, 5.0]);
        let b = ctx.upload_f32(&[10.0, 20.0, 30.0, 40.0, 50.0]);
        let out = ctx.alloc_f32(5);
        let dispatch = ctx
            .build_cached_dispatch(
                crate::CachedDispatchRequest {
                    label: "add_ts_staging",
                    key: "add_ts_staging",
                    kernel: &spv,
                    workgroup: [64, 1, 1],
                    threads: [5, 1, 1],
                },
                &[
                    crate::WgpuKernelArg::at_base(&a, 5),
                    crate::WgpuKernelArg::at_base(&b, 5),
                ],
                crate::WgpuKernelArg::at_base(&out, 5),
            )
            .expect("build cached dispatch");
        let staging_before: poot_runtime_common::MemoryCounterSnapshot = ctx
            .memory()
            .into_iter()
            .find(|&(role, _)| role == poot_runtime_common::BufferRole::Staging)
            .map(|(_, snap)| snap)
            .unwrap_or_default();
        ctx.submit_cached(&[&dispatch]).expect("submit");
        let staging_after: poot_runtime_common::MemoryCounterSnapshot = ctx
            .memory()
            .into_iter()
            .find(|&(role, _)| role == poot_runtime_common::BufferRole::Staging)
            .map(|(_, snap)| snap)
            .unwrap_or_default();
        assert!(
            staging_after.allocations > staging_before.allocations,
            "the typed device-timing path's timestamp buffers must be charged under \
             BufferRole::Staging: before={}, after={}",
            staging_before.allocations,
            staging_after.allocations
        );
    }
}

/// Card 628: the marked packed-dequant-style `a*b - c*d` kernel
/// (`no_contract_probe_kernel(true)`) dispatched on real RADV/ACO hardware, checked against the unfused
/// scalar reference bit for bit on rows specifically chosen to be FMA-sensitive - a row where fusing the
/// second multiply into the subtract (one rounding, what `NoContraction`'s absence would let ACO do) gives
/// a different f32 than computing them separately (two roundings), so a passing dispatch is real evidence
/// the decoration worked, not a coincidence of rows where fusion would not have mattered anyway.
mod no_contract_tests {
    use crate::{KernelBuffer, WgpuContext};
    use poot_codegen::CompiledKernel;
    use poot_runtime_common::DeviceBackend;
    use poot_runtime_common::device_skip::open_or_skip;

    fn spv_for(body: &poot_kernel_ir::Body, name: &str) -> CompiledKernel {
        let dir = std::env::temp_dir().join("poot-wgpu-runtime-test");
        std::fs::create_dir_all(&dir).unwrap();
        let out = poot_codegen::artifact_path(&dir, name, poot_codegen::CodegenTarget::SpirvVulkan);
        let artifact = poot_codegen::compile_kernel(body, poot_target::Backend::SpirvVulkan, &out)
            .expect("compile spirv");
        poot_codegen::kernel_handle(body, &artifact).unwrap()
    }

    /// `n` `(a, b, c, d)` rows where `a*b - c*d` computed with two separate f32 roundings (`m1 = a*b`,
    /// `m2 = c*d`, `r = m1 - m2`) differs from the same expression with the second multiply and the
    /// subtract fused into one rounding step (`(-c).mul_add(d, m1)`, exactly what contracting them into an
    /// FMA computes) - i.e. genuinely FMA-sensitive rows, found by a small deterministic search (splitmix64)
    /// so the test is provably a detector rather than an assumption that some row happens to diverge.
    fn fma_sensitive_rows(n: usize) -> Vec<(f32, f32, f32, f32)> {
        let mut state = 0x2545_F491_4F6C_DD1Du64;
        let mut next_unit = || {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            // [0.5, 2.0): keeps every product well within f32 range with plenty of rounding to bite on.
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

    #[test]
    fn spirv_no_contract_marker_matches_unfused_reference_on_fma_sensitive_rows() {
        let Some(ctx) = open_or_skip(DeviceBackend::Wgpu, WgpuContext::new()) else {
            return;
        };
        let rows = fma_sensitive_rows(64);
        let a: Vec<f32> = rows.iter().map(|r| r.0).collect();
        let b: Vec<f32> = rows.iter().map(|r| r.1).collect();
        let c: Vec<f32> = rows.iter().map(|r| r.2).collect();
        let d: Vec<f32> = rows.iter().map(|r| r.3).collect();
        let want: Vec<f32> = rows.iter().map(|&(a, b, c, d)| a * b - c * d).collect();

        let spv = spv_for(
            &poot_kernel_ir::test_support::no_contract_probe_kernel(true),
            "no_contract_marked",
        );
        let mut bufs = [
            KernelBuffer::read_only_f32(&a),
            KernelBuffer::read_only_f32(&b),
            KernelBuffer::read_only_f32(&c),
            KernelBuffer::read_only_f32(&d),
            KernelBuffer::write_f32(rows.len()),
        ];
        ctx.dispatch(
            "no_contract_probe",
            &spv,
            [64, 1, 1],
            [rows.len() as u32, 1, 1],
            &mut bufs,
        )
        .expect("dispatch");
        assert_eq!(
            bufs[4].as_f32(),
            &want[..],
            "SC-002: the NoContraction-marked SPIR-V kernel diverged from the unfused scalar reference on \
             an FMA-sensitive row - RADV/ACO contracted the marked subtract with one of its producing \
             multiplies despite the decoration"
        );
    }

    /// The mutation half of SC-002 (dropping the marker) as a real-hardware detector, not just the
    /// structural absence check in `poot-codegen`'s `no_contract.rs`: with `no_contract_probe_kernel(false)`
    /// (the unmarked body), RADV/ACO fuses the second multiply into the subtract by default (confirms
    /// dquant.md 3.3's R1 risk is real on this hardware, not merely theoretical), so the unmarked dispatch
    /// diverges from the unfused reference on the same FMA-sensitive rows the marked test uses.
    #[test]
    fn spirv_unmarked_probe_diverges_from_unfused_reference_on_the_same_rows() {
        let Some(ctx) = open_or_skip(DeviceBackend::Wgpu, WgpuContext::new()) else {
            return;
        };
        let rows = fma_sensitive_rows(64);
        let a: Vec<f32> = rows.iter().map(|r| r.0).collect();
        let b: Vec<f32> = rows.iter().map(|r| r.1).collect();
        let c: Vec<f32> = rows.iter().map(|r| r.2).collect();
        let d: Vec<f32> = rows.iter().map(|r| r.3).collect();
        let want: Vec<f32> = rows.iter().map(|&(a, b, c, d)| a * b - c * d).collect();

        let spv = spv_for(
            &poot_kernel_ir::test_support::no_contract_probe_kernel(false),
            "no_contract_unmarked",
        );
        let mut bufs = [
            KernelBuffer::read_only_f32(&a),
            KernelBuffer::read_only_f32(&b),
            KernelBuffer::read_only_f32(&c),
            KernelBuffer::read_only_f32(&d),
            KernelBuffer::write_f32(rows.len()),
        ];
        ctx.dispatch(
            "no_contract_probe",
            &spv,
            [64, 1, 1],
            [rows.len() as u32, 1, 1],
            &mut bufs,
        )
        .expect("dispatch");
        assert_ne!(
            bufs[4].as_f32(),
            &want[..],
            "expected the unmarked probe to diverge from the unfused reference on at least one \
             FMA-sensitive row (RADV/ACO contracting by default) - if this now matches, either this \
             hardware/driver stopped contracting by default (re-check the marked test still adds value) or \
             `fma_sensitive_rows` needs revisiting"
        );
    }
}

/// Card 144 / spec 134 P0.75: real dispatch (not just static llc/spirv-val) of the vec4-load SPIR-V shape
/// from `tests/fixtures/dispatch_probe/`, through `WgpuContext` on RADV with a readback check. In-crate (not
/// `tests/`) because it drives `KernelBuffer::read_write_f32`, `pub(crate)` only (dead-pub has no
/// exemption for a pub item an integration test alone would keep alive). The fixture is hand-written raw
/// LLVM IR (not a `poot_kernel_ir::Body`), so this shells out to `llc` directly, skip-if-absent, same
/// convention as `poot-codegen/tests/llc.rs`; `tests/dispatch_probe.rs` keeps the other two (negative and
/// mixed-scalar-vec4) cases, which need no `read_write_f32`.
mod vec4_probe_tests {
    use poot_codegen::{ArgSchema, CompiledKernel};
    use poot_target::ArgAccess;
    use std::path::PathBuf;
    use std::process::Command;

    use crate::{KernelBuffer, WgpuContext};
    use poot_codegen::KernelCode;
    use poot_runtime_common::DeviceBackend;
    use poot_runtime_common::device_skip::open_or_skip;

    fn probe_dir() -> PathBuf {
        let d = std::env::temp_dir().join("poot-wgpu-runtime-vec4-probe");
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    /// Compile raw SPIR-V-target LLVM IR text to a `.spv` via system `llc`, then validate it with
    /// `spirv-val`. Panics with the tool's stderr on failure (a hard gate, not a skip; the caller already
    /// required `llc` and `spirv-val`).
    fn compile_and_validate(ll_source: &str, tag: &str) -> Vec<u8> {
        let dir = probe_dir();
        let ll_path = dir.join(format!("{tag}.ll"));
        std::fs::write(&ll_path, ll_source).unwrap();
        let spv_path = dir.join(format!("{tag}.spv"));
        let llc = std::env::var("POOT_LLC").unwrap_or_else(|_| "llc".to_string());
        let out = Command::new(&llc)
            .args([
                "-O0",
                "-filetype=obj",
                "--spirv-ext=+SPV_EXT_shader_atomic_float_add",
            ])
            .arg(&ll_path)
            .arg("-o")
            .arg(&spv_path)
            .output()
            .expect("failed to run llc");
        assert!(
            out.status.success(),
            "llc failed for {tag}:\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
        let bytes = std::fs::read(&spv_path).unwrap();
        let v = Command::new("spirv-val")
            .arg("--target-env")
            .arg("vulkan1.3")
            .arg(&spv_path)
            .output()
            .expect("failed to run spirv-val");
        assert!(
            v.status.success(),
            "spirv-val failed for {tag}:\n{}",
            String::from_utf8_lossy(&v.stderr)
        );
        bytes
    }

    /// Wrap hand-written raw-LLVM-IR SPIR-V (not `poot_kernel_ir::Body` + `poot_codegen`) as a
    /// dispatchable [`CompiledKernel`] (card 608's sanctioned "imported kernel" escape hatch: this fixture
    /// is not compiler output, so the test builds the handle itself).
    fn kernel_from_spv(spv: &[u8], args: Vec<ArgSchema>) -> CompiledKernel {
        let words: Vec<u32> = spv
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        // SAFETY: `spv` is `llc`/`spirv-val`-clean SPIR-V (checked by `compile_and_validate`) whose
        // bindings match `args` exactly, by construction of this fixture.
        unsafe {
            CompiledKernel::new(
                poot_target::TargetId::Gpu(poot_target::Backend::SpirvVulkan),
                "main",
                KernelCode::SpirvWords(words.into_boxed_slice()),
                args,
                false,
            )
        }
    }

    /// Case 1 (FR-004 / SC-003): a storage buffer declared with a `<4 x float>` element type
    /// (`A1_vec4_typed_buffer_WORKS.ll`, not a bitcast over a scalar-element resource). 64 lanes (one
    /// workgroup) each vec4-load their own 4-float slot, add 1 to every lane, and store it back, checking
    /// the round trip through wgpu/RADV for every lane.
    #[test]
    fn vec4_load_store_runs_on_gpu() {
        poot_test_util::toolchain::require_tools(&["llc", "spirv-val"]);
        let Some(ctx) = open_or_skip(DeviceBackend::Wgpu, WgpuContext::new()) else {
            return;
        };
        let ll = include_str!("../tests/fixtures/dispatch_probe/A1_vec4_typed_buffer_WORKS.ll");
        let spv = compile_and_validate(ll, "a1_vec4");

        // 64 lanes * 4 floats/lane = 256 floats; values 1..=256 make every lane's vec4 distinguishable.
        let input: Vec<f32> = (1..=256).map(|i| i as f32).collect();
        let mut bufs = [KernelBuffer::read_write_f32(&input)];
        let kernel = kernel_from_spv(
            &spv,
            vec![ArgSchema::new(
                poot_target::ElementKind::F32,
                ArgAccess::Write,
            )],
        );
        ctx.dispatch("a1_vec4", &kernel, [64, 1, 1], [64, 1, 1], &mut bufs)
            .expect("dispatch");

        let want: Vec<f32> = input.iter().map(|x| x + 1.0).collect();
        assert_eq!(bufs[0].as_f32(), &want[..], "vec4 load+store mismatch");
    }
}

#[path = "tests/cached_pass_packing.rs"]
mod cached_pass_packing;

/// Card 547a SC-003: a BF16 buffer written and read through the storage-typed primitives
/// (`alloc_storage`/`write_bytes`/`read_bytes`) round-trips bit for bit, with exactly `elems * 2`
/// bytes read.
///
/// Mutation (recorded here, applied by hand against real hardware, never left in the tree): in this
/// test, requested `elems * 4` bytes (as if every element were a 4-byte f32 lane) instead of `elems *
/// 2`. Result: RED - wgpu's own validation layer panicked before any native copy ("Copy at offset 0
/// for 68 bytes would end up overrunning the bounds of the Source buffer of size 36"; 17 elements:
/// `36` is the real BF16 allocation, padded from 34 to the next 4-byte multiple, `68 = 17*4` the
/// wrongly-doubled request). Reverted: GREEN, exact bit-for-bit round trip at the true `elems * 2`
/// byte count.
#[test]
fn bf16_round_trips_through_the_storage_typed_primitives_with_exactly_elems_times_2_bytes_gpu() {
    use crate::WgpuContext;
    use poot_runtime_common::device_skip::open_or_skip;
    use poot_runtime_common::{BufferRole, DeviceBackend};

    let Some(ctx) = open_or_skip(DeviceBackend::Wgpu, WgpuContext::new()) else {
        return;
    };
    let elems = 17usize; // odd count: a 4-byte-lane mutation would desync the tail element.
    let want_bits: Vec<u16> = (0..elems as u16).map(|i| 0x3F00 + i).collect();
    let bytes: Vec<u8> = want_bits.iter().flat_map(|b| b.to_le_bytes()).collect();
    assert_eq!(bytes.len(), elems * 2, "fixture bytes must be elems * 2");

    let buf = ctx
        .alloc_storage(BufferRole::Activation, BufferStorage::bf16(), elems)
        .expect("alloc");
    write_host_bytes(&ctx, &buf, 0, &bytes).expect("write_with");

    let mut got = vec![0u8; elems * 2];
    ctx.read_bytes(&buf, &mut got).expect("read_bytes");
    assert_eq!(
        got.len(),
        elems * 2,
        "read_bytes must read exactly elems * 2 bytes for a bf16-width buffer"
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

/// Card 547a: `read_bytes` with an `out` longer than the source buffer's byte capacity must
/// return the typed [`WgpuError::RangeOutOfBounds`] (mirroring [`WgpuContext::write_with`]'s own
/// `checked_byte_range` check), never panic inside wgpu's own validation layer. A BF16 buffer (odd
/// element count, so its allocated capacity is itself padded to a 4-byte multiple below the
/// requested-but-refused size) checks that an `out.len()` not a multiple of 4 never overruns the
/// source's allocated capacity on the device-side padded copy.
///
/// Mutation (recorded here, applied by hand against real hardware, never left in the tree; card 547a): in `WgpuContext::read_bytes` (`crates/poot-wgpu-runtime/src/context/readback.rs`), removed the
/// `checked_byte_range("read_bytes", b, 0, out.len())?;` call at the top of the function (the
/// `size`/`padded_capacity` cap stays, so the device-side copy itself does not overrun - it is the
/// final `out.copy_from_slice(&data[..out.len()])` that reads past the now-shorter mapped range).
/// Result: RED - a raw Rust slice-index panic instead of this test's `.expect_err(...)` observing a
/// clean `Err`: `thread '...' panicked at crates/poot-wgpu-runtime/src/context/readback.rs:190:38: range
/// end index 68 out of range for slice of length 36` (17 bf16 elements: 34 real bytes padded to 36;
/// `68 = 17*4` the oversized request). Reverted: GREEN.
#[test]
fn read_bytes_past_the_buffers_end_is_a_typed_refusal_not_a_wgpu_panic_gpu() {
    use crate::WgpuContext;
    use poot_runtime_common::device_skip::open_or_skip;
    use poot_runtime_common::{BufferRole, DeviceBackend};

    let Some(ctx) = open_or_skip(DeviceBackend::Wgpu, WgpuContext::new()) else {
        return;
    };
    let elems = 17usize; // odd count: real capacity (34 bytes) is itself not a multiple of 4.
    let buf = ctx
        .alloc_storage(BufferRole::Activation, BufferStorage::bf16(), elems)
        .expect("alloc");

    let mut too_long = vec![0u8; elems * 4]; // real capacity is elems * 2 = 34 bytes.
    let err = ctx
        .read_bytes(&buf, &mut too_long)
        .expect_err("a read past the buffer's byte capacity must be refused, not panic");
    assert!(
        matches!(err, WgpuError::RangeOutOfBounds { .. }),
        "expected RangeOutOfBounds, got {err:?}"
    );

    // The in-bounds read this refusal guards must still work.
    let mut in_bounds = vec![0u8; elems * 2];
    ctx.read_bytes(&buf, &mut in_bounds)
        .expect("an in-bounds read_bytes must still succeed");
}

/// Card 552 review F1/F2/F6: one submit path (`WgpuContext::submit_encoded`) serves both the
/// counters-only default and the typed detailed-timing path, and `WgpuContext::discard_device_timing`
/// prevents a failed step's registrations from leaking into the next one's drain.
mod device_timing_tests {
    use crate::{CachedDispatch, WgpuBuffer, WgpuContext};
    use poot_codegen::CompiledKernel;
    use poot_runtime_common::DeviceBackend;
    use poot_runtime_common::device_skip::open_or_skip;

    fn kernel(body: &poot_kernel_ir::Body, name: &str) -> CompiledKernel {
        let dir = std::env::temp_dir().join("poot-wgpu-runtime-device-timing-test");
        std::fs::create_dir_all(&dir).unwrap();
        let path =
            poot_codegen::artifact_path(&dir, name, poot_codegen::CodegenTarget::SpirvVulkan);
        let artifact =
            poot_codegen::compile_kernel(body, poot_target::Backend::SpirvVulkan, &path).unwrap();
        poot_codegen::kernel_handle(body, &artifact).unwrap()
    }

    fn cached(
        ctx: &WgpuContext,
        label: &str,
        key: &str,
        kernel: &CompiledKernel,
        inputs: &[&WgpuBuffer],
        output: &WgpuBuffer,
        threads: u32,
    ) -> CachedDispatch {
        let input_lens: Vec<usize> = inputs.iter().map(|b| b.elem_count()).collect();
        ctx.build_cached_dispatch(
            crate::CachedDispatchRequest {
                label,
                key,
                kernel,
                workgroup: [64, 1, 1],
                threads: [threads, 1, 1],
            },
            &inputs
                .iter()
                .zip(&input_lens)
                .map(|(buffer, &len)| crate::WgpuKernelArg::at_base(buffer, len))
                .collect::<Vec<_>>(),
            crate::WgpuKernelArg::at_base(output, output.elem_count()),
        )
        .unwrap()
    }

    /// One two-dispatch batch (add, then square) run on a fresh context, returning the output and
    /// the `submits()` delta `submit_cached` touched (the diagnostic launch-tax counter: one
    /// `queue.submit` per `submit_cached` call).
    fn run_batch(ctx: &WgpuContext, seed: f32) -> (Vec<f32>, usize) {
        let add = kernel(&poot_kernel_ir::fixtures::add_kernel(), "dt-add");
        let square = kernel(&poot_kernel_ir::test_support::square_kernel(), "dt-square");
        let a = ctx.upload_f32(&[seed, seed + 1.0]);
        let b = ctx.upload_f32(&[seed + 2.0, seed + 3.0]);
        let sum = ctx.alloc_f32(2);
        let out = ctx.alloc_f32(2);
        let d1 = cached(ctx, "dt-0", "dt-add", &add, &[&a, &b], &sum, 2);
        let d2 = cached(ctx, "dt-1", "dt-square", &square, &[&sum], &out, 2);
        let before = ctx.submits();
        ctx.submit_cached(&[&d1, &d2]).unwrap();
        ctx.poll_wait().unwrap();
        (ctx.download_f32(&out).unwrap(), ctx.submits() - before)
    }

    /// Serial iterations of the `spin_busy` probe's dependent chain per lane in the timeout row. It only needs
    /// to outlast [`WAIT_BOUND`] by a wide margin on any GPU and to stay far below the driver's hang timeout.
    const SPIN_ITERATIONS: u32 = 800_000_000;

    /// The configured wait bound of the timeout row: fixed, not derived from a measurement.
    const WAIT_BOUND: std::time::Duration = std::time::Duration::from_millis(100);

    /// SC-004 (wgpu): a wait that outlasts its configured bound fails with the typed `WaitTimeout`, after at
    /// least that bound, and poisons the context; the next call is `Poisoned`. The work is the `spin_busy`
    /// probe (`poot-rocm-device`'s committed fixture), a single-lane busy loop of [`SPIN_ITERATIONS`]
    /// serial iterations: its duration is a property of the kernel, not of how fast or contended the GPU is, so
    /// the fixed [`WAIT_BOUND`] is outlasted on any device (a first measured run made the bound a function of
    /// the machine's load, which flaked both ways). Mutation: pass `timeout: None` in `WgpuContext::wait_idle`;
    /// the wait runs until the dispatch finishes and returns `Ok` (red). Mutation: do not poison the context
    /// on the timeout; the next call is not `Poisoned` (red).
    #[test]
    fn a_wait_past_its_bound_times_out_and_poisons_the_context() {
        let Some(ctx) = open_or_skip(
            DeviceBackend::Wgpu,
            WgpuContext::new_with_options(crate::WgpuContextOptions {
                wait_timeout: WAIT_BOUND,
                ..crate::WgpuContextOptions::default()
            }),
        ) else {
            return;
        };
        let body = super::probe_body("spin_busy");
        let spin = kernel(&body, "spin-busy");
        let iterations = ctx.upload_u32(&[SPIN_ITERATIONS]);
        let out = ctx.alloc_f32(1);
        let d = cached(&ctx, "spin-0", "spin-busy", &spin, &[&iterations], &out, 1);
        ctx.submit_cached(&[&d]).unwrap();
        let start = std::time::Instant::now();
        let timed_out = ctx.poll_wait();
        let elapsed = start.elapsed();
        assert!(
            matches!(timed_out, Err(crate::WgpuError::WaitTimeout { .. })),
            "got {timed_out:?} after {elapsed:?}"
        );
        assert!(
            elapsed >= WAIT_BOUND,
            "the wait ended at {elapsed:?}, before its {WAIT_BOUND:?} bound"
        );
        let refused = ctx.poll_wait();
        assert!(
            matches!(refused, Err(crate::WgpuError::Poisoned { .. })),
            "got {refused:?}"
        );
    }

    /// The link calibration a context times as it opens has its own time limit: a context whose configured wait
    /// bound no wait could meet still opens, with its links timed.
    ///
    /// Mutation: wait in `external::calibrate` under the context's `wait_timeout`; the open fails with
    /// `WgpuError::Calibration`.
    #[test]
    fn a_context_opens_and_times_its_links_whatever_its_wait_bound() {
        if open_or_skip(DeviceBackend::Wgpu, WgpuContext::new()).is_none() {
            return;
        }
        let context = WgpuContext::new_with_options(crate::WgpuContextOptions {
            wait_timeout: std::time::Duration::ZERO,
            ..crate::WgpuContextOptions::default()
        })
        .expect("the open is not bound by the wait bound");
        let topology = context.memory_topology();
        assert!(topology.staging.known().is_some(), "{topology:?}");
        assert!(
            topology.completion_wait_ns.known().is_some(),
            "{topology:?}"
        );
    }

    /// Card 552: the one `submit_encoded` path - a counters-only context and a detailed-
    /// timing context running the identical batch produce bit-identical output and the same
    /// `submits()` delta (one `queue.submit` per `submit_cached` call either way); only the compute-
    /// pass *shape* differs (batched vs per-dispatch), never the submission/output cost, which
    /// must stay unchanged.
    ///
    /// MUTATION (recorded here, not left in the tree; Card 552): in `submit_encoded`,
    /// change `let attributed = self.profiler.is_some() || self.device_timing.get();` to `let
    /// attributed = self.profiler.is_some();` (ignore `device_timing` for the pass-shape/query-set
    /// decision - the bug this review flagged before the fix). Result: RED - the detailed run's
    /// `device_time()` stays `Unknown` because no query set was ever built, so this test's
    /// `assert!(matches!(detailed_time, DeviceTime::Measured(_)))` fails. Reverted: GREEN.
    #[test]
    fn counters_only_and_detailed_contexts_agree_on_output_and_submit_count_gpu() {
        let Some(plain) = open_or_skip(DeviceBackend::Wgpu, WgpuContext::new()) else {
            return;
        };
        let Some(detailed) =
            open_or_skip(DeviceBackend::Wgpu, WgpuContext::new_with_device_timing(4))
        else {
            return;
        };

        let (plain_out, plain_submits) = run_batch(&plain, 1.0);
        let (detailed_out, detailed_submits) = run_batch(&detailed, 1.0);

        assert_eq!(
            plain_out, detailed_out,
            "identical inputs must give identical outputs"
        );
        assert_eq!(
            plain_submits, detailed_submits,
            "one submit_cached call must cost one queue.submit either way"
        );

        // The detailed context actually collected something (proving the query-set/timestamp path
        // really ran, not just that it was skipped identically to the plain path).
        let detailed_time = detailed
            .drain_device_timing()
            .expect("drain_device_timing reports no fault");
        assert!(
            detailed_time.is_some(),
            "a detailed context must have collected per-dispatch device time"
        );
        assert!(
            plain
                .drain_device_timing()
                .expect("drain_device_timing reports no fault")
                .is_none(),
            "a plain context must never collect device timing"
        );
    }

    /// Card 552: a step that registers pending device timing and then fails (here,
    /// simulated by discarding instead of draining - the same call `WgpuDevice::replay`/`abort`
    /// make on a real failure) must not contaminate the next step's drain. Without
    /// `discard_device_timing`, the next step's `drain_device_timing` would sum both steps'
    /// dispatches and misattribute the first step's ticks onto the second step's (different)
    /// dispatch indices.
    ///
    /// MUTATION (recorded here, not left in the tree; Card 552): comment out the
    /// `ctx.discard_device_timing();` call below (matching the pre-fix `WgpuDevice::replay`, which
    /// never discarded). Result: RED - the second batch's drain reports 4 dispatches (2 leaked from
    /// the "failed" first batch + 2 of its own) instead of 2, so this test's
    /// `assert_eq!(second.per_dispatch.len(), 2)` fails with `left: 4, right: 2`. Restored: GREEN.
    #[test]
    fn discard_device_timing_prevents_cross_step_contamination_gpu() {
        let Some(ctx) = open_or_skip(DeviceBackend::Wgpu, WgpuContext::new_with_device_timing(4))
        else {
            return;
        };

        // Step 1: registers pending device timing, then "fails" (discarded, never drained) - the
        // same thing a real kernel-assert fault or a mid-replay submit error would trigger via
        // `WgpuDevice::replay`'s own leading `discard_device_timing` call on the *next* step, or
        // `abort`'s defensive one on this step.
        let (_out1, ..) = run_batch(&ctx, 10.0);
        ctx.discard_device_timing();

        // Step 2: a fresh batch. Its drain must reflect only its own two dispatches.
        let (_out2, ..) = run_batch(&ctx, 20.0);
        let second = ctx
            .drain_device_timing()
            .expect("drain_device_timing reports no fault")
            .expect("step 2 must have collected its own device timing");
        assert_eq!(
            second.per_dispatch.len(),
            2,
            "step 2's drain must not include step 1's discarded dispatches"
        );
        assert_eq!(
            second.per_dispatch.iter().map(|(i, _)| *i).max(),
            Some(1),
            "step 2's dispatch indices must restart at 0, not continue from step 1's"
        );
    }

    /// Card 552: a declared `max_in_flight_queries` bound of 1 is actually enforced - two
    /// `submit_cached` calls before any drain register two pending readbacks, which must not both
    /// stay pending at once; the second registration drains the first early (an extra `waits()`),
    /// and the step's own final `drain_device_timing` still sums both dispatches correctly (no
    /// resource is ever reused while still in flight, no data is lost to the early drain).
    ///
    /// MUTATION (recorded here, not left in the tree; Card 552): in `Context::
    /// drain_for_capacity`, change `while self.pending_device_timing.borrow().len() >= bound` to
    /// `while false` (never enforce the bound - the pre-fix dead-config behavior). Result: RED -
    /// this test's `assert!(waits_after > waits_before)` fails (no early drain ever happened, so
    /// `waits()` does not move between the two `submit_cached` calls). Reverted: GREEN.
    #[test]
    fn max_in_flight_queries_bound_is_enforced_gpu() {
        let Some(ctx) = open_or_skip(DeviceBackend::Wgpu, WgpuContext::new_with_device_timing(1))
        else {
            return;
        };
        let add = kernel(&poot_kernel_ir::fixtures::add_kernel(), "dt-inflight-add");
        let a = ctx.upload_f32(&[1.0, 2.0]);
        let b = ctx.upload_f32(&[3.0, 4.0]);
        let out1 = ctx.alloc_f32(2);
        let out2 = ctx.alloc_f32(2);
        let d1 = cached(
            &ctx,
            "dt-inflight-0",
            "dt-inflight-add",
            &add,
            &[&a, &b],
            &out1,
            2,
        );
        let d2 = cached(
            &ctx,
            "dt-inflight-1",
            "dt-inflight-add",
            &add,
            &[&a, &b],
            &out2,
            2,
        );

        ctx.submit_cached(&[&d1]).unwrap();
        let waits_before = ctx.counters().snapshot().waits;
        // With the bound at 1, this second registration must drain the first early.
        ctx.submit_cached(&[&d2]).unwrap();
        let waits_after = ctx.counters().snapshot().waits;
        assert!(
            waits_after > waits_before,
            "a second registration past the bound of 1 must poll/drain the first early"
        );

        ctx.poll_wait().unwrap();
        let result = ctx
            .drain_device_timing()
            .expect("drain_device_timing reports no fault")
            .expect("both submissions' device timing must still be collected");
        assert_eq!(
            result.per_dispatch.len(),
            2,
            "the early-drained first dispatch and the final-drained second must both be present"
        );
    }
}

/// POOT-1074: a write at a non-zero byte offset lands there and leaves its neighbours intact; an offset
/// outside the buffer, an overflowing one and a misaligned one are typed refusals that write nothing.
/// Mutation: ignore `offset` in `WgpuContext::write_with` (pass 0 to `queue.write_buffer`); the neighbour
/// check goes red.
#[test]
fn a_write_at_an_offset_leaves_its_neighbours_intact_and_bad_ranges_are_typed() {
    use crate::{WgpuContext, WgpuError};
    use poot_runtime_common::device_skip::open_or_skip;
    use poot_runtime_common::{BufferRole, DeviceBackend};

    let Some(ctx) = open_or_skip(DeviceBackend::Wgpu, WgpuContext::new()) else {
        return;
    };
    let words =
        |values: &[f32]| -> Vec<u8> { values.iter().flat_map(|v| v.to_le_bytes()).collect() };
    let buf = ctx
        .alloc_storage(BufferRole::State, BufferStorage::f32(), 4)
        .expect("alloc");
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
                WgpuError::RangeOutOfBounds { .. } | WgpuError::RangeOverflow { .. }
            ),
            "offset {offset} len {len}: {error:?}"
        );
    }
    for (offset, len) in [(2, 4), (4, 2)] {
        let error = write_host_bytes(&ctx, &buf, offset, &vec![0u8; len]).unwrap_err();
        assert!(
            matches!(error, WgpuError::Misaligned { .. }),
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

/// Write `bytes` at `offset` of `buf` through the context's one write primitive, `write_with` (a test helper:
/// the contexts have no slice-taking write of their own).
fn write_host_bytes(
    ctx: &crate::WgpuContext,
    buf: &crate::WgpuBuffer,
    offset: usize,
    bytes: &[u8],
) -> Result<(), crate::WgpuError> {
    ctx.write_with(buf, offset, bytes.len(), &mut |range, out| {
        out.copy_from_slice(&bytes[range.start - offset..range.end - offset]);
    })
}

/// POOT-1313: an upload to a device that is gone names the device instead of reporting a misaligned
/// range (`write_with` returns `WgpuError::DeviceLost` when wgpu yields no staging view). Driven through the production `write_with` on a device the
/// test destroyed, the stand-in for the context a dispatch past the display watchdog resets.
/// Mutation: map the missing staging view back to `WgpuError::Misaligned`; the match goes red.
#[test]
fn an_upload_to_a_lost_device_is_a_device_loss_not_a_misaligned_range() {
    use crate::{WgpuContext, WgpuError};
    use poot_runtime_common::device_skip::open_or_skip;
    use poot_runtime_common::{BufferRole, DeviceBackend};

    let Some(ctx) = open_or_skip(DeviceBackend::Wgpu, WgpuContext::new()) else {
        return;
    };
    let buf = ctx
        .alloc_storage(BufferRole::State, BufferStorage::f32(), 4)
        .expect("alloc");
    ctx.device.destroy();
    let error = write_host_bytes(&ctx, &buf, 0, &[0u8; 16]).unwrap_err();
    // Either is right and wgpu decides which: a destroyed device reports its loss through the lost callback
    // when that has fired by now (`DeviceLost`), and otherwise the refused allocation is all the write can name
    // (`StagingRefused`). The row pins what matters: neither is `Misaligned`.
    assert!(
        matches!(
            error,
            WgpuError::DeviceLost(_) | WgpuError::StagingRefused { .. }
        ),
        "a write to a destroyed device: {error:?}"
    );
}

/// Multi-tensor uploads where each individual `write_with` call is smaller than
/// `WRITE_CHUNK_BYTES` (32 MiB < 64 MiB) still flush at `FLUSH_STAGING_BYTES` and retire completed
/// staging before exceeding `PENDING_STAGING_BYTES` (128 MiB), and tensors above 64 MiB receive
/// dedicated memory blocks without 256 MiB slab tail waste.
///
/// Mutations (each observed RED on Strix Halo RADV, then reverted):
/// 1. Reset `unsubmitted_bytes = padded` per write instead of accumulating across calls:
///    RED - `peak_staging_bytes=402653184` (384 MiB) > ceiling `138412032`, `submit_delta=0`,
///    `wait_delta=0`.
/// 2. Disable `StagingWindow::needs_retire` (submit without polling/waiting on oldest in-flight
///    uploads): RED - `wait_delta=0` (expected `>= 2`), and both `staging_window_tests` fail.
/// 3. Open the device with `wgpu::MemoryHints::Performance` (256 MiB blocks): RED -
///    `allocated_delta=440401920`, `reserved_delta=805306368`, `slab_waste=364904448` (348 MiB)
///    > `16777216` (16 MiB); reverted to `MemoryHints::MemoryUsage`: `slab_waste=0`.
#[test]
fn many_sub_threshold_writes_bound_live_staging_and_large_weights_avoid_slab_waste_gpu() {
    use crate::WgpuContext;
    use crate::context::transfer::PENDING_STAGING_BYTES;
    use poot_runtime_common::device_skip::open_or_skip;
    use poot_runtime_common::{BufferRole, DeviceBackend};

    let Some(ctx) = open_or_skip(DeviceBackend::Wgpu, WgpuContext::new()) else {
        return;
    };

    const TENSORS: usize = 12;
    const TENSOR_BYTES: usize = 32 << 20;
    const TENSOR_WORDS: usize = TENSOR_BYTES / 4;

    let tensors: Vec<_> = (0..TENSORS)
        .map(|_| {
            ctx.alloc_storage(BufferRole::Weight, BufferStorage::i32(), TENSOR_WORDS)
                .expect("alloc 32 MiB weight")
        })
        .collect();

    let baseline_allocated = ctx
        .device
        .generate_allocator_report()
        .map(|r| r.total_allocated_bytes);
    let counters_before = ctx.counters().snapshot();
    let mut peak_staging_bytes = 0u64;

    let expected_word = |tensor: usize, word_idx: usize| -> u32 {
        ((tensor as u32 + 1).wrapping_mul(0x9E37_79B9)) ^ (word_idx as u32)
    };

    for (i, buf) in tensors.iter().enumerate() {
        ctx.write_with(buf, 0, TENSOR_BYTES, &mut |range, out| {
            let base_word = range.start / 4;
            for (k, slot) in out.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                *slot = expected_word(i, base_word + k).to_le_bytes();
            }
        })
        .expect("write_with 32 MiB tensor");

        if let (Some(base), Some(report)) =
            (baseline_allocated, ctx.device.generate_allocator_report())
        {
            let extra = report.total_allocated_bytes.saturating_sub(base);
            peak_staging_bytes = peak_staging_bytes.max(extra);
        }
    }

    let counters_after = ctx.counters().snapshot();
    let submit_delta = counters_after.native_submits - counters_before.native_submits;
    let wait_delta = counters_after.waits - counters_before.waits;
    eprintln!(
        "multi-tensor upload: peak_staging_bytes={peak_staging_bytes}, submit_delta={submit_delta}, wait_delta={wait_delta}"
    );

    if baseline_allocated.is_some() {
        let ceiling = (PENDING_STAGING_BYTES as u64) + (4 << 20);
        assert!(
            peak_staging_bytes <= ceiling,
            "live staging across {TENSORS}x32 MiB writes reached {peak_staging_bytes} bytes, exceeding ceiling {ceiling}"
        );
    }
    assert!(
        submit_delta >= 6,
        "expected at least 6 upload submissions for 384 MiB at 64 MiB flush threshold, got {submit_delta}"
    );
    assert!(
        wait_delta >= 2,
        "expected at least 2 staging-retirement waits to keep 384 MiB within 128 MiB window, got {wait_delta}"
    );

    for check_idx in [0, TENSORS / 2, TENSORS - 1] {
        let mut readback = vec![0u8; TENSOR_BYTES];
        ctx.read_bytes(&tensors[check_idx], &mut readback)
            .expect("read back uploaded tensor");
        for sample_word in [0, 1, 257, TENSOR_WORDS / 2, TENSOR_WORDS - 1] {
            let off = sample_word * 4;
            let got = u32::from_le_bytes(readback[off..off + 4].try_into().unwrap());
            let want = expected_word(check_idx, sample_word);
            assert_eq!(
                got, want,
                "tensor {check_idx} word {sample_word} mismatch: got {got:#x}, want {want:#x}"
            );
        }
    }
    drop(tensors);

    // Three 140 MiB tensors (each > 64 MiB and <= 256 MiB): dedicated blocks avoid 256 MiB slab waste.
    const LARGE_BYTES: usize = 140 << 20;
    let before_large = ctx.device.generate_allocator_report();
    let large_buffers: Vec<_> = (0..3)
        .map(|_| {
            ctx.alloc_storage(BufferRole::Weight, BufferStorage::i32(), LARGE_BYTES / 4)
                .expect("alloc 140 MiB weight")
        })
        .collect();
    if let (Some(before), Some(after)) = (before_large, ctx.device.generate_allocator_report()) {
        let allocated_delta = after
            .total_allocated_bytes
            .saturating_sub(before.total_allocated_bytes);
        let reserved_delta = after
            .total_reserved_bytes
            .saturating_sub(before.total_reserved_bytes);
        let slab_waste = reserved_delta.saturating_sub(allocated_delta);
        eprintln!(
            "large weights (3x140 MiB): allocated_delta={allocated_delta}, reserved_delta={reserved_delta}, slab_waste={slab_waste}"
        );
        assert!(
            allocated_delta >= (3 * LARGE_BYTES) as u64,
            "expected at least {} allocated bytes, got {allocated_delta}",
            3 * LARGE_BYTES
        );
        assert!(
            slab_waste <= 16 << 20,
            "3x140 MiB allocations stranded {slab_waste} bytes in oversized memory blocks"
        );
    }
    drop(large_buffers);
}
