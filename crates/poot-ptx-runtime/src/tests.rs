use super::*;
use crate::buffer::allocate_owned;
use crate::buffer::test_only::checked_buffer;
use crate::context::KernelArgs;
use crate::driver::CudaDriver;
use crate::graph::{CaptureRetention, ModuleConstruction, create_event_pair, instantiate_graph};
use crate::owner::{PtxOwner, construct_owner};
use crate::stream::CommandStream;
use crate::upload::UploadRing;
use cudarc::driver::{DriverError, result, sys};
use poot_runtime_common::{BufferRole, RING_SLOTS};
use poot_runtime_common::{checked_copy, checked_layout};
use poot_target::BufferStorage;
use poot_target::ElementKind;
use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

use std::cell::{Cell, RefCell};
use std::sync::Mutex;

/// A test double for [`CudaDriver`] (R471-010): `Mutex`-backed, not `Cell`/`RefCell`-backed, so it is
/// `Send + Sync` like every real implementor must be now that `Arc<dyn CudaDriver>` replaces `Rc`.
#[derive(Default)]
pub(crate) struct MockCleanup {
    events: Mutex<Vec<String>>,
    current: Mutex<Option<usize>>,
    fail_next_set: Mutex<bool>,
    fail_set_target: Mutex<Option<usize>>,
    /// The error `launch_graph` returns, when set.
    launch_error: Mutex<Option<sys::CUresult>>,
    /// Whether `synchronize_stream` fails.
    synchronize_fails: Mutex<bool>,
    /// The node kinds `graph_node_types` reports.
    graph_nodes: Mutex<Vec<sys::CUgraphNodeType>>,
    /// The memory `malloc_host` handed out and `free_host` has not taken back.
    host: Mutex<Vec<Vec<u8>>>,
}

impl MockCleanup {
    fn record(&self, event: impl Into<String>) {
        self.events.lock().unwrap().push(event.into());
    }

    fn snapshot(&self) -> Vec<String> {
        self.events.lock().unwrap().clone()
    }

    fn clear(&self) {
        self.events.lock().unwrap().clear();
    }

    fn current(&self) -> Option<sys::CUcontext> {
        (*self.current.lock().unwrap()).map(fake_context)
    }

    fn set_mock_current(&self, ctx: Option<sys::CUcontext>) {
        *self.current.lock().unwrap() = ctx.map(|ctx| ctx as usize);
    }

    fn fail_set_to(&self, ctx: Option<sys::CUcontext>) {
        *self.fail_set_target.lock().unwrap() = Some(ctx.map_or(0, |ctx| ctx as usize));
    }

    fn context_event(&self, prefix: &str, ctx: Option<sys::CUcontext>) -> String {
        match ctx {
            Some(ctx) => format!("{prefix}:{}", ctx as usize),
            None => format!("{prefix}:none"),
        }
    }

    fn record_context_dependent(&self, event: &'static str) {
        if self.current() == Some(fake_context(11)) {
            self.record(event);
        } else {
            self.record(format!("{event}:wrong_context"));
        }
    }
}

impl CudaDriver for MockCleanup {
    fn get_current(&self) -> Result<Option<sys::CUcontext>, DriverError> {
        let current = self.current();
        self.record(self.context_event("driver:get_current", current));
        Ok(current)
    }

    fn set_current(&self, ctx: Option<sys::CUcontext>) -> Result<(), DriverError> {
        self.record(self.context_event("driver:set_current", ctx));
        let target = ctx.map_or(0, |ctx| ctx as usize);
        let fail_target = *self.fail_set_target.lock().unwrap() == Some(target);
        if fail_target {
            *self.fail_set_target.lock().unwrap() = None;
            return Err(DriverError(sys::CUresult::CUDA_ERROR_UNKNOWN));
        }
        if std::mem::replace(&mut *self.fail_next_set.lock().unwrap(), false) {
            return Err(DriverError(sys::CUresult::CUDA_ERROR_INVALID_CONTEXT));
        }
        self.set_mock_current(ctx);
        Ok(())
    }

    fn free(&self, _ptr: sys::CUdeviceptr) {
        self.record_context_dependent("cleanup:free");
    }

    fn unload_module(&self, _module: sys::CUmodule) {
        self.record_context_dependent("cleanup:unload_module");
    }

    fn destroy_stream(&self, _stream: sys::CUstream) {
        self.record_context_dependent("cleanup:destroy_stream");
    }

    fn release_primary(&self, _device: sys::CUdevice) {
        if self.current() == Some(fake_context(11)) {
            self.record("cleanup:release_primary:while_current");
        } else {
            self.record("cleanup:release_primary");
        }
    }

    fn destroy_event(&self, _event: sys::CUevent) {
        self.record_context_dependent("cleanup:destroy_event");
    }

    fn destroy_graph_exec(&self, _exec: sys::CUgraphExec) {
        self.record_context_dependent("cleanup:destroy_graph_exec");
    }

    fn destroy_graph(&self, _graph: sys::CUgraph) {
        self.record_context_dependent("cleanup:destroy_graph");
    }

    fn launch_graph(
        &self,
        _exec: sys::CUgraphExec,
        _stream: sys::CUstream,
    ) -> Result<(), DriverError> {
        self.record_context_dependent("operation:launch_graph");
        match *self.launch_error.lock().unwrap() {
            Some(error) => Err(DriverError(error)),
            None => Ok(()),
        }
    }

    fn synchronize_stream(&self, _stream: sys::CUstream) -> Result<(), DriverError> {
        self.record_context_dependent("operation:synchronize_stream");
        if *self.synchronize_fails.lock().unwrap() {
            return Err(DriverError(sys::CUresult::CUDA_ERROR_UNKNOWN));
        }
        Ok(())
    }

    fn begin_capture(&self, _stream: sys::CUstream) -> Result<(), DriverError> {
        self.record_context_dependent("operation:begin_capture");
        Ok(())
    }

    fn end_capture(&self, _stream: sys::CUstream) -> Result<sys::CUgraph, DriverError> {
        self.record_context_dependent("operation:end_capture");
        Ok(fake_graph(23))
    }

    fn instantiate_graph(
        &self,
        _graph: sys::CUgraph,
        exec: &mut sys::CUgraphExec,
    ) -> Result<(), DriverError> {
        self.record_context_dependent("operation:instantiate_graph");
        *exec = fake_graph_exec(29);
        Ok(())
    }

    fn graph_node_types(
        &self,
        _graph: sys::CUgraph,
    ) -> Result<Vec<sys::CUgraphNodeType>, DriverError> {
        Ok(self.graph_nodes.lock().unwrap().clone())
    }

    fn malloc(&self, _bytes: usize) -> Result<sys::CUdeviceptr, DriverError> {
        self.record_context_dependent("operation:malloc");
        Ok(0x2000)
    }

    unsafe fn memset_zero(
        &self,
        _ptr: sys::CUdeviceptr,
        _bytes: usize,
        _stream: sys::CUstream,
    ) -> Result<(), DriverError> {
        self.record_context_dependent("operation:memset");
        Ok(())
    }

    fn malloc_host(&self, bytes: usize) -> Result<*mut std::ffi::c_void, DriverError> {
        let mut memory = vec![0u8; bytes];
        let host = memory.as_mut_ptr().cast();
        self.host.lock().unwrap().push(memory);
        Ok(host)
    }

    unsafe fn free_host(&self, host: *mut std::ffi::c_void) {
        self.host
            .lock()
            .unwrap()
            .retain(|memory| !std::ptr::eq(memory.as_ptr(), host.cast::<u8>()));
    }

    unsafe fn copy_to_device(
        &self,
        _dst: sys::CUdeviceptr,
        _src: &[u8],
        _stream: sys::CUstream,
    ) -> Result<(), DriverError> {
        self.record_context_dependent("operation:copy_to_device");
        Ok(())
    }

    fn create_event(&self, _flags: sys::CUevent_flags) -> Result<sys::CUevent, DriverError> {
        Ok(fake_event(37))
    }

    fn record_event(
        &self,
        _event: sys::CUevent,
        _stream: sys::CUstream,
    ) -> Result<(), DriverError> {
        self.record_context_dependent("operation:record_event");
        Ok(())
    }

    fn wait_event(&self, _stream: sys::CUstream, _event: sys::CUevent) -> Result<(), DriverError> {
        self.record_context_dependent("operation:wait_event");
        Ok(())
    }

    fn synchronize_event(&self, _event: sys::CUevent) -> Result<(), DriverError> {
        self.record_context_dependent("operation:synchronize_event");
        Ok(())
    }
}

fn fake_context(value: usize) -> sys::CUcontext {
    value as sys::CUcontext
}

fn fake_stream(value: usize) -> sys::CUstream {
    value as sys::CUstream
}

fn fake_module(value: usize) -> sys::CUmodule {
    value as sys::CUmodule
}

fn fake_event(value: usize) -> sys::CUevent {
    value as sys::CUevent
}

fn fake_graph(value: usize) -> sys::CUgraph {
    value as sys::CUgraph
}

fn fake_graph_exec(value: usize) -> sys::CUgraphExec {
    value as sys::CUgraphExec
}

fn injected_error() -> PtxError {
    PtxError::InvalidOrdinal {
        ordinal: usize::MAX,
    }
}

pub(crate) fn mock_owner(mock: &Arc<MockCleanup>) -> Arc<PtxOwner> {
    let driver: Arc<dyn CudaDriver> = mock.clone();
    Arc::new(PtxOwner {
        driver,
        device: 7,
        ctx: fake_context(11),
        stream: CommandStream::new(fake_stream(13)),
        modules: Mutex::new(Vec::new()),
        memory: poot_runtime_common::MemoryCounters::new(),
        counters: Default::default(),
        lost: Default::default(),
    })
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ContextFailure {
    Retain,
    Activation,
    Stream,
    None,
}

#[test]
fn context_construction_releases_each_acquired_handle_in_order() {
    struct Case {
        failure: ContextFailure,
        prior: Option<sys::CUcontext>,
        fail_unbind: bool,
        expected_current: Option<sys::CUcontext>,
        expected: Vec<&'static str>,
    }

    let cases = [
        Case {
            failure: ContextFailure::Retain,
            prior: None,
            fail_unbind: false,
            expected_current: None,
            expected: vec!["acquire:retain"],
        },
        Case {
            failure: ContextFailure::Activation,
            prior: None,
            fail_unbind: false,
            expected_current: None,
            expected: vec![
                "acquire:retain",
                "driver:get_current:none",
                "driver:set_current:11",
                "driver:set_current:none",
                "cleanup:release_primary",
            ],
        },
        Case {
            failure: ContextFailure::Activation,
            prior: Some(fake_context(31)),
            fail_unbind: false,
            expected_current: Some(fake_context(31)),
            expected: vec![
                "acquire:retain",
                "driver:get_current:31",
                "driver:set_current:11",
                "driver:set_current:31",
                "cleanup:release_primary",
            ],
        },
        Case {
            failure: ContextFailure::Activation,
            prior: Some(fake_context(11)),
            fail_unbind: false,
            expected_current: None,
            expected: vec![
                "acquire:retain",
                "driver:get_current:11",
                "driver:set_current:11",
                "driver:set_current:11",
                "driver:set_current:none",
                "cleanup:release_primary",
            ],
        },
        Case {
            failure: ContextFailure::Activation,
            prior: Some(fake_context(11)),
            fail_unbind: true,
            expected_current: Some(fake_context(11)),
            expected: vec![
                "acquire:retain",
                "driver:get_current:11",
                "driver:set_current:11",
                "driver:set_current:11",
                "driver:set_current:none",
            ],
        },
        Case {
            failure: ContextFailure::Stream,
            prior: None,
            fail_unbind: false,
            expected_current: None,
            expected: vec![
                "acquire:retain",
                "driver:get_current:none",
                "driver:set_current:11",
                "acquire:create_stream",
                "driver:set_current:none",
                "cleanup:release_primary",
            ],
        },
        Case {
            failure: ContextFailure::None,
            prior: None,
            fail_unbind: false,
            expected_current: None,
            expected: vec![
                "acquire:retain",
                "driver:get_current:none",
                "driver:set_current:11",
                "acquire:create_stream",
                "driver:get_current:11",
                "driver:set_current:11",
                "cleanup:destroy_stream",
                "driver:set_current:none",
                "cleanup:release_primary",
            ],
        },
    ];

    for case in cases {
        let failure = case.failure;
        let mock = Arc::new(MockCleanup::default());
        mock.set_mock_current(case.prior);
        let driver: Arc<dyn CudaDriver> = mock.clone();
        let retain_mock = Arc::clone(&mock);
        let stream_mock = Arc::clone(&mock);
        if failure == ContextFailure::Activation {
            *mock.fail_next_set.lock().unwrap() = true;
        }
        if case.fail_unbind {
            mock.fail_set_to(None);
        }
        let result = construct_owner(
            driver,
            7,
            move || {
                retain_mock.record("acquire:retain");
                if failure == ContextFailure::Retain {
                    Err(injected_error())
                } else {
                    Ok(fake_context(11))
                }
            },
            move || {
                stream_mock.record("acquire:create_stream");
                if failure == ContextFailure::Stream {
                    Err(injected_error())
                } else {
                    Ok(fake_stream(13))
                }
            },
        );
        match (failure, result) {
            (ContextFailure::None, Ok(owner)) => drop(owner),
            (
                ContextFailure::Activation,
                Err(PtxError::Driver(DriverError(sys::CUresult::CUDA_ERROR_INVALID_CONTEXT))),
            ) => {}
            (ContextFailure::Retain | ContextFailure::Stream, Err(_)) => {}
            _ => panic!("constructor returned the wrong injected result"),
        }
        assert_eq!(mock.snapshot(), case.expected);
        assert_eq!(mock.current(), case.expected_current);
    }
}

#[test]
fn cleanup_restores_foreign_and_no_current_states() {
    let cases = [
        (
            Some(fake_context(31)),
            vec![
                "driver:get_current:31",
                "driver:set_current:11",
                "cleanup:free",
                "driver:set_current:31",
            ],
        ),
        (
            None,
            vec![
                "driver:get_current:none",
                "driver:set_current:11",
                "cleanup:free",
                "driver:set_current:none",
            ],
        ),
    ];

    for (prior, expected) in cases {
        let mock = Arc::new(MockCleanup::default());
        mock.set_mock_current(prior);
        let owner = mock_owner(&mock);
        let buffer = allocate_owned(
            Arc::clone(&owner),
            "test_alloc",
            1,
            BufferStorage::f32(),
            BufferRole::Activation,
            |_| Ok(101),
            |_, _| Ok(()),
        )
        .expect("mock allocation");

        drop(buffer);

        assert_eq!(mock.snapshot(), expected);
        assert_eq!(mock.current(), prior);
        drop(owner);
    }
}

#[test]
fn cleanup_activation_failure_suppresses_context_dependent_destruction() {
    let mock = Arc::new(MockCleanup::default());
    let foreign = Some(fake_context(31));
    mock.set_mock_current(foreign);
    let owner = mock_owner(&mock);
    let buffer = allocate_owned(
        Arc::clone(&owner),
        "test_alloc",
        1,
        BufferStorage::f32(),
        BufferRole::Activation,
        |_| Ok(101),
        |_, _| Ok(()),
    )
    .expect("mock allocation");
    *mock.fail_next_set.lock().unwrap() = true;

    drop(buffer);

    assert_eq!(
        mock.snapshot(),
        [
            "driver:get_current:31",
            "driver:set_current:11",
            "driver:set_current:31",
        ]
    );
    assert_eq!(mock.current(), foreign);
    drop(owner);
}

#[test]
fn final_owner_release_unbinds_owner_or_restores_prior_context() {
    let cases = [
        (
            Some(fake_context(11)),
            None,
            vec![
                "driver:get_current:11",
                "driver:set_current:11",
                "cleanup:destroy_stream",
                "driver:set_current:none",
                "cleanup:release_primary",
            ],
        ),
        (
            Some(fake_context(31)),
            Some(fake_context(31)),
            vec![
                "driver:get_current:31",
                "driver:set_current:11",
                "cleanup:destroy_stream",
                "driver:set_current:31",
                "cleanup:release_primary",
            ],
        ),
        (
            None,
            None,
            vec![
                "driver:get_current:none",
                "driver:set_current:11",
                "cleanup:destroy_stream",
                "driver:set_current:none",
                "cleanup:release_primary",
            ],
        ),
    ];

    for (prior, restored, expected) in cases {
        let mock = Arc::new(MockCleanup::default());
        mock.set_mock_current(prior);

        drop(mock_owner(&mock));

        assert_eq!(mock.snapshot(), expected);
        assert_eq!(mock.current(), restored);
    }
}

#[test]
fn final_owner_restore_failure_suppresses_primary_release() {
    let mock = Arc::new(MockCleanup::default());
    mock.set_mock_current(Some(fake_context(31)));
    mock.fail_set_to(Some(fake_context(31)));

    drop(mock_owner(&mock));

    assert_eq!(
        mock.snapshot(),
        [
            "driver:get_current:31",
            "driver:set_current:11",
            "cleanup:destroy_stream",
            "driver:set_current:31",
        ]
    );
    assert_eq!(mock.current(), Some(fake_context(11)));
}

#[test]
fn surviving_graph_scopes_launch_and_sync_after_context_switch_or_clear() {
    let mock = Arc::new(MockCleanup::default());
    let owner = mock_owner(&mock);
    let context = PtxContext {
        upload: RefCell::new(UploadRing::new(Arc::clone(&owner))),
        owner,
        funcs: RefCell::new(HashMap::new()),
        capture: CaptureRetention::default(),
        device_caps: poot_target::DeviceCaps::ptx_default(),
        memory_domain: poot_target::MemoryDomain::Local,
        pci_address: poot_target::Queried::Unknown,
        device_timing: false,
        peers: RefCell::new(Vec::new()),
    };
    let graph = instantiate_graph(
        Arc::clone(&context.owner),
        fake_graph(23),
        Vec::new(),
        |exec| {
            *exec = fake_graph_exec(29);
            Ok(1)
        },
    )
    .expect("mock graph");
    drop(context);

    mock.set_mock_current(Some(fake_context(31)));
    graph.launch().expect("launch under retained owner");
    assert_eq!(
        mock.snapshot(),
        [
            "driver:get_current:31",
            "driver:set_current:11",
            "operation:launch_graph",
            "driver:set_current:31",
        ]
    );
    assert_eq!(mock.current(), Some(fake_context(31)));

    mock.clear();
    mock.set_mock_current(None);
    graph
        .synchronize()
        .expect("synchronize under retained owner");
    assert_eq!(
        mock.snapshot(),
        [
            "driver:get_current:none",
            "driver:set_current:11",
            "operation:synchronize_stream",
            "driver:set_current:none",
        ]
    );
    assert_eq!(mock.current(), None);
    drop(graph);
}

#[test]
fn allocation_initialization_failure_frees_before_returning() {
    for initialization in ["initialize:copy", "initialize:memset"] {
        let mock = Arc::new(MockCleanup::default());
        let owner = mock_owner(&mock);

        let result = allocate_owned(
            Arc::clone(&owner),
            "test_allocation",
            4,
            BufferStorage::f32(),
            BufferRole::Activation,
            |_| {
                mock.record("acquire:malloc");
                Ok(101)
            },
            |_, _| {
                mock.record(initialization);
                Err(injected_error())
            },
        );

        assert!(result.is_err());
        assert_eq!(
            mock.snapshot(),
            [
                "acquire:malloc",
                initialization,
                "driver:get_current:none",
                "driver:set_current:11",
                "cleanup:free",
                "driver:set_current:none",
            ]
        );
        drop(owner);
    }
}

#[test]
fn module_lookup_failure_unloads_the_loaded_module() {
    let mock = Arc::new(MockCleanup::default());
    let owner = mock_owner(&mock);
    mock.record("acquire:load_module");

    let guard = ModuleConstruction::new(fake_module(17), Arc::clone(&owner));
    mock.record("lookup:get_function_failed");
    drop(guard);

    assert_eq!(
        mock.snapshot(),
        [
            "acquire:load_module",
            "lookup:get_function_failed",
            "driver:get_current:none",
            "driver:set_current:11",
            "cleanup:unload_module",
            "driver:set_current:none",
        ]
    );
    drop(owner);
}

#[test]
fn event_pair_failure_destroys_the_first_event() {
    let cases = [
        (0, vec!["acquire:create_event"]),
        (
            1,
            vec![
                "acquire:create_event",
                "acquire:create_event",
                "driver:get_current:none",
                "driver:set_current:11",
                "cleanup:destroy_event",
                "driver:set_current:none",
            ],
        ),
    ];

    for (fail_call, expected) in cases {
        let mock = Arc::new(MockCleanup::default());
        let owner = mock_owner(&mock);
        let calls = Cell::new(0);
        let result = create_event_pair(Arc::clone(&owner), || {
            let call = calls.get();
            calls.set(call + 1);
            mock.record("acquire:create_event");
            if call == fail_call {
                Err(injected_error())
            } else {
                Ok(fake_event(19 + call))
            }
        });

        assert!(result.is_err());
        assert_eq!(mock.snapshot(), expected);
        drop(owner);
    }
}

#[test]
fn graph_instantiate_failure_destroys_partial_exec_then_graph() {
    let cases = [
        (
            false,
            vec![
                "acquire:instantiate_graph",
                "driver:get_current:none",
                "driver:set_current:11",
                "cleanup:destroy_graph",
                "driver:set_current:none",
            ],
        ),
        (
            true,
            vec![
                "acquire:instantiate_graph",
                "driver:get_current:none",
                "driver:set_current:11",
                "cleanup:destroy_graph_exec",
                "cleanup:destroy_graph",
                "driver:set_current:none",
            ],
        ),
    ];

    for (returned_exec, expected) in cases {
        let mock = Arc::new(MockCleanup::default());
        let owner = mock_owner(&mock);
        let result = instantiate_graph(Arc::clone(&owner), fake_graph(23), Vec::new(), |exec| {
            mock.record("acquire:instantiate_graph");
            if returned_exec {
                *exec = fake_graph_exec(29);
            }
            Err(injected_error())
        });

        assert!(result.is_err());
        assert_eq!(mock.snapshot(), expected);
        drop(owner);
    }
}

#[test]
fn children_delay_context_cleanup_and_preserve_dependency_order() {
    let mock = Arc::new(MockCleanup::default());
    let owner = mock_owner(&mock);
    ModuleConstruction::new(fake_module(17), Arc::clone(&owner)).finish();
    let context = PtxContext {
        upload: RefCell::new(UploadRing::new(Arc::clone(&owner))),
        owner,
        funcs: RefCell::new(HashMap::new()),
        capture: CaptureRetention::default(),
        device_caps: poot_target::DeviceCaps::ptx_default(),
        memory_domain: poot_target::MemoryDomain::Local,
        pci_address: poot_target::Queried::Unknown,
        device_timing: false,
        peers: RefCell::new(Vec::new()),
    };
    let buffer = allocate_owned(
        Arc::clone(&context.owner),
        "test_alloc",
        1,
        BufferStorage::f32(),
        BufferRole::Activation,
        |_| Ok(101),
        |_, _| Ok(()),
    )
    .expect("mock allocation");
    let graph = instantiate_graph(
        Arc::clone(&context.owner),
        fake_graph(23),
        Vec::new(),
        |exec| {
            *exec = fake_graph_exec(29);
            Ok(1)
        },
    )
    .expect("mock graph");

    drop(context);
    assert!(mock.snapshot().is_empty(), "children must retain the owner");
    drop(graph);
    assert_eq!(
        mock.snapshot(),
        [
            "driver:get_current:none",
            "driver:set_current:11",
            "cleanup:destroy_graph_exec",
            "cleanup:destroy_graph",
            "driver:set_current:none",
        ]
    );
    drop(buffer);
    assert_eq!(
        mock.snapshot(),
        [
            "driver:get_current:none",
            "driver:set_current:11",
            "cleanup:destroy_graph_exec",
            "cleanup:destroy_graph",
            "driver:set_current:none",
            "driver:get_current:none",
            "driver:set_current:11",
            "cleanup:free",
            "driver:set_current:none",
            "driver:get_current:none",
            "driver:set_current:11",
            "cleanup:unload_module",
            "cleanup:destroy_stream",
            "driver:set_current:none",
            "cleanup:release_primary",
        ]
    );
}

fn mock_context(mock: &Arc<MockCleanup>) -> PtxContext {
    let owner = mock_owner(mock);
    PtxContext {
        upload: RefCell::new(UploadRing::new(Arc::clone(&owner))),
        owner,
        funcs: RefCell::new(HashMap::new()),
        capture: CaptureRetention::default(),
        device_caps: poot_target::DeviceCaps::ptx_default(),
        memory_domain: poot_target::MemoryDomain::Local,
        pci_address: poot_target::Queried::Unknown,
        device_timing: false,
        peers: RefCell::new(Vec::new()),
    }
}

fn free_count(mock: &MockCleanup) -> usize {
    mock.snapshot()
        .iter()
        .filter(|event| *event == "cleanup:free")
        .count()
}

/// Card 516a SC-002: a captured graph owns every buffer its dispatches referenced, so dropping the caller's
/// handles cannot free memory a replay still addresses. The allocations are freed only after the graph that
/// records their addresses is destroyed.
#[test]
fn captured_graph_owns_dispatched_buffers_until_it_drops() {
    let mock = Arc::new(MockCleanup::default());
    let context = mock_context(&mock);
    let alloc = |ptr: sys::CUdeviceptr| {
        allocate_owned(
            Arc::clone(&context.owner),
            "test_alloc",
            4,
            BufferStorage::f32(),
            BufferRole::Activation,
            |_| Ok(ptr),
            |_, _| Ok(()),
        )
        .expect("mock allocation")
    };
    // Fake device addresses on the binding alignment (`poot_kernel_ir::BUFFER_PARAM_ALIGN`), as `cuMemAlloc` returns.
    let (a, b, out) = (alloc(0x1010), alloc(0x1020), alloc(0x1030));
    let uncaptured = alloc(0x1040);

    context.capture.begin();
    let args = KernelArgs::pack(
        &context.capture,
        poot_kernel_ir::IndexWidth::Native,
        &[
            crate::PtxBinding::at_base(&a, a.elem_count()),
            crate::PtxBinding::at_base(&b, b.elem_count()),
        ],
        crate::PtxBinding::at_base(&out, out.elem_count()),
    )
    .expect("lengths fit the i64 kernel ABI");
    let params: Vec<u64> = args
        .params()
        .iter()
        // SAFETY: each parameter points at a live `u64` device pointer or `i64` length owned by `args`.
        .map(|param| unsafe { param.cast::<u64>().read() })
        .collect();
    assert_eq!(params, [0x1010, 4, 0x1020, 4, 0x1030, 4]);
    drop((a, b, out));
    assert_eq!(
        free_count(&mock),
        0,
        "an open capture must retain the buffers it dispatched"
    );

    let graph = instantiate_graph(
        Arc::clone(&context.owner),
        fake_graph(23),
        context.capture.finish(),
        |exec| {
            *exec = fake_graph_exec(29);
            Ok(1)
        },
    )
    .expect("mock graph");
    assert!(!context.capture.is_open());
    drop(uncaptured);
    assert_eq!(
        free_count(&mock),
        1,
        "only the buffer no dispatch referenced is freed while the graph lives"
    );
    graph
        .launch()
        .expect("launch with every captured buffer alive");
    assert_eq!(free_count(&mock), 1);

    mock.clear();
    drop(graph);
    let free_one = [
        "driver:get_current:none",
        "driver:set_current:11",
        "cleanup:free",
        "driver:set_current:none",
    ];
    let mut expected = vec![
        "driver:get_current:none",
        "driver:set_current:11",
        "cleanup:destroy_graph_exec",
        "cleanup:destroy_graph",
        "driver:set_current:none",
    ];
    for _ in 0..3 {
        expected.extend(free_one);
    }
    assert_eq!(mock.snapshot(), expected);
}

/// POOT-1405: a buffer bound to a kernel parameter off the binding alignment is refused before any launch
/// parameter is packed or any buffer is retained, naming the parameter (inputs in order, the output last): the
/// kernels read aligned vector groups of a parameter (`Rvalue::VectorLoad`, `align 16`) on that guarantee.
/// Mutation: drop the alignment check in `KernelArgs::pack`; the misaligned input packs and this row goes red.
#[test]
fn kernel_args_refuse_a_buffer_off_the_binding_alignment() {
    use poot_kernel_ir::IndexWidth::Native;
    let mock = Arc::new(MockCleanup::default());
    let context = mock_context(&mock);
    let alloc = |ptr: sys::CUdeviceptr| {
        allocate_owned(
            Arc::clone(&context.owner),
            "test_alloc",
            4,
            BufferStorage::f32(),
            BufferRole::Activation,
            |_| Ok(ptr),
            |_, _| Ok(()),
        )
        .expect("mock allocation")
    };
    let (aligned, misaligned, out) = (alloc(0x2000), alloc(0x2104), alloc(0x2200));
    let refused = KernelArgs::pack(
        &context.capture,
        Native,
        &[
            crate::PtxBinding::at_base(&aligned, 4),
            crate::PtxBinding::at_base(&misaligned, 4),
        ],
        crate::PtxBinding::at_base(&out, 4),
    );
    assert!(
        matches!(
            refused,
            Err(PtxError::MisalignedBinding {
                param: 1,
                address: 0x2104,
                alignment: 16,
                ..
            })
        ),
        "a misaligned input binding must be refused by name, got {:?}",
        refused.as_ref().err()
    );
    let refused_out = KernelArgs::pack(
        &context.capture,
        Native,
        &[crate::PtxBinding::at_base(&aligned, 4)],
        crate::PtxBinding::at_base(&misaligned, 4),
    );
    assert!(
        matches!(
            refused_out,
            Err(PtxError::MisalignedBinding { param: 1, .. })
        ),
        "a misaligned output binding is refused too, got {:?}",
        refused_out.as_ref().err()
    );
    KernelArgs::pack(
        &context.capture,
        Native,
        &[crate::PtxBinding::at_base(&aligned, 4)],
        crate::PtxBinding::at_base(&out, 4),
    )
    .expect("aligned bindings pack");
}

/// POOT-1405: a kernel narrowed to 32-bit index math is refused a binding whose longest length its index bound
/// carries past the 32-bit index range, before any launch parameter is packed; the same bound admits the
/// longest length that stays within it, and a native-width kernel takes any length. The lengths are the
/// caller's own (the plan's), so the refusal is the runtime's half of the planner's proof.
/// Mutation: drop the index-bound check in `KernelArgs::pack`; the over-long binding packs and this row goes red.
#[test]
fn kernel_args_refuse_a_binding_past_a_narrowed_kernels_index_bound() {
    use poot_kernel_ir::{IndexBound, IndexWidth};
    let mock = Arc::new(MockCleanup::default());
    let context = mock_context(&mock);
    let (input, out) = (
        allocate_owned(
            Arc::clone(&context.owner),
            "test_alloc",
            4,
            BufferStorage::f32(),
            BufferRole::Activation,
            |_| Ok(0x3000),
            |_, _| Ok(()),
        )
        .expect("mock allocation"),
        allocate_owned(
            Arc::clone(&context.owner),
            "test_alloc",
            4,
            BufferStorage::f32(),
            BufferRole::Activation,
            |_| Ok(0x3100),
            |_, _| Ok(()),
        )
        .expect("mock allocation"),
    );
    let bound = IndexBound {
        scale: 32,
        slack: 4096,
    };
    // The longest length whose indices stay within the 32-bit range, and one past it.
    let fits = ((IndexBound::U32_LIMIT - 4096) / 32) as usize;
    let narrowed = IndexWidth::U32(bound);
    let refused = KernelArgs::pack(
        &context.capture,
        narrowed,
        &[crate::PtxBinding::at_base(&input, fits + 1)],
        crate::PtxBinding::at_base(&out, 4),
    );
    assert!(
        matches!(
            refused,
            Err(PtxError::IndexBoundExceeded {
                elems,
                scale: 32,
                slack: 4096,
                ..
            }) if elems == fits + 1
        ),
        "a length past the narrowed kernel's bound must be refused by name, got {:?}",
        refused.as_ref().err()
    );
    KernelArgs::pack(
        &context.capture,
        narrowed,
        &[crate::PtxBinding::at_base(&input, fits)],
        crate::PtxBinding::at_base(&out, 4),
    )
    .expect("the longest length within the bound packs");
    KernelArgs::pack(
        &context.capture,
        IndexWidth::Native,
        &[crate::PtxBinding::at_base(&input, fits + 1)],
        crate::PtxBinding::at_base(&out, 4),
    )
    .expect("a native-width kernel takes any length its ABI holds");
}

/// Card 516a: while a capture is open only kernel dispatches may reach the stream. Every other operation is
/// refused before any driver call, since it would allocate, free, synchronize, or record a host copy that
/// every replay would repeat from caller memory.
#[test]
fn every_non_dispatch_operation_refuses_while_a_capture_is_open() {
    type Operation = fn(&PtxContext, &PtxBuffer) -> Result<(), PtxError>;
    let operations: [(&str, Operation); 13] = [
        ("synchronize", |ctx, _| ctx.synchronize()),
        ("upload_f32", |ctx, _| ctx.upload_f32(&[1.0]).map(drop)),
        ("upload_i32", |ctx, _| ctx.upload_i32(&[1]).map(drop)),
        ("alloc_f32", |ctx, _| ctx.alloc_f32(1).map(drop)),
        ("upload_f16", |ctx, _| ctx.upload_f16(&[0, 0]).map(drop)),
        ("update_f32", |ctx, buf| ctx.update_f32(buf, &[1.0; 4])),
        ("write_with", |ctx, buf| {
            ctx.write_with(buf, 0, 16, &mut |_, out| out.fill(0))
        }),
        ("read_bytes", |ctx, buf| ctx.read_bytes(buf, &mut [0u8; 16])),
        ("download_f32", |ctx, buf| ctx.download_f32(buf).map(drop)),
        ("download_i32", |ctx, buf| ctx.download_i32(buf).map(drop)),
        ("begin_capture", |ctx, _| ctx.begin_capture()),
        ("create_sync_event", |ctx, _| {
            ctx.create_sync_event().map(drop)
        }),
        ("enable_peer_access", |ctx, _| ctx.enable_peer_access(ctx)),
    ];
    let mock = Arc::new(MockCleanup::default());
    let context = mock_context(&mock);
    let buffer = test_buffer(4, BufferStorage::f32());
    context.capture.begin();
    for (name, operation) in operations {
        match operation(&context, &buffer) {
            Err(PtxError::CaptureOpen { op }) => assert_eq!(op, name),
            other => panic!("{name} during capture: expected CaptureOpen, got {other:?}"),
        }
    }
    assert!(
        mock.snapshot().is_empty(),
        "a refused operation must not reach the driver"
    );
    assert!(context.capture.is_open());
}

/// A mock owner on another device and context than [`mock_owner`]'s, sharing its recording driver.
fn mock_owner_on(mock: &Arc<MockCleanup>, device: sys::CUdevice, context: usize) -> Arc<PtxOwner> {
    let driver: Arc<dyn CudaDriver> = mock.clone();
    Arc::new(PtxOwner {
        driver,
        device,
        ctx: fake_context(context),
        stream: CommandStream::new(fake_stream(context + 2)),
        modules: Mutex::new(Vec::new()),
        memory: poot_runtime_common::MemoryCounters::new(),
        counters: Default::default(),
        lost: Default::default(),
    })
}

fn owned_buffer(owner: &Arc<PtxOwner>, ptr: sys::CUdeviceptr) -> PtxBuffer {
    allocate_owned(
        Arc::clone(owner),
        "test_alloc",
        4,
        BufferStorage::f32(),
        BufferRole::Activation,
        |_| Ok(ptr),
        |_, _| Ok(()),
    )
    .expect("mock allocation")
}

fn sync_event(owner: &Arc<PtxOwner>, handle: usize) -> PtxSyncEvent {
    PtxSyncEvent {
        event: Arc::new(crate::graph::PtxEvent::new(
            fake_event(handle),
            Arc::clone(owner),
        )),
    }
}

/// The context's counters report each native object the sequence created and each launch, from the
/// driver-facing seams (an instantiated graph, a launch, an event), never an engine-side tally.
/// Mutation: skip the bump in `instantiate_graph`; the instantiation count reads 0.
#[test]
fn native_counters_count_instantiations_launches_and_events() {
    let mock = Arc::new(MockCleanup::default());
    let context = mock_context(&mock);
    let _event = sync_event(&context.owner, 41);
    context.capture.begin();
    let graph = instantiate_graph(
        Arc::clone(&context.owner),
        fake_graph(23),
        context.capture.finish(),
        |exec| {
            *exec = fake_graph_exec(29);
            Ok(1)
        },
    )
    .expect("mock graph");
    graph.launch().expect("launch");
    graph.launch().expect("launch");
    assert_eq!(
        context.native_counters(),
        PtxNativeCounters {
            graph_instantiations: 1,
            graph_launches: 2,
            events: 1,
            ..PtxNativeCounters::default()
        }
    );
}

/// Event ordering is a stream operation and never a captured node, a record names only its own
/// context's event, and a peer copy only exists inside a capture on a context the destination's device
/// was enabled for; each refusal precedes any driver call. Mutation: drop the owner check in
/// `record_sync_event`; the foreign event is recorded through this context's stream and the row fails.
#[test]
fn cross_device_operations_refuse_in_a_capture_outside_one_and_on_foreign_handles() {
    let mock = Arc::new(MockCleanup::default());
    let context = mock_context(&mock);
    let peer = mock_owner_on(&mock, 8, 21);
    let own_event = sync_event(&context.owner, 41);
    let foreign_event = sync_event(&peer, 42);
    let own_buffer = owned_buffer(&context.owner, 101);
    let peer_buffer = owned_buffer(&peer, 201);

    assert!(matches!(
        context.record_sync_event(&foreign_event),
        Err(PtxError::ForeignHandle {
            op: "record_sync_event"
        })
    ));
    assert!(matches!(
        context.copy_to_peer(&own_buffer, &peer_buffer, 16),
        Err(PtxError::CaptureClosed { op: "copy_to_peer" })
    ));

    context.capture.begin();
    for refused in [
        context.record_sync_event(&own_event),
        context.wait_sync_event(&foreign_event),
    ] {
        assert!(
            matches!(refused, Err(PtxError::CaptureOpen { .. })),
            "{refused:?}"
        );
    }
    assert!(matches!(
        context.copy_to_peer(&peer_buffer, &own_buffer, 16),
        Err(PtxError::ForeignHandle { op: "copy_to_peer" })
    ));
    assert!(
        matches!(
            context.copy_to_peer(&own_buffer, &peer_buffer, 16),
            Err(PtxError::PeerNotEnabled)
        ),
        "a destination on a device that was never enabled is refused before the driver"
    );
    assert!(matches!(
        context.copy_to_peer(&own_buffer, &own_buffer, 1 << 20),
        Err(PtxError::RangeOutOfBounds { .. })
    ));
    assert!(mock.snapshot().is_empty());
}

fn test_buffer(elements: usize, storage: BufferStorage) -> PtxBuffer {
    checked_buffer(0, "test_buffer", elements, storage, None).expect("valid test buffer")
}

fn count_copy(
    buffer: &PtxBuffer,
    expected: BufferStorage,
    offset: usize,
    elements: usize,
    whole: bool,
    calls: &Cell<usize>,
) -> Result<(), PtxError> {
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
        PtxError::SizeMismatch {
            op: "test_copy",
            have: 2,
            got: 3
        }
    ));
    assert_eq!(calls.get(), 0, "rejection entered the native copy closure");
}

#[test]
fn narrow_buffer_rejected_by_f32_operation_before_copy() {
    let buffer = test_buffer(4, BufferStorage::bf16());
    let calls = Cell::new(0);

    let error = count_copy(&buffer, BufferStorage::f32(), 0, 4, true, &calls)
        .expect_err("bf16 storage must not admit an f32 copy");

    let PtxError::RepresentationMismatch {
        op: "test_copy",
        expected,
        actual,
    } = error
    else {
        panic!("expected RepresentationMismatch, got {error:?}");
    };
    assert_eq!(expected, BufferStorage::f32());
    assert_eq!(actual, BufferStorage::bf16());
    assert_eq!(calls.get(), 0, "rejection entered the native copy closure");
}

/// Card 527 (R484-001, R471-009), mechanism-level (the production bind-path acceptance evidence is
/// `poot-ptx-device`'s `bind_value_for_capture_bf16_cache_mismatch_is_a_typed_refusal`, card 527): `bf16_packed()` canonicalizes on `ElementKind::I32` (review F2), the one word PTX's packed
/// upload would use if it ever packed (it does not - Nvptx never selects `Bf16Packed`, but the shared
/// `poot-target` type still has to compare correctly for the backends that do). A packed-BF16 value and
/// a plain dense I32 value share native element kind; only `checked_copy`'s full `BufferStorage`
/// comparison (not element kind alone) tells them apart.
#[test]
fn bf16_packed_word_rejected_by_dense_i32_bind() {
    let buffer = test_buffer(7, BufferStorage::bf16_packed());
    let calls = Cell::new(0);

    let error = count_copy(&buffer, BufferStorage::i32(), 2, 3, false, &calls)
        .expect_err("packed bf16 lanes must not admit a dense-i32 copy");

    let PtxError::RepresentationMismatch {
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
    assert_eq!(calls.get(), 0, "rejection entered the native copy closure");
}

#[test]
fn overflowing_partial_offset_makes_zero_copy_calls() {
    let buffer = test_buffer(4, BufferStorage::f32());
    let calls = Cell::new(0);

    let error = count_copy(&buffer, BufferStorage::f32(), usize::MAX, 1, false, &calls)
        .expect_err("overflowing element offset must fail");

    assert!(matches!(
        error,
        PtxError::RangeOverflow {
            op: "test_copy",
            element_offset: usize::MAX,
            elements: 1,
        }
    ));
    assert_eq!(calls.get(), 0, "rejection entered the native copy closure");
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
        checked_layout::<PtxError>("alloc_f32", usize::MAX, BufferStorage::f32()),
        Err(PtxError::ByteSizeOverflow { .. })
    ));
}

/// POOT-1317 on a real device: a buffer of more than `u32::MAX` elements allocates, reports its true
/// element count, and its last bytes are writable (Flash-Next's PLE table is 7.2 G words). Only the host
/// layout bounds the count; the kernel ABI's lengths are `i64`.
///
/// Mutation: make `poot_runtime_common::checked_byte_capacity` refuse a count past `u32::MAX`; the
/// allocation is refused and the first expectation goes red.
#[test]
fn a_buffer_past_u32_elements_allocates_and_its_tail_is_writable() {
    let Some(ctx) = poot_runtime_common::device_skip::open_or_skip(
        poot_runtime_common::DeviceBackend::Ptx,
        PtxContext::new(),
    ) else {
        return;
    };
    let elements = u32::MAX as usize + 2;
    let buffer = ctx
        .alloc_storage(BufferRole::Weight, BufferStorage::raw_bytes(), elements)
        .expect("a buffer past u32 elements");
    assert_eq!(buffer.elem_count(), elements);
    write_host_bytes(&ctx, &buffer, elements - 4, &[1, 2, 3, 4]).expect("the tail is in range");
    let error = write_host_bytes(&ctx, &buffer, buffer.byte_capacity() - 3, &[0; 4]).unwrap_err();
    assert!(
        matches!(error, PtxError::RangeOutOfBounds { .. }),
        "a write past the end is a typed range error, got {error:?}"
    );
}

/// The kernel ABI's lengths are `i64` (`KernelArgs`), so an element count past `u32::MAX` is a valid
/// layout whose size is its byte count (POOT-1317: Flash-Next's 7.2 G-word PLE table).
#[test]
fn allocation_layout_accepts_an_element_count_past_u32() {
    let elements = u32::MAX as usize + 1;
    assert_eq!(
        checked_layout::<PtxError>("alloc_i32", elements, BufferStorage::i32())
            .expect("a 64-bit layout"),
        elements * 4
    );
}

const LIFECYCLE_PTX: &str = r#"
.version 7.0
.target sm_70
.address_size 64

.visible .entry card305_add_one(
    .param .u64 input_ptr,
    .param .u64 input_len,
    .param .u64 output_ptr,
    .param .u64 output_len
)
{
    .reg .pred %p<2>;
    .reg .b32 %r<2>;
    .reg .b64 %rd<8>;
    .reg .f32 %f<3>;

    ld.param.u64 %rd1, [input_ptr];
    ld.param.u64 %rd2, [input_len];
    ld.param.u64 %rd3, [output_ptr];
    mov.u32 %r1, %tid.x;
    cvt.u64.u32 %rd4, %r1;
    setp.ge.u64 %p1, %rd4, %rd2;
    @%p1 bra DONE;
    mul.wide.u32 %rd5, %r1, 4;
    add.s64 %rd6, %rd1, %rd5;
    add.s64 %rd7, %rd3, %rd5;
    ld.global.f32 %f1, [%rd6];
    add.f32 %f2, %f1, 0f3F800000;
    st.global.f32 [%rd7], %f2;

DONE:
    ret;
}
"#;

/// A [`CompiledKernel`] for [`LIFECYCLE_PTX`]'s one-input-one-output f32 kernel: hand-written PTX text,
/// not compiler output, so this test builds the handle directly (card 608's sanctioned "imported kernel"
/// escape hatch, see `poot_codegen::CompiledKernel::new`'s doc).
fn lifecycle_kernel() -> poot_codegen::CompiledKernel {
    // SAFETY: `LIFECYCLE_PTX` above declares exactly one f32 input pointer/length pair and one f32
    // output pointer/length pair, matching this schema; it never traps.
    unsafe {
        poot_codegen::CompiledKernel::new(
            poot_target::TargetId::Gpu(poot_target::Backend::Nvptx),
            "card305_add_one",
            poot_codegen::KernelCode::Ptx(LIFECYCLE_PTX.into()),
            vec![
                poot_codegen::ArgSchema::new(
                    poot_target::ElementKind::F32,
                    poot_target::ArgAccess::Read,
                ),
                poot_codegen::ArgSchema::new(
                    poot_target::ElementKind::F32,
                    poot_target::ArgAccess::Write,
                ),
            ],
            false,
        )
    }
}

#[test]
fn card305_ptx_lifecycle_repeated_contexts_and_surviving_children() {
    let Some(observer) = poot_runtime_common::device_skip::open_or_skip(
        poot_runtime_common::DeviceBackend::Ptx,
        PtxContext::new(),
    ) else {
        return;
    };
    let expected = [2.0, 3.0, 4.0, 5.0];
    let mut free_samples = Vec::with_capacity(32);

    for cycle in 0..40 {
        let worker = PtxContext::new().expect("repeated PTX context construction");
        let input = worker
            .upload_f32(&[1.0, 2.0, 3.0, 4.0])
            .expect("lifecycle input upload");
        let output = worker.alloc_f32(4).expect("lifecycle output allocation");
        worker.synchronize().expect("settle output initialization");

        worker
            .dispatch_dev(
                &lifecycle_kernel(),
                [32, 1, 1],
                [4, 1, 1],
                &[crate::PtxBinding::at_base(&input, input.elem_count())],
                crate::PtxBinding::at_base(&output, output.elem_count()),
            )
            .expect("load module and warm tiny kernel");
        worker.synchronize().expect("settle warm dispatch");

        worker.begin_capture().expect("begin lifecycle capture");
        worker
            .dispatch_dev(
                &lifecycle_kernel(),
                [32, 1, 1],
                [4, 1, 1],
                &[crate::PtxBinding::at_base(&input, input.elem_count())],
                crate::PtxBinding::at_base(&output, output.elem_count()),
            )
            .expect("capture tiny kernel");
        let graph = worker.end_capture().expect("instantiate lifecycle graph");

        drop(worker);
        // A surviving graph is its own usable child, not merely a lifetime token. Clear the thread's current context
        // before both use and destruction so its retained owner must activate the originating context and
        // restore the no-current state itself.
        // SAFETY: a null context only unbinds the calling thread.
        unsafe { result::ctx::set_current(std::ptr::null_mut()) }
            .expect("clear current context before surviving graph use");
        graph
            .launch()
            .expect("launch graph after context handle drop");
        graph
            .synchronize()
            .expect("synchronize graph after context handle drop");
        assert_eq!(
            result::ctx::get_current().expect("query context after surviving graph use"),
            None,
            "surviving graph use must restore no-current state"
        );
        observer
            .make_current()
            .expect("rebind observer before output download");
        assert_eq!(
            observer
                .download_f32(&output)
                .expect("read surviving output buffer"),
            expected,
            "cycle {cycle}"
        );

        // SAFETY: a null context only unbinds the calling thread.
        unsafe { result::ctx::set_current(std::ptr::null_mut()) }
            .expect("clear current context before surviving child drops");
        drop(graph);
        drop(input);
        drop(output);
        assert_eq!(
            result::ctx::get_current().expect("query context after surviving child drops"),
            None,
            "surviving child cleanup must restore no-current state"
        );
        observer
            .make_current()
            .expect("rebind observer before memory sample");
        let (free, _) = observer.mem_info().expect("sample device memory");
        if cycle >= 8 {
            free_samples.push(free);
        }
    }

    let min_free = *free_samples.iter().min().expect("32 memory samples");
    let max_free = *free_samples.iter().max().expect("32 memory samples");
    let span = max_free - min_free;
    eprintln!(
        "CARD305_PTX_LIFECYCLE cycles=40 samples={} min_free={} max_free={} span_bytes={}",
        free_samples.len(),
        min_free,
        max_free,
        span
    );
    assert!(
        span <= 64 * 1024 * 1024,
        "post-drop device-memory span {span} exceeded 64 MiB"
    );
}

#[test]
fn native_buffer_contract_roundtrip_ptx() {
    let Some(ctx) = poot_runtime_common::device_skip::open_or_skip(
        poot_runtime_common::DeviceBackend::Ptx,
        PtxContext::new(),
    ) else {
        return;
    };

    let f32_buffer = ctx.upload_f32(&[1.0, 2.0, 3.0, 4.0]).expect("upload f32");
    ctx.update_f32(&f32_buffer, &[10.0, 20.0, 30.0, 40.0])
        .expect("update f32");
    assert_eq!(
        ctx.download_f32(&f32_buffer).expect("download f32"),
        [10.0, 20.0, 30.0, 40.0]
    );
    assert_eq!(f32_buffer.elem_count(), 4);
    assert_eq!(f32_buffer.byte_capacity(), 16);
    assert_eq!(f32_buffer.element(), ElementKind::F32);

    let i32_buffer = ctx.upload_i32(&[1, 2, 3, 4]).expect("upload i32");
    assert_eq!(
        ctx.download_i32(&i32_buffer).expect("download i32"),
        [1, 2, 3, 4]
    );
    assert_eq!(i32_buffer.elem_count(), 4);
    assert_eq!(i32_buffer.byte_capacity(), 16);
    assert_eq!(i32_buffer.element(), ElementKind::I32);

    let f16 = ctx
        .upload_f16(&[0x00, 0x3c, 0x00, 0xc0])
        .expect("upload f16");
    assert_eq!(f16.elem_count(), 2);
    assert_eq!(f16.byte_capacity(), 4);
    assert_eq!(f16.element(), ElementKind::F16);
    assert!(matches!(
        ctx.download_f32(&f16),
        Err(PtxError::RepresentationMismatch { .. })
    ));
    assert!(matches!(
        ctx.update_f32(&f16, &[1.0, -2.0]),
        Err(PtxError::RepresentationMismatch { .. })
    ));
    assert!(matches!(
        ctx.download_i32(&f32_buffer),
        Err(PtxError::RepresentationMismatch { .. })
    ));

    let clone = f16.clone();
    assert_eq!(clone.elem_count(), f16.elem_count());
    assert_eq!(clone.byte_capacity(), f16.byte_capacity());
    assert_eq!(clone.element(), f16.element());
}

// --- card 628: BinaryOpNoContract on real CUDA hardware (SC-001) -------------------------------------

/// `n` `(a, b, c, d)` rows where `a*b - c*d` computed with two separate f32 roundings differs from the
/// same expression with the second multiply and the subtract fused into one rounding step - i.e.
/// genuinely FMA-sensitive rows, found by a small deterministic search (splitmix64). Mirrors
/// `poot-wgpu-runtime`'s and `poot-rocm-runtime`'s own `no_contract_fma_sensitive_rows` (kept crate-local
/// rather than shared, matching this crate's existing self-contained-fixture style).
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

/// Compile `poot_kernel_ir::test_support::no_contract_probe_kernel(marked)` for `CodegenTarget::Nvptx` through the
/// real production toolchain (the same `poot_codegen::compile_kernel`/`kernel_handle` pair every other backend's
/// device test uses - `poot-wgpu-runtime`'s `no_contract_tests`, `poot-rocm-runtime`'s `no_contract_*`).
fn no_contract_nvptx_kernel(marked: bool) -> poot_codegen::CompiledKernel {
    let tag = if marked { "marked" } else { "unmarked" };
    let body = poot_kernel_ir::test_support::no_contract_probe_kernel(marked);
    let dir = std::env::temp_dir().join("poot-ptx-runtime-no-contract-test");
    std::fs::create_dir_all(&dir).expect("create fixture artifact dir");
    let out = poot_codegen::artifact_path(
        &dir,
        &format!("no_contract_{tag}"),
        poot_codegen::CodegenTarget::Nvptx,
    );
    let artifact = poot_codegen::compile_kernel(&body, poot_target::Backend::Nvptx, &out)
        .unwrap_or_else(|e| panic!("compile no_contract_{tag}: {e}"));
    poot_codegen::kernel_handle(&body, &artifact).unwrap()
}

/// SC-001 (dquant.md section 7 R1): the marked packed-dequant-style `a*b - c*d` kernel
/// dispatched on real CUDA hardware, checked against the unfused scalar reference bit for bit on
/// FMA-sensitive rows. This is real acceptance evidence that the marked kernel matches the CPU reference on
/// real hardware today - and it is not a lucky/undocumented default: `ptxas` is REQUIRED to honour it, per
/// PTX ISA 9.4 SS9.7.3.4 ("sub", Notes) - "a sub instruction with an explicit rounding modifier is treated
/// conservatively by the code optimizer" (contrasted with a modifier-less sub, which "may be optimized
/// aggressively... to use fused-multiply-add instructions"). `poot-codegen`'s own toolchain (`llc`, no
/// `ptxas`) always emits that explicit `.rn` for ordinary float sub, marked or not, so the marked and
/// unmarked kernels compile to byte-identical, ISA-protected `.ptx` text
/// (`poot-codegen/tests/no_contract.rs`'s `nvptx_marked_subtract_emits_constrained_intrinsic_under_strictfp`
/// proves this directly and asserts the `.rn` is present, no GPU needed) - which is also why the unmarked
/// kernel doesn't diverge on real NVPTX hardware either (batch #4, RTX 4090/driver 610.43.02,
/// 2026-09-29). There is deliberately no "unmarked diverges" counterpart test on Nvptx (removed 2026-09-29,
/// card 628 follow-up): the ISA guarantee above covers both kernels identically, so that assertion would
/// only ever restate it under a name that implies the opposite (that the unmarked kernel is unprotected),
/// which the same batch #4 run showed is false. Skips (passes) with no CUDA device; `POOT_REQUIRE_PTX=1`
/// turns that into a loud failure instead (`PtxContext::new`'s own `require_gpu_check`), for a pod run that
/// must not silently skip.
#[test]
fn no_contract_marker_matches_unfused_reference_on_fma_sensitive_rows() {
    let Some(ctx) = poot_runtime_common::device_skip::open_or_skip(
        poot_runtime_common::DeviceBackend::Ptx,
        PtxContext::new(),
    ) else {
        return;
    };
    let rows = no_contract_fma_sensitive_rows(64);
    let a: Vec<f32> = rows.iter().map(|r| r.0).collect();
    let b: Vec<f32> = rows.iter().map(|r| r.1).collect();
    let c: Vec<f32> = rows.iter().map(|r| r.2).collect();
    let d: Vec<f32> = rows.iter().map(|r| r.3).collect();
    let want: Vec<f32> = rows.iter().map(|&(a, b, c, d)| a * b - c * d).collect();

    let kernel = no_contract_nvptx_kernel(true);
    let a_buf = ctx.upload_f32(&a).expect("upload a");
    let b_buf = ctx.upload_f32(&b).expect("upload b");
    let c_buf = ctx.upload_f32(&c).expect("upload c");
    let d_buf = ctx.upload_f32(&d).expect("upload d");
    let out_buf = ctx.alloc_f32(rows.len()).expect("alloc out");
    let n = rows.len() as u32;
    ctx.dispatch_dev(
        &kernel,
        [n, 1, 1],
        [n, 1, 1],
        &[
            crate::PtxBinding::at_base(&a_buf, a_buf.elem_count()),
            crate::PtxBinding::at_base(&b_buf, b_buf.elem_count()),
            crate::PtxBinding::at_base(&c_buf, c_buf.elem_count()),
            crate::PtxBinding::at_base(&d_buf, d_buf.elem_count()),
        ],
        crate::PtxBinding::at_base(&out_buf, out_buf.elem_count()),
    )
    .expect("dispatch no_contract_probe (marked)");
    let got = ctx.download_f32(&out_buf).expect("download out");
    assert_eq!(
        got, want,
        "the NoContraction-marked NVPTX kernel diverged from the unfused scalar reference on an \
         FMA-sensitive row - ptxas contracted the marked subtract with a producing multiply despite the \
         constrained intrinsic"
    );
}

/// Card 549 SC-005 (R471-010): a `PtxBuffer` (and the `PtxContext` that allocated it) are `Send` - they
/// can be built on one thread and moved, whole, into another, which is exactly the shape
/// `poot-serve`'s model-load-thread-to-engine-loop-thread handoff needs (`crate` module doc). This only
/// compiles because every owning handle's shared native state (`PtxOwner`) is `Arc`-backed, not
/// `Rc`-backed: `Rc<T>` is never `Send` regardless of what it owns, so this function would not even
/// type-check against the pre-549 `Rc`-based buffer.
///
/// Mutation (R471-010): revert `PtxBuffer`'s `alloc: Arc<PtxAlloc>` field (and `PtxAlloc::owner`) back to
/// `Rc`; this test stops compiling with `` `Rc<PtxAlloc>` cannot be sent between threads safely `` (E0277),
/// which is the row's required red signal (a deletion/soundness row is proven by the compiler, ADR-0090).
#[test]
fn ptx_buffer_and_its_context_move_into_another_thread() {
    let Some(ctx) = poot_runtime_common::device_skip::open_or_skip(
        poot_runtime_common::DeviceBackend::Ptx,
        PtxContext::new(),
    ) else {
        return;
    };
    let buffer = ctx.upload_f32(&[1.0, 2.0, 3.0, 4.0]).expect("upload f32");
    let handle = std::thread::spawn(move || {
        // A moved `PtxContext` is current only on the thread that built it (module doc); establish it
        // here before touching either handle.
        ctx.make_current().expect("make_current on the new thread");
        ctx.download_f32(&buffer)
            .expect("download f32 on the new thread")
    });
    assert_eq!(
        handle.join().expect("worker thread panicked"),
        vec![1.0, 2.0, 3.0, 4.0]
    );
}

/// POOT-1074: a write at a non-zero byte offset lands there and leaves its neighbours intact; an offset
/// outside the buffer and an overflowing one are typed refusals that write nothing.
/// Mutation: ignore `range.byte_offset` in `PtxContext::write_with`; the neighbour check goes red.
#[test]
fn a_write_at_an_offset_leaves_its_neighbours_intact_and_bad_ranges_are_typed() {
    let Some(ctx) = poot_runtime_common::device_skip::open_or_skip(
        poot_runtime_common::DeviceBackend::Ptx,
        PtxContext::new(),
    ) else {
        return;
    };
    let words =
        |values: &[f32]| -> Vec<u8> { values.iter().flat_map(|v| v.to_le_bytes()).collect() };
    let buf = ctx
        .alloc_storage(BufferRole::State, BufferStorage::f32(), 4)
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
                PtxError::RangeOutOfBounds { .. } | PtxError::RangeOverflow { .. }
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

/// Write `bytes` at `offset` of `buf` through the context's one write primitive, `write_with` (a test helper:
/// the contexts have no slice-taking write of their own).
fn write_host_bytes(
    ctx: &PtxContext,
    buf: &PtxBuffer,
    offset: usize,
    bytes: &[u8],
) -> Result<(), PtxError> {
    ctx.write_with(buf, offset, bytes.len(), &mut |range, out| {
        out.copy_from_slice(&bytes[range.start - offset..range.end - offset]);
    })
}

fn mock_graph(mock: &Arc<MockCleanup>) -> PtxGraphExec {
    mock_graph_of(&mock_owner(mock), 1)
}

/// A graph of `owner` whose launch puts `commands` on the stream.
fn mock_graph_of(owner: &Arc<PtxOwner>, commands: u64) -> PtxGraphExec {
    instantiate_graph(Arc::clone(owner), fake_graph(23), Vec::new(), |exec| {
        *exec = fake_graph_exec(29);
        Ok(commands)
    })
    .expect("mock graph")
}

/// The launches, event records and synchronizes the driver saw, in order.
fn stream_operations(mock: &MockCleanup) -> Vec<&'static str> {
    mock.snapshot()
        .iter()
        .filter_map(|event| match event.as_str() {
            "operation:launch_graph" => Some("launch"),
            "operation:record_event" => Some("record"),
            "operation:synchronize_stream" => Some("synchronize"),
            _ => None,
        })
        .collect()
}

/// POOT-1707: a context states that its launches have blocked nothing while no more than
/// [`QUEUED_PLACE_BOUND`] commands have been queued since the last synchronize, and states nothing past that
/// until the next one. It never synchronizes the stream itself to stay below. Mutations: in
/// `CommandStream::blocked_time`, compare with `u64::MAX` (a zero where the driver may have held a call), or
/// with `<` in place of `<=` (the launch that reaches the bound exactly is unstated); have `PtxGraphExec::launch`
/// synchronize the stream when it is past the bound (the driver sees a synchronize no caller asked for).
#[test]
fn a_context_states_no_blocked_time_past_the_queue_bound_until_a_synchronize() {
    let mock = Arc::new(MockCleanup::default());
    let context = mock_context(&mock);
    let half = mock_graph_of(&context.owner, QUEUED_PLACE_BOUND / 2);
    let one = mock_graph_of(&context.owner, 1);
    half.launch().expect("launch");
    half.launch().expect("launch");
    one.launch().expect("launch");
    assert_eq!(
        context.blocked_time(),
        Some(Duration::ZERO),
        "the bound exactly, one short of the depth at which the driver holds"
    );
    one.launch().expect("launch");
    assert_eq!(context.blocked_time(), None, "past the bound");
    one.launch().expect("launch");
    assert_eq!(context.blocked_time(), None, "and after it");
    assert_eq!(
        stream_operations(&mock),
        ["launch", "launch", "launch", "launch", "launch"]
    );
    one.synchronize().expect("synchronize");
    assert_eq!(
        context.blocked_time(),
        Some(Duration::ZERO),
        "after a synchronize"
    );
}

/// POOT-1707: only a synchronize that succeeded takes anything out of the count: after a failed one a context past
/// the bound still states no blocked time. Mutation: in `CommandStream::synchronize`, lower the count before the
/// driver's call.
#[test]
fn a_failed_synchronize_leaves_a_context_past_the_bound() {
    let mock = Arc::new(MockCleanup::default());
    let context = mock_context(&mock);
    let past = mock_graph_of(&context.owner, QUEUED_PLACE_BOUND + 1);
    past.launch().expect("launch");
    *mock.synchronize_fails.lock().unwrap() = true;
    past.synchronize().expect_err("the injected failure");
    assert_eq!(context.blocked_time(), None);
}

/// Hold `operation` to putting exactly `commands` on a context's stream: with a launch of one command behind it,
/// the context still states its figure when what was queued before left room for that many commands and one more,
/// and states none when it left room for that many alone.
fn assert_puts_on_the_stream(commands: u64, device_timing: bool, operation: impl Fn(&PtxContext)) {
    for (room, stated) in [(commands + 1, true), (commands, false)] {
        let mock = Arc::new(MockCleanup::default());
        let mut context = mock_context(&mock);
        context.device_timing = device_timing;
        mock_graph_of(&context.owner, QUEUED_PLACE_BOUND - room)
            .launch()
            .expect("launch");
        operation(&context);
        mock_graph_of(&context.owner, 1).launch().expect("launch");
        assert_eq!(
            context.blocked_time().is_some(),
            stated,
            "room for {room}, expecting {commands} commands"
        );
    }
}

/// A write is a copy and the record of its upload slot's event, for a write of one chunk. Mutation: in
/// `UploadRing::write`, count one command, or none, for a chunk; the context keeps its figure past the bound.
#[test]
fn an_upload_counts_its_copy_and_its_event_record() {
    assert_puts_on_the_stream(2, false, |context| {
        let buffer = owned_buffer(&context.owner, 0x1000);
        context
            .write_with(&buffer, 0, buffer.byte_capacity(), &mut |_, out| {
                out.fill(7)
            })
            .expect("write");
    });
}

/// A zeroed allocation is a memset on the stream. Mutation: in `PtxContext::alloc_zeroed`, hand the memset
/// `self.owner.stream.handle()`; the context keeps its figure past the bound.
#[test]
fn a_zeroed_allocation_counts_its_memset() {
    assert_puts_on_the_stream(1, false, |context| {
        context
            .alloc_storage(BufferRole::Activation, BufferStorage::f32(), 4)
            .expect("allocation");
    });
}

/// POOT-1728: the host's wait for an upload slot's event proves every place counted up to that upload finished, so a
/// load of many tensors leaves the stream counted at the uploads the ring has not waited for yet, a copy and an event
/// record for each of its slots, and not at the whole load. A model of a few hundred tensors is past the bound
/// otherwise, and the first step after its load would state no host cost. Mutation: in `UploadRing::next_slot_with`,
/// do not call `finished_through` after the wait; the context is past the bound after the load.
#[test]
fn a_long_load_leaves_only_the_uploads_the_ring_has_not_waited_for_counted() {
    let in_flight = 2 * RING_SLOTS as u64;
    let writes = 2 * usize::try_from(QUEUED_PLACE_BOUND).unwrap();
    for (room, stated) in [(in_flight, true), (in_flight - 1, false)] {
        let mock = Arc::new(MockCleanup::default());
        let context = mock_context(&mock);
        let buffer = owned_buffer(&context.owner, 0x1000);
        for _ in 0..writes {
            context
                .write_with(&buffer, 0, buffer.byte_capacity(), &mut |_, out| {
                    out.fill(7)
                })
                .expect("write");
        }
        mock_graph_of(&context.owner, QUEUED_PLACE_BOUND - room)
            .launch()
            .expect("launch");
        assert_eq!(
            context.blocked_time().is_some(),
            stated,
            "{writes} writes, then a launch that leaves room for {room} more places"
        );
    }
}

/// A sync event's record is a stream command. Mutation: in `PtxContext::record_sync_event`, hand the record
/// `self.owner.stream.handle()`; the context keeps its figure past the bound.
#[test]
fn a_sync_event_record_counts_toward_the_queue_bound() {
    assert_puts_on_the_stream(1, false, |context| {
        context
            .record_sync_event(&sync_event(&context.owner, 41))
            .expect("record");
    });
}

/// A wait on a sync event is a stream command. Mutation: in `PtxContext::wait_sync_event`, hand the wait
/// `self.owner.stream.handle()`; the context keeps its figure past the bound.
#[test]
fn a_sync_event_wait_counts_toward_the_queue_bound() {
    assert_puts_on_the_stream(1, false, |context| {
        context
            .wait_sync_event(&sync_event(&context.owner, 41))
            .expect("wait");
    });
}

/// A timed replay is its graph and the two records around it, all counted, and past the bound it is still those
/// three alone. Mutations: in `PtxContext::launch_timed`, hand either record `self.owner.stream.handle()` (the
/// context keeps its figure past the bound), or synchronize the stream before the first record.
#[test]
fn a_timed_replay_counts_its_records_and_adds_no_synchronize() {
    assert_puts_on_the_stream(3, true, |context| {
        context
            .launch_timed(&mock_graph_of(&context.owner, 1))
            .expect("launch");
    });
    let mock = Arc::new(MockCleanup::default());
    let mut context = mock_context(&mock);
    context.device_timing = true;
    mock_graph_of(&context.owner, QUEUED_PLACE_BOUND)
        .launch()
        .expect("launch");
    mock.clear();
    context
        .launch_timed(&mock_graph_of(&context.owner, 1))
        .expect("launch");
    assert_eq!(stream_operations(&mock), ["record", "launch", "record"]);
    assert_eq!(context.blocked_time(), None);
}

/// What a launch of a captured graph takes in the queue, as measured on two GPUs ([`QUEUED_PLACE_BOUND`]): a graph
/// of only kernels and copies takes one place for its launch, and a graph that holds an event record or memory set
/// node takes one per node that is not a copy. Mutation: have `launch_places` count every node of the graph; the
/// graphs of kernel and copy nodes take places they do not.
#[test]
fn a_captured_graph_takes_one_place_unless_a_record_or_set_makes_it_enqueue_per_node() {
    use sys::CUgraphNodeType::{
        CU_GRAPH_NODE_TYPE_EMPTY as EMPTY, CU_GRAPH_NODE_TYPE_EVENT_RECORD as RECORD,
        CU_GRAPH_NODE_TYPE_KERNEL as KERNEL, CU_GRAPH_NODE_TYPE_MEMCPY as COPY,
        CU_GRAPH_NODE_TYPE_MEMSET as SET,
    };
    let kernels = |n| vec![KERNEL; n];
    let cases: [(&str, Vec<sys::CUgraphNodeType>, u64); 8] = [
        ("no node", vec![], 1),
        ("600 kernels", kernels(600), 1),
        (
            "a kernel and 300 copies",
            [kernels(1), vec![COPY; 300]].concat(),
            1,
        ),
        (
            "a kernel and 3 event records",
            [kernels(1), vec![RECORD; 3]].concat(),
            4,
        ),
        (
            "a kernel and 2 memory sets",
            [kernels(1), vec![SET; 2]].concat(),
            3,
        ),
        (
            // Nine places, held after 113 launches on both GPUs: the timed captures the device records.
            "a timed capture of 4 launches: a record at the start and after each",
            [vec![RECORD], [kernels(1), vec![RECORD]].concat().repeat(4)].concat(),
            9,
        ),
        (
            // One place more for the copies: measured 18 for 17 non-copy nodes and 8 copies (held at 57 launches).
            "a timed capture with a commit copy: the copies add one place",
            [
                vec![RECORD],
                [kernels(1), vec![RECORD], vec![COPY]].concat(),
            ]
            .concat(),
            4,
        ),
        (
            "an unmeasured node kind beside a record counts with the rest",
            [kernels(1), vec![RECORD], vec![EMPTY]].concat(),
            3,
        ),
    ];
    for (what, nodes, places) in cases {
        let mock = Arc::new(MockCleanup::default());
        *mock.graph_nodes.lock().unwrap() = nodes;
        let context = mock_context(&mock);
        context.begin_capture().expect("capture");
        let graph = context.end_capture().expect("graph");
        assert_eq!(graph.places, places, "{what}");
        // Launched as many times as the bound holds, it states its figure; one launch more and it states none.
        for _ in 0..QUEUED_PLACE_BOUND / places {
            graph.launch().expect("launch");
        }
        assert_eq!(context.blocked_time(), Some(Duration::ZERO), "{what}");
        graph.launch().expect("launch");
        assert_eq!(
            context.blocked_time(),
            None,
            "{what}: one launch past the bound"
        );
    }
}

/// A synchronize empties the count: a stream its owner synchronized holds the whole bound again. Mutation: in
/// `CommandStream::synchronize`, do not take what the stream held out of `queued`.
#[test]
fn a_synchronized_stream_has_room_for_the_whole_bound() {
    let mock = Arc::new(MockCleanup::default());
    let context = mock_context(&mock);
    let whole = mock_graph_of(&context.owner, QUEUED_PLACE_BOUND);
    whole.launch().expect("launch");
    whole.synchronize().expect("synchronize");
    whole.launch().expect("launch");
    assert_eq!(
        stream_operations(&mock),
        ["launch", "synchronize", "launch"]
    );
    assert_eq!(context.blocked_time(), Some(Duration::ZERO));
}

/// SC-002 (model-free half): a launch the driver fails with a sticky device fault is the typed
/// `DeviceLost`, poisons the owner, and the next launch is `Poisoned` without touching the driver. A
/// recoverable driver error is neither. Mutation: delete the `lost.set` in `PtxOwner::observe`; the
/// next launch reaches the driver again (red). The pod run drives the same path with a real kernel.
#[test]
fn a_sticky_device_fault_is_device_lost_and_the_next_call_is_poisoned() {
    let mock = Arc::new(MockCleanup::default());
    let graph = mock_graph(&mock);

    *mock.launch_error.lock().unwrap() = Some(sys::CUresult::CUDA_ERROR_OUT_OF_MEMORY);
    assert!(matches!(graph.launch(), Err(PtxError::Driver(_))));
    graph
        .owner
        .ensure_healthy()
        .expect("an OOM is not a lost device");

    *mock.launch_error.lock().unwrap() = Some(sys::CUresult::CUDA_ERROR_ILLEGAL_ADDRESS);
    let lost = graph.launch();
    assert!(
        matches!(
            lost,
            Err(PtxError::DeviceLost(DriverError(
                sys::CUresult::CUDA_ERROR_ILLEGAL_ADDRESS
            )))
        ),
        "got {lost:?}"
    );
    assert!(graph.owner.ensure_healthy().is_err());

    mock.clear();
    let next = graph.launch();
    assert!(
        matches!(
            next,
            Err(PtxError::Poisoned {
                cause: DriverError(sys::CUresult::CUDA_ERROR_ILLEGAL_ADDRESS)
            })
        ),
        "got {next:?}"
    );
    assert!(
        mock.snapshot().is_empty(),
        "a poisoned owner must not touch the driver"
    );
}

/// SC-002 (device half, run on a pod): the `add` fixture dispatched with lengths its buffers cannot
/// meet stores far out of bounds. The synchronize that surfaces the fault returns the typed
/// `DeviceLost`, the context is poisoned, and the next call is `Poisoned`. Mutation: skip the
/// `lost.set` in `PtxOwner::observe`; the next call reaches the driver and returns the sticky
/// `Driver` error instead of `Poisoned` (red). Skips with no CUDA device.
#[test]
fn an_out_of_bounds_store_is_device_lost_and_poisons_the_context() {
    let Some(ctx) = poot_runtime_common::device_skip::open_or_skip(
        poot_runtime_common::DeviceBackend::Ptx,
        PtxContext::new(),
    ) else {
        return;
    };
    let body = poot_kernel_ir::fixtures::add_kernel();
    let dir = std::env::temp_dir().join("poot-ptx-runtime-device-lost-test");
    std::fs::create_dir_all(&dir).expect("create fixture artifact dir");
    let out = poot_codegen::artifact_path(&dir, "add", poot_codegen::CodegenTarget::Nvptx);
    let artifact = poot_codegen::compile_kernel(&body, poot_target::Backend::Nvptx, &out)
        .expect("compile add");
    let kernel = poot_codegen::kernel_handle(&body, &artifact).unwrap();

    let a = ctx.upload_f32(&[1.0; 4]).expect("upload a");
    let b = ctx.upload_f32(&[1.0; 4]).expect("upload b");
    let c = ctx.alloc_f32(4).expect("alloc c");
    let wild = 1usize << 30;
    // The kernel carries its body's workgroup size as `maxntid`, so the block is that size: a wider block is
    // refused by the driver at the launch, before any store.
    let block = body.workgroup_size;
    ctx.dispatch_dev(
        &kernel,
        block,
        [u32::MAX - (block[0] - 1), 1, 1],
        &[
            crate::PtxBinding::at_base(&a, wild),
            crate::PtxBinding::at_base(&b, wild),
        ],
        crate::PtxBinding::at_base(&c, wild),
    )
    .expect("the launch itself is accepted: the fault is asynchronous");
    let lost = ctx.synchronize();
    assert!(matches!(lost, Err(PtxError::DeviceLost(_))), "got {lost:?}");
    let next = ctx.synchronize();
    assert!(
        matches!(next, Err(PtxError::Poisoned { .. })),
        "got {next:?}"
    );
}

/// SC-d (PTX, run on a pod): the integer `Rvalue::VectorLoad` fixtures, compiled for NVPTX and dispatched, read what
/// scalar loads of the same words read: `ld.global.v4.b32` for the first fixture, a `v4` and a `v2` next to a scalar
/// load of the same param for the second. Mutation (kept out of the tree): in `emit_vector_load`'s pointer arm, load
/// `<2 x i32>` at the element index and again at the index plus one in place of the `<4 x i32>`; the lanes of every
/// other word are wrong and this row goes red. Skips with no CUDA device.
#[test]
fn u32x4_vector_load_matches_scalar_loads_on_ptx() {
    let Some(ctx) = poot_runtime_common::device_skip::open_or_skip(
        poot_runtime_common::DeviceBackend::Ptx,
        PtxContext::new(),
    ) else {
        return;
    };
    let dir = std::env::temp_dir().join("poot-ptx-runtime-vector-load-test");
    std::fs::create_dir_all(&dir).expect("create fixture artifact dir");
    for case in poot_kernel_ir::test_support::vector_load_cases() {
        let name = case.body.name.clone();
        let out = poot_codegen::artifact_path(&dir, &name, poot_codegen::CodegenTarget::Nvptx);
        let artifact = poot_codegen::compile_kernel(&case.body, poot_target::Backend::Nvptx, &out)
            .unwrap_or_else(|e| panic!("compile {name}: {e}"));
        let kernel = poot_codegen::kernel_handle(&case.body, &artifact).unwrap();
        let input = ctx
            .alloc_storage(BufferRole::Input, BufferStorage::i32(), case.input.len())
            .expect("alloc input");
        let bytes: Vec<u8> = case.input.iter().flat_map(|w| w.to_le_bytes()).collect();
        ctx.write_with(&input, 0, bytes.len(), &mut |range, out| {
            out.copy_from_slice(&bytes[range]);
        })
        .expect("write input");
        let output = ctx
            .alloc_storage(BufferRole::Output, BufferStorage::i32(), case.want.len())
            .expect("alloc output");
        ctx.dispatch_dev(
            &kernel,
            case.body.workgroup_size,
            [poot_kernel_ir::test_support::VECTOR_LOAD_THREADS, 1, 1],
            &[crate::PtxBinding::at_base(&input, case.input.len())],
            crate::PtxBinding::at_base(&output, case.want.len()),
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

/// SC-4 (PTX, run on a pod): the `Rvalue::SubgroupShuffleXor` fixtures, compiled for NVPTX and dispatched at 128
/// lanes, store what the interpreter does: lane `LocalX` receives the value of lane `LocalX ^ mask`
/// (`shfl.sync.bfly`). Mutation (kept out of the tree): in `emit_subgroup_shuffle_xor`'s NVPTX arm, pass the
/// butterfly `mask << 1`; every received value is the wrong lane's and this row goes red. Skips with no CUDA device.
#[test]
fn subgroup_shuffle_xor_matches_the_interpreter_on_ptx() {
    use poot_kernel_ir::Ty;
    use poot_kernel_ir::test_support::{
        SHUFFLE_MASKS, subgroup_shuffle_xor_expected, subgroup_shuffle_xor_kernel,
    };
    const THREADS: u32 = 512;
    const WORKGROUP: u32 = 128;
    let Some(ctx) = poot_runtime_common::device_skip::open_or_skip(
        poot_runtime_common::DeviceBackend::Ptx,
        PtxContext::new(),
    ) else {
        return;
    };
    let dir = std::env::temp_dir().join("poot-ptx-runtime-subgroup-shuffle-test");
    std::fs::create_dir_all(&dir).expect("create fixture artifact dir");
    for ty in [Ty::U32, Ty::F32] {
        let body = subgroup_shuffle_xor_kernel(ty.clone(), WORKGROUP);
        let name = body.name.clone();
        let out = poot_codegen::artifact_path(&dir, &name, poot_codegen::CodegenTarget::Nvptx);
        let artifact = poot_codegen::compile_kernel(&body, poot_target::Backend::Nvptx, &out)
            .unwrap_or_else(|e| panic!("compile {name}: {e}"));
        let kernel = poot_codegen::kernel_handle(&body, &artifact).unwrap();
        let words = THREADS as usize * SHUFFLE_MASKS.len();
        let storage = match ty {
            Ty::U32 => BufferStorage::i32(),
            _ => BufferStorage::f32(),
        };
        let output = ctx
            .alloc_storage(BufferRole::Output, storage, words)
            .expect("alloc output");
        ctx.dispatch_dev(
            &kernel,
            body.workgroup_size,
            [THREADS, 1, 1],
            &[],
            crate::PtxBinding::at_base(&output, words),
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

#[test]
fn cuda_pci_bus_id_parses_domain_bus_device_and_function() {
    use crate::context::pci_address_from_bus_id;
    assert_eq!(
        pci_address_from_bus_id("0000:41:00.0"),
        Some(poot_target::PciAddress {
            domain: 0,
            bus: 0x41,
            device: 0,
            function: 0,
        })
    );
    assert_eq!(
        pci_address_from_bus_id("00010000:3b:1f.7"),
        Some(poot_target::PciAddress {
            domain: 0x0001_0000,
            bus: 0x3b,
            device: 0x1f,
            function: 7,
        })
    );
    assert_eq!(pci_address_from_bus_id("0000:41:20.0"), None);
    assert_eq!(pci_address_from_bus_id("0000:41:00.8"), None);
    assert_eq!(pci_address_from_bus_id("not-a-bus-id"), None);
}
