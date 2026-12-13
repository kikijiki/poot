/// A Level Zero runtime failure. [`L0Error::LibraryNotFound`] and [`L0Error::NoDevice`] are the typed
/// "this machine has no Level Zero NPU" signals a device row turns into a skip.
#[derive(Debug, thiserror::Error)]
pub enum L0Error {
    /// `libze_loader.so.1` is not on the loader path; the cause carries the OS `dlopen` message.
    #[error("libze_loader.so.1 not found")]
    LibraryNotFound(#[source] poot_runtime_common::DlError),
    /// The loader library lacks an entry point this runtime calls.
    #[error("the Level Zero loader has no symbol `{symbol}`")]
    MissingSymbol {
        /// The entry point the library does not export.
        symbol: &'static str,
    },
    /// A Level Zero call returned a `ze_result_t` other than success.
    #[error("{call} returned ze_result_t 0x{result:x}")]
    Driver {
        /// The Level Zero function that failed.
        call: &'static str,
        /// The raw `ze_result_t`.
        result: u32,
    },
    /// The loader found no driver with an NPU device (no Intel NPU driver on the library path, or no NPU).
    #[error("no Level Zero NPU device is visible")]
    NoDevice,
    /// The device has no compute command queue group.
    #[error("the Level Zero device has no compute command queue group")]
    NoComputeQueue,
    /// A copy between buffers of different lengths.
    #[error("copy of a {host}-byte buffer into a {device}-byte buffer")]
    TransferLength {
        /// The host slice length in bytes.
        host: usize,
        /// The device buffer length in bytes.
        device: usize,
    },
    /// An execution bound a different number of buffers than the graph has arguments.
    #[error("graph takes {expected} arguments but the execution bound {given}")]
    ArgumentCount {
        /// The graph's argument count.
        expected: u32,
        /// The number of buffers the execution passed.
        given: usize,
    },
    /// The driver does not provide an extension this runtime needs.
    #[error("the Level Zero driver has no `{extension}` extension")]
    MissingExtension {
        /// The extension's name.
        extension: &'static str,
    },
    /// The driver's graph compiler rejected a graph. `log` is the build log it left, which names the layer.
    #[error("graph creation returned ze_result_t 0x{result:x}: {log}")]
    GraphBuild {
        /// The raw `ze_result_t`.
        result: u32,
        /// The compiler's build log (empty when the driver kept none).
        log: String,
    },
    /// An operation on a recording that was already finished.
    #[error("the recording is already closed")]
    RecordingClosed,
    /// A graph's build flags or an argument name contained an interior NUL byte.
    #[error("a graph string contains a NUL byte")]
    GraphString,
    /// The queue did not drain within the allowed time.
    #[error("the Level Zero queue did not finish within {millis} ms")]
    Timeout {
        /// The wait that expired, in milliseconds.
        millis: u64,
    },
    /// A host allocation must hold at least one byte.
    #[error("a Level Zero host allocation must hold at least one byte")]
    ZeroSizeAllocation,
    /// `zeMemAllocHost` reported success but returned a null pointer.
    #[error("zeMemAllocHost returned a null pointer")]
    NullAllocation,
    /// The driver reported a graph initialization stage this runtime does not recognize.
    #[error("unsupported Level Zero graph initialization stage 0x{stage:x}")]
    UnsupportedInitStage {
        /// The raw `ze_graph_init_stage_t` bitmask the driver reported.
        stage: u32,
    },
    /// A byte range outside a host buffer.
    #[error("range {start}..{end} is outside a {len}-byte host buffer")]
    HostRange {
        /// The start of the range.
        start: usize,
        /// The end of the range.
        end: usize,
        /// The buffer length.
        len: usize,
    },
    /// A buffer, graph or recording created by one context was given to another.
    #[error("{resource} belongs to a different Level Zero context")]
    ForeignResource {
        /// Which resource kind was foreign.
        resource: &'static str,
    },
    /// The driver answered an export query without a descriptor.
    #[error("zeMemGetAllocProperties exported no descriptor")]
    NoDescriptor,
    /// The exported descriptor could not be duplicated.
    #[error("cannot duplicate the exported descriptor")]
    Descriptor(#[source] std::io::Error),
    /// The process's own mappings, where the loaded driver and compiler are found, cannot be read.
    #[error("cannot read /proc/self/maps")]
    ProcessMaps(#[source] std::io::Error),
    /// A library of the NPU user-mode stack is not mapped into this process under its expected name.
    #[error("no `{library}` of the NPU user-mode stack is mapped into this process")]
    StackNotMapped {
        /// How the missing library's file name starts.
        library: &'static str,
    },
    /// A library of the NPU user-mode stack was replaced on disk after this process loaded it.
    #[error("`{}` was replaced on disk after it was loaded", path.display())]
    StackReplaced {
        /// The path the library was loaded from.
        path: std::path::PathBuf,
    },
    /// The compiler beside the compiler's loader is not one this process has loaded: it compiles with another,
    /// loaded before the file there was renamed or the link there was pointed elsewhere.
    #[error("`{}` is not the compiler this process has loaded", path.display())]
    CompilerNotLoaded {
        /// The compiler beside the loader.
        path: std::path::PathBuf,
    },
}

/// Map a `ze_result_t` to `Ok(())` or a [`L0Error::Driver`] naming the failing call.
pub(crate) fn check(call: &'static str, result: u32) -> Result<(), L0Error> {
    if result == crate::ffi::ZE_RESULT_SUCCESS {
        Ok(())
    } else {
        Err(L0Error::Driver { call, result })
    }
}
