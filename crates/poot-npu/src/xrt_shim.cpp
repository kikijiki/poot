// extern "C" shim over the XRT native C++ API for poot-npu (POOT-641).
//
// XRT's native API is C++ only (xrt::device, xrt::bo, xrt::hw_context, xrt::kernel, xrt::run), so the Rust
// FFI talks to this C surface. Every function catches every C++ exception and reports it as a message in the
// caller's error buffer: no exception crosses the FFI boundary. Each handle is a heap object the Rust RAII
// wrapper (src/xrt.rs) frees exactly once.
//
// The dispatch pattern follows mlir-aie's host runtime (python/aie/utils/hostruntime.py, retrieved
// 2026-10-11, https://github.com/Xilinx/mlir-aie): register the xclbin, open a hardware context, open the
// kernel, hand it opcode 3, the instruction stream BO, its byte length and the data BOs, and wait. The
// pre-POOT-633 poot-npu shim (git 616c2181f) proved the same sequence on this hardware.

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include <xrt/experimental/xrt_ext.h>
#include <xrt/experimental/xrt_xclbin.h>
#include <xrt/xrt_bo.h>
#include <xrt/xrt_device.h>
#include <xrt/xrt_hw_context.h>
#include <xrt/xrt_kernel.h>

namespace {

// Copy `message` into the caller's error buffer of `capacity` bytes (NUL included), truncated to fit.
void set_err(char* out, std::size_t capacity, const std::string& message) {
    if (out == nullptr || capacity == 0) return;
    const std::size_t n = message.size() < capacity - 1 ? message.size() : capacity - 1;
    std::memcpy(out, message.data(), n);
    out[n] = '\0';
}

struct Device {
    xrt::device device;
};

struct Bo {
    xrt::ext::bo bo;
    void* map;
    std::size_t size;
};

struct RegisteredKernel {
    xrt::xclbin xclbin;
    std::string name;
    std::vector<std::uint8_t> instructions;
    std::uint32_t arg_count;
};

struct ActiveContext {
    // Member declaration order is reverse destruction order: `instructions` destroys first, then `kernel`,
    // then `context`, matching XRT's lifetime rule that instruction BOs and kernels release before their
    // hardware context.
    xrt::hw_context context;
    xrt::kernel kernel;
    xrt::bo instructions;
    std::uint32_t instruction_bytes;
    // Set when a run was abandoned unfinished: XRT aborts the process if an `xrt::run` is destroyed while its
    // command is still in progress, and a hardware context is not known idle, so such a context is never
    // destroyed (see `poot_xrt_active_free`).
    bool wedged = false;
};

// One run object with its arguments set, and the buffers those arguments name.
struct Run {
    xrt::run run;
    std::vector<xrt::bo> buffers;
};

}  // namespace

extern "C" {

void* poot_xrt_device_open(unsigned index, char* err, std::size_t err_len) {
    if (err && err_len > 0) err[0] = '\0';
    try {
        return new Device{xrt::device(index)};
    } catch (const std::exception& e) {
        set_err(err, err_len, std::string("device open: ") + e.what());
    } catch (...) {
        set_err(err, err_len, "device open: unknown C++ exception");
    }
    return nullptr;
}

void poot_xrt_device_free(void* handle) { delete static_cast<Device*>(handle); }

// A zero-filled, host-mapped buffer object of `bytes` bytes (at least one byte is allocated).
void* poot_xrt_bo_alloc(void* device, std::size_t bytes, char* err, std::size_t err_len) {
    if (err && err_len > 0) err[0] = '\0';
    try {
        auto* dev = static_cast<Device*>(device);
        const std::size_t size = bytes == 0 ? 1 : bytes;
        xrt::ext::bo bo(dev->device, size);
        void* map = bo.map();
        std::memset(map, 0, size);
        bo.sync(XCL_BO_SYNC_BO_TO_DEVICE);
        return new Bo{std::move(bo), map, size};
    } catch (const std::exception& e) {
        set_err(err, err_len, std::string("bo alloc: ") + e.what());
    } catch (...) {
        set_err(err, err_len, "bo alloc: unknown C++ exception");
    }
    return nullptr;
}

void poot_xrt_bo_free(void* handle) { delete static_cast<Bo*>(handle); }

// The host address of the buffer's mapping; valid until the buffer is freed.
void* poot_xrt_bo_map(void* handle) { return static_cast<Bo*>(handle)->map; }

// `to_device` != 0: make host writes visible to the device; else make device writes visible to the host.
int poot_xrt_bo_sync(void* handle, int to_device, std::size_t size, std::size_t offset, char* err,
                     std::size_t err_len) {
    if (err && err_len > 0) err[0] = '\0';
    try {
        auto* bo = static_cast<Bo*>(handle);
        bo->bo.sync(to_device ? XCL_BO_SYNC_BO_TO_DEVICE : XCL_BO_SYNC_BO_FROM_DEVICE, size, offset);
        return 0;
    } catch (const std::exception& e) {
        set_err(err, err_len, std::string("bo sync: ") + e.what());
    } catch (...) {
        set_err(err, err_len, "bo sync: unknown C++ exception");
    }
    return -1;
}

// Parse and register `xclbin`, verify that it declares `name`, read its declared argument count into
// `*arg_count`, and retain `instructions` for later hardware-context opens. Opens no `xrt::hw_context`.
void* poot_xrt_kernel_register(void* device, const std::uint8_t* xclbin, std::size_t xclbin_bytes,
                               const char* name, const std::uint8_t* instructions,
                               std::size_t instruction_bytes, std::uint32_t* arg_count, char* err,
                               std::size_t err_len) {
    if (err && err_len > 0) err[0] = '\0';
    try {
        auto* dev = static_cast<Device*>(device);
        std::vector<char> image(reinterpret_cast<const char*>(xclbin),
                                reinterpret_cast<const char*>(xclbin) + xclbin_bytes);
        xrt::xclbin xclb(image);
        const std::string kernel_name(name);
        auto k = xclb.get_kernel(kernel_name);
        if (!k) {
            throw std::runtime_error("kernel not found in xclbin: " + kernel_name);
        }
        *arg_count = static_cast<std::uint32_t>(k.get_args().size());
        dev->device.register_xclbin(xclb);
        std::vector<std::uint8_t> insts(instructions, instructions + instruction_bytes);
        return new RegisteredKernel{
            std::move(xclb), kernel_name, std::move(insts), *arg_count};
    } catch (const std::exception& e) {
        set_err(err, err_len, std::string("kernel load: ") + e.what());
    } catch (...) {
        set_err(err, err_len, "kernel load: unknown C++ exception");
    }
    return nullptr;
}

void poot_xrt_kernel_unregister(void* handle) { delete static_cast<RegisteredKernel*>(handle); }

// Open one hardware context for `registered_kernel`, open its kernel handle, and upload its instruction
// stream to a device-visible buffer on the context's instruction bank (`kernel.group_id(1)`).
void* poot_xrt_active_open(void* device, void* registered_kernel, char* err, std::size_t err_len) {
    if (err && err_len > 0) err[0] = '\0';
    try {
        auto* dev = static_cast<Device*>(device);
        auto* reg = static_cast<RegisteredKernel*>(registered_kernel);
        xrt::hw_context context(dev->device, reg->xclbin.get_uuid());
        xrt::kernel kernel(context, reg->name);
        // Argument 1 is the instruction buffer's bank (mlir-aie hostruntime: `kernel.group_id(1)`).
        xrt::bo insts(dev->device, reg->instructions.size(), XRT_BO_FLAGS_CACHEABLE,
                      static_cast<xrt::memory_group>(kernel.group_id(1)));
        insts.write(reg->instructions.data(), reg->instructions.size(), 0);
        insts.sync(XCL_BO_SYNC_BO_TO_DEVICE);
        return new ActiveContext{std::move(context), std::move(kernel), std::move(insts),
                                 static_cast<std::uint32_t>(reg->instructions.size()), false};
    } catch (const std::exception& e) {
        set_err(err, err_len, std::string("hw_context open: ") + e.what());
    } catch (...) {
        set_err(err, err_len, "hw_context open: unknown C++ exception");
    }
    return nullptr;
}

// A context that abandoned a run is leaked on purpose: destroying its hardware context or the in-flight
// command would abort the process, and process teardown reclaims the context.
void poot_xrt_active_free(void* handle) {
    auto* a = static_cast<ActiveContext*>(handle);
    if (a != nullptr && !a->wedged) delete a;
}

// One run object of the active hardware context over `n` data buffers (argument slots 3..3+n): everything a
// start needs, so a replay only starts and waits. XRT keeps a run's arguments from one start to the next. The
// handle also holds its buffers, so none is freed while the run object can still be started.
void* poot_xrt_run_new(void* active, void* const* bos, std::size_t n, char* err, std::size_t err_len) {
    if (err && err_len > 0) err[0] = '\0';
    try {
        auto* a = static_cast<ActiveContext*>(active);
        auto built = std::make_unique<Run>(Run{xrt::run(a->kernel), {}});
        built->run.set_arg(0, static_cast<std::uint64_t>(3));
        built->run.set_arg(1, a->instructions);
        built->run.set_arg(2, a->instruction_bytes);
        built->buffers.reserve(n);
        for (std::size_t i = 0; i < n; ++i) {
            built->buffers.push_back(static_cast<Bo*>(bos[i])->bo);
            built->run.set_arg(static_cast<int>(3 + i), built->buffers.back());
        }
        return built.release();
    } catch (const std::exception& e) {
        set_err(err, err_len, std::string("run object: ") + e.what());
    } catch (...) {
        set_err(err, err_len, "run object: unknown C++ exception");
    }
    return nullptr;
}

// The run object of an abandoned run may be freed: the copy `poot_xrt_run_start_and_wait` leaked keeps XRT's
// reference-counted command alive.
void poot_xrt_run_free(void* handle) { delete static_cast<Run*>(handle); }

// Start `run_handle`, a run object of `active` whose previous start (if any) completed in time, and wait up
// to `timeout_us` microseconds from this start for a successful completion. A completion first seen later
// than that is a timeout like no completion at all, however long the host thread was held up; a timeout or
// any other terminal state is a failure (-1), after which the run object is not started again. The wait polls
// the run's state: XRT's own wait has millisecond resolution, and a finite AIE stream finishes in well under
// one. `*waited_ns` receives the time from the command's start until the wait ended, on success and on failure
// alike (0 when the command was never started): the time the host spent blocked on the run.
int poot_xrt_run_start_and_wait(void* active, void* run_handle, std::uint64_t timeout_us,
                                std::uint64_t* waited_ns, char* err, std::size_t err_len) {
    if (err && err_len > 0) err[0] = '\0';
    *waited_ns = 0;
    try {
        auto* a = static_cast<ActiveContext*>(active);
        xrt::run& run = static_cast<Run*>(run_handle)->run;
        // Taken before the start, so that no part of the run's time goes uncounted.
        const auto started = std::chrono::steady_clock::now();
        run.start();
        // Everything past the start is the wait for the command, whichever way this scope ends.
        const struct Wait {
            std::chrono::steady_clock::time_point from;
            std::uint64_t* out;
            ~Wait() {
                *out = static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                                      std::chrono::steady_clock::now() - from)
                                                      .count());
            }
        } wait{std::chrono::steady_clock::now(), waited_ns};
        // From here the command is in flight: whatever ends this scope without a terminal state, a timeout or
        // an exception from the state query or the sleep, abandons the run the same way. XRT aborts the
        // process when an `xrt::run` is destroyed in progress, so a copy of the (reference-counted) run is
        // leaked and the active context marked wedged.
        auto abandon = [&](const std::string& why) {
            new xrt::run(run);
            a->wedged = true;
            set_err(err, err_len, why);
            return -1;
        };
        try {
            const auto deadline = started + std::chrono::microseconds(timeout_us);
            const std::string timed_out =
                "kernel run: timed out after " + std::to_string(timeout_us) + " us";
            for (;;) {
                const ert_cmd_state state = run.state();
                // Read after the state: a state accepted as in time was reached in time.
                const bool late = std::chrono::steady_clock::now() >= deadline;
                if (state == ERT_CMD_STATE_NEW || state == ERT_CMD_STATE_QUEUED ||
                    state == ERT_CMD_STATE_RUNNING || state == ERT_CMD_STATE_SUBMITTED) {
                    if (late) return abandon(timed_out);
                    std::this_thread::sleep_for(std::chrono::microseconds(20));
                    continue;
                }
                if (state != ERT_CMD_STATE_COMPLETED) {
                    set_err(err, err_len, "kernel run: the command ended in state " + std::to_string(state));
                    return -1;
                }
                if (late) {
                    // The run has ended, so it is destroyed as usual; the device is poisoned all the same.
                    set_err(err, err_len, timed_out);
                    return -1;
                }
                return 0;
            }
        } catch (const std::exception& e) {
            return abandon(std::string("kernel run: ") + e.what());
        } catch (...) {
            return abandon("kernel run: unknown C++ exception while the run was in flight");
        }
    } catch (const std::exception& e) {
        set_err(err, err_len, std::string("kernel run: ") + e.what());
    } catch (...) {
        set_err(err, err_len, "kernel run: unknown C++ exception");
    }
    return -1;
}

}  // extern "C"
