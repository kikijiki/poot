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

#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <fcntl.h>
#include <limits>
#include <memory>
#include <string>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <thread>
#include <unistd.h>
#include <vector>

#include <drm/amdxdna_accel.h>
#include <drm/drm.h>
#include <xrt/experimental/xrt_ext.h>
#include <xrt/experimental/xrt_xclbin.h>
#include <xrt/xrt_bo.h>
#include <xrt/xrt_device.h>
#include <xrt/xrt_hw_context.h>
#include <xrt/xrt_kernel.h>

namespace {

// Copy `message` of `len` bytes into the caller's error buffer of `capacity` bytes (NUL included), truncated
// to fit.
void set_err(char* out, std::size_t capacity, const char* message, std::size_t len) {
    if (out == nullptr || capacity == 0) return;
    const std::size_t n = len < capacity - 1 ? len : capacity - 1;
    std::memcpy(out, message, n);
    out[n] = '\0';
}

void set_err(char* out, std::size_t capacity, const char* message) {
    set_err(out, capacity, message, std::strlen(message));
}

void set_err(char* out, std::size_t capacity, const std::string& message) {
    set_err(out, capacity, message.data(), message.size());
}

struct Device {
    xrt::device device;
};

struct Bo {
    xrt::bo bo;
    void* map;
    std::size_t size;
    std::size_t offset;
};

// Direct `/dev/accel/accelN` hardware context used only during open-time link calibration to time a zero-command
// `ERT_CMD_CHAIN` submission and timeline syncobj wait without needing a linked xclbin.
struct WaitProbe {
    int fd = -1;
    std::uint32_t umq_handle = 0;
    void* heap_raw = MAP_FAILED;
    std::size_t heap_size = 0;
    std::uint32_t hwctx_handle = 0;
    std::uint32_t syncobj_handle = 0;
    std::uint32_t cmd_handle = 0;
    std::uint32_t* cmd_ptr = nullptr;
    bool wedged = false;

    ~WaitProbe() {
        if (wedged) return;
        if (cmd_ptr != nullptr && cmd_ptr != MAP_FAILED) {
            munmap(cmd_ptr, 4096);
        }
        if (fd >= 0 && cmd_handle != 0) {
            struct drm_gem_close gc {};
            gc.handle = cmd_handle;
            ioctl(fd, DRM_IOCTL_GEM_CLOSE, &gc);
        }
        if (fd >= 0 && hwctx_handle != 0) {
            struct amdxdna_drm_destroy_hwctx dctx {};
            dctx.handle = hwctx_handle;
            ioctl(fd, DRM_IOWR(DRM_COMMAND_BASE + DRM_AMDXDNA_DESTROY_HWCTX, struct amdxdna_drm_destroy_hwctx),
                  &dctx);
        }
        if (heap_raw != MAP_FAILED && heap_size != 0) {
            munmap(heap_raw, heap_size * 2);
        }
        if (fd >= 0 && umq_handle != 0) {
            struct drm_gem_close gc {};
            gc.handle = umq_handle;
            ioctl(fd, DRM_IOCTL_GEM_CLOSE, &gc);
        }
        if (fd >= 0) {
            close(fd);
        }
    }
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
    bool abandoned = false;
};

// Zero a newly allocated host-mapped buffer object, throwing before `std::memset` if the driver
// returned a null mapping.
void zero_mapped_bo(void* map, std::size_t size) {
    if (map == nullptr) {
        throw std::runtime_error("allocated bo has no host mapping");
    }
    std::memset(map, 0, size);
}

// Bounds-check `timeout_us` before converting from unsigned `uint64_t` to signed
// `std::chrono::microseconds::rep` (`int64_t`), preventing overflow to a negative duration.
std::chrono::microseconds checked_timeout_us(std::uint64_t timeout_us) {
    constexpr std::uint64_t max_us =
        static_cast<std::uint64_t>(std::numeric_limits<std::chrono::microseconds::rep>::max());
    if (timeout_us > max_us) {
        throw std::runtime_error("timeout_us " + std::to_string(timeout_us) +
                                 " exceeds INT64_MAX");
    }
    return std::chrono::microseconds(static_cast<std::chrono::microseconds::rep>(timeout_us));
}

// Compute `started + timeout` without overflowing `steady_clock::time_point`.
std::chrono::steady_clock::time_point checked_deadline(
    std::chrono::steady_clock::time_point started,
    std::chrono::microseconds timeout) {
    const auto remaining = std::chrono::steady_clock::time_point::max() - started;
    const auto remaining_us = std::chrono::duration_cast<std::chrono::microseconds>(remaining);
    if (timeout >= remaining_us) {
        return std::chrono::steady_clock::time_point::max();
    }
    return started + timeout;
}

// Bounds-check a vector length before narrowing `std::size_t` to `std::uint32_t`.
std::uint32_t checked_u32_len(std::size_t len, const char* what) {
    if (len > static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max())) {
        throw std::runtime_error(std::string(what) + " " + std::to_string(len) +
                                 " exceeds UINT32_MAX");
    }
    return static_cast<std::uint32_t>(len);
}

// Bounds-check the buffer count `n` for `poot_xrt_run_new` so every argument index `3 + i`
// (`0 <= i < n`) fits in a non-negative `int` without overflow or narrowing.
void checked_run_arg_count(std::size_t n) {
    constexpr std::size_t leading_args = 3;
    constexpr std::size_t max_int =
        static_cast<std::size_t>(std::numeric_limits<int>::max());
    if (n > max_int - leading_args) {
        throw std::runtime_error("run buffer count " + std::to_string(n) +
                                 " overflows int argument index");
    }
}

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
        zero_mapped_bo(map, size);
        bo.sync(XCL_BO_SYNC_BO_TO_DEVICE);
        return new Bo{std::move(bo), map, size, 0};
    } catch (const std::exception& e) {
        set_err(err, err_len, std::string("bo alloc: ") + e.what());
    } catch (...) {
        set_err(err, err_len, "bo alloc: unknown C++ exception");
    }
    return nullptr;
}

// Import a foreign dma-buf descriptor at `[offset, offset + bytes)` with no copy. Does not take ownership of
// `fd` (the caller closes it after this call returns).
void* poot_xrt_bo_import_dmabuf(void* device, int fd, std::size_t offset, std::size_t bytes, char* err,
                                std::size_t err_len) {
    if (err && err_len > 0) err[0] = '\0';
    try {
        auto* dev = static_cast<Device*>(device);
        xrt::bo bo(dev->device, fd);
        const std::size_t bo_size = bo.size();
        if (offset > bo_size || bytes > bo_size - offset) {
            throw std::runtime_error("dmabuf size " + std::to_string(bo_size) +
                                     " does not cover offset " + std::to_string(offset) + " + " +
                                     std::to_string(bytes));
        }
        void* base = bo.map();
        if (base == nullptr) {
            throw std::runtime_error("imported dmabuf has no host mapping");
        }
        void* slice_map = static_cast<std::uint8_t*>(base) + offset;
        return new Bo{std::move(bo), slice_map, bytes, offset};
    } catch (const std::exception& e) {
        set_err(err, err_len, std::string("dmabuf import: ") + e.what());
    } catch (...) {
        set_err(err, err_len, "dmabuf import: unknown C++ exception");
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
    if (size == 0) return 0;
    try {
        auto* bo = static_cast<Bo*>(handle);
        if (offset > bo->size || size > bo->size - offset) {
            throw std::runtime_error("bo sync range [" + std::to_string(offset) + ", +" +
                                     std::to_string(size) + ") exceeds buffer size " +
                                     std::to_string(bo->size));
        }
        bo->bo.sync(to_device ? XCL_BO_SYNC_BO_TO_DEVICE : XCL_BO_SYNC_BO_FROM_DEVICE, size,
                    bo->offset + offset);
        return 0;
    } catch (const std::exception& e) {
        set_err(err, err_len, std::string("bo sync: ") + e.what());
    } catch (...) {
        set_err(err, err_len, "bo sync: unknown C++ exception");
    }
    return -1;
}

// Open a minimal `amdxdna` hardware context and command buffer on `/dev/accel/accel{index}` for open-time
// completion-wait calibration.
void* poot_xrt_wait_probe_open(unsigned index, char* err, std::size_t err_len) {
    if (err && err_len > 0) err[0] = '\0';
    try {
        auto probe = std::make_unique<WaitProbe>();
        const std::string path = "/dev/accel/accel" + std::to_string(index);
        probe->fd = open(path.c_str(), O_RDWR | O_CLOEXEC);
        if (probe->fd < 0) {
            throw std::runtime_error("open " + path + ": " + std::strerror(errno));
        }

        // `amdxdna` requires a 64 MiB `DEV_HEAP` BO mapped at a 64 MiB-aligned virtual address for the
        // hardware context's UMQ/heap.
        const std::size_t heap_size = 64ULL << 20;
        struct amdxdna_drm_create_bo umq {};
        umq.size = heap_size;
        umq.type = AMDXDNA_BO_DEV_HEAP;
        if (ioctl(probe->fd, DRM_IOWR(DRM_COMMAND_BASE + DRM_AMDXDNA_CREATE_BO, struct amdxdna_drm_create_bo),
                  &umq) < 0) {
            throw std::runtime_error(std::string("CREATE_BO(DEV_HEAP): ") + std::strerror(errno));
        }
        probe->umq_handle = umq.handle;

        struct amdxdna_drm_get_bo_info info {};
        info.handle = umq.handle;
        if (ioctl(probe->fd, DRM_IOWR(DRM_COMMAND_BASE + DRM_AMDXDNA_GET_BO_INFO, struct amdxdna_drm_get_bo_info),
                  &info) < 0) {
            throw std::runtime_error(std::string("GET_BO_INFO(DEV_HEAP): ") + std::strerror(errno));
        }

        probe->heap_raw = mmap(nullptr, heap_size * 2, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (probe->heap_raw == MAP_FAILED) {
            throw std::runtime_error(std::string("mmap(DEV_HEAP reserve): ") + std::strerror(errno));
        }
        probe->heap_size = heap_size;
        const std::uintptr_t aligned =
            (reinterpret_cast<std::uintptr_t>(probe->heap_raw) + heap_size - 1) & ~(heap_size - 1);
        if (mmap(reinterpret_cast<void*>(aligned), heap_size, PROT_READ | PROT_WRITE,
                 MAP_SHARED | MAP_FIXED | MAP_LOCKED, probe->fd,
                 static_cast<off_t>(info.map_offset)) == MAP_FAILED) {
            throw std::runtime_error(std::string("mmap(DEV_HEAP): ") + std::strerror(errno));
        }

        struct amdxdna_qos_info qos {};
        // Normal priority (`AMDXDNA_QOS_NORMAL_PRIORITY = 0x200`; XRT's bundled header omits the macro).
        qos.priority = 0x200;
        struct amdxdna_drm_create_hwctx ctx {};
        ctx.qos_p = reinterpret_cast<__u64>(&qos);
        ctx.umq_bo = umq.handle;
        ctx.max_opc = 1;
        ctx.num_tiles = 4;
        ctx.mem_size = 65536;
        if (ioctl(probe->fd, DRM_IOWR(DRM_COMMAND_BASE + DRM_AMDXDNA_CREATE_HWCTX, struct amdxdna_drm_create_hwctx),
                  &ctx) < 0) {
            throw std::runtime_error(std::string("CREATE_HWCTX: ") + std::strerror(errno));
        }
        probe->hwctx_handle = ctx.handle;
        probe->syncobj_handle = ctx.syncobj_handle;

        struct amdxdna_drm_create_bo cmd {};
        cmd.size = 4096;
        cmd.type = AMDXDNA_BO_CMD;
        if (ioctl(probe->fd, DRM_IOWR(DRM_COMMAND_BASE + DRM_AMDXDNA_CREATE_BO, struct amdxdna_drm_create_bo),
                  &cmd) < 0) {
            throw std::runtime_error(std::string("CREATE_BO(CMD): ") + std::strerror(errno));
        }
        probe->cmd_handle = cmd.handle;

        struct amdxdna_drm_get_bo_info cinfo {};
        cinfo.handle = cmd.handle;
        if (ioctl(probe->fd, DRM_IOWR(DRM_COMMAND_BASE + DRM_AMDXDNA_GET_BO_INFO, struct amdxdna_drm_get_bo_info),
                  &cinfo) < 0) {
            throw std::runtime_error(std::string("GET_BO_INFO(CMD): ") + std::strerror(errno));
        }
        void* mapped = mmap(nullptr, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, probe->fd,
                            static_cast<off_t>(cinfo.map_offset));
        if (mapped == MAP_FAILED) {
            throw std::runtime_error(std::string("mmap(CMD): ") + std::strerror(errno));
        }
        probe->cmd_ptr = static_cast<std::uint32_t*>(mapped);
        return probe.release();
    } catch (const std::exception& e) {
        set_err(err, err_len, std::string("wait probe open: ") + e.what());
    } catch (...) {
        set_err(err, err_len, "wait probe open: unknown C++ exception");
    }
    return nullptr;
}

// Submit one empty `ERT_CMD_CHAIN` (0 chained commands) and wait on the context's timeline syncobj up to
// `timeout_ns` nanoseconds.
int poot_xrt_wait_probe_step(void* handle, std::uint64_t timeout_ns, char* err, std::size_t err_len) {
    if (err && err_len > 0) err[0] = '\0';
    try {
        auto* probe = static_cast<WaitProbe*>(handle);
        if (probe->wedged) {
            throw std::runtime_error("wait probe is wedged after an earlier failure");
        }
        // `ERT_CMD_CHAIN` (opcode 19), count = 6 words (header + 0 commands), state = `ERT_CMD_STATE_NEW` (1).
        std::memset(probe->cmd_ptr, 0, 32);
        probe->cmd_ptr[0] = (19u << 23) | (6u << 12) | 1u;

        struct amdxdna_drm_exec_cmd exec {};
        exec.hwctx = probe->hwctx_handle;
        exec.type = AMDXDNA_CMD_SUBMIT_EXEC_BUF;
        exec.cmd_handles = probe->cmd_handle;
        exec.cmd_count = 1;
        if (ioctl(probe->fd, DRM_IOWR(DRM_COMMAND_BASE + DRM_AMDXDNA_EXEC_CMD, struct amdxdna_drm_exec_cmd),
                  &exec) < 0) {
            throw std::runtime_error(std::string("EXEC_CMD: ") + std::strerror(errno));
        }

        struct timespec ts {};
        clock_gettime(CLOCK_MONOTONIC, &ts);
        const std::uint64_t now_ns =
            static_cast<std::uint64_t>(ts.tv_sec) * 1000000000ULL + static_cast<std::uint64_t>(ts.tv_nsec);
        constexpr std::uint64_t max_signed = static_cast<std::uint64_t>(INT64_MAX);
        const std::uint64_t abs_timeout =
            (now_ns >= max_signed || timeout_ns > max_signed - now_ns) ? max_signed : (now_ns + timeout_ns);
        std::uint32_t syncobj = probe->syncobj_handle;
        std::uint64_t point = exec.seq;
        for (;;) {
            struct drm_syncobj_timeline_wait tw {};
            tw.handles = reinterpret_cast<__u64>(&syncobj);
            tw.points = reinterpret_cast<__u64>(&point);
            tw.timeout_nsec = static_cast<__s64>(abs_timeout);
            tw.count_handles = 1;
            tw.flags = DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL | DRM_SYNCOBJ_WAIT_FLAGS_WAIT_FOR_SUBMIT;
            if (ioctl(probe->fd, DRM_IOCTL_SYNCOBJ_TIMELINE_WAIT, &tw) == 0) {
                return 0;
            }
            if (errno == EINTR) {
                continue;
            }
            probe->wedged = true;
            throw std::runtime_error(std::string("SYNCOBJ_TIMELINE_WAIT: ") + std::strerror(errno));
        }
    } catch (const std::exception& e) {
        set_err(err, err_len, std::string("wait probe step: ") + e.what());
    } catch (...) {
        set_err(err, err_len, "wait probe step: unknown C++ exception");
    }
    return -1;
}

void poot_xrt_wait_probe_free(void* handle) { delete static_cast<WaitProbe*>(handle); }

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
        *arg_count = checked_u32_len(k.get_args().size(), "kernel argument count");
        checked_u32_len(instruction_bytes, "instruction byte length");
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
        const std::uint32_t inst_bytes =
            checked_u32_len(reg->instructions.size(), "instruction byte length");
        // Argument 1 is the instruction buffer's bank (mlir-aie hostruntime: `kernel.group_id(1)`).
        xrt::bo insts(dev->device, reg->instructions.size(), XRT_BO_FLAGS_CACHEABLE,
                      static_cast<xrt::memory_group>(kernel.group_id(1)));
        insts.write(reg->instructions.data(), reg->instructions.size(), 0);
        insts.sync(XCL_BO_SYNC_BO_TO_DEVICE);
        return new ActiveContext{std::move(context), std::move(kernel), std::move(insts),
                                 inst_bytes, false};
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
        checked_run_arg_count(n);
        auto* a = static_cast<ActiveContext*>(active);
        auto built = std::make_unique<Run>(Run{xrt::run(a->kernel), {}, false});
        built->run.set_arg(0, static_cast<std::uint64_t>(3));
        built->run.set_arg(1, a->instructions);
        built->run.set_arg(2, a->instruction_bytes);
        built->buffers.reserve(n);
        for (std::size_t i = 0; i < n; ++i) {
            auto* b = static_cast<Bo*>(bos[i]);
            if (b->offset != 0) {
                throw std::runtime_error("run object cannot bind a non-zero dmabuf offset directly");
            }
            built->buffers.push_back(b->bo);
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
// any other terminal state is a failure (-1) that marks the run object abandoned, after which any start of it
// is refused before touching XRT. The wait polls the run's state: XRT's own wait has millisecond resolution,
// and a finite AIE stream finishes in well under one. `*waited_ns` receives the time from the command's start
// until the wait ended, on success and on failure alike (0 when the command was never started): the time the
// host spent blocked on the run.
int poot_xrt_run_start_and_wait(void* active, void* run_handle, std::uint64_t timeout_us,
                                std::uint64_t* waited_ns, char* err, std::size_t err_len) {
    if (err && err_len > 0) err[0] = '\0';
    *waited_ns = 0;
    try {
        const auto timeout = checked_timeout_us(timeout_us);
        auto* a = static_cast<ActiveContext*>(active);
        auto* r = static_cast<Run*>(run_handle);
        if (r->abandoned) {
            set_err(err, err_len, "kernel run: cannot restart an abandoned XRT run");
            return -1;
        }
        xrt::run& run = r->run;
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
        // leaked, the active context marked wedged, and the run marked abandoned.
        auto abandon = [&](const std::string& why) {
            r->abandoned = true;
            new xrt::run(run);
            a->wedged = true;
            set_err(err, err_len, why);
            return -1;
        };
        auto timed_out_message = [&]() {
            return "kernel run: timed out after " + std::to_string(timeout_us) + " us";
        };
        try {
            const auto deadline = checked_deadline(started, timeout);
            for (;;) {
                const ert_cmd_state state = run.state();
                // Read after the state: a state accepted as in time was reached in time.
                const bool late = std::chrono::steady_clock::now() >= deadline;
                if (state == ERT_CMD_STATE_NEW || state == ERT_CMD_STATE_QUEUED ||
                    state == ERT_CMD_STATE_RUNNING || state == ERT_CMD_STATE_SUBMITTED) {
                    if (late) return abandon(timed_out_message());
                    std::this_thread::sleep_for(std::chrono::microseconds(20));
                    continue;
                }
                if (state != ERT_CMD_STATE_COMPLETED) {
                    r->abandoned = true;
                    set_err(err, err_len, "kernel run: the command ended in state " + std::to_string(state));
                    return -1;
                }
                if (late) {
                    // The run has ended, so it is destroyed as usual; the run is retired and the device
                    // poisoned all the same.
                    r->abandoned = true;
                    set_err(err, err_len, timed_out_message());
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

// Test-only entry points invoking the exact production null/bounds helpers above without needing
// an open XRT device.
int poot_xrt_test_zero_mapped_bo(void* map, std::size_t size, char* err, std::size_t err_len) {
    if (err && err_len > 0) err[0] = '\0';
    try {
        zero_mapped_bo(map, size);
        return 0;
    } catch (const std::exception& e) {
        set_err(err, err_len, std::string("bo alloc: ") + e.what());
    } catch (...) {
        set_err(err, err_len, "bo alloc: unknown C++ exception");
    }
    return -1;
}

int poot_xrt_test_check_timeout_us(std::uint64_t timeout_us, char* err, std::size_t err_len) {
    if (err && err_len > 0) err[0] = '\0';
    try {
        const auto timeout = checked_timeout_us(timeout_us);
        const auto started = std::chrono::steady_clock::now();
        const auto deadline = checked_deadline(started, timeout);
        if (deadline < started) {
            throw std::runtime_error("deadline wrapped before start");
        }
        return 0;
    } catch (const std::exception& e) {
        set_err(err, err_len, std::string("kernel run: ") + e.what());
    } catch (...) {
        set_err(err, err_len, "kernel run: unknown C++ exception");
    }
    return -1;
}

int poot_xrt_test_check_u32_len(std::size_t len, std::uint32_t* out, char* err, std::size_t err_len) {
    if (err && err_len > 0) err[0] = '\0';
    try {
        *out = checked_u32_len(len, "length");
        return 0;
    } catch (const std::exception& e) {
        set_err(err, err_len, std::string("length check: ") + e.what());
    } catch (...) {
        set_err(err, err_len, "length check: unknown C++ exception");
    }
    return -1;
}

}  // extern "C"
