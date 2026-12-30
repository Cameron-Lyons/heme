// OpenCL 1.2+ ABI v4.1 backend for Heme (`HE_KIND_OPENCL`).
// Dynamically loads the system OpenCL ICD (`libOpenCL.so.1` / `libOpenCL.so` /
// `OpenCL.framework/OpenCL` / `OpenCL.dll`) so this backend compiles cleanly on any
// host without requiring OpenCL development headers, while supporting `-DHEME_OPENCL_STATIC_LINK`
// if static/direct linking is preferred.
//
// Implements all 18 ABI v4.1 dtypes, all compute operators (including tiled GEMM,
// QMatmul 5 modes, Conv3d, GroupedGemm, PagedAttention, FlashAttnVarlen), and all
// 27 optional trailing ABI v4.1 entrypoints (streams, events, async execution,
// persistent cl_mem buffers, eager op dispatch, D2D slot copy/aliasing, pinned host
// memory, DLPack v1.0 kDLOpenCL interop, and IPC memory handles).

#include "../../cuda/api.h"
#include "../common/host_comm.hpp"
#include "../common/dlpack_util.hpp"
#include "../common/engine.hpp"
#include "kernels_embed.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(_WIN32)
#define NOMINMAX
#include <windows.h>
#include <malloc.h>
#else
#include <dlfcn.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace heme {
namespace {

// --- Minimal self-contained OpenCL 1.2 C ABI definitions ---
typedef int32_t cl_int;
typedef uint32_t cl_uint;
typedef uint64_t cl_ulong;
typedef uint32_t cl_bool;
typedef uint64_t cl_bitfield;
typedef cl_bitfield cl_device_type;
typedef cl_bitfield cl_mem_flags;
typedef cl_bitfield cl_command_queue_properties;
typedef uint32_t cl_device_info;
typedef uint32_t cl_program_build_info;
typedef uint32_t cl_event_info;
typedef uint32_t cl_profiling_info;
typedef intptr_t cl_context_properties;

typedef struct _cl_platform_id *cl_platform_id;
typedef struct _cl_device_id *cl_device_id;
typedef struct _cl_context *cl_context;
typedef struct _cl_command_queue *cl_command_queue;
typedef struct _cl_mem *cl_mem;
typedef struct _cl_program *cl_program;
typedef struct _cl_kernel *cl_kernel;
typedef struct _cl_event *cl_event;

constexpr cl_int CL_SUCCESS = 0;
constexpr cl_bool CL_FALSE = 0;
constexpr cl_bool CL_TRUE = 1;
constexpr cl_device_type CL_DEVICE_TYPE_CPU = (1ULL << 1);
constexpr cl_device_type CL_DEVICE_TYPE_GPU = (1ULL << 2);
constexpr cl_device_type CL_DEVICE_TYPE_ACCELERATOR = (1ULL << 3);
constexpr cl_device_type CL_DEVICE_TYPE_ALL = 0xFFFFFFFFULL;

constexpr cl_device_info CL_DEVICE_TYPE = 0x1000u;
constexpr cl_device_info CL_DEVICE_GLOBAL_MEM_SIZE = 0x101Fu;
constexpr cl_device_info CL_DEVICE_NAME = 0x102Bu;
constexpr cl_device_info CL_DEVICE_VERSION = 0x102Fu;
constexpr cl_device_info CL_DEVICE_EXTENSIONS = 0x1030u;

constexpr cl_mem_flags CL_MEM_READ_WRITE = (1ULL << 0);
constexpr cl_command_queue_properties CL_QUEUE_PROFILING_ENABLE = (1ULL << 1);
constexpr cl_profiling_info CL_PROFILING_COMMAND_START = 0x1282u;
constexpr cl_profiling_info CL_PROFILING_COMMAND_END = 0x1283u;

#if defined(_WIN32)
#define HEME_CL_CALL __stdcall
#else
#define HEME_CL_CALL
#endif

struct ClApi {
    void *lib = nullptr;
    bool loaded = false;

    cl_int (HEME_CL_CALL *clGetPlatformIDs)(cl_uint, cl_platform_id *, cl_uint *) = nullptr;
    cl_int (HEME_CL_CALL *clGetDeviceIDs)(cl_platform_id, cl_device_type, cl_uint, cl_device_id *, cl_uint *) = nullptr;
    cl_int (HEME_CL_CALL *clGetDeviceInfo)(cl_device_id, cl_device_info, size_t, void *, size_t *) = nullptr;
    cl_context (HEME_CL_CALL *clCreateContext)(const cl_context_properties *, cl_uint, const cl_device_id *,
                                               void (*)(const char *, const void *, size_t, void *),
                                               void *, cl_int *) = nullptr;
    cl_int (HEME_CL_CALL *clReleaseContext)(cl_context) = nullptr;
    cl_command_queue (HEME_CL_CALL *clCreateCommandQueue)(cl_context, cl_device_id,
                                                          cl_command_queue_properties, cl_int *) = nullptr;
    cl_int (HEME_CL_CALL *clReleaseCommandQueue)(cl_command_queue) = nullptr;
    cl_mem (HEME_CL_CALL *clCreateBuffer)(cl_context, cl_mem_flags, size_t, void *, cl_int *) = nullptr;
    cl_int (HEME_CL_CALL *clReleaseMemObject)(cl_mem) = nullptr;
    cl_int (HEME_CL_CALL *clRetainMemObject)(cl_mem) = nullptr;
    cl_int (HEME_CL_CALL *clEnqueueReadBuffer)(cl_command_queue, cl_mem, cl_bool, size_t, size_t,
                                               void *, cl_uint, const cl_event *, cl_event *) = nullptr;
    cl_int (HEME_CL_CALL *clEnqueueWriteBuffer)(cl_command_queue, cl_mem, cl_bool, size_t, size_t,
                                                const void *, cl_uint, const cl_event *, cl_event *) = nullptr;
    cl_int (HEME_CL_CALL *clEnqueueCopyBuffer)(cl_command_queue, cl_mem, cl_mem, size_t, size_t, size_t,
                                               cl_uint, const cl_event *, cl_event *) = nullptr;
    cl_int (HEME_CL_CALL *clEnqueueFillBuffer)(cl_command_queue, cl_mem, const void *, size_t,
                                               size_t, size_t, cl_uint, const cl_event *, cl_event *) = nullptr;
    cl_program (HEME_CL_CALL *clCreateProgramWithSource)(cl_context, cl_uint, const char **,
                                                         const size_t *, cl_int *) = nullptr;
    cl_int (HEME_CL_CALL *clBuildProgram)(cl_program, cl_uint, const cl_device_id *, const char *,
                                          void (*)(cl_program, void *), void *) = nullptr;
    cl_int (HEME_CL_CALL *clGetProgramBuildInfo)(cl_program, cl_device_id, cl_program_build_info,
                                                 size_t, void *, size_t *) = nullptr;
    cl_int (HEME_CL_CALL *clReleaseProgram)(cl_program) = nullptr;
    cl_kernel (HEME_CL_CALL *clCreateKernel)(cl_program, const char *, cl_int *) = nullptr;
    cl_int (HEME_CL_CALL *clReleaseKernel)(cl_kernel) = nullptr;
    cl_int (HEME_CL_CALL *clSetKernelArg)(cl_kernel, cl_uint, size_t, const void *) = nullptr;
    cl_int (HEME_CL_CALL *clEnqueueNDRangeKernel)(cl_command_queue, cl_kernel, cl_uint, const size_t *,
                                                  const size_t *, const size_t *, cl_uint,
                                                  const cl_event *, cl_event *) = nullptr;
    cl_int (HEME_CL_CALL *clFlush)(cl_command_queue) = nullptr;
    cl_int (HEME_CL_CALL *clFinish)(cl_command_queue) = nullptr;
    cl_int (HEME_CL_CALL *clEnqueueMarkerWithWaitList)(cl_command_queue, cl_uint, const cl_event *, cl_event *) = nullptr;
    cl_int (HEME_CL_CALL *clEnqueueBarrierWithWaitList)(cl_command_queue, cl_uint, const cl_event *, cl_event *) = nullptr;
    cl_int (HEME_CL_CALL *clWaitForEvents)(cl_uint, const cl_event *) = nullptr;
    cl_int (HEME_CL_CALL *clReleaseEvent)(cl_event) = nullptr;
    cl_int (HEME_CL_CALL *clRetainEvent)(cl_event) = nullptr;
    cl_int (HEME_CL_CALL *clGetEventInfo)(cl_event, cl_event_info, size_t, void *, size_t *) = nullptr;
    cl_int (HEME_CL_CALL *clGetEventProfilingInfo)(cl_event, cl_profiling_info, size_t, void *, size_t *) = nullptr;

    static void *sym(void *h, const char *name) {
#if defined(_WIN32)
        return reinterpret_cast<void *>(GetProcAddress(static_cast<HMODULE>(h), name));
#else
        return dlsym(h, name);
#endif
    }

    bool init() {
        if (loaded) return lib != nullptr;
        loaded = true;
#if defined(_WIN32)
        lib = static_cast<void *>(LoadLibraryA("OpenCL.dll"));
#elif defined(__APPLE__)
        lib = dlopen("/System/Library/Frameworks/OpenCL.framework/OpenCL", RTLD_LAZY | RTLD_LOCAL);
#else
        lib = dlopen("libOpenCL.so.1", RTLD_LAZY | RTLD_LOCAL);
        if (!lib) lib = dlopen("libOpenCL.so", RTLD_LAZY | RTLD_LOCAL);
#endif
        if (!lib) return false;
#define HEME_LOAD_CL(fn) \
    fn = reinterpret_cast<decltype(fn)>(sym(lib, #fn)); \
    if (!fn) { lib = nullptr; return false; }
        HEME_LOAD_CL(clGetPlatformIDs)
        HEME_LOAD_CL(clGetDeviceIDs)
        HEME_LOAD_CL(clGetDeviceInfo)
        HEME_LOAD_CL(clCreateContext)
        HEME_LOAD_CL(clReleaseContext)
        HEME_LOAD_CL(clCreateCommandQueue)
        HEME_LOAD_CL(clReleaseCommandQueue)
        HEME_LOAD_CL(clCreateBuffer)
        HEME_LOAD_CL(clReleaseMemObject)
        HEME_LOAD_CL(clRetainMemObject)
        HEME_LOAD_CL(clEnqueueReadBuffer)
        HEME_LOAD_CL(clEnqueueWriteBuffer)
        HEME_LOAD_CL(clEnqueueCopyBuffer)
        HEME_LOAD_CL(clCreateProgramWithSource)
        HEME_LOAD_CL(clBuildProgram)
        HEME_LOAD_CL(clGetProgramBuildInfo)
        HEME_LOAD_CL(clReleaseProgram)
        HEME_LOAD_CL(clCreateKernel)
        HEME_LOAD_CL(clReleaseKernel)
        HEME_LOAD_CL(clSetKernelArg)
        HEME_LOAD_CL(clEnqueueNDRangeKernel)
        HEME_LOAD_CL(clFlush)
        HEME_LOAD_CL(clFinish)
        HEME_LOAD_CL(clWaitForEvents)
        HEME_LOAD_CL(clReleaseEvent)
        HEME_LOAD_CL(clRetainEvent)
        HEME_LOAD_CL(clGetEventInfo)
        HEME_LOAD_CL(clGetEventProfilingInfo)
#undef HEME_LOAD_CL
        // Optional OpenCL 1.2 functions (graceful fallback if ICD is OpenCL 1.1)
        clEnqueueFillBuffer = reinterpret_cast<decltype(clEnqueueFillBuffer)>(sym(lib, "clEnqueueFillBuffer"));
        clEnqueueMarkerWithWaitList = reinterpret_cast<decltype(clEnqueueMarkerWithWaitList)>(sym(lib, "clEnqueueMarkerWithWaitList"));
        clEnqueueBarrierWithWaitList = reinterpret_cast<decltype(clEnqueueBarrierWithWaitList)>(sym(lib, "clEnqueueBarrierWithWaitList"));
        return true;
    }

    static ClApi &get() {
        static ClApi api;
        static std::once_flag once;
        std::call_once(once, [&]() { api.init(); });
        return api;
    }
};

// Matches `ClOpSpec` layout in `kernels.cl` exactly.
struct ClOpSpec {
    uint32_t op = 0;
    uint32_t rank = 0;
    uint32_t math_mode = 0;
    uint32_t aux = 0;
    uint32_t a_dt = 0;
    uint32_t b_dt = 0;
    uint32_t c_dt = 0;
    uint32_t out_dt = 0;
    uint64_t count = 0;
    uint64_t rows = 0;
    uint64_t cols = 0;
    uint64_t inner = 0;
    uint64_t flags = 0;
    uint64_t a_off = 0;
    uint64_t b_off = 0;
    uint64_t c_off = 0;
    uint64_t out_off = 0;
    uint64_t dims[16]{};
    uint64_t left[16]{};
    uint64_t right[16]{};
};

struct ClEnumeratedDevice {
    cl_platform_id platform = nullptr;
    cl_device_id device = nullptr;
    cl_device_type type = 0;
    uint64_t mem_bytes = 0;
    uint32_t ver_major = 1;
    uint32_t ver_minor = 2;
    bool has_fp64 = false;
    std::string name;
};

struct ClSharedDevice {
    int32_t ordinal = 0;
    ClEnumeratedDevice info{};
    cl_context ctx = nullptr;
    cl_command_queue queue = nullptr;
    cl_program prog = nullptr;
    cl_mem dummy_buf = nullptr;
    cl_mem invalid_buf = nullptr;
    cl_mem loss_buf = nullptr;
    std::mutex exec_mu;

    cl_kernel k_elem = nullptr;
    cl_kernel k_gemm = nullptr;
    cl_kernel k_reduce = nullptr;
    cl_kernel k_log_softmax = nullptr;
    cl_kernel k_structural = nullptr;
    cl_kernel k_indexing = nullptr;
    cl_kernel k_cast = nullptr;
    cl_kernel k_qmatmul = nullptr;
    cl_kernel k_conv3d = nullptr;
    cl_kernel k_grouped_gemm = nullptr;
    cl_kernel k_paged_attn = nullptr;
    cl_kernel k_flash_varlen = nullptr;
    cl_kernel k_validate = nullptr;

    ~ClSharedDevice() {
        auto &cl = ClApi::get();
        if (!cl.lib) return;
        if (queue) cl.clFinish(queue);
        auto rel_k = [&](cl_kernel &k) { if (k) { cl.clReleaseKernel(k); k = nullptr; } };
        rel_k(k_elem); rel_k(k_gemm); rel_k(k_reduce); rel_k(k_log_softmax);
        rel_k(k_structural); rel_k(k_indexing); rel_k(k_cast); rel_k(k_qmatmul);
        rel_k(k_conv3d); rel_k(k_grouped_gemm); rel_k(k_paged_attn);
        rel_k(k_flash_varlen); rel_k(k_validate);
        if (loss_buf) cl.clReleaseMemObject(loss_buf);
        if (invalid_buf) cl.clReleaseMemObject(invalid_buf);
        if (dummy_buf) cl.clReleaseMemObject(dummy_buf);
        if (prog) cl.clReleaseProgram(prog);
        if (queue) cl.clReleaseCommandQueue(queue);
        if (ctx) cl.clReleaseContext(ctx);
    }

    int init(int32_t ord, const ClEnumeratedDevice &dev_info) {
        auto &cl = ClApi::get();
        if (!cl.lib) return HE_DEVICE;
        ordinal = ord;
        info = dev_info;
        cl_int err = CL_SUCCESS;
        ctx = cl.clCreateContext(nullptr, 1, &info.device, nullptr, nullptr, &err);
        if (err != CL_SUCCESS || !ctx) return HE_DEVICE;
        queue = cl.clCreateCommandQueue(ctx, info.device, CL_QUEUE_PROFILING_ENABLE, &err);
        if (err != CL_SUCCESS || !queue) {
            queue = cl.clCreateCommandQueue(ctx, info.device, 0, &err);
            if (err != CL_SUCCESS || !queue) return HE_DEVICE;
        }
        const char *src = kHemeOpenClKernelSrc;
        const size_t len = std::strlen(src);
        prog = cl.clCreateProgramWithSource(ctx, 1, &src, &len, &err);
        if (err != CL_SUCCESS || !prog) return HE_DEVICE;
        err = cl.clBuildProgram(prog, 1, &info.device, "-cl-std=CL1.2", nullptr, nullptr);
        if (err != CL_SUCCESS) {
            err = cl.clBuildProgram(prog, 1, &info.device, "", nullptr, nullptr);
            if (err != CL_SUCCESS) return HE_DEVICE;
        }
        auto mk = [&](const char *name, cl_kernel &out) -> bool {
            cl_int ke = CL_SUCCESS;
            out = cl.clCreateKernel(prog, name, &ke);
            return ke == CL_SUCCESS && out != nullptr;
        };
        if (!mk("heme_elementwise", k_elem) ||
            !mk("heme_gemm", k_gemm) ||
            !mk("heme_reduce", k_reduce) ||
            !mk("heme_log_softmax", k_log_softmax) ||
            !mk("heme_structural", k_structural) ||
            !mk("heme_indexing", k_indexing) ||
            !mk("heme_cast", k_cast) ||
            !mk("heme_qmatmul", k_qmatmul) ||
            !mk("heme_conv3d", k_conv3d) ||
            !mk("heme_grouped_gemm", k_grouped_gemm) ||
            !mk("heme_paged_attn", k_paged_attn) ||
            !mk("heme_flash_attn_varlen", k_flash_varlen) ||
            !mk("heme_validate", k_validate)) {
            return HE_DEVICE;
        }
        dummy_buf = cl.clCreateBuffer(ctx, CL_MEM_READ_WRITE, 64, nullptr, &err);
        invalid_buf = cl.clCreateBuffer(ctx, CL_MEM_READ_WRITE, sizeof(uint32_t), nullptr, &err);
        loss_buf = cl.clCreateBuffer(ctx, CL_MEM_READ_WRITE, sizeof(float), nullptr, &err);
        if (!dummy_buf || !invalid_buf || !loss_buf) return HE_ALLOC;
        return HE_OK;
    }
};

struct ClAllocEntry {
    std::shared_ptr<ClSharedDevice> dev;
    cl_mem mem = nullptr;
    uint8_t *va_base = nullptr; // Unique host VA range (never dereferenced; used as opaque slot pointer)
    size_t bytes = 0;
    bool owns_mem = true;
};

struct ClDeviceRegistry {
    std::mutex mu;
    bool enumerated = false;
    std::vector<ClEnumeratedDevice> devs;
    std::unordered_map<int32_t, std::shared_ptr<ClSharedDevice>> open_devs;

    // Global VA -> ClAllocEntry registry so slot_alias_buf, pooled arenas, and cross-context D2D
    // all resolve opaque Slot::raw() pointers cleanly in O(log N) / O(1).
    std::mutex alloc_mu;
    std::vector<ClAllocEntry> allocs;
    std::atomic<uint64_t> next_va{0x400000000000ULL};

    static ClDeviceRegistry &get() {
        static ClDeviceRegistry reg;
        return reg;
    }

    void ensure_enumerated() {
        if (enumerated) return;
        enumerated = true;
        auto &cl = ClApi::get();
        if (!cl.lib) return;
        cl_uint nplat = 0;
        if (cl.clGetPlatformIDs(0, nullptr, &nplat) != CL_SUCCESS || nplat == 0) return;
        std::vector<cl_platform_id> plats(nplat);
        if (cl.clGetPlatformIDs(nplat, plats.data(), nullptr) != CL_SUCCESS) return;

        std::vector<ClEnumeratedDevice> gpus, others;
        for (cl_platform_id p : plats) {
            cl_uint nd = 0;
            if (cl.clGetDeviceIDs(p, CL_DEVICE_TYPE_ALL, 0, nullptr, &nd) != CL_SUCCESS || nd == 0) continue;
            std::vector<cl_device_id> dlist(nd);
            if (cl.clGetDeviceIDs(p, CL_DEVICE_TYPE_ALL, nd, dlist.data(), nullptr) != CL_SUCCESS) continue;
            for (cl_device_id d : dlist) {
                ClEnumeratedDevice ed{};
                ed.platform = p;
                ed.device = d;
                cl.clGetDeviceInfo(d, CL_DEVICE_TYPE, sizeof(ed.type), &ed.type, nullptr);
                cl_ulong mem = 0;
                cl.clGetDeviceInfo(d, CL_DEVICE_GLOBAL_MEM_SIZE, sizeof(mem), &mem, nullptr);
                ed.mem_bytes = static_cast<uint64_t>(mem);
                char name_buf[256]{};
                cl.clGetDeviceInfo(d, CL_DEVICE_NAME, sizeof(name_buf) - 1, name_buf, nullptr);
                ed.name = name_buf[0] ? name_buf : "OpenCL Device";
                char ver_buf[128]{};
                if (cl.clGetDeviceInfo(d, CL_DEVICE_VERSION, sizeof(ver_buf) - 1, ver_buf, nullptr) == CL_SUCCESS) {
                    const char *sp = std::strchr(ver_buf, ' ');
                    if (sp) {
                        unsigned maj = 1, min = 2;
                        if (std::sscanf(sp + 1, "%u.%u", &maj, &min) == 2) {
                            ed.ver_major = maj;
                            ed.ver_minor = min;
                        }
                    }
                }
                size_t ext_len = 0;
                if (cl.clGetDeviceInfo(d, CL_DEVICE_EXTENSIONS, 0, nullptr, &ext_len) == CL_SUCCESS && ext_len > 0) {
                    std::string exts(ext_len, '\0');
                    if (cl.clGetDeviceInfo(d, CL_DEVICE_EXTENSIONS, ext_len, exts.data(), nullptr) == CL_SUCCESS) {
                        ed.has_fp64 = (exts.find("cl_khr_fp64") != std::string::npos);
                    }
                }
                if ((ed.type & CL_DEVICE_TYPE_GPU) != 0) gpus.push_back(std::move(ed));
                else if ((ed.type & (CL_DEVICE_TYPE_ACCELERATOR | CL_DEVICE_TYPE_CPU)) != 0) others.push_back(std::move(ed));
            }
        }
        for (auto &g : gpus) devs.push_back(std::move(g));
        for (auto &o : others) devs.push_back(std::move(o));
    }

    int get_device(int32_t ordinal, std::shared_ptr<ClSharedDevice> &out) {
        std::lock_guard<std::mutex> lock(mu);
        ensure_enumerated();
        if (ordinal < 0 || static_cast<size_t>(ordinal) >= devs.size()) return HE_DEVICE;
        auto it = open_devs.find(ordinal);
        if (it != open_devs.end()) {
            out = it->second;
            return HE_OK;
        }
        auto sd = std::make_shared<ClSharedDevice>();
        const int rc = sd->init(ordinal, devs[static_cast<size_t>(ordinal)]);
        if (rc != HE_OK) return rc;
        open_devs[ordinal] = sd;
        out = sd;
        return HE_OK;
    }

    uint8_t *register_mem(const std::shared_ptr<ClSharedDevice> &dev, cl_mem mem,
                          size_t bytes, bool owns_mem) {
        const size_t stride = std::max<size_t>((bytes + 4095u) & ~size_t(4095u), 4096u);
        const uint64_t addr = next_va.fetch_add(stride, std::memory_order_relaxed);
        auto *va = reinterpret_cast<uint8_t *>(static_cast<uintptr_t>(addr));
        std::lock_guard<std::mutex> lock(alloc_mu);
        allocs.push_back(ClAllocEntry{dev, mem, va, bytes, owns_mem});
        return va;
    }

    bool resolve(const void *ptr, cl_mem &out_mem, uint64_t &out_off,
                 size_t &out_avail, std::shared_ptr<ClSharedDevice> *out_dev = nullptr) {
        if (!ptr) return false;
        const auto addr = reinterpret_cast<uintptr_t>(ptr);
        std::lock_guard<std::mutex> lock(alloc_mu);
        for (const auto &e : allocs) {
            const auto lo = reinterpret_cast<uintptr_t>(e.va_base);
            if (addr >= lo && addr < lo + std::max<size_t>(e.bytes, 1u)) {
                out_mem = e.mem;
                out_off = static_cast<uint64_t>(addr - lo);
                out_avail = e.bytes - static_cast<size_t>(out_off);
                if (out_dev) *out_dev = e.dev;
                return true;
            }
        }
        return false;
    }

    void unregister_and_release(void *va) {
        if (!va) return;
        ClAllocEntry entry{};
        bool found = false;
        {
            std::lock_guard<std::mutex> lock(alloc_mu);
            for (size_t i = 0; i < allocs.size(); ++i) {
                if (allocs[i].va_base == va) {
                    entry = std::move(allocs[i]);
                    allocs[i] = std::move(allocs.back());
                    allocs.pop_back();
                    found = true;
                    break;
                }
            }
        }
        if (found && entry.owns_mem && entry.mem) {
            auto &cl = ClApi::get();
            if (cl.lib) cl.clReleaseMemObject(entry.mem);
        }
    }
};

struct ClBufStorage {
    std::shared_ptr<ClSharedDevice> dev;
    cl_mem mem = nullptr;
    uint8_t *va = nullptr;
    uint64_t count = 0;
    uint32_t dtype = HE_DTYPE_F32;
    size_t bytes = 0;
    bool owns_va = true;

    ~ClBufStorage() {
        if (owns_va && va) {
            ClDeviceRegistry::get().unregister_and_release(va);
            va = nullptr;
            mem = nullptr;
        }
    }
};

struct ClBufHandle {
    std::shared_ptr<ClBufStorage> storage;
};

struct ClStream {
    std::shared_ptr<ClSharedDevice> dev;
    cl_command_queue q = nullptr;
    ~ClStream() {
        if (q) {
            auto &cl = ClApi::get();
            if (cl.lib) {
                cl.clFinish(q);
                cl.clReleaseCommandQueue(q);
            }
        }
    }
};

struct ClEvent {
    std::mutex mu;
    cl_event ev = nullptr;
    ~ClEvent() {
        if (ev) {
            auto &cl = ClApi::get();
            if (cl.lib) cl.clReleaseEvent(ev);
        }
    }
};

struct ClDlpackMgr {
    std::shared_ptr<ClBufStorage> storage;
    int64_t shape[HEME_RANK]{};
    int64_t strides[HEME_RANK]{};
};

inline void cl_dlpack_deleter(DLManagedTensor *self) {
    if (!self) return;
    delete static_cast<ClDlpackMgr *>(self->manager_ctx);
    delete self;
}

struct ClIpcPayload {
    uint32_t magic;
    uint32_t kind; // 1 = in-process live handle, 2 = POSIX shm snapshot
    int32_t pid;
    int32_t dev;
    uint64_t token;
    uint64_t bytes;
};
constexpr uint32_t kClIpcMagic = 0x48434C49u; // 'HCLI'

struct ClIpcRegistry {
    std::mutex mu;
    uint64_t next_tok = 1;
    std::unordered_map<uint64_t, std::weak_ptr<ClBufStorage>> live;
    static ClIpcRegistry &get() {
        static ClIpcRegistry r;
        return r;
    }
};

inline int enqueue_cl_op(ClSharedDevice &sd, cl_command_queue q, const HemeSpec &s,
                         cl_mem ma, uint64_t oa, uint32_t dta,
                         cl_mem mb, uint64_t ob, uint32_t dtb,
                         cl_mem mc, uint64_t oc, uint32_t dtc,
                         cl_mem mout, uint64_t oout, uint32_t dtout,
                         uint32_t math_mode, cl_event *ev_out = nullptr,
                         uint32_t aux = 0u) {
    auto &cl = ClApi::get();
    ClOpSpec sp{};
    sp.op = static_cast<uint32_t>(s.op);
    sp.rank = static_cast<uint32_t>(s.rank);
    sp.math_mode = math_mode;
    sp.aux = aux;
    sp.a_dt = dta;
    sp.b_dt = dtb;
    sp.c_dt = dtc;
    sp.out_dt = dtout;
    sp.count = s.count;
    sp.rows = s.rows;
    sp.cols = s.cols;
    sp.inner = s.inner;
    sp.flags = s.flags;
    sp.a_off = oa;
    sp.b_off = ob;
    sp.c_off = oc;
    sp.out_off = oout;
    for (int d = 0; d < HEME_RANK; ++d) {
        sp.dims[d] = s.dims[d];
        sp.left[d] = s.left[d];
        sp.right[d] = s.right[d];
    }

    cl_mem a = ma ? ma : sd.dummy_buf;
    cl_mem b = mb ? mb : sd.dummy_buf;
    cl_mem c = mc ? mc : sd.dummy_buf;
    cl_mem o = mout ? mout : sd.dummy_buf;

    auto set_arg = [&](cl_kernel k, cl_uint idx, size_t sz, const void *p) -> bool {
        return cl.clSetKernelArg(k, idx, sz, p) == CL_SUCCESS;
    };

    cl_int err = CL_SUCCESS;
    if (s.op == HE_MATMUL) {
        if (!set_arg(sd.k_gemm, 0, sizeof(cl_mem), &a) ||
            !set_arg(sd.k_gemm, 1, sizeof(cl_mem), &b) ||
            !set_arg(sd.k_gemm, 2, sizeof(cl_mem), &o) ||
            !set_arg(sd.k_gemm, 3, sizeof(ClOpSpec), &sp)) return HE_DEVICE;
        const size_t batches = static_cast<size_t>(s.count / (s.rows * s.cols));
        const size_t gx = static_cast<size_t>(((s.cols + 15ULL) / 16ULL) * 16ULL);
        const size_t gy = static_cast<size_t>(((s.rows + 15ULL) / 16ULL) * 16ULL);
        const size_t gsz[3] = {gx, gy, std::max<size_t>(batches, 1u)};
        const size_t lsz[3] = {16u, 16u, 1u};
        err = cl.clEnqueueNDRangeKernel(q, sd.k_gemm, 3, nullptr, gsz, lsz, 0, nullptr, ev_out);
    } else if (is_reduce_op(s.op)) {
        if (!set_arg(sd.k_reduce, 0, sizeof(cl_mem), &a) ||
            !set_arg(sd.k_reduce, 1, sizeof(cl_mem), &o) ||
            !set_arg(sd.k_reduce, 2, sizeof(ClOpSpec), &sp)) return HE_DEVICE;
        const size_t gsz = static_cast<size_t>(std::max<uint64_t>(s.count, 1ULL));
        err = cl.clEnqueueNDRangeKernel(q, sd.k_reduce, 1, nullptr, &gsz, nullptr, 0, nullptr, ev_out);
    } else if (s.op == HE_LOG_SOFTMAX) {
        if (!set_arg(sd.k_log_softmax, 0, sizeof(cl_mem), &a) ||
            !set_arg(sd.k_log_softmax, 1, sizeof(cl_mem), &o) ||
            !set_arg(sd.k_log_softmax, 2, sizeof(ClOpSpec), &sp)) return HE_DEVICE;
        const size_t gsz = static_cast<size_t>(std::max<uint64_t>(s.count / s.cols, 1ULL));
        err = cl.clEnqueueNDRangeKernel(q, sd.k_log_softmax, 1, nullptr, &gsz, nullptr, 0, nullptr, ev_out);
    } else if (s.op == HE_GATHER || s.op == HE_SLICE || s.op == HE_CONCAT ||
               s.op == HE_PAD || s.op == HE_UNFOLD || s.op == HE_FOLD) {
        if (!set_arg(sd.k_structural, 0, sizeof(cl_mem), &a) ||
            !set_arg(sd.k_structural, 1, sizeof(cl_mem), &b) ||
            !set_arg(sd.k_structural, 2, sizeof(cl_mem), &o) ||
            !set_arg(sd.k_structural, 3, sizeof(ClOpSpec), &sp)) return HE_DEVICE;
        const size_t gsz = static_cast<size_t>(std::max<uint64_t>(s.count, 1ULL));
        err = cl.clEnqueueNDRangeKernel(q, sd.k_structural, 1, nullptr, &gsz, nullptr, 0, nullptr, ev_out);
    } else if (s.op == HE_GATHER_AXIS || s.op == HE_SCATTER_ADD ||
               s.op == HE_INDEX_SELECT || s.op == HE_INDEX_ADD || s.op == HE_TOPK_INDICES) {
        if (!set_arg(sd.k_indexing, 0, sizeof(cl_mem), &a) ||
            !set_arg(sd.k_indexing, 1, sizeof(cl_mem), &b) ||
            !set_arg(sd.k_indexing, 2, sizeof(cl_mem), &c) ||
            !set_arg(sd.k_indexing, 3, sizeof(cl_mem), &o) ||
            !set_arg(sd.k_indexing, 4, sizeof(ClOpSpec), &sp)) return HE_DEVICE;
        const uint64_t work = (s.op == HE_TOPK_INDICES) ? (s.rows * s.inner) : s.count;
        const size_t gsz = static_cast<size_t>(std::max<uint64_t>(work, 1ULL));
        err = cl.clEnqueueNDRangeKernel(q, sd.k_indexing, 1, nullptr, &gsz, nullptr, 0, nullptr, ev_out);
    } else if (s.op == HE_CAST) {
        if (!set_arg(sd.k_cast, 0, sizeof(cl_mem), &a) ||
            !set_arg(sd.k_cast, 1, sizeof(cl_mem), &o) ||
            !set_arg(sd.k_cast, 2, sizeof(ClOpSpec), &sp)) return HE_DEVICE;
        const size_t gsz = static_cast<size_t>(std::max<uint64_t>(s.count, 1ULL));
        err = cl.clEnqueueNDRangeKernel(q, sd.k_cast, 1, nullptr, &gsz, nullptr, 0, nullptr, ev_out);
    } else if (s.op == HE_QMATMUL) {
        if (!set_arg(sd.k_qmatmul, 0, sizeof(cl_mem), &a) ||
            !set_arg(sd.k_qmatmul, 1, sizeof(cl_mem), &b) ||
            !set_arg(sd.k_qmatmul, 2, sizeof(cl_mem), &c) ||
            !set_arg(sd.k_qmatmul, 3, sizeof(cl_mem), &o) ||
            !set_arg(sd.k_qmatmul, 4, sizeof(ClOpSpec), &sp)) return HE_DEVICE;
        const size_t gsz = static_cast<size_t>(std::max<uint64_t>(s.rows * s.cols, 1ULL));
        err = cl.clEnqueueNDRangeKernel(q, sd.k_qmatmul, 1, nullptr, &gsz, nullptr, 0, nullptr, ev_out);
    } else if (s.op == HE_CONV3D) {
        if (!set_arg(sd.k_conv3d, 0, sizeof(cl_mem), &a) ||
            !set_arg(sd.k_conv3d, 1, sizeof(cl_mem), &b) ||
            !set_arg(sd.k_conv3d, 2, sizeof(cl_mem), &c) ||
            !set_arg(sd.k_conv3d, 3, sizeof(cl_mem), &o) ||
            !set_arg(sd.k_conv3d, 4, sizeof(ClOpSpec), &sp)) return HE_DEVICE;
        const size_t gsz = static_cast<size_t>(std::max<uint64_t>(s.count, 1ULL));
        err = cl.clEnqueueNDRangeKernel(q, sd.k_conv3d, 1, nullptr, &gsz, nullptr, 0, nullptr, ev_out);
    } else if (s.op == HE_GROUPED_GEMM) {
        if (!set_arg(sd.k_grouped_gemm, 0, sizeof(cl_mem), &a) ||
            !set_arg(sd.k_grouped_gemm, 1, sizeof(cl_mem), &b) ||
            !set_arg(sd.k_grouped_gemm, 2, sizeof(cl_mem), &c) ||
            !set_arg(sd.k_grouped_gemm, 3, sizeof(cl_mem), &o) ||
            !set_arg(sd.k_grouped_gemm, 4, sizeof(ClOpSpec), &sp)) return HE_DEVICE;
        const size_t gsz = static_cast<size_t>(std::max<uint64_t>(s.rows * s.cols, 1ULL));
        err = cl.clEnqueueNDRangeKernel(q, sd.k_grouped_gemm, 1, nullptr, &gsz, nullptr, 0, nullptr, ev_out);
    } else if (s.op == HE_PAGED_ATTN) {
        if (!set_arg(sd.k_paged_attn, 0, sizeof(cl_mem), &a) ||
            !set_arg(sd.k_paged_attn, 1, sizeof(cl_mem), &b) ||
            !set_arg(sd.k_paged_attn, 2, sizeof(cl_mem), &c) ||
            !set_arg(sd.k_paged_attn, 3, sizeof(cl_mem), &o) ||
            !set_arg(sd.k_paged_attn, 4, sizeof(ClOpSpec), &sp)) return HE_DEVICE;
        const size_t gsz = static_cast<size_t>(std::max<uint64_t>(s.dims[0] * s.dims[1], 1ULL));
        err = cl.clEnqueueNDRangeKernel(q, sd.k_paged_attn, 1, nullptr, &gsz, nullptr, 0, nullptr, ev_out);
    } else if (s.op == HE_OP_FLASH_ATTN_VARLEN) {
        if (!set_arg(sd.k_flash_varlen, 0, sizeof(cl_mem), &a) ||
            !set_arg(sd.k_flash_varlen, 1, sizeof(cl_mem), &b) ||
            !set_arg(sd.k_flash_varlen, 2, sizeof(cl_mem), &c) ||
            !set_arg(sd.k_flash_varlen, 3, sizeof(cl_mem), &o) ||
            !set_arg(sd.k_flash_varlen, 4, sizeof(ClOpSpec), &sp)) return HE_DEVICE;
        const size_t gsz = static_cast<size_t>(std::max<uint64_t>(s.dims[5] * s.dims[2], 1ULL));
        err = cl.clEnqueueNDRangeKernel(q, sd.k_flash_varlen, 1, nullptr, &gsz, nullptr, 0, nullptr, ev_out);
    } else {
        if (!set_arg(sd.k_elem, 0, sizeof(cl_mem), &a) ||
            !set_arg(sd.k_elem, 1, sizeof(cl_mem), &b) ||
            !set_arg(sd.k_elem, 2, sizeof(cl_mem), &c) ||
            !set_arg(sd.k_elem, 3, sizeof(cl_mem), &o) ||
            !set_arg(sd.k_elem, 4, sizeof(ClOpSpec), &sp)) return HE_DEVICE;
        const size_t gsz = static_cast<size_t>(std::max<uint64_t>(s.count, 1ULL));
        err = cl.clEnqueueNDRangeKernel(q, sd.k_elem, 1, nullptr, &gsz, nullptr, 0, nullptr, ev_out);
    }
    return (err == CL_SUCCESS) ? HE_OK : HE_DEVICE;
}

struct ClCustomOpEntry {
    std::string name;
    HemeCustomOpFn fn = nullptr;
    void *user_data = nullptr;
};

using ClCommRegistry = HostCommRegistry<HE_KIND_OPENCL>;

struct OpenCLRuntime {
    static constexpr bool supports_typed_objective = true;

    std::shared_ptr<ClSharedDevice> dev;
    int32_t ordinal = 0;
    uint32_t math_mode = HE_MATH_PEDANTIC_F32;
    uint32_t storage_dtype = HE_DTYPE_F32;
    bool pool_active = false;
    std::vector<ClCustomOpEntry> custom_ops;
    bool train_finite = true;
    float staged_loss = 0.0f;

    static int device_count(int32_t *out) {
        if (!out) return HE_INVALID;
        auto &reg = ClDeviceRegistry::get();
        std::lock_guard<std::mutex> lock(reg.mu);
        reg.ensure_enumerated();
        *out = static_cast<int32_t>(reg.devs.size());
        return HE_OK;
    }

    static int device_info(int32_t device, HemeDeviceInfo *out) {
        if (!out) return HE_INVALID;
        auto &reg = ClDeviceRegistry::get();
        std::lock_guard<std::mutex> lock(reg.mu);
        reg.ensure_enumerated();
        if (device < 0 || static_cast<size_t>(device) >= reg.devs.size()) return HE_DEVICE;
        const auto &d = reg.devs[static_cast<size_t>(device)];
        std::memset(out, 0, sizeof(*out));
        out->ordinal = device;
        out->kind = HE_KIND_OPENCL;
        out->memory_bytes = d.mem_bytes;
        out->compute_major = d.ver_major;
        out->compute_minor = d.ver_minor;
        std::strncpy(out->name, d.name.c_str(), HEME_DEVICE_NAME_LEN - 1);
        out->name[HEME_DEVICE_NAME_LEN - 1] = '\0';
        return HE_OK;
    }

    int init(int32_t device) {
        ordinal = device;
        return ClDeviceRegistry::get().get_device(device, dev);
    }

    int activate() { return dev ? HE_OK : HE_DEVICE; }
    void shutdown() { dev.reset(); }
    void close() { shutdown(); }

    int set_options(const HemeSessionOptions *opt) {
        if (!opt) return HE_INVALID;
        math_mode = opt->math_mode;
        storage_dtype = opt->storage_dtype;
        pool_active = (opt->enable_buffer_pool != 0);
        return HE_OK;
    }
    void set_math_mode(uint32_t mode) { math_mode = mode; }
    void set_storage_dtype(uint32_t dt) { storage_dtype = dt; }
    void set_pool_active(bool active) { pool_active = active; }
    void on_graph_mutated() {}
    void invalidate_caches() {}
    template <class Fn>
    int replay(ReplayKey, Fn &&fn) { return fn(); }
    bool slot_elided(uint64_t, uint8_t, uint64_t) const { return false; }

    int register_custom_op(const char *name, HemeCustomOpFn fn, void *user_data,
                           uint64_t *op_id_out) {
        for (size_t i = 0; i < custom_ops.size(); ++i) {
            if (custom_ops[i].name == name) {
                custom_ops[i].fn = fn;
                custom_ops[i].user_data = user_data;
                *op_id_out = static_cast<uint64_t>(i + 1);
                return HE_OK;
            }
        }
        custom_ops.push_back(ClCustomOpEntry{std::string(name), fn, user_data});
        *op_id_out = static_cast<uint64_t>(custom_ops.size());
        return HE_OK;
    }

    int allocate_bytes(void **out, size_t bytes) {
        if (!dev || !out) return HE_INVALID;
        auto &cl = ClApi::get();
        const size_t sz = std::max<size_t>(bytes, 16u);
        cl_int err = CL_SUCCESS;
        cl_mem mem = cl.clCreateBuffer(dev->ctx, CL_MEM_READ_WRITE, sz, nullptr, &err);
        if (err != CL_SUCCESS || !mem) return HE_ALLOC;
        *out = ClDeviceRegistry::get().register_mem(dev, mem, sz, true);
        return HE_OK;
    }

    void release_bytes(void *ptr) {
        ClDeviceRegistry::get().unregister_and_release(ptr);
    }

    int allocate(float **out, size_t count) {
        void *raw = nullptr;
        HE_TRY(allocate_bytes(&raw, count * sizeof(float)));
        *out = static_cast<float *>(raw);
        return HE_OK;
    }

    void release(float *ptr) { release_bytes(ptr); }

    int write_bytes(void *dst, const uint8_t *src, size_t bytes) {
        if (!bytes) return HE_OK;
        cl_mem mem = nullptr;
        uint64_t off = 0;
        size_t avail = 0;
        if (!ClDeviceRegistry::get().resolve(dst, mem, off, avail) || bytes > avail) return HE_INVALID;
        std::lock_guard<std::mutex> lock(dev->exec_mu);
        return ClApi::get().clEnqueueWriteBuffer(dev->queue, mem, CL_TRUE, static_cast<size_t>(off),
                                                 bytes, src, 0, nullptr, nullptr) == CL_SUCCESS
                   ? HE_OK : HE_DEVICE;
    }

    int read_bytes(const void *src, uint8_t *dst, size_t bytes) {
        if (!bytes) return HE_OK;
        cl_mem mem = nullptr;
        uint64_t off = 0;
        size_t avail = 0;
        if (!ClDeviceRegistry::get().resolve(src, mem, off, avail) || bytes > avail) return HE_INVALID;
        std::lock_guard<std::mutex> lock(dev->exec_mu);
        return ClApi::get().clEnqueueReadBuffer(dev->queue, mem, CL_TRUE, static_cast<size_t>(off),
                                                bytes, dst, 0, nullptr, nullptr) == CL_SUCCESS
                   ? HE_OK : HE_DEVICE;
    }

    int write(float *dst, const float *src, size_t n) {
        return write_bytes(dst, reinterpret_cast<const uint8_t *>(src), n * sizeof(float));
    }

    int read(const float *src, float *dst, size_t n) {
        return read_bytes(src, reinterpret_cast<uint8_t *>(dst), n * sizeof(float));
    }

    int sync() {
        if (!dev) return HE_OK;
        std::lock_guard<std::mutex> lock(dev->exec_mu);
        return ClApi::get().clFinish(dev->queue) == CL_SUCCESS ? HE_OK : HE_DEVICE;
    }

    int run_custom_op(const Slot *slots, uint64_t i, cl_command_queue q) {
        const auto &s = slots[i].spec;
        if (s.flags == 0 || s.flags > custom_ops.size() || !custom_ops[s.flags - 1].fn) {
            return HE_INVALID;
        }
        auto &cl = ClApi::get();
        if (cl.clFinish(q) != CL_SUCCESS) return HE_DEVICE;

        const bool ha = has_a_operand(s);
        const bool hb = has_b_operand(s);
        const bool hc = has_c_operand(s);
        std::vector<uint8_t> ba, bb, bc, bout(slots[i].byte_size, 0);
        auto read_slot = [&](uint64_t idx, std::vector<uint8_t> &buf) -> int {
            buf.resize(slots[idx].byte_size);
            if (buf.empty()) return HE_OK;
            cl_mem m = nullptr; uint64_t off = 0; size_t av = 0;
            if (!ClDeviceRegistry::get().resolve(slots[idx].raw(), m, off, av)) return HE_INVALID;
            return cl.clEnqueueReadBuffer(q, m, CL_TRUE, static_cast<size_t>(off), buf.size(),
                                          buf.data(), 0, nullptr, nullptr) == CL_SUCCESS ? HE_OK : HE_DEVICE;
        };
        if (ha) HE_TRY(read_slot(s.a, ba));
        if (hb) HE_TRY(read_slot(s.b, bb));
        if (hc) HE_TRY(read_slot(s.c, bc));

        HemeCustomOpArgs args{};
        args.spec = &s;
        args.a = ha ? ba.data() : nullptr;
        args.b = hb ? bb.data() : nullptr;
        args.c = hc ? bc.data() : nullptr;
        args.out = bout.data();
        args.a_dtype = ha ? slots[s.a].dtype : static_cast<uint32_t>(HE_DTYPE_F32);
        args.b_dtype = hb ? slots[s.b].dtype : static_cast<uint32_t>(HE_DTYPE_F32);
        args.c_dtype = hc ? slots[s.c].dtype : static_cast<uint32_t>(HE_DTYPE_F32);
        args.out_dtype = slots[i].dtype;
        args.a_count = ha ? slots[s.a].spec.count : 0;
        args.b_count = hb ? slots[s.b].spec.count : 0;
        args.c_count = hc ? slots[s.c].spec.count : 0;
        args.stream = q;
        args.device = ordinal;

        const auto &entry = custom_ops[s.flags - 1];
        const int rc = entry.fn(&args, entry.user_data);
        if (rc != HE_OK) return rc;
        if (!bout.empty()) {
            cl_mem mo = nullptr; uint64_t oo = 0; size_t av = 0;
            if (!ClDeviceRegistry::get().resolve(slots[i].raw(), mo, oo, av)) return HE_INVALID;
            if (cl.clEnqueueWriteBuffer(q, mo, CL_TRUE, static_cast<size_t>(oo), bout.size(),
                                        bout.data(), 0, nullptr, nullptr) != CL_SUCCESS) return HE_DEVICE;
        }
        return HE_OK;
    }

    int execute_ops_on_queue(const Slot *slots, uint64_t count, cl_command_queue q,
                             uint64_t *step_ns = nullptr) {
        auto &cl = ClApi::get();
        auto &reg = ClDeviceRegistry::get();
        for (uint64_t i = 0; i < count; ++i) {
            const auto &s = slots[i].spec;
            if (s.op == HE_LEAF) {
                if (step_ns) step_ns[i] = 0;
                continue;
            }
            if (s.op == HE_CUSTOM) {
                const auto t0 = std::chrono::steady_clock::now();
                HE_TRY(run_custom_op(slots, i, q));
                if (step_ns) {
                    const auto t1 = std::chrono::steady_clock::now();
                    step_ns[i] = static_cast<uint64_t>(
                        std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
                }
                continue;
            }
            cl_mem ma = nullptr, mb = nullptr, mc = nullptr, mo = nullptr;
            uint64_t oa = 0, ob = 0, oc = 0, oo = 0;
            size_t ava = 0, avb = 0, avc = 0, avo = 0;
            uint32_t dta = HE_DTYPE_F32, dtb = HE_DTYPE_F32, dtc = HE_DTYPE_F32;
            if (has_a_operand(s)) {
                if (!reg.resolve(slots[s.a].raw(), ma, oa, ava)) return HE_INVALID;
                dta = slots[s.a].dtype;
            }
            if (has_b_operand(s)) {
                if (!reg.resolve(slots[s.b].raw(), mb, ob, avb)) return HE_INVALID;
                dtb = slots[s.b].dtype;
            }
            if (has_c_operand(s)) {
                if (!reg.resolve(slots[s.c].raw(), mc, oc, avc)) return HE_INVALID;
                dtc = slots[s.c].dtype;
            }
            if (!reg.resolve(slots[i].raw(), mo, oo, avo)) return HE_INVALID;

            const uint32_t aux = (s.op == HE_QMATMUL && s.flags == HE_QUANT_W8A8 &&
                                  has_c_operand(s) && slots[s.c].spec.count == 2) ? 1u : 0u;
            cl_event ev = nullptr;
            HE_TRY(enqueue_cl_op(*dev, q, s, ma, oa, dta, mb, ob, dtb, mc, oc, dtc,
                                 mo, oo, slots[i].dtype, math_mode, step_ns ? &ev : nullptr, aux));
            if (step_ns) {
                uint64_t ns = 0;
                if (ev) {
                    cl.clWaitForEvents(1, &ev);
                    cl_ulong ts = 0, te = 0;
                    if (cl.clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_START, sizeof(ts), &ts, nullptr) == CL_SUCCESS &&
                        cl.clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_END, sizeof(te), &te, nullptr) == CL_SUCCESS &&
                        te >= ts) {
                        ns = static_cast<uint64_t>(te - ts);
                    }
                    cl.clReleaseEvent(ev);
                }
                step_ns[i] = ns;
            }
        }
        return HE_OK;
    }

    int execute_forward(const Slot *slots, uint64_t count, uint8_t) {
        std::lock_guard<std::mutex> lock(dev->exec_mu);
        HE_TRY(execute_ops_on_queue(slots, count, dev->queue));
        return ClApi::get().clFinish(dev->queue) == CL_SUCCESS ? HE_OK : HE_DEVICE;
    }

    int execute_forward_full(const Slot *slots, uint64_t count) {
        return execute_forward(slots, count, 0);
    }

    int begin_profile(const Slot *, uint64_t) { return HE_OK; }

    int profile_step(const Slot *slots, uint64_t idx, const HemeSpec &,
                     const float *, const float *, const float *, float *,
                     uint64_t *elapsed_ns) {
        std::lock_guard<std::mutex> lock(dev->exec_mu);
        auto &cl = ClApi::get();
        auto &reg = ClDeviceRegistry::get();
        const auto &s = slots[idx].spec;
        if (s.op == HE_LEAF) { *elapsed_ns = 0; return HE_OK; }
        const auto t0 = std::chrono::steady_clock::now();
        if (s.op == HE_CUSTOM) {
            HE_TRY(run_custom_op(slots, idx, dev->queue));
        } else {
            cl_mem ma = nullptr, mb = nullptr, mc = nullptr, mo = nullptr;
            uint64_t oa = 0, ob = 0, oc = 0, oo = 0;
            size_t ava = 0, avb = 0, avc = 0, avo = 0;
            uint32_t dta = HE_DTYPE_F32, dtb = HE_DTYPE_F32, dtc = HE_DTYPE_F32;
            if (has_a_operand(s)) { if (!reg.resolve(slots[s.a].raw(), ma, oa, ava)) return HE_INVALID; dta = slots[s.a].dtype; }
            if (has_b_operand(s)) { if (!reg.resolve(slots[s.b].raw(), mb, ob, avb)) return HE_INVALID; dtb = slots[s.b].dtype; }
            if (has_c_operand(s)) { if (!reg.resolve(slots[s.c].raw(), mc, oc, avc)) return HE_INVALID; dtc = slots[s.c].dtype; }
            if (!reg.resolve(slots[idx].raw(), mo, oo, avo)) return HE_INVALID;
            const uint32_t aux = (s.op == HE_QMATMUL && s.flags == HE_QUANT_W8A8 &&
                                  has_c_operand(s) && slots[s.c].spec.count == 2) ? 1u : 0u;
            cl_event ev = nullptr;
            HE_TRY(enqueue_cl_op(*dev, dev->queue, s, ma, oa, dta, mb, ob, dtb, mc, oc, dtc,
                                 mo, oo, slots[idx].dtype, math_mode, &ev, aux));
            if (ev) {
                cl.clWaitForEvents(1, &ev);
                cl_ulong ts = 0, te = 0;
                uint64_t ns = 0;
                if (cl.clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_START, sizeof(ts), &ts, nullptr) == CL_SUCCESS &&
                    cl.clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_END, sizeof(te), &te, nullptr) == CL_SUCCESS &&
                    te >= ts) {
                    ns = static_cast<uint64_t>(te - ts);
                }
                cl.clReleaseEvent(ev);
                if (ns > 0) { *elapsed_ns = ns; return HE_OK; }
            }
            if (cl.clFinish(dev->queue) != CL_SUCCESS) return HE_DEVICE;
        }
        const auto t1 = std::chrono::steady_clock::now();
        const uint64_t wall = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
        *elapsed_ns = wall ? wall : 1ULL;
        return HE_OK;
    }

    int execute_train_on_queue(const Slot *slots, uint64_t size,
                               const Update *updates, size_t changes,
                               uint64_t objective, float *loss, cl_command_queue q) {
        auto &cl = ClApi::get();
        auto &reg = ClDeviceRegistry::get();
        HE_TRY(execute_ops_on_queue(slots, size, q));

        uint32_t zero = 0;
        if (cl.clEnqueueWriteBuffer(q, dev->invalid_buf, CL_FALSE, 0, sizeof(zero), &zero, 0, nullptr, nullptr) != CL_SUCCESS) {
            return HE_DEVICE;
        }
        auto validate_slot = [&](uint64_t idx, uint32_t write_loss) -> int {
            cl_mem m = nullptr; uint64_t off = 0; size_t av = 0;
            if (!reg.resolve(slots[idx].raw(), m, off, av)) return HE_INVALID;
            ClOpSpec sp{};
            sp.a_dt = slots[idx].dtype;
            sp.a_off = off;
            sp.count = slots[idx].spec.count;
            sp.aux = write_loss;
            if (cl.clSetKernelArg(dev->k_validate, 0, sizeof(cl_mem), &m) != CL_SUCCESS ||
                cl.clSetKernelArg(dev->k_validate, 1, sizeof(cl_mem), &dev->invalid_buf) != CL_SUCCESS ||
                cl.clSetKernelArg(dev->k_validate, 2, sizeof(cl_mem), &dev->loss_buf) != CL_SUCCESS ||
                cl.clSetKernelArg(dev->k_validate, 3, sizeof(ClOpSpec), &sp) != CL_SUCCESS) {
                return HE_DEVICE;
            }
            const size_t gsz = static_cast<size_t>(std::max<uint64_t>(sp.count, 1ULL));
            return cl.clEnqueueNDRangeKernel(q, dev->k_validate, 1, nullptr, &gsz, nullptr, 0, nullptr, nullptr) == CL_SUCCESS
                       ? HE_OK : HE_DEVICE;
        };

        HE_TRY(validate_slot(objective, 1u));
        for (size_t u = 0; u < changes; ++u) {
            HE_TRY(validate_slot(updates[u].source, 0u));
        }

        uint32_t invalid = 0;
        float obj_val = 0.0f;
        if (cl.clEnqueueReadBuffer(q, dev->invalid_buf, CL_TRUE, 0, sizeof(invalid), &invalid, 0, nullptr, nullptr) != CL_SUCCESS ||
            cl.clEnqueueReadBuffer(q, dev->loss_buf, CL_TRUE, 0, sizeof(obj_val), &obj_val, 0, nullptr, nullptr) != CL_SUCCESS) {
            return HE_DEVICE;
        }
        if (invalid != 0u) return HE_NONFINITE;
        if (loss) *loss = obj_val;

        for (size_t u = 0; u < changes; ++u) {
            cl_mem md = nullptr, ms = nullptr;
            uint64_t od = 0, os = 0;
            size_t avd = 0, avs = 0;
            if (!reg.resolve(slots[updates[u].target].raw(), md, od, avd) ||
                !reg.resolve(slots[updates[u].source].raw(), ms, os, avs)) return HE_INVALID;
            const size_t bytes = slots[updates[u].target].byte_size;
            if (cl.clEnqueueCopyBuffer(q, ms, md, static_cast<size_t>(os), static_cast<size_t>(od),
                                       bytes, 0, nullptr, nullptr) != CL_SUCCESS) return HE_DEVICE;
        }
        return cl.clFinish(q) == CL_SUCCESS ? HE_OK : HE_DEVICE;
    }

    int execute_train(const Slot *slots, uint64_t size,
                      const Update *updates, size_t changes, uint64_t objective) {
        std::lock_guard<std::mutex> lock(dev->exec_mu);
        const int rc = execute_train_on_queue(slots, size, updates, changes, objective, &staged_loss, dev->queue);
        train_finite = (rc != HE_NONFINITE);
        return (rc == HE_NONFINITE) ? HE_OK : rc;
    }

    int begin_validation() { train_finite = true; return HE_OK; }
    int check_slot(const Slot &) { return HE_OK; }
    int stage_validation_slot(const Slot &) { return HE_OK; }
    int finish_validation(float *loss) {
        if (loss) *loss = staged_loss;
        return train_finite ? HE_OK : HE_NONFINITE;
    }

    // --- Collectives (local + multi-rank via HostCommRegistry with D2H/H2D staging) ---
    static int allreduce_mean(OpenCLRuntime **runtimes, float **buffers,
                              size_t world_size, uint64_t count) {
        std::vector<void *> raw(world_size);
        for (size_t r = 0; r < world_size; ++r) raw[r] = static_cast<void *>(buffers[r]);
        const uint32_t dt = HE_DTYPE_F32;
        return collective_allreduce(nullptr, runtimes, raw.data(), &count, &dt,
                                    world_size, 1, HE_REDUCE_OP_MEAN);
    }

    static int comm_unique_id(uint8_t *id_out, size_t *len_inout) {
        return ClCommRegistry::instance().create_unique_id(id_out, len_inout);
    }

    int comm_init_rank(int32_t world_size, int32_t rank, const uint8_t *unique_id,
                       size_t id_len, void **comm_out) {
        std::shared_ptr<HostCommGroup> grp;
        HE_TRY(ClCommRegistry::instance().join(world_size, rank, unique_id, id_len, grp));
        auto *c = new (std::nothrow) HostComm{std::move(grp), world_size, rank};
        if (!c) return HE_ALLOC;
        *comm_out = c;
        return HE_OK;
    }

    static int comm_destroy(void *comm) {
        auto *c = static_cast<HostComm *>(comm);
        if (c) {
            if (c->group) ClCommRegistry::instance().leave(c->group, c->rank);
            delete c;
        }
        return HE_OK;
    }

    static int read_va_bytes(const void *va, uint8_t *dst, size_t bytes) {
        if (!bytes) return HE_OK;
        cl_mem m = nullptr; uint64_t off = 0; size_t av = 0;
        std::shared_ptr<ClSharedDevice> sd;
        if (!ClDeviceRegistry::get().resolve(va, m, off, av, &sd) || bytes > av) return HE_INVALID;
        std::lock_guard<std::mutex> lock(sd->exec_mu);
        return ClApi::get().clEnqueueReadBuffer(sd->queue, m, CL_TRUE, static_cast<size_t>(off),
                                                bytes, dst, 0, nullptr, nullptr) == CL_SUCCESS ? HE_OK : HE_DEVICE;
    }

    static int write_va_bytes(void *va, const uint8_t *src, size_t bytes) {
        if (!bytes) return HE_OK;
        cl_mem m = nullptr; uint64_t off = 0; size_t av = 0;
        std::shared_ptr<ClSharedDevice> sd;
        if (!ClDeviceRegistry::get().resolve(va, m, off, av, &sd) || bytes > av) return HE_INVALID;
        std::lock_guard<std::mutex> lock(sd->exec_mu);
        return ClApi::get().clEnqueueWriteBuffer(sd->queue, m, CL_TRUE, static_cast<size_t>(off),
                                                 bytes, src, 0, nullptr, nullptr) == CL_SUCCESS ? HE_OK : HE_DEVICE;
    }

    static int collective_allreduce(void *comm, OpenCLRuntime **, void *const *buffers,
                                    const uint64_t *counts, const uint32_t *dtypes,
                                    size_t world_size, size_t slot_count, uint32_t reduce_op) {
        if (comm != nullptr) {
            auto *rc = static_cast<HostComm *>(comm);
            std::vector<std::vector<uint8_t>> host_bufs(slot_count);
            std::vector<void *> my_ptrs(slot_count);
            for (size_t s = 0; s < slot_count; ++s) {
                uint64_t bytes = 0;
                if (!dtype_byte_size(dtypes[s], counts[s], bytes)) return HE_INVALID;
                host_bufs[s].resize(static_cast<size_t>(bytes));
                HE_TRY(read_va_bytes(buffers[s], host_bufs[s].data(), host_bufs[s].size()));
                my_ptrs[s] = host_bufs[s].data();
            }
            HE_TRY(rc->group->rendezvous(
                rc->rank, std::move(my_ptrs), nullptr,
                [&](const std::vector<std::vector<void *>> &all_sends,
                    const std::vector<void *> &) -> int {
                    const size_t ws = static_cast<size_t>(rc->world_size);
                    std::vector<void *> per_rank(ws);
                    for (size_t s = 0; s < slot_count; ++s) {
                        for (size_t r = 0; r < ws; ++r) per_rank[r] = all_sends[r][s];
                        HE_TRY(host_reduce_in_place(per_rank.data(), ws, counts[s], dtypes[s], reduce_op));
                    }
                    return HE_OK;
                }));
            for (size_t s = 0; s < slot_count; ++s) {
                HE_TRY(write_va_bytes(buffers[s], host_bufs[s].data(), host_bufs[s].size()));
            }
            return HE_OK;
        }
        for (size_t s = 0; s < slot_count; ++s) {
            uint64_t bytes = 0;
            if (!dtype_byte_size(dtypes[s], counts[s], bytes)) return HE_INVALID;
            std::vector<std::vector<uint8_t>> staging(world_size, std::vector<uint8_t>(static_cast<size_t>(bytes)));
            std::vector<void *> ptrs(world_size);
            for (size_t r = 0; r < world_size; ++r) {
                HE_TRY(read_va_bytes(buffers[r * slot_count + s], staging[r].data(), staging[r].size()));
                ptrs[r] = staging[r].data();
            }
            HE_TRY(host_reduce_in_place(ptrs.data(), world_size, counts[s], dtypes[s], reduce_op));
            for (size_t r = 0; r < world_size; ++r) {
                HE_TRY(write_va_bytes(buffers[r * slot_count + s], staging[r].data(), staging[r].size()));
            }
        }
        return HE_OK;
    }

    static int collective_broadcast(void *comm, OpenCLRuntime **, void **buffers,
                                    size_t world_size, uint64_t count,
                                    uint32_t dtype, int32_t root) {
        uint64_t bytes = 0;
        if (!dtype_byte_size(dtype, count, bytes)) return HE_INVALID;
        if (comm != nullptr) {
            auto *rc = static_cast<HostComm *>(comm);
            if (root < 0 || root >= rc->world_size) return HE_INVALID;
            std::vector<uint8_t> hb(static_cast<size_t>(bytes));
            HE_TRY(read_va_bytes(buffers[0], hb.data(), hb.size()));
            HE_TRY(rc->group->rendezvous(
                rc->rank, {hb.data()}, nullptr,
                [&](const std::vector<std::vector<void *>> &all_sends,
                    const std::vector<void *> &) -> int {
                    const size_t ws = static_cast<size_t>(rc->world_size);
                    std::vector<void *> per_rank(ws);
                    for (size_t r = 0; r < ws; ++r) per_rank[r] = all_sends[r][0];
                    return host_broadcast_bufs(per_rank.data(), ws, count, dtype, root);
                }));
            return write_va_bytes(buffers[0], hb.data(), hb.size());
        }
        std::vector<uint8_t> hb(static_cast<size_t>(bytes));
        HE_TRY(read_va_bytes(buffers[root], hb.data(), hb.size()));
        for (size_t r = 0; r < world_size; ++r) {
            if (static_cast<int32_t>(r) != root) HE_TRY(write_va_bytes(buffers[r], hb.data(), hb.size()));
        }
        return HE_OK;
    }

    static int collective_allgather(void *comm, OpenCLRuntime **, void *const *send_bufs,
                                    void **recv_bufs, size_t world_size,
                                    uint64_t send_count, uint64_t recv_count, uint32_t dtype) {
        uint64_t sbytes = 0, rbytes = 0;
        if (!dtype_byte_size(dtype, send_count, sbytes) || !dtype_byte_size(dtype, recv_count, rbytes)) return HE_INVALID;
        if (comm != nullptr) {
            auto *rc = static_cast<HostComm *>(comm);
            if (recv_count != send_count * static_cast<uint64_t>(rc->world_size)) return HE_INVALID;
            std::vector<uint8_t> sb(static_cast<size_t>(sbytes)), rb(static_cast<size_t>(rbytes));
            HE_TRY(read_va_bytes(send_bufs[0], sb.data(), sb.size()));
            HE_TRY(rc->group->rendezvous(
                rc->rank, {sb.data()}, rb.data(),
                [&](const std::vector<std::vector<void *>> &as, const std::vector<void *> &ar) -> int {
                    const size_t ws = static_cast<size_t>(rc->world_size);
                    std::vector<void *> sptrs(ws);
                    for (size_t r = 0; r < ws; ++r) sptrs[r] = as[r][0];
                    return host_allgather_bufs(sptrs.data(), ar.data(), ws, send_count, dtype);
                }));
            return write_va_bytes(recv_bufs[0], rb.data(), rb.size());
        }
        std::vector<std::vector<uint8_t>> sb(world_size, std::vector<uint8_t>(static_cast<size_t>(sbytes)));
        std::vector<std::vector<uint8_t>> rb(world_size, std::vector<uint8_t>(static_cast<size_t>(rbytes)));
        std::vector<void *> sptrs(world_size), rptrs(world_size);
        for (size_t r = 0; r < world_size; ++r) {
            HE_TRY(read_va_bytes(send_bufs[r], sb[r].data(), sb[r].size()));
            sptrs[r] = sb[r].data(); rptrs[r] = rb[r].data();
        }
        HE_TRY(host_allgather_bufs(sptrs.data(), rptrs.data(), world_size, send_count, dtype));
        for (size_t r = 0; r < world_size; ++r) HE_TRY(write_va_bytes(recv_bufs[r], rb[r].data(), rb[r].size()));
        return HE_OK;
    }

    static int collective_reduce_scatter(void *comm, OpenCLRuntime **, void *const *send_bufs,
                                         void **recv_bufs, size_t world_size,
                                         uint64_t send_count, uint64_t recv_count,
                                         uint32_t dtype, uint32_t reduce_op) {
        uint64_t sbytes = 0, rbytes = 0;
        if (!dtype_byte_size(dtype, send_count, sbytes) || !dtype_byte_size(dtype, recv_count, rbytes)) return HE_INVALID;
        if (comm != nullptr) {
            auto *rc = static_cast<HostComm *>(comm);
            if (send_count != recv_count * static_cast<uint64_t>(rc->world_size)) return HE_INVALID;
            std::vector<uint8_t> sb(static_cast<size_t>(sbytes)), rb(static_cast<size_t>(rbytes));
            HE_TRY(read_va_bytes(send_bufs[0], sb.data(), sb.size()));
            HE_TRY(rc->group->rendezvous(
                rc->rank, {sb.data()}, rb.data(),
                [&](const std::vector<std::vector<void *>> &as, const std::vector<void *> &ar) -> int {
                    const size_t ws = static_cast<size_t>(rc->world_size);
                    std::vector<void *> sptrs(ws);
                    for (size_t r = 0; r < ws; ++r) sptrs[r] = as[r][0];
                    return host_reduce_scatter_bufs(sptrs.data(), ar.data(), ws, recv_count, dtype, reduce_op);
                }));
            return write_va_bytes(recv_bufs[0], rb.data(), rb.size());
        }
        std::vector<std::vector<uint8_t>> sb(world_size, std::vector<uint8_t>(static_cast<size_t>(sbytes)));
        std::vector<std::vector<uint8_t>> rb(world_size, std::vector<uint8_t>(static_cast<size_t>(rbytes)));
        std::vector<void *> sptrs(world_size), rptrs(world_size);
        for (size_t r = 0; r < world_size; ++r) {
            HE_TRY(read_va_bytes(send_bufs[r], sb[r].data(), sb[r].size()));
            sptrs[r] = sb[r].data(); rptrs[r] = rb[r].data();
        }
        HE_TRY(host_reduce_scatter_bufs(sptrs.data(), rptrs.data(), world_size, recv_count, dtype, reduce_op));
        for (size_t r = 0; r < world_size; ++r) HE_TRY(write_va_bytes(recv_bufs[r], rb[r].data(), rb[r].size()));
        return HE_OK;
    }

    static int collective_alltoall(void *comm, OpenCLRuntime **, void *const *send_bufs,
                                   void **recv_bufs, size_t world_size,
                                   uint64_t total_count, uint32_t dtype) {
        uint64_t bytes = 0;
        if (!dtype_byte_size(dtype, total_count, bytes)) return HE_INVALID;
        if (comm != nullptr) {
            auto *rc = static_cast<HostComm *>(comm);
            if ((total_count % static_cast<uint64_t>(rc->world_size)) != 0) return HE_INVALID;
            std::vector<uint8_t> sb(static_cast<size_t>(bytes)), rb(static_cast<size_t>(bytes));
            HE_TRY(read_va_bytes(send_bufs[0], sb.data(), sb.size()));
            HE_TRY(rc->group->rendezvous(
                rc->rank, {sb.data()}, rb.data(),
                [&](const std::vector<std::vector<void *>> &as, const std::vector<void *> &ar) -> int {
                    const size_t ws = static_cast<size_t>(rc->world_size);
                    std::vector<void *> sptrs(ws);
                    for (size_t r = 0; r < ws; ++r) sptrs[r] = as[r][0];
                    return host_alltoall_bufs(sptrs.data(), ar.data(), ws, total_count, dtype);
                }));
            return write_va_bytes(recv_bufs[0], rb.data(), rb.size());
        }
        std::vector<std::vector<uint8_t>> sb(world_size, std::vector<uint8_t>(static_cast<size_t>(bytes)));
        std::vector<std::vector<uint8_t>> rb(world_size, std::vector<uint8_t>(static_cast<size_t>(bytes)));
        std::vector<void *> sptrs(world_size), rptrs(world_size);
        for (size_t r = 0; r < world_size; ++r) {
            HE_TRY(read_va_bytes(send_bufs[r], sb[r].data(), sb[r].size()));
            sptrs[r] = sb[r].data(); rptrs[r] = rb[r].data();
        }
        HE_TRY(host_alltoall_bufs(sptrs.data(), rptrs.data(), world_size, total_count, dtype));
        for (size_t r = 0; r < world_size; ++r) HE_TRY(write_va_bytes(recv_bufs[r], rb[r].data(), rb[r].size()));
        return HE_OK;
    }

    int collective_p2p_send(void *comm, const void *buf, uint64_t count,
                            uint32_t dtype, int32_t peer_rank) {
        auto *rc = static_cast<HostComm *>(comm);
        if (!rc || !rc->group || peer_rank < 0 || peer_rank >= rc->world_size) return HE_INVALID;
        uint64_t bytes = 0;
        if (!dtype_byte_size(dtype, count, bytes)) return HE_INVALID;
        std::vector<uint8_t> payload(static_cast<size_t>(bytes));
        HE_TRY(read_va_bytes(buf, payload.data(), payload.size()));
        rc->group->p2p_push(rc->rank, peer_rank, std::move(payload));
        return HE_OK;
    }

    int collective_p2p_recv(void *comm, void *buf, uint64_t count,
                            uint32_t dtype, int32_t peer_rank) {
        auto *rc = static_cast<HostComm *>(comm);
        if (!rc || !rc->group || peer_rank < 0 || peer_rank >= rc->world_size) return HE_INVALID;
        uint64_t bytes = 0;
        if (!dtype_byte_size(dtype, count, bytes)) return HE_INVALID;
        std::vector<uint8_t> payload;
        HE_TRY(rc->group->p2p_pop(peer_rank, rc->rank, static_cast<size_t>(bytes), payload));
        return write_va_bytes(buf, payload.data(), payload.size());
    }

    // --- ABI v4.1 Streams, Events & Async Execution ---
    int stream_create(void **stream_out) {
        if (!stream_out || !dev) return HE_INVALID;
        cl_int err = CL_SUCCESS;
        cl_command_queue q = ClApi::get().clCreateCommandQueue(dev->ctx, dev->info.device, 0, &err);
        if (err != CL_SUCCESS || !q) return HE_DEVICE;
        auto *st = new (std::nothrow) ClStream{dev, q};
        if (!st) { ClApi::get().clReleaseCommandQueue(q); return HE_ALLOC; }
        *stream_out = st;
        return HE_OK;
    }

    int stream_destroy(void *stream) {
        delete static_cast<ClStream *>(stream);
        return HE_OK;
    }

    int stream_sync(void *stream) {
        auto *st = static_cast<ClStream *>(stream);
        cl_command_queue q = st ? st->q : (dev ? dev->queue : nullptr);
        if (!q) return HE_OK;
        return ClApi::get().clFinish(q) == CL_SUCCESS ? HE_OK : HE_DEVICE;
    }

    int event_create(void **event_out) {
        if (!event_out) return HE_INVALID;
        auto *ev = new (std::nothrow) ClEvent{};
        if (!ev) return HE_ALLOC;
        *event_out = ev;
        return HE_OK;
    }

    int event_destroy(void *event) {
        delete static_cast<ClEvent *>(event);
        return HE_OK;
    }

    int event_record(void *event, void *stream) {
        auto *ev = static_cast<ClEvent *>(event);
        if (!ev || !dev) return HE_INVALID;
        auto *st = static_cast<ClStream *>(stream);
        cl_command_queue q = st ? st->q : dev->queue;
        auto &cl = ClApi::get();
        cl_event new_ev = nullptr;
        if (cl.clEnqueueMarkerWithWaitList) {
            if (cl.clEnqueueMarkerWithWaitList(q, 0, nullptr, &new_ev) != CL_SUCCESS) return HE_DEVICE;
        } else {
            if (cl.clFinish(q) != CL_SUCCESS) return HE_DEVICE;
        }
        std::lock_guard<std::mutex> lock(ev->mu);
        if (ev->ev) cl.clReleaseEvent(ev->ev);
        ev->ev = new_ev;
        return HE_OK;
    }

    int event_wait(void *stream, void *event) {
        auto *ev = static_cast<ClEvent *>(event);
        if (!ev || !dev) return HE_INVALID;
        auto *st = static_cast<ClStream *>(stream);
        cl_command_queue q = st ? st->q : dev->queue;
        auto &cl = ClApi::get();
        cl_event wait_ev = nullptr;
        {
            std::lock_guard<std::mutex> lock(ev->mu);
            if (ev->ev) {
                cl.clRetainEvent(ev->ev);
                wait_ev = ev->ev;
            }
        }
        if (!wait_ev) return HE_OK;
        cl_int rc = CL_SUCCESS;
        if (cl.clEnqueueBarrierWithWaitList) {
            rc = cl.clEnqueueBarrierWithWaitList(q, 1, &wait_ev, nullptr);
        } else {
            rc = cl.clWaitForEvents(1, &wait_ev);
        }
        cl.clReleaseEvent(wait_ev);
        return rc == CL_SUCCESS ? HE_OK : HE_DEVICE;
    }

    int execute_forward_async(const Slot *slots, uint64_t count, uint8_t, void *stream) {
        auto *st = static_cast<ClStream *>(stream);
        cl_command_queue q = st ? st->q : dev->queue;
        std::lock_guard<std::mutex> lock(dev->exec_mu);
        HE_TRY(execute_ops_on_queue(slots, count, q));
        return ClApi::get().clFlush(q) == CL_SUCCESS ? HE_OK : HE_DEVICE;
    }

    int execute_train_async(const Slot *slots, uint64_t size,
                            const Update *updates, size_t changes,
                            uint64_t objective, void *stream, float *loss_out) {
        auto *st = static_cast<ClStream *>(stream);
        cl_command_queue q = st ? st->q : dev->queue;
        std::lock_guard<std::mutex> lock(dev->exec_mu);
        return execute_train_on_queue(slots, size, updates, changes, objective, loss_out, q);
    }

    int write_bytes_async(void *dst, const uint8_t *src, size_t bytes, void *stream) {
        if (!bytes) return HE_OK;
        cl_mem mem = nullptr; uint64_t off = 0; size_t avail = 0;
        if (!ClDeviceRegistry::get().resolve(dst, mem, off, avail) || bytes > avail) return HE_INVALID;
        auto *st = static_cast<ClStream *>(stream);
        cl_command_queue q = st ? st->q : dev->queue;
        return ClApi::get().clEnqueueWriteBuffer(q, mem, CL_TRUE, static_cast<size_t>(off),
                                                 bytes, src, 0, nullptr, nullptr) == CL_SUCCESS
                   ? HE_OK : HE_DEVICE;
    }

    int read_bytes_async(const void *src, uint8_t *dst, size_t bytes, void *stream) {
        if (!bytes) return HE_OK;
        cl_mem mem = nullptr; uint64_t off = 0; size_t avail = 0;
        if (!ClDeviceRegistry::get().resolve(src, mem, off, avail) || bytes > avail) return HE_INVALID;
        auto *st = static_cast<ClStream *>(stream);
        cl_command_queue q = st ? st->q : dev->queue;
        return ClApi::get().clEnqueueReadBuffer(q, mem, CL_TRUE, static_cast<size_t>(off),
                                                bytes, dst, 0, nullptr, nullptr) == CL_SUCCESS
                   ? HE_OK : HE_DEVICE;
    }

    int collective_wait(void *, void *stream) { return stream_sync(stream); }
    int collective_poll(void *, int32_t *done_out) {
        if (!done_out) return HE_INVALID;
        *done_out = 1;
        return HE_OK;
    }

    // --- ABI v4.1 Persistent Device Buffers & Eager Op Dispatch ---
    static int buf_alloc(int32_t dev_ord, uint64_t count, uint32_t dtype, void **buf_out) {
        if (!buf_out || !count || !is_valid_dtype(dtype)) return HE_INVALID;
        uint64_t bytes64 = 0;
        if (!dtype_byte_size(dtype, count, bytes64) || bytes64 > SIZE_MAX) return HE_INVALID;
        std::shared_ptr<ClSharedDevice> sd;
        HE_TRY(ClDeviceRegistry::get().get_device(dev_ord, sd));
        const size_t sz = std::max<size_t>(static_cast<size_t>(bytes64), 16u);
        cl_int err = CL_SUCCESS;
        cl_mem mem = ClApi::get().clCreateBuffer(sd->ctx, CL_MEM_READ_WRITE, sz, nullptr, &err);
        if (err != CL_SUCCESS || !mem) return HE_ALLOC;
        auto st = std::make_shared<ClBufStorage>();
        st->dev = sd;
        st->mem = mem;
        st->va = ClDeviceRegistry::get().register_mem(sd, mem, sz, true);
        st->count = count;
        st->dtype = dtype;
        st->bytes = static_cast<size_t>(bytes64);
        auto *h = new (std::nothrow) ClBufHandle{std::move(st)};
        if (!h) return HE_ALLOC;
        *buf_out = h;
        return HE_OK;
    }

    static void buf_free(void *buf) {
        delete static_cast<ClBufHandle *>(buf);
    }

    static int buf_write(void *buf, const uint8_t *data, size_t byte_len) {
        auto *h = static_cast<ClBufHandle *>(buf);
        if (!h || !h->storage || (!data && byte_len)) return HE_INVALID;
        if (byte_len > h->storage->bytes) return HE_INVALID;
        if (!byte_len) return HE_OK;
        std::lock_guard<std::mutex> lock(h->storage->dev->exec_mu);
        return ClApi::get().clEnqueueWriteBuffer(h->storage->dev->queue, h->storage->mem, CL_TRUE,
                                                 0, byte_len, data, 0, nullptr, nullptr) == CL_SUCCESS
                   ? HE_OK : HE_DEVICE;
    }

    static int buf_read(void *buf, uint8_t *data, size_t byte_len) {
        auto *h = static_cast<ClBufHandle *>(buf);
        if (!h || !h->storage || (!data && byte_len)) return HE_INVALID;
        if (byte_len > h->storage->bytes) return HE_INVALID;
        if (!byte_len) return HE_OK;
        std::lock_guard<std::mutex> lock(h->storage->dev->exec_mu);
        return ClApi::get().clEnqueueReadBuffer(h->storage->dev->queue, h->storage->mem, CL_TRUE,
                                                0, byte_len, data, 0, nullptr, nullptr) == CL_SUCCESS
                   ? HE_OK : HE_DEVICE;
    }

    static int buf_copy_d2d(void *dst_buf, uint64_t dst_off,
                            void *src_buf, uint64_t src_off, size_t byte_len) {
        auto *dh = static_cast<ClBufHandle *>(dst_buf);
        auto *sh = static_cast<ClBufHandle *>(src_buf);
        if (!dh || !dh->storage || !sh || !sh->storage) return HE_INVALID;
        if (dst_off + byte_len > dh->storage->bytes || src_off + byte_len > sh->storage->bytes) return HE_INVALID;
        if (!byte_len) return HE_OK;
        auto &cl = ClApi::get();
        if (dh->storage->dev == sh->storage->dev) {
            std::lock_guard<std::mutex> lock(dh->storage->dev->exec_mu);
            if (cl.clEnqueueCopyBuffer(dh->storage->dev->queue, sh->storage->mem, dh->storage->mem,
                                       static_cast<size_t>(src_off), static_cast<size_t>(dst_off),
                                       byte_len, 0, nullptr, nullptr) != CL_SUCCESS) return HE_DEVICE;
            return cl.clFinish(dh->storage->dev->queue) == CL_SUCCESS ? HE_OK : HE_DEVICE;
        }
        std::vector<uint8_t> tmp(byte_len);
        {
            std::lock_guard<std::mutex> lock(sh->storage->dev->exec_mu);
            if (cl.clEnqueueReadBuffer(sh->storage->dev->queue, sh->storage->mem, CL_TRUE,
                                       static_cast<size_t>(src_off), byte_len, tmp.data(),
                                       0, nullptr, nullptr) != CL_SUCCESS) return HE_DEVICE;
        }
        {
            std::lock_guard<std::mutex> lock(dh->storage->dev->exec_mu);
            if (cl.clEnqueueWriteBuffer(dh->storage->dev->queue, dh->storage->mem, CL_TRUE,
                                        static_cast<size_t>(dst_off), byte_len, tmp.data(),
                                        0, nullptr, nullptr) != CL_SUCCESS) return HE_DEVICE;
        }
        return HE_OK;
    }

    static void *buf_raw_ptr(void *buf) {
        auto *h = static_cast<ClBufHandle *>(buf);
        return (h && h->storage) ? h->storage->va : nullptr;
    }

    static bool buf_meta(void *buf, int32_t &dev_out, uint64_t &count_out,
                         uint32_t &dtype_out, uint64_t &bytes_out) {
        auto *h = static_cast<ClBufHandle *>(buf);
        if (!h || !h->storage || !h->storage->dev) return false;
        dev_out = h->storage->dev->ordinal;
        count_out = h->storage->count;
        dtype_out = h->storage->dtype;
        bytes_out = static_cast<uint64_t>(h->storage->bytes);
        return true;
    }

    static int copy_slot_d2d(OpenCLRuntime *dst_rt, void *dst, OpenCLRuntime *src_rt,
                             const void *src, size_t bytes) {
        if (!bytes) return HE_OK;
        cl_mem md = nullptr, ms = nullptr;
        uint64_t od = 0, os = 0;
        size_t avd = 0, avs = 0;
        std::shared_ptr<ClSharedDevice> dd, sd;
        if (!ClDeviceRegistry::get().resolve(dst, md, od, avd, &dd) ||
            !ClDeviceRegistry::get().resolve(src, ms, os, avs, &sd) ||
            bytes > avd || bytes > avs) return HE_INVALID;
        (void)dst_rt; (void)src_rt;
        auto &cl = ClApi::get();
        if (dd == sd) {
            std::lock_guard<std::mutex> lock(dd->exec_mu);
            if (cl.clEnqueueCopyBuffer(dd->queue, ms, md, static_cast<size_t>(os), static_cast<size_t>(od),
                                       bytes, 0, nullptr, nullptr) != CL_SUCCESS) return HE_DEVICE;
            return cl.clFinish(dd->queue) == CL_SUCCESS ? HE_OK : HE_DEVICE;
        }
        std::vector<uint8_t> tmp(bytes);
        {
            std::lock_guard<std::mutex> lock(sd->exec_mu);
            if (cl.clEnqueueReadBuffer(sd->queue, ms, CL_TRUE, static_cast<size_t>(os), bytes,
                                       tmp.data(), 0, nullptr, nullptr) != CL_SUCCESS) return HE_DEVICE;
        }
        {
            std::lock_guard<std::mutex> lock(dd->exec_mu);
            if (cl.clEnqueueWriteBuffer(dd->queue, md, CL_TRUE, static_cast<size_t>(od), bytes,
                                        tmp.data(), 0, nullptr, nullptr) != CL_SUCCESS) return HE_DEVICE;
        }
        return HE_OK;
    }

    static int exec_eager_op(int32_t dev_ord, const HemeSpec *spec,
                             void *const *in_bufs, size_t in_count,
                             void *out_buf, uint32_t math_mode) {
        if (!spec || !out_buf) return HE_INVALID;
        auto *oh = static_cast<ClBufHandle *>(out_buf);
        if (!oh->storage || !oh->storage->dev) return HE_INVALID;
        std::shared_ptr<ClSharedDevice> sd;
        HE_TRY(ClDeviceRegistry::get().get_device(dev_ord, sd));
        auto get_in = [&](size_t idx, cl_mem &m, uint32_t &dt) -> bool {
            if (idx >= in_count || !in_bufs || !in_bufs[idx]) return false;
            auto *ih = static_cast<ClBufHandle *>(in_bufs[idx]);
            if (!ih->storage) return false;
            m = ih->storage->mem;
            dt = ih->storage->dtype;
            return true;
        };
        cl_mem ma = nullptr, mb = nullptr, mc = nullptr;
        uint32_t dta = HE_DTYPE_F32, dtb = HE_DTYPE_F32, dtc = HE_DTYPE_F32;
        if (has_a_operand(*spec) && !get_in(0, ma, dta)) return HE_INVALID;
        if (has_b_operand(*spec) && !get_in(1, mb, dtb)) return HE_INVALID;
        if (has_c_operand(*spec) && !get_in(2, mc, dtc)) return HE_INVALID;

        const uint32_t aux = (spec->op == HE_QMATMUL && spec->flags == HE_QUANT_W8A8 &&
                              in_count > 2 && in_bufs && in_bufs[2] &&
                              static_cast<ClBufHandle *>(in_bufs[2])->storage &&
                              static_cast<ClBufHandle *>(in_bufs[2])->storage->count == 2) ? 1u : 0u;
        std::lock_guard<std::mutex> lock(sd->exec_mu);
        HE_TRY(enqueue_cl_op(*sd, sd->queue, *spec, ma, 0, dta, mb, 0, dtb, mc, 0, dtc,
                             oh->storage->mem, 0, oh->storage->dtype, math_mode, nullptr, aux));
        return ClApi::get().clFinish(sd->queue) == CL_SUCCESS ? HE_OK : HE_DEVICE;
    }

    // --- ABI v4.1 Pinned Host Alloc, DLPack kDLOpenCL, IPC Handles ---
    static int host_alloc_pinned(int32_t, size_t byte_len, void **ptr_out) {
        if (!ptr_out || !byte_len) return HE_INVALID;
        void *p = nullptr;
#if defined(_WIN32)
        p = _aligned_malloc(byte_len, 64);
#else
        const size_t aligned = (byte_len + 63u) & ~size_t(63u);
        if (posix_memalign(&p, 64, aligned) != 0) p = nullptr;
        if (p) (void)mlock(p, aligned);
#endif
        if (!p) return HE_ALLOC;
        *ptr_out = p;
        return HE_OK;
    }

    static int host_free_pinned(void *ptr) {
        if (!ptr) return HE_OK;
#if defined(_WIN32)
        _aligned_free(ptr);
#else
        std::free(ptr);
#endif
        return HE_OK;
    }

    static int dlpack_export(void *buf, const int64_t *shape, int32_t ndim, void **dl_managed_out) {
        auto *h = static_cast<ClBufHandle *>(buf);
        if (!h || !h->storage || !shape || ndim <= 0 || ndim > HEME_RANK || !dl_managed_out) {
            return HE_INVALID;
        }
        DLDataType dldt{};
        if (!heme_dtype_to_dlpack(h->storage->dtype, dldt)) return HE_UNSUPPORTED;
        uint64_t prod = 1;
        for (int32_t d = 0; d < ndim; ++d) {
            if (shape[d] <= 0 || !mul_checked(prod, static_cast<uint64_t>(shape[d]), prod)) return HE_INVALID;
        }
        if (prod != h->storage->count) return HE_INVALID;

        auto *mgr = new (std::nothrow) ClDlpackMgr{};
        auto *mt = new (std::nothrow) DLManagedTensor{};
        if (!mgr || !mt) { delete mgr; delete mt; return HE_ALLOC; }
        mgr->storage = h->storage;
        int64_t st = 1;
        for (int32_t d = ndim - 1; d >= 0; --d) {
            mgr->shape[d] = shape[d];
            mgr->strides[d] = st;
            st *= shape[d];
        }
        mt->dl_tensor.data = static_cast<void *>(h->storage->mem);
        mt->dl_tensor.device = DLDevice{kDLOpenCL, h->storage->dev->ordinal};
        mt->dl_tensor.ndim = ndim;
        mt->dl_tensor.dtype = dldt;
        mt->dl_tensor.shape = mgr->shape;
        mt->dl_tensor.strides = mgr->strides;
        mt->dl_tensor.byte_offset = 0;
        mt->manager_ctx = mgr;
        mt->deleter = cl_dlpack_deleter;
        *dl_managed_out = mt;
        return HE_OK;
    }

    static int dlpack_import(int32_t dev_ord, void *dl_managed, void **buf_out,
                             uint64_t *count_out, uint32_t *dtype_out) {
        if (!dl_managed || !buf_out || !count_out || !dtype_out) return HE_INVALID;
        auto *mt = static_cast<DLManagedTensor *>(dl_managed);
        const DLTensor &t = mt->dl_tensor;
        if (!t.data || t.ndim <= 0 || t.ndim > HEME_RANK || !t.shape) return HE_INVALID;
        uint32_t dt = HE_DTYPE_F32;
        if (!dlpack_to_heme_dtype(t.dtype, dt)) return HE_UNSUPPORTED;
        uint64_t cnt = 1;
        for (int32_t d = 0; d < t.ndim; ++d) {
            if (t.shape[d] <= 0 || !mul_checked(cnt, static_cast<uint64_t>(t.shape[d]), cnt)) return HE_INVALID;
        }
        uint64_t bytes64 = 0;
        if (!dtype_byte_size(dt, cnt, bytes64) || bytes64 > SIZE_MAX) return HE_INVALID;

        if (t.device.device_type == kDLOpenCL && t.byte_offset == 0) {
            std::shared_ptr<ClSharedDevice> sd;
            HE_TRY(ClDeviceRegistry::get().get_device(dev_ord, sd));
            auto mem = static_cast<cl_mem>(t.data);
            if (ClApi::get().clRetainMemObject(mem) != CL_SUCCESS) return HE_DEVICE;
            auto st = std::make_shared<ClBufStorage>();
            st->dev = sd;
            st->mem = mem;
            st->va = ClDeviceRegistry::get().register_mem(sd, mem, static_cast<size_t>(bytes64), true);
            st->count = cnt;
            st->dtype = dt;
            st->bytes = static_cast<size_t>(bytes64);
            auto *h = new (std::nothrow) ClBufHandle{std::move(st)};
            if (!h) return HE_ALLOC;
            if (mt->deleter) mt->deleter(mt);
            *buf_out = h;
            *count_out = cnt;
            *dtype_out = dt;
            return HE_OK;
        }
        if (t.device.device_type == kDLCPU) {
            void *b = nullptr;
            HE_TRY(buf_alloc(dev_ord, cnt, dt, &b));
            const auto *src = static_cast<const uint8_t *>(t.data) + t.byte_offset;
            const int rc = buf_write(b, src, static_cast<size_t>(bytes64));
            if (mt->deleter) mt->deleter(mt);
            if (rc != HE_OK) { buf_free(b); return rc; }
            *buf_out = b;
            *count_out = cnt;
            *dtype_out = dt;
            return HE_OK;
        }
        return HE_UNSUPPORTED;
    }

    static int ipc_export_handle(void *buf, uint8_t *handle_out, size_t *len_inout) {
        auto *h = static_cast<ClBufHandle *>(buf);
        if (!h || !h->storage || !len_inout) return HE_INVALID;
        if (!handle_out || *len_inout < sizeof(ClIpcPayload)) {
            *len_inout = sizeof(ClIpcPayload);
            return handle_out ? HE_INVALID : HE_OK;
        }
        uint64_t tok = 0;
        {
            auto &ir = ClIpcRegistry::get();
            std::lock_guard<std::mutex> lock(ir.mu);
            tok = ir.next_tok++;
            ir.live[tok] = h->storage;
        }
        ClIpcPayload p{};
        p.magic = kClIpcMagic;
        p.kind = 1u;
#if defined(_WIN32)
        p.pid = static_cast<int32_t>(GetCurrentProcessId());
#else
        p.pid = static_cast<int32_t>(getpid());
#endif
        p.dev = h->storage->dev->ordinal;
        p.token = tok;
        p.bytes = h->storage->bytes;
        std::memcpy(handle_out, &p, sizeof(p));
        *len_inout = sizeof(p);
        return HE_OK;
    }

    static int ipc_import_handle(int32_t dev_ord, const uint8_t *handle, size_t len,
                                 uint64_t count, uint32_t dtype, void **buf_out) {
        if (!handle || len < sizeof(ClIpcPayload) || !buf_out || !count || !is_valid_dtype(dtype)) {
            return HE_INVALID;
        }
        ClIpcPayload p{};
        std::memcpy(&p, handle, sizeof(p));
        if (p.magic != kClIpcMagic) return HE_INVALID;
        std::shared_ptr<ClBufStorage> st;
        {
            auto &ir = ClIpcRegistry::get();
            std::lock_guard<std::mutex> lock(ir.mu);
            auto it = ir.live.find(p.token);
            if (it != ir.live.end()) st = it->second.lock();
        }
        if (!st) return HE_INVALID;
        if (st->dev->ordinal == dev_ord) {
            auto *h = new (std::nothrow) ClBufHandle{std::move(st)};
            if (!h) return HE_ALLOC;
            *buf_out = h;
            return HE_OK;
        }
        void *nb = nullptr;
        HE_TRY(buf_alloc(dev_ord, count, dtype, &nb));
        ClBufHandle src_h{st};
        const int rc = buf_copy_d2d(nb, 0, &src_h, 0, std::min<size_t>(st->bytes, static_cast<ClBufHandle *>(nb)->storage->bytes));
        if (rc != HE_OK) { buf_free(nb); return rc; }
        *buf_out = nb;
        return HE_OK;
    }
};

} // namespace
} // namespace heme

extern "C" HEME_API_EXPORT const HemeApi *heme_backend_v1(void) {
    return heme::Program<heme::OpenCLRuntime>::api();
}
