// WebGPU ABI v4.1 backend for Heme (`HE_KIND_WEBGPU`).
// Targets the standard WebGPU C API (`webgpu.h` / Dawn / wgpu-native / Emscripten WASM).
// Dynamically loads `libwgpu_native.so` / `libwebgpu_dawn.so` (or `.dylib` / `.dll`) by default
// so this backend builds cleanly on any host without WebGPU SDK headers, or links directly
// when compiled with `-DHEME_WEBGPU_STATIC_LINK`.
//
// Implements all 18 ABI v4.1 dtypes, all compute operators (elementwise, tiled GEMM,
// reductions, log_softmax, structural, indexing/topk, cast/dequant, QMatmul 5 modes,
// Conv3d, GroupedGemm, PagedAttention, FlashAttnVarlen, HE_CUSTOM), and all 27 optional
// trailing ABI v4.1 entrypoints (streams, events, async queue execution, persistent
// WGPUBuffer handles, eager op dispatch, D2D slot copy/aliasing, pinned host staging,
// DLPack v1.0 kDLWebGPU interop, and IPC memory handles).

#include "../../cuda/api.h"
#include "../common/dlpack_util.hpp"
#include "../common/engine.hpp"
#include "../common/host_comm.hpp"
#include "shaders_embed.h"
#include "wgpu_abi.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(_WIN32)
#define NOMINMAX
#include <windows.h>
#include <malloc.h>
#else
#include <dlfcn.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace heme {
namespace {

#define HEME_WG_FUNCTIONS(X) \
    X(wgpuCreateInstance) X(wgpuInstanceRelease) X(wgpuInstanceRequestAdapter) \
    X(wgpuInstanceProcessEvents) X(wgpuAdapterRelease) X(wgpuAdapterRequestDevice) \
    X(wgpuAdapterGetLimits) X(wgpuAdapterGetInfo) X(wgpuAdapterInfoFreeMembers) X(wgpuDeviceRelease) \
    X(wgpuDeviceGetQueue) X(wgpuDeviceCreateBuffer) X(wgpuDeviceCreateShaderModule) \
    X(wgpuDeviceCreateBindGroupLayout) X(wgpuDeviceCreatePipelineLayout) \
    X(wgpuDeviceCreateComputePipeline) X(wgpuDeviceCreateBindGroup) X(wgpuDeviceCreateCommandEncoder) \
    X(wgpuQueueRelease) X(wgpuQueueSubmit) X(wgpuQueueWriteBuffer) X(wgpuQueueOnSubmittedWorkDone) \
    X(wgpuBufferDestroy) X(wgpuBufferRelease) X(wgpuBufferAddRef) X(wgpuBufferMapAsync) \
    X(wgpuBufferGetConstMappedRange) X(wgpuBufferUnmap) X(wgpuShaderModuleRelease) \
    X(wgpuBindGroupLayoutRelease) X(wgpuPipelineLayoutRelease) X(wgpuComputePipelineRelease) \
    X(wgpuBindGroupRelease) X(wgpuCommandEncoderBeginComputePass) \
    X(wgpuCommandEncoderCopyBufferToBuffer) X(wgpuCommandEncoderFinish) X(wgpuCommandEncoderRelease) \
    X(wgpuComputePassEncoderSetPipeline) X(wgpuComputePassEncoderSetBindGroup) \
    X(wgpuComputePassEncoderDispatchWorkgroups) X(wgpuComputePassEncoderEnd) \
    X(wgpuComputePassEncoderRelease) X(wgpuCommandBufferRelease)

struct WgpuApi {
    void *lib = nullptr;
#define HEME_WG_DECLARE(fn) decltype(&::fn) fn = nullptr;
    HEME_WG_FUNCTIONS(HEME_WG_DECLARE)
#undef HEME_WG_DECLARE
    WGPUBool (*wgpuDevicePoll)(WGPUDevice, WGPUBool, const void *) = nullptr; // only in wgpu-native

    bool init() {
#if defined(HEME_WEBGPU_STATIC_LINK)
        lib = this;
#define HEME_WG_BIND(fn) fn = &::fn;
        HEME_WG_FUNCTIONS(HEME_WG_BIND)
#undef HEME_WG_BIND
        return true;
#else
#if defined(_WIN32)
        const auto open = [](const char *name) { return LoadLibraryA(name); };
        const auto sym = [&](const char *name) { return reinterpret_cast<void *>(GetProcAddress(static_cast<HMODULE>(lib), name)); };
        const char *cands[] = {"wgpu_native.dll", "webgpu_dawn.dll", "dawn.dll"};
#else
        const auto open = [](const char *name) { return dlopen(name, RTLD_LAZY | RTLD_LOCAL); };
        const auto sym = [&](const char *name) { return dlsym(lib, name); };
#if defined(__APPLE__)
        const char *cands[] = {"libwgpu_native.dylib", "libwebgpu_dawn.dylib"};
#else
        const char *cands[] = {"libwgpu_native.so", "libwebgpu_dawn.so", "libwebgpu.so"};
#endif
#endif
        for (const char *c : cands) {
            lib = static_cast<void *>(open(c));
            // wgpu-native before version 27 has other structs and callbacks, and lacks this function.
            bool ok = lib && sym("wgpuGetInstanceFeatures");
#define HEME_WG_LOAD(fn) ok = ok && (fn = reinterpret_cast<decltype(fn)>(sym(#fn)));
            HEME_WG_FUNCTIONS(HEME_WG_LOAD)
#undef HEME_WG_LOAD
            if (!ok) continue;
            wgpuDevicePoll = reinterpret_cast<decltype(wgpuDevicePoll)>(sym("wgpuDevicePoll"));
            return true;
        }
        lib = nullptr;
        return false;
#endif
    }

    static WgpuApi &get() {
        static WgpuApi api;
        static std::once_flag once;
        std::call_once(once, [&]() { api.init(); });
        return api;
    }
};

// Matches `WgOpSpec` in `shaders_embed.h` exactly (4-byte aligned, 68 * u32 = 272 bytes).
struct WgOpSpec {
    uint32_t op = 0;
    uint32_t rank = 0;
    uint32_t math_mode = 0;
    uint32_t aux = 0;
    uint32_t a_dt = 0;
    uint32_t b_dt = 0;
    uint32_t c_dt = 0;
    uint32_t out_dt = 0;
    uint32_t count = 0;
    uint32_t rows = 0;
    uint32_t cols = 0;
    uint32_t inner = 0;
    uint32_t flags_lo = 0;
    uint32_t flags_hi = 0;
    uint32_t a_off = 0;
    uint32_t b_off = 0;
    uint32_t c_off = 0;
    uint32_t out_off = 0;
    uint32_t pad0 = 0;
    uint32_t pad1 = 0;
    uint32_t dims[16]{};
    uint32_t left[16]{};
    uint32_t right[16]{};
};

inline WGPUStringView wg_str(const char *s) { return {s, WGPU_STRLEN}; }

struct WgSharedDevice {
    int32_t ordinal = 0;
    WGPUInstance instance = nullptr;
    WGPUAdapter adapter = nullptr;
    WGPUDevice device = nullptr;
    WGPUQueue queue = nullptr;
    WGPUShaderModule shader = nullptr;
    WGPUBindGroupLayout bgl = nullptr;
    WGPUPipelineLayout pl = nullptr;
    WGPUBuffer dummy_buf = nullptr;
    WGPUBuffer spec_buf = nullptr;
    WGPUBuffer val_buf = nullptr;
    WGPUBuffer alias_buf = nullptr; // the output of an op that also reads its output buffer
    uint64_t alias_bytes = 0;
    uint64_t mem_bytes = 256ULL * 1024ULL * 1024ULL;
    std::string name = "WebGPU Adapter";
    std::mutex exec_mu;
    std::atomic<bool> failed{false}, lost{false}; // set by the library's error callbacks

    WGPUComputePipeline p_elem = nullptr;
    WGPUComputePipeline p_gemm = nullptr;
    WGPUComputePipeline p_gemm_int = nullptr;
    WGPUComputePipeline p_reduce = nullptr;
    WGPUComputePipeline p_log_softmax = nullptr;
    WGPUComputePipeline p_structural = nullptr;
    WGPUComputePipeline p_indexing = nullptr;
    WGPUComputePipeline p_cast = nullptr;
    WGPUComputePipeline p_qmatmul = nullptr;
    WGPUComputePipeline p_conv3d = nullptr;
    WGPUComputePipeline p_grouped_gemm = nullptr;
    WGPUComputePipeline p_paged_attn = nullptr;
    WGPUComputePipeline p_flash_varlen = nullptr;
    WGPUComputePipeline p_validate = nullptr;

    ~WgSharedDevice() {
        auto &wg = WgpuApi::get();
        if (!wg.lib) return;
        auto rel_p = [&](WGPUComputePipeline &p) { if (p) { wg.wgpuComputePipelineRelease(p); p = nullptr; } };
        rel_p(p_elem); rel_p(p_gemm); rel_p(p_gemm_int); rel_p(p_reduce); rel_p(p_log_softmax);
        rel_p(p_structural); rel_p(p_indexing); rel_p(p_cast); rel_p(p_qmatmul);
        rel_p(p_conv3d); rel_p(p_grouped_gemm); rel_p(p_paged_attn);
        rel_p(p_flash_varlen); rel_p(p_validate);
        auto rel_b = [&](WGPUBuffer &b) {
            if (b) { wg.wgpuBufferDestroy(b); wg.wgpuBufferRelease(b); b = nullptr; }
        };
        rel_b(alias_buf); rel_b(val_buf); rel_b(spec_buf); rel_b(dummy_buf);
        if (pl) wg.wgpuPipelineLayoutRelease(pl);
        if (bgl) wg.wgpuBindGroupLayoutRelease(bgl);
        if (shader) wg.wgpuShaderModuleRelease(shader);
        if (queue) wg.wgpuQueueRelease(queue);
        if (device) wg.wgpuDeviceRelease(device);
        if (adapter) wg.wgpuAdapterRelease(adapter);
        if (instance) wg.wgpuInstanceRelease(instance);
    }

    void poll_once() const {
        auto &wg = WgpuApi::get();
        if (wg.wgpuDevicePoll && device) {
            wg.wgpuDevicePoll(device, 1u, nullptr);
        } else if (instance) {
            wg.wgpuInstanceProcessEvents(instance);
        }
    }

    // The library reports a failed call only through the callbacks, and then carries on.
    int status() { return failed.exchange(false) || lost ? HE_DEVICE : HE_OK; }

    // A failed creation still returns a buffer, which no command can use. Call with exec_mu held.
    int create_buffer(uint64_t size, WGPUFlags usage, WGPUBuffer &out) {
        auto &wg = WgpuApi::get();
        WGPUBufferDescriptor bd{};
        bd.usage = usage;
        bd.size = size;
        WGPUBuffer buf = wg.wgpuDeviceCreateBuffer(device, &bd);
        if (buf && status() == HE_OK) {
            out = buf;
            return HE_OK;
        }
        if (buf) wg.wgpuBufferRelease(buf);
        return lost ? HE_DEVICE : HE_ALLOC;
    }

    // The memory of a tensor.
    int create_storage(uint64_t size, WGPUBuffer &out) {
        if (size > mem_bytes) return HE_ALLOC;
        std::lock_guard<std::mutex> lock(exec_mu);
        return create_buffer(size, WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc | WGPUBufferUsage_CopyDst, out);
    }

    // Ends and submits the commands. wgpu-native aborts the process if they cannot run, so check first.
    int submit(WGPUCommandEncoder enc) {
        auto &wg = WgpuApi::get();
        WGPUCommandBuffer cb = wg.wgpuCommandEncoderFinish(enc, nullptr);
        wg.wgpuCommandEncoderRelease(enc);
        const int rc = status();
        if (rc == HE_OK) wg.wgpuQueueSubmit(queue, 1, &cb);
        wg.wgpuCommandBufferRelease(cb);
        return rc;
    }

    int wait_queue_done() {
        auto &wg = WgpuApi::get();
        if (!queue) return HE_OK;
        struct DoneState {
            std::atomic<bool> done{false};
            std::atomic<int> rc{HE_OK};
        } st;
        auto cb = [](WGPUQueueWorkDoneStatus status, WGPUStringView, void *ud, void *) {
            auto *s = static_cast<DoneState *>(ud);
            s->rc.store(status == WGPUQueueWorkDoneStatus_Success ? HE_OK : HE_DEVICE, std::memory_order_release);
            s->done.store(true, std::memory_order_release);
        };
        wg.wgpuQueueOnSubmittedWorkDone(queue, {nullptr, WGPUCallbackMode_AllowProcessEvents, cb, &st, nullptr});
        while (!st.done.load(std::memory_order_acquire)) {
            poll_once();
            std::this_thread::yield();
        }
        HE_TRY(status());
        return st.rc.load(std::memory_order_acquire);
    }

    int read_buffer_sync(WGPUBuffer src, uint64_t src_off, uint8_t *dst, size_t bytes) {
        if (!bytes) return HE_OK;
        auto &wg = WgpuApi::get();
        const uint64_t aligned_sz = (static_cast<uint64_t>(bytes) + 3ULL) & ~3ULL;
        const uint64_t aligned_off = src_off & ~3ULL;
        const size_t lead = static_cast<size_t>(src_off - aligned_off);
        const uint64_t copy_sz = ((static_cast<uint64_t>(bytes) + lead) + 3ULL) & ~3ULL;

        const uint64_t staging_sz = std::max<uint64_t>(copy_sz, aligned_sz);
        WGPUBuffer staging = nullptr;
        HE_TRY(create_buffer(staging_sz, WGPUBufferUsage_CopyDst | WGPUBufferUsage_MapRead, staging));

        WGPUCommandEncoder enc = wg.wgpuDeviceCreateCommandEncoder(device, nullptr);
        wg.wgpuCommandEncoderCopyBufferToBuffer(enc, src, aligned_off, staging, 0, staging_sz);
        if (const int rc = submit(enc); rc != HE_OK) {
            wg.wgpuBufferRelease(staging);
            return rc;
        }

        struct MapState {
            std::atomic<bool> done{false};
            std::atomic<int> rc{HE_OK};
        } ms;
        auto cb_map = [](WGPUMapAsyncStatus status, WGPUStringView, void *ud, void *) {
            auto *s = static_cast<MapState *>(ud);
            s->rc.store(status == WGPUMapAsyncStatus_Success ? HE_OK : HE_DEVICE, std::memory_order_release);
            s->done.store(true, std::memory_order_release);
        };
        wg.wgpuBufferMapAsync(staging, WGPUMapMode_Read, 0, static_cast<size_t>(staging_sz),
                              {nullptr, WGPUCallbackMode_AllowProcessEvents, cb_map, &ms, nullptr});
        while (!ms.done.load(std::memory_order_acquire)) {
            poll_once();
            std::this_thread::yield();
        }
        int rc = ms.rc.load(std::memory_order_acquire);
        if (rc == HE_OK) {
            const void *mapped = wg.wgpuBufferGetConstMappedRange(staging, 0, static_cast<size_t>(staging_sz));
            if (mapped) {
                std::memcpy(dst, static_cast<const uint8_t *>(mapped) + lead, bytes);
            } else {
                rc = HE_DEVICE;
            }
            wg.wgpuBufferUnmap(staging);
        }
        wg.wgpuBufferDestroy(staging);
        wg.wgpuBufferRelease(staging);
        HE_TRY(status());
        return rc;
    }

    int write_buffer_sync(WGPUBuffer dst, uint64_t dst_off, const uint8_t *src, size_t bytes) {
        if (!bytes) return HE_OK;
        auto &wg = WgpuApi::get();
        // WebGPU queueWriteBuffer requires 4-byte aligned offset & size!
        if ((dst_off & 3ULL) == 0ULL && (bytes & 3u) == 0u) {
            wg.wgpuQueueWriteBuffer(queue, dst, dst_off, src, bytes);
            return status();
        }
        const uint64_t aligned_off = dst_off & ~3ULL;
        const size_t lead = static_cast<size_t>(dst_off - aligned_off);
        const size_t total = ((bytes + lead) + 3u) & ~size_t(3u);
        std::vector<uint8_t> tmp(total, 0u);
        HE_TRY(read_buffer_sync(dst, aligned_off, tmp.data(), total));
        std::memcpy(tmp.data() + lead, src, bytes);
        wg.wgpuQueueWriteBuffer(queue, dst, aligned_off, tmp.data(), total);
        return status();
    }

    int init(int32_t ord, WGPUPowerPreference pref) {
        auto &wg = WgpuApi::get();
        if (!wg.lib) return HE_DEVICE;
        ordinal = ord;

        instance = wg.wgpuCreateInstance(nullptr);
        if (!instance) return HE_DEVICE;

        struct AdapterReq {
            std::atomic<bool> done{false};
            WGPUAdapter adapter = nullptr;
        } areq;
        WGPURequestAdapterOptions aopt{};
        aopt.powerPreference = pref;
        wg.wgpuInstanceRequestAdapter(
            instance, &aopt,
            {nullptr, WGPUCallbackMode_AllowProcessEvents,
             [](WGPURequestAdapterStatus st, WGPUAdapter ad, WGPUStringView, void *ud, void *) {
                 auto *r = static_cast<AdapterReq *>(ud);
                 if (st == WGPURequestAdapterStatus_Success) r->adapter = ad;
                 r->done.store(true, std::memory_order_release);
             },
             &areq, nullptr});
        while (!areq.done.load(std::memory_order_acquire)) {
            wg.wgpuInstanceProcessEvents(instance);
            std::this_thread::yield();
        }
        if (!areq.adapter) return HE_DEVICE;
        adapter = areq.adapter;

        WGPULimits lim{};
        const bool has_limits = wg.wgpuAdapterGetLimits(adapter, &lim) == WGPUStatus_Success && lim.maxBufferSize > 0;
        // The shaders count bytes in 32 bits.
        if (has_limits) mem_bytes = std::min({lim.maxBufferSize, lim.maxStorageBufferBindingSize, uint64_t{0xFFFFFFF0}});
        WGPUAdapterInfo ai{};
        if (wg.wgpuAdapterGetInfo(adapter, &ai) == WGPUStatus_Success) {
            const WGPUStringView found = ai.device.length ? ai.device : ai.description;
            if (found.length) name.assign(found.data, found.length);
            wg.wgpuAdapterInfoFreeMembers(ai);
        }

        struct DeviceReq {
            std::atomic<bool> done{false};
            WGPUDevice dev = nullptr;
        } dreq;
        WGPUDeviceDescriptor ddesc{};
        ddesc.label = wg_str("heme_webgpu_device");
        if (has_limits) ddesc.requiredLimits = &lim; // the default limits are much lower
        ddesc.deviceLostCallbackInfo = {nullptr, WGPUCallbackMode_AllowProcessEvents,
            [](const WGPUDevice *, WGPUDeviceLostReason, WGPUStringView, void *ud, void *) {
                static_cast<WgSharedDevice *>(ud)->lost = true;
            }, this, nullptr};
        ddesc.uncapturedErrorCallbackInfo = {nullptr,
            [](const WGPUDevice *, WGPUErrorType, WGPUStringView, void *ud, void *) {
                static_cast<WgSharedDevice *>(ud)->failed = true;
            }, this, nullptr};
        wg.wgpuAdapterRequestDevice(
            adapter, &ddesc,
            {nullptr, WGPUCallbackMode_AllowProcessEvents,
             [](WGPURequestDeviceStatus st, WGPUDevice dv, WGPUStringView, void *ud, void *) {
                 auto *r = static_cast<DeviceReq *>(ud);
                 if (st == WGPURequestDeviceStatus_Success) r->dev = dv;
                 r->done.store(true, std::memory_order_release);
             },
             &dreq, nullptr});
        while (!dreq.done.load(std::memory_order_acquire)) {
            wg.wgpuInstanceProcessEvents(instance);
            std::this_thread::yield();
        }
        if (!dreq.dev) return HE_DEVICE;
        device = dreq.dev;
        queue = wg.wgpuDeviceGetQueue(device);
        if (!queue) return HE_DEVICE;

        WGPUShaderSourceWGSL wgsl{};
        wgsl.chain.sType = WGPUSType_ShaderSourceWGSL;
        wgsl.code = wg_str(kHemeWebGpuShaderSrc);
        WGPUShaderModuleDescriptor smd{};
        smd.nextInChain = &wgsl.chain;
        smd.label = wg_str("heme_wgsl");
        shader = wg.wgpuDeviceCreateShaderModule(device, &smd);
        if (!shader) return HE_DEVICE;

        WGPUBindGroupLayoutEntry entries[5]{};
        for (uint32_t i = 0; i < 5; ++i) {
            entries[i].binding = i;
            entries[i].visibility = WGPUShaderStage_Compute;
            if (i == 3u) entries[i].buffer.type = WGPUBufferBindingType_Storage;
            else if (i == 4u) entries[i].buffer.type = WGPUBufferBindingType_Uniform;
            else entries[i].buffer.type = WGPUBufferBindingType_ReadOnlyStorage;
        }
        WGPUBindGroupLayoutDescriptor bgld{};
        bgld.entryCount = 5;
        bgld.entries = entries;
        bgl = wg.wgpuDeviceCreateBindGroupLayout(device, &bgld);
        if (!bgl) return HE_DEVICE;

        WGPUPipelineLayoutDescriptor pld{};
        pld.bindGroupLayoutCount = 1;
        pld.bindGroupLayouts = &bgl;
        pl = wg.wgpuDeviceCreatePipelineLayout(device, &pld);
        if (!pl) return HE_DEVICE;

        auto mk_pipe = [&](const char *entry, WGPUComputePipeline &out) -> bool {
            WGPUComputePipelineDescriptor cpd{};
            cpd.label = wg_str(entry);
            cpd.layout = pl;
            cpd.compute.module = shader;
            cpd.compute.entryPoint = wg_str(entry);
            out = wg.wgpuDeviceCreateComputePipeline(device, &cpd);
            return out != nullptr;
        };
        if (!mk_pipe("heme_elementwise", p_elem) ||
            !mk_pipe("heme_gemm", p_gemm) ||
            !mk_pipe("heme_gemm_int", p_gemm_int) ||
            !mk_pipe("heme_reduce", p_reduce) ||
            !mk_pipe("heme_log_softmax", p_log_softmax) ||
            !mk_pipe("heme_structural", p_structural) ||
            !mk_pipe("heme_indexing", p_indexing) ||
            !mk_pipe("heme_cast", p_cast) ||
            !mk_pipe("heme_qmatmul", p_qmatmul) ||
            !mk_pipe("heme_conv3d", p_conv3d) ||
            !mk_pipe("heme_grouped_gemm", p_grouped_gemm) ||
            !mk_pipe("heme_paged_attn", p_paged_attn) ||
            !mk_pipe("heme_flash_attn_varlen", p_flash_varlen) ||
            !mk_pipe("heme_validate", p_validate)) {
            return HE_DEVICE;
        }

        const WGPUFlags st_usage = WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc | WGPUBufferUsage_CopyDst;
        HE_TRY(status());
        HE_TRY(create_buffer(64, st_usage, dummy_buf));
        HE_TRY(create_buffer(sizeof(WgOpSpec), WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst, spec_buf));
        return create_buffer(16, st_usage, val_buf);
    }

    // A dispatch has at most 65535 groups per dimension. Above that, the shaders count rows of 65535 groups.
    static void dispatch_1d(WGPUComputePassEncoder pass, uint32_t groups) {
        const uint32_t rows = (groups + 65534u) / 65535u;
        WgpuApi::get().wgpuComputePassEncoderDispatchWorkgroups(pass, rows > 1u ? 65535u : std::max(groups, 1u), std::max(rows, 1u), 1u);
    }
};

struct WgAllocEntry {
    std::shared_ptr<WgSharedDevice> dev;
    WGPUBuffer buf = nullptr;
    uint8_t *va_base = nullptr;
    size_t bytes = 0;
    size_t alloc_bytes = 0;
    bool owns_buf = true;
};

struct WgDeviceRegistry {
    std::mutex mu;
    bool probed = false;
    bool has_adapter = false;
    uint64_t probed_mem = 256ULL * 1024ULL * 1024ULL;
    std::string probed_name = "WebGPU Adapter";
    std::shared_ptr<WgSharedDevice> dev0;

    std::mutex alloc_mu;
    std::vector<WgAllocEntry> allocs;
    std::atomic<uint64_t> next_va{0x500000000000ULL};

    static WgDeviceRegistry &get() {
        // Never destroyed: buffers may be freed after static destructors run.
        static WgDeviceRegistry &r = *new WgDeviceRegistry;
        return r;
    }

    void ensure_probed() {
        if (probed) return;
        probed = true;
        if (!WgpuApi::get().lib) return;
        auto sd = std::make_shared<WgSharedDevice>();
        if (sd->init(0, WGPUPowerPreference_HighPerformance) == HE_OK) {
            has_adapter = true;
            probed_mem = sd->mem_bytes;
            probed_name = sd->name;
            dev0 = sd;
        }
    }

    int get_device(int32_t ord, std::shared_ptr<WgSharedDevice> &out) {
        std::lock_guard<std::mutex> lock(mu);
        ensure_probed();
        if (ord != 0 || !has_adapter || !dev0) return HE_DEVICE;
        out = dev0;
        return HE_OK;
    }

    uint8_t *register_buf(const std::shared_ptr<WgSharedDevice> &dev, WGPUBuffer buf,
                          size_t bytes, size_t alloc_bytes, bool owns_buf) {
        const size_t stride = std::max<size_t>((alloc_bytes + 4095u) & ~size_t(4095u), 4096u);
        const uint64_t addr = next_va.fetch_add(stride, std::memory_order_relaxed);
        auto *va = reinterpret_cast<uint8_t *>(static_cast<uintptr_t>(addr));
        std::lock_guard<std::mutex> lock(alloc_mu);
        allocs.push_back(WgAllocEntry{dev, buf, va, bytes, alloc_bytes, owns_buf});
        return va;
    }

    bool resolve(const void *ptr, WGPUBuffer &out_buf, uint64_t &out_off,
                 size_t &out_alloc, std::shared_ptr<WgSharedDevice> *out_dev = nullptr) {
        if (!ptr) return false;
        const auto addr = reinterpret_cast<uintptr_t>(ptr);
        std::lock_guard<std::mutex> lock(alloc_mu);
        for (const auto &e : allocs) {
            const auto lo = reinterpret_cast<uintptr_t>(e.va_base);
            if (addr >= lo && addr < lo + std::max<size_t>(e.alloc_bytes, 1u)) {
                out_buf = e.buf;
                out_off = static_cast<uint64_t>(addr - lo);
                out_alloc = e.alloc_bytes;
                if (out_dev) *out_dev = e.dev;
                return true;
            }
        }
        return false;
    }

    void unregister_and_release(void *va) {
        if (!va) return;
        WgAllocEntry entry{};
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
        if (found && entry.owns_buf && entry.buf) {
            auto &wg = WgpuApi::get();
            // Not destroyed: a DLPack import may hold another reference.
            if (wg.lib) wg.wgpuBufferRelease(entry.buf);
        }
    }
};

struct WgBufStorage {
    std::shared_ptr<WgSharedDevice> dev;
    WGPUBuffer buf = nullptr;
    uint8_t *va = nullptr;
    uint64_t count = 0;
    uint32_t dtype = HE_DTYPE_F32;
    size_t bytes = 0;
    size_t alloc_bytes = 0;

    ~WgBufStorage() {
        if (va) {
            WgDeviceRegistry::get().unregister_and_release(va);
            va = nullptr;
            buf = nullptr;
        }
    }
};

struct WgBufHandle {
    std::shared_ptr<WgBufStorage> storage;
};

struct WgStream {
    std::shared_ptr<WgSharedDevice> dev;
};

struct WgEvent {
    std::atomic<bool> signaled{true};
};

struct WgIpcPayload {
    uint32_t magic;
    uint32_t kind;
    int32_t pid;
    int32_t dev;
    uint64_t token;
    uint64_t bytes;
};
constexpr uint32_t kWgIpcMagic = 0x48574750u; // 'HWGP'

struct WgIpcRegistry {
    std::mutex mu;
    uint64_t next_tok = 1;
    std::unordered_map<uint64_t, std::weak_ptr<WgBufStorage>> live;
    static WgIpcRegistry &get() {
        static WgIpcRegistry r;
        return r;
    }
};

struct WgCustomOpEntry {
    std::string name;
    HemeCustomOpFn fn = nullptr;
    void *user_data = nullptr;
};

using WgCommRegistry = HostCommRegistry<HE_KIND_WEBGPU>;

inline int dispatch_wg_op(WgSharedDevice &sd, const HemeSpec &s,
                          WGPUBuffer ba, uint64_t oa, size_t sza, uint32_t dta,
                          WGPUBuffer bb, uint64_t ob, size_t szb, uint32_t dtb,
                          WGPUBuffer bc, uint64_t oc, size_t szc, uint32_t dtc,
                          WGPUBuffer bo, uint64_t oo, size_t szo, uint32_t dto,
                          uint32_t math_mode, uint32_t aux = 0u) {
    auto &wg = WgpuApi::get();
    if (s.op == HE_MATMUL) { // one group per 16x16 block and batch, at most 65535 in each dimension
        constexpr uint64_t kMaxGroups = 65535;
        if (s.rows > kMaxGroups * 16 || s.cols > kMaxGroups * 16 || s.count / (s.rows * s.cols) > kMaxGroups)
            return HE_ALLOC;
    }
    // A dispatch may not read and write one buffer: write to another one and copy the result.
    WGPUBuffer dst = nullptr;
    const uint64_t dst_off = oo;
    uint64_t dst_bytes = 0;
    if (bo && (bo == ba || bo == bb || bo == bc)) {
        if (!dtype_byte_size(dto, s.count, dst_bytes)) return HE_INVALID;
        dst_bytes = (dst_bytes + 3ULL) & ~3ULL;
        if (sd.alias_bytes < dst_bytes) { // the queue runs ops in order, so they can share it
            WGPUBuffer grown = nullptr;
            HE_TRY(sd.create_buffer(dst_bytes, WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc, grown));
            if (sd.alias_buf) wg.wgpuBufferRelease(sd.alias_buf);
            sd.alias_buf = grown;
            sd.alias_bytes = dst_bytes;
        }
        dst = bo;
        bo = sd.alias_buf;
        oo = 0;
        szo = static_cast<size_t>(dst_bytes);
    }
    WgOpSpec sp{};
    sp.op = static_cast<uint32_t>(s.op);
    sp.rank = static_cast<uint32_t>(s.rank);
    sp.math_mode = math_mode;
    sp.aux = aux;
    sp.a_dt = dta; sp.b_dt = dtb; sp.c_dt = dtc; sp.out_dt = dto;
    sp.count = static_cast<uint32_t>(s.count);
    sp.rows = static_cast<uint32_t>(s.rows);
    sp.cols = static_cast<uint32_t>(s.cols);
    sp.inner = static_cast<uint32_t>(s.inner);
    sp.flags_lo = static_cast<uint32_t>(s.flags & 0xffffffffULL);
    sp.flags_hi = static_cast<uint32_t>(s.flags >> 32);
    sp.a_off = static_cast<uint32_t>(oa);
    sp.b_off = static_cast<uint32_t>(ob);
    sp.c_off = static_cast<uint32_t>(oc);
    sp.out_off = static_cast<uint32_t>(oo);
    sp.pad0 = static_cast<uint32_t>(s.left[1] >> 32);
    for (int d = 0; d < HEME_RANK; ++d) {
        sp.dims[d] = static_cast<uint32_t>(s.dims[d]);
        sp.left[d] = static_cast<uint32_t>(s.left[d]);
        sp.right[d] = static_cast<uint32_t>(s.right[d]);
    }
    wg.wgpuQueueWriteBuffer(sd.queue, sd.spec_buf, 0, &sp, sizeof(sp));

    WGPUBindGroupEntry bg_entries[5]{};
    bg_entries[0] = {nullptr, 0, ba ? ba : sd.dummy_buf, 0, ba ? sza : 64u, nullptr, nullptr};
    bg_entries[1] = {nullptr, 1, bb ? bb : sd.dummy_buf, 0, bb ? szb : 64u, nullptr, nullptr};
    bg_entries[2] = {nullptr, 2, bc ? bc : sd.dummy_buf, 0, bc ? szc : 64u, nullptr, nullptr};
    bg_entries[3] = {nullptr, 3, bo ? bo : sd.dummy_buf, 0, bo ? szo : 64u, nullptr, nullptr};
    bg_entries[4] = {nullptr, 4, sd.spec_buf, 0, sizeof(WgOpSpec), nullptr, nullptr};

    WGPUBindGroupDescriptor bgd{};
    bgd.layout = sd.bgl;
    bgd.entryCount = 5;
    bgd.entries = bg_entries;
    WGPUBindGroup bg = wg.wgpuDeviceCreateBindGroup(sd.device, &bgd);
    if (!bg) return HE_DEVICE;

    WGPUComputePipeline pipe = sd.p_elem;
    uint32_t gx = static_cast<uint32_t>((s.count + 255ULL) / 256ULL);
    uint32_t gy = 1u, gz = 1u;
    if (s.op == HE_MATMUL) {
        pipe = (is_int_dtype(dta) && is_int_dtype(dtb) && is_int_dtype(dto)) ? sd.p_gemm_int : sd.p_gemm;
        gx = static_cast<uint32_t>((s.cols + 15ULL) / 16ULL);
        gy = static_cast<uint32_t>((s.rows + 15ULL) / 16ULL);
        gz = static_cast<uint32_t>(std::max<uint64_t>(s.count / (s.rows * s.cols), 1ULL));
    } else if (is_reduce_op(s.op)) {
        pipe = sd.p_reduce;
    } else if (s.op == HE_LOG_SOFTMAX) {
        pipe = sd.p_log_softmax;
        gx = static_cast<uint32_t>(((s.count / s.cols) + 255ULL) / 256ULL);
    } else if (s.op == HE_GATHER || s.op == HE_SLICE || s.op == HE_CONCAT ||
               s.op == HE_PAD || s.op == HE_UNFOLD || s.op == HE_FOLD) {
        pipe = sd.p_structural;
    } else if (s.op == HE_GATHER_AXIS || s.op == HE_SCATTER_ADD ||
               s.op == HE_INDEX_SELECT || s.op == HE_INDEX_ADD || s.op == HE_TOPK_INDICES) {
        pipe = sd.p_indexing;
        const uint64_t work = (s.op == HE_TOPK_INDICES) ? (s.rows * s.inner) : s.count;
        gx = static_cast<uint32_t>((work + 255ULL) / 256ULL);
    } else if (s.op == HE_CAST) {
        pipe = sd.p_cast;
    } else if (s.op == HE_QMATMUL) {
        pipe = sd.p_qmatmul;
        gx = static_cast<uint32_t>((s.rows * s.cols + 255ULL) / 256ULL);
    } else if (s.op == HE_CONV3D) {
        pipe = sd.p_conv3d;
    } else if (s.op == HE_GROUPED_GEMM) {
        pipe = sd.p_grouped_gemm;
        gx = static_cast<uint32_t>((s.rows * s.cols + 255ULL) / 256ULL);
    } else if (s.op == HE_PAGED_ATTN) {
        pipe = sd.p_paged_attn;
        gx = static_cast<uint32_t>((s.dims[0] * s.dims[1] + 63ULL) / 64ULL);
    } else if (s.op == HE_OP_FLASH_ATTN_VARLEN) {
        pipe = sd.p_flash_varlen;
        gx = static_cast<uint32_t>((s.dims[5] * s.dims[2] + 63ULL) / 64ULL);
    }

    WGPUCommandEncoder enc = wg.wgpuDeviceCreateCommandEncoder(sd.device, nullptr);
    WGPUComputePassEncoder pass = wg.wgpuCommandEncoderBeginComputePass(enc, nullptr);
    wg.wgpuComputePassEncoderSetPipeline(pass, pipe);
    wg.wgpuComputePassEncoderSetBindGroup(pass, 0, bg, 0, nullptr);
    if (s.op == HE_MATMUL) wg.wgpuComputePassEncoderDispatchWorkgroups(pass, std::max(gx, 1u), gy, gz);
    else sd.dispatch_1d(pass, gx);
    wg.wgpuComputePassEncoderEnd(pass);
    wg.wgpuComputePassEncoderRelease(pass);
    if (dst) wg.wgpuCommandEncoderCopyBufferToBuffer(enc, bo, 0, dst, dst_off, dst_bytes);
    wg.wgpuBindGroupRelease(bg);
    return sd.submit(enc);
}

struct WebGpuRuntime;
struct WgCommOps {
    static void *direct_ptr(WebGpuRuntime *, void *, size_t) { return nullptr; }
    static int read_bytes(WebGpuRuntime *, const void *va, uint8_t *dst, size_t bytes) {
        if (!bytes) return HE_OK;
        WGPUBuffer b = nullptr; uint64_t off = 0; size_t sz = 0;
        std::shared_ptr<WgSharedDevice> sd;
        if (!WgDeviceRegistry::get().resolve(va, b, off, sz, &sd) || off + bytes > sz) return HE_INVALID;
        std::lock_guard<std::mutex> lock(sd->exec_mu);
        return sd->read_buffer_sync(b, off, dst, bytes);
    }
    static int write_bytes(WebGpuRuntime *, void *va, const uint8_t *src, size_t bytes) {
        if (!bytes) return HE_OK;
        WGPUBuffer b = nullptr; uint64_t off = 0; size_t sz = 0;
        std::shared_ptr<WgSharedDevice> sd;
        if (!WgDeviceRegistry::get().resolve(va, b, off, sz, &sd) || off + bytes > sz) return HE_INVALID;
        std::lock_guard<std::mutex> lock(sd->exec_mu);
        return sd->write_buffer_sync(b, off, src, bytes);
    }
};

struct WebGpuRuntime : HostCommAdapter<HE_KIND_WEBGPU, WebGpuRuntime, WgCommOps> {
    static constexpr bool supports_typed_objective = true;

    std::shared_ptr<WgSharedDevice> dev;
    int32_t ordinal = 0;
    uint32_t math_mode = HE_MATH_PEDANTIC_F32;
    uint32_t storage_dtype = HE_DTYPE_F32;
    bool pool_active = false;
    std::vector<WgCustomOpEntry> custom_ops;
    bool train_finite = true;
    float staged_loss = 0.0f;

    static int device_count(int32_t *out) {
        if (!out) return HE_INVALID;
        auto &reg = WgDeviceRegistry::get();
        std::lock_guard<std::mutex> lock(reg.mu);
        reg.ensure_probed();
        *out = reg.has_adapter ? 1 : 0;
        return HE_OK;
    }

    static int device_info(int32_t device, HemeDeviceInfo *out) {
        if (!out) return HE_INVALID;
        auto &reg = WgDeviceRegistry::get();
        std::lock_guard<std::mutex> lock(reg.mu);
        reg.ensure_probed();
        if (device != 0 || !reg.has_adapter) return HE_DEVICE;
        std::memset(out, 0, sizeof(*out));
        out->ordinal = 0;
        out->kind = HE_KIND_WEBGPU;
        out->memory_bytes = reg.probed_mem;
        out->compute_major = 1;
        out->compute_minor = 0;
        std::strncpy(out->name, reg.probed_name.c_str(), HEME_DEVICE_NAME_LEN - 1);
        out->name[HEME_DEVICE_NAME_LEN - 1] = '\0';
        return HE_OK;
    }

    int init(int32_t device) {
        ordinal = device;
        return WgDeviceRegistry::get().get_device(device, dev);
    }

    int activate() { return dev ? HE_OK : HE_DEVICE; }

    int set_options(const HemeSessionOptions *opt) {
        if (!opt) return HE_INVALID;
        math_mode = opt->math_mode;
        storage_dtype = opt->storage_dtype;
        pool_active = (opt->enable_buffer_pool != 0);
        return HE_OK;
    }
    void set_pool_active(bool active) { pool_active = active; }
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
        custom_ops.push_back(WgCustomOpEntry{std::string(name), fn, user_data});
        *op_id_out = static_cast<uint64_t>(custom_ops.size());
        return HE_OK;
    }

    int allocate_bytes(void **out, size_t bytes) {
        if (!dev || !out) return HE_INVALID;
        const size_t alloc_sz = std::max<size_t>((bytes + 15u) & ~size_t(15u), 16u);
        WGPUBuffer buf = nullptr;
        HE_TRY(dev->create_storage(alloc_sz, buf));
        *out = WgDeviceRegistry::get().register_buf(dev, buf, bytes, alloc_sz, true);
        return HE_OK;
    }

    void release_bytes(void *ptr) {
        WgDeviceRegistry::get().unregister_and_release(ptr);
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
        WGPUBuffer b = nullptr; uint64_t off = 0; size_t sz = 0;
        if (!WgDeviceRegistry::get().resolve(dst, b, off, sz) || off + bytes > sz) return HE_INVALID;
        std::lock_guard<std::mutex> lock(dev->exec_mu);
        return dev->write_buffer_sync(b, off, src, bytes);
    }

    int read_bytes(const void *src, uint8_t *dst, size_t bytes) {
        if (!bytes) return HE_OK;
        WGPUBuffer b = nullptr; uint64_t off = 0; size_t sz = 0;
        if (!WgDeviceRegistry::get().resolve(src, b, off, sz) || off + bytes > sz) return HE_INVALID;
        std::lock_guard<std::mutex> lock(dev->exec_mu);
        return dev->read_buffer_sync(b, off, dst, bytes);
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
        return dev->wait_queue_done();
    }

    int run_custom_op_locked(const Slot *slots, uint64_t i) {
        const auto &s = slots[i].spec;
        if (s.flags == 0 || s.flags > custom_ops.size() || !custom_ops[s.flags - 1].fn) return HE_INVALID;
        HE_TRY(dev->wait_queue_done());
        const bool ha = has_a_operand(s), hb = has_b_operand(s), hc = has_c_operand(s);
        std::vector<uint8_t> ba, bb, bc, bout(slots[i].byte_size, 0);
        auto pull = [&](uint64_t idx, std::vector<uint8_t> &buf) -> int {
            buf.resize(slots[idx].byte_size);
            if (buf.empty()) return HE_OK;
            WGPUBuffer b = nullptr; uint64_t off = 0; size_t sz = 0;
            if (!WgDeviceRegistry::get().resolve(slots[idx].raw(), b, off, sz)) return HE_INVALID;
            return dev->read_buffer_sync(b, off, buf.data(), buf.size());
        };
        if (ha) HE_TRY(pull(s.a, ba));
        if (hb) HE_TRY(pull(s.b, bb));
        if (hc) HE_TRY(pull(s.c, bc));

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
        args.stream = dev->queue;
        args.device = ordinal;

        const auto &e = custom_ops[s.flags - 1];
        HE_TRY(e.fn(&args, e.user_data));
        if (!bout.empty()) {
            WGPUBuffer bo = nullptr; uint64_t oo = 0; size_t szo = 0;
            if (!WgDeviceRegistry::get().resolve(slots[i].raw(), bo, oo, szo)) return HE_INVALID;
            HE_TRY(dev->write_buffer_sync(bo, oo, bout.data(), bout.size()));
        }
        return HE_OK;
    }

    int execute_slot_locked(const Slot *slots, uint64_t i) {
        const auto &s = slots[i].spec;
        if (s.op == HE_LEAF) return HE_OK;
        if (s.op == HE_CUSTOM) return run_custom_op_locked(slots, i);
        auto &reg = WgDeviceRegistry::get();
        WGPUBuffer ba = nullptr, bb = nullptr, bc = nullptr, bo = nullptr;
        uint64_t oa = 0, ob = 0, oc = 0, oo = 0;
        size_t sza = 0, szb = 0, szc = 0, szo = 0;
        uint32_t dta = HE_DTYPE_F32, dtb = HE_DTYPE_F32, dtc = HE_DTYPE_F32;
        if (has_a_operand(s)) {
            if (!reg.resolve(slots[s.a].raw(), ba, oa, sza)) return HE_INVALID;
            dta = slots[s.a].dtype;
        }
        if (has_b_operand(s)) {
            if (!reg.resolve(slots[s.b].raw(), bb, ob, szb)) return HE_INVALID;
            dtb = slots[s.b].dtype;
        }
        if (has_c_operand(s)) {
            if (!reg.resolve(slots[s.c].raw(), bc, oc, szc)) return HE_INVALID;
            dtc = slots[s.c].dtype;
        }
        if (!reg.resolve(slots[i].raw(), bo, oo, szo)) return HE_INVALID;
        const uint32_t aux = (s.op == HE_QMATMUL && s.flags == HE_QUANT_W8A8 &&
                              has_c_operand(s) && slots[s.c].spec.count == 2) ? 1u : 0u;
        return dispatch_wg_op(*dev, s, ba, oa, sza, dta, bb, ob, szb, dtb,
                              bc, oc, szc, dtc, bo, oo, szo, slots[i].dtype, math_mode, aux);
    }

    int execute_forward(const Slot *slots, uint64_t count, uint8_t) {
        std::lock_guard<std::mutex> lock(dev->exec_mu);
        for (uint64_t i = 0; i < count; ++i) HE_TRY(execute_slot_locked(slots, i));
        return dev->wait_queue_done();
    }

    int execute_forward_full(const Slot *slots, uint64_t count) {
        return execute_forward(slots, count, 0);
    }

    int begin_profile(const Slot *, uint64_t) { return HE_OK; }

    int profile_step(const Slot *slots, uint64_t idx, const HemeSpec &,
                     const float *, const float *, const float *, float *,
                     uint64_t *elapsed_ns) {
        std::lock_guard<std::mutex> lock(dev->exec_mu);
        if (slots[idx].spec.op == HE_LEAF) { *elapsed_ns = 0; return HE_OK; }
        const auto t0 = std::chrono::steady_clock::now();
        HE_TRY(execute_slot_locked(slots, idx));
        HE_TRY(dev->wait_queue_done());
        const auto t1 = std::chrono::steady_clock::now();
        const uint64_t ns = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
        *elapsed_ns = ns ? ns : 1ULL;
        return HE_OK;
    }

    int execute_train_locked(const Slot *slots, uint64_t size,
                             const Update *updates, size_t changes,
                             uint64_t objective, float *loss_out) {
        auto &wg = WgpuApi::get();
        auto &reg = WgDeviceRegistry::get();
        for (uint64_t i = 0; i < size; ++i) HE_TRY(execute_slot_locked(slots, i));

        uint32_t zero_pair[4] = {0, 0, 0, 0};
        wg.wgpuQueueWriteBuffer(dev->queue, dev->val_buf, 0, zero_pair, sizeof(zero_pair));

        auto val_slot = [&](uint64_t idx, uint32_t write_loss) -> int {
            WGPUBuffer b = nullptr; uint64_t off = 0; size_t sz = 0;
            if (!reg.resolve(slots[idx].raw(), b, off, sz)) return HE_INVALID;
            WgOpSpec sp{};
            sp.a_dt = slots[idx].dtype;
            sp.a_off = static_cast<uint32_t>(off);
            sp.count = static_cast<uint32_t>(slots[idx].spec.count);
            sp.aux = write_loss;
            wg.wgpuQueueWriteBuffer(dev->queue, dev->spec_buf, 0, &sp, sizeof(sp));
            WGPUBindGroupEntry bge[5] = {
                {nullptr, 0, b, 0, sz, nullptr, nullptr},
                {nullptr, 1, dev->dummy_buf, 0, 64, nullptr, nullptr},
                {nullptr, 2, dev->dummy_buf, 0, 64, nullptr, nullptr},
                {nullptr, 3, dev->val_buf, 0, 16, nullptr, nullptr},
                {nullptr, 4, dev->spec_buf, 0, sizeof(WgOpSpec), nullptr, nullptr},
            };
            WGPUBindGroupDescriptor bgd{nullptr, {}, dev->bgl, 5, bge};
            WGPUBindGroup bg = wg.wgpuDeviceCreateBindGroup(dev->device, &bgd);
            if (!bg) return HE_DEVICE;
            WGPUCommandEncoder enc = wg.wgpuDeviceCreateCommandEncoder(dev->device, nullptr);
            WGPUComputePassEncoder pass = wg.wgpuCommandEncoderBeginComputePass(enc, nullptr);
            wg.wgpuComputePassEncoderSetPipeline(pass, dev->p_validate);
            wg.wgpuComputePassEncoderSetBindGroup(pass, 0, bg, 0, nullptr);
            dev->dispatch_1d(pass, sp.count / 256u + (sp.count % 256u != 0u));
            wg.wgpuComputePassEncoderEnd(pass);
            wg.wgpuComputePassEncoderRelease(pass);
            wg.wgpuBindGroupRelease(bg);
            return dev->submit(enc);
        };

        HE_TRY(val_slot(objective, 1u));
        for (size_t u = 0; u < changes; ++u) HE_TRY(val_slot(updates[u].source, 0u));

        uint32_t res[2]{};
        HE_TRY(dev->read_buffer_sync(dev->val_buf, 0, reinterpret_cast<uint8_t *>(res), sizeof(res)));
        if (res[0] != 0u) return HE_NONFINITE;
        float obj_val = 0.0f;
        std::memcpy(&obj_val, &res[1], sizeof(float));
        if (loss_out) *loss_out = obj_val;

        if (changes > 0) {
            WGPUCommandEncoder enc = wg.wgpuDeviceCreateCommandEncoder(dev->device, nullptr);
            for (size_t u = 0; u < changes; ++u) {
                WGPUBuffer bd = nullptr, bs = nullptr;
                uint64_t od = 0, os = 0;
                size_t szd = 0, szs = 0;
                if (!reg.resolve(slots[updates[u].target].raw(), bd, od, szd) ||
                    !reg.resolve(slots[updates[u].source].raw(), bs, os, szs)) {
                    wg.wgpuCommandEncoderRelease(enc);
                    return HE_INVALID;
                }
                const uint64_t copy_bytes = (slots[updates[u].target].byte_size + 3ULL) & ~3ULL;
                wg.wgpuCommandEncoderCopyBufferToBuffer(enc, bs, os, bd, od, copy_bytes);
            }
            HE_TRY(dev->submit(enc));
            HE_TRY(dev->wait_queue_done());
        }
        return HE_OK;
    }

    int execute_train(const Slot *slots, uint64_t size,
                      const Update *updates, size_t changes, uint64_t objective) {
        std::lock_guard<std::mutex> lock(dev->exec_mu);
        const int rc = execute_train_locked(slots, size, updates, changes, objective, &staged_loss);
        train_finite = (rc != HE_NONFINITE);
        return (rc == HE_NONFINITE) ? HE_OK : rc;
    }

    int finish_validation(float *loss) {
        if (loss) *loss = staged_loss;
        return train_finite ? HE_OK : HE_NONFINITE;
    }

    // --- ABI v4.1 Streams, Events & Async Execution ---
    int stream_create(void **stream_out) {
        if (!stream_out || !dev) return HE_INVALID;
        auto *st = new (std::nothrow) WgStream{dev};
        if (!st) return HE_ALLOC;
        *stream_out = st;
        return HE_OK;
    }

    int stream_destroy(void *stream) {
        delete static_cast<WgStream *>(stream);
        return HE_OK;
    }

    int stream_sync(void *) { return sync(); }

    int event_create(void **event_out) {
        if (!event_out) return HE_INVALID;
        auto *ev = new (std::nothrow) WgEvent{};
        if (!ev) return HE_ALLOC;
        *event_out = ev;
        return HE_OK;
    }

    int event_destroy(void *event) {
        delete static_cast<WgEvent *>(event);
        return HE_OK;
    }

    int event_record(void *event, void *) {
        auto *ev = static_cast<WgEvent *>(event);
        if (!ev || !dev) return HE_INVALID;
        HE_TRY(sync());
        ev->signaled.store(true, std::memory_order_release);
        return HE_OK;
    }

    int event_wait(void *, void *event) {
        auto *ev = static_cast<WgEvent *>(event);
        if (!ev) return HE_INVALID;
        if (!ev->signaled.load(std::memory_order_acquire)) HE_TRY(sync());
        return HE_OK;
    }

    int execute_forward_async(const Slot *slots, uint64_t count, uint8_t, void *) {
        std::lock_guard<std::mutex> lock(dev->exec_mu);
        for (uint64_t i = 0; i < count; ++i) HE_TRY(execute_slot_locked(slots, i));
        return HE_OK;
    }

    int execute_train_async(const Slot *slots, uint64_t size,
                            const Update *updates, size_t changes,
                            uint64_t objective, void *, float *loss_out) {
        std::lock_guard<std::mutex> lock(dev->exec_mu);
        return execute_train_locked(slots, size, updates, changes, objective, loss_out);
    }

    int write_bytes_async(void *dst, const uint8_t *src, size_t bytes, void *) {
        return write_bytes(dst, src, bytes);
    }

    int read_bytes_async(const void *src, uint8_t *dst, size_t bytes, void *) {
        return read_bytes(src, dst, bytes);
    }

    int collective_wait(void *, void *) { return sync(); }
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
        std::shared_ptr<WgSharedDevice> sd;
        HE_TRY(WgDeviceRegistry::get().get_device(dev_ord, sd));
        const size_t alloc_sz = std::max<size_t>((static_cast<size_t>(bytes64) + 15u) & ~size_t(15u), 16u);
        WGPUBuffer buf = nullptr;
        HE_TRY(sd->create_storage(alloc_sz, buf));
        auto st = std::make_shared<WgBufStorage>();
        st->dev = sd;
        st->buf = buf;
        st->va = WgDeviceRegistry::get().register_buf(sd, buf, static_cast<size_t>(bytes64), alloc_sz, true);
        st->count = count;
        st->dtype = dtype;
        st->bytes = static_cast<size_t>(bytes64);
        st->alloc_bytes = alloc_sz;
        auto *h = new (std::nothrow) WgBufHandle{std::move(st)};
        if (!h) return HE_ALLOC;
        *buf_out = h;
        return HE_OK;
    }

    static void buf_free(void *buf) {
        delete static_cast<WgBufHandle *>(buf);
    }

    static int buf_write(void *buf, const uint8_t *data, size_t byte_len) {
        auto *h = static_cast<WgBufHandle *>(buf);
        if (!h || !h->storage || (!data && byte_len) || byte_len > h->storage->bytes) return HE_INVALID;
        std::lock_guard<std::mutex> lock(h->storage->dev->exec_mu);
        return h->storage->dev->write_buffer_sync(h->storage->buf, 0, data, byte_len);
    }

    static int buf_read(void *buf, uint8_t *data, size_t byte_len) {
        auto *h = static_cast<WgBufHandle *>(buf);
        if (!h || !h->storage || (!data && byte_len) || byte_len > h->storage->bytes) return HE_INVALID;
        std::lock_guard<std::mutex> lock(h->storage->dev->exec_mu);
        return h->storage->dev->read_buffer_sync(h->storage->buf, 0, data, byte_len);
    }

    static int copy_wg_buf(WgSharedDevice &sd, WGPUBuffer dst_b, uint64_t dst_off,
                           WGPUBuffer src_b, uint64_t src_off, size_t bytes) {
        if (!bytes) return HE_OK;
        auto &wg = WgpuApi::get();
        std::lock_guard<std::mutex> lock(sd.exec_mu);
        if ((dst_off & 3ULL) == 0ULL && (src_off & 3ULL) == 0ULL && (bytes & 3u) == 0u) {
            WGPUCommandEncoder enc = wg.wgpuDeviceCreateCommandEncoder(sd.device, nullptr);
            wg.wgpuCommandEncoderCopyBufferToBuffer(enc, src_b, src_off, dst_b, dst_off, bytes);
            HE_TRY(sd.submit(enc));
            return sd.wait_queue_done();
        }
        std::vector<uint8_t> tmp(bytes);
        HE_TRY(sd.read_buffer_sync(src_b, src_off, tmp.data(), bytes));
        return sd.write_buffer_sync(dst_b, dst_off, tmp.data(), bytes);
    }

    static int buf_copy_d2d(void *dst_buf, uint64_t dst_off,
                            void *src_buf, uint64_t src_off, size_t byte_len) {
        auto *dh = static_cast<WgBufHandle *>(dst_buf);
        auto *sh = static_cast<WgBufHandle *>(src_buf);
        if (!dh || !dh->storage || !sh || !sh->storage) return HE_INVALID;
        if (dst_off + byte_len > dh->storage->bytes || src_off + byte_len > sh->storage->bytes) return HE_INVALID;
        return copy_wg_buf(*dh->storage->dev, dh->storage->buf, dst_off,
                           sh->storage->buf, src_off, byte_len);
    }

    static void *buf_raw_ptr(void *buf) {
        auto *h = static_cast<WgBufHandle *>(buf);
        return (h && h->storage) ? h->storage->va : nullptr;
    }

    static bool buf_meta(void *buf, int32_t &dev_out, uint64_t &count_out,
                         uint32_t &dtype_out, uint64_t &bytes_out) {
        auto *h = static_cast<WgBufHandle *>(buf);
        if (!h || !h->storage || !h->storage->dev) return false;
        dev_out = h->storage->dev->ordinal;
        count_out = h->storage->count;
        dtype_out = h->storage->dtype;
        bytes_out = static_cast<uint64_t>(h->storage->bytes);
        return true;
    }

    static bool bufs_overlap(void *a, void *b) {
        const auto &x = static_cast<WgBufHandle *>(a)->storage, &y = static_cast<WgBufHandle *>(b)->storage;
        return x && y && x->buf == y->buf;
    }

    static int copy_slot_d2d(WebGpuRuntime *, void *dst, WebGpuRuntime *,
                             const void *src, size_t bytes) {
        if (!bytes) return HE_OK;
        WGPUBuffer bd = nullptr, bs = nullptr;
        uint64_t od = 0, os = 0;
        size_t szd = 0, szs = 0;
        std::shared_ptr<WgSharedDevice> sd;
        if (!WgDeviceRegistry::get().resolve(dst, bd, od, szd, &sd) ||
            !WgDeviceRegistry::get().resolve(src, bs, os, szs) ||
            od + bytes > szd || os + bytes > szs) return HE_INVALID;
        return copy_wg_buf(*sd, bd, od, bs, os, bytes);
    }

    static int exec_eager_op(int32_t dev_ord, const HemeSpec *spec,
                             void *const *in_bufs, size_t in_count,
                             void *out_buf, uint32_t math_mode) {
        return exec_eager_as_graph<WebGpuRuntime, WgBufHandle>(dev_ord, spec, in_bufs, in_count, out_buf, math_mode);
    }

    // --- ABI v4.1 Pinned Host Staging, DLPack kDLWebGPU, IPC Handles ---
    static int host_alloc_pinned(int32_t, size_t byte_len, void **ptr_out) {
        if (!ptr_out || !byte_len) return HE_INVALID;
        return PinnedHostAllocator::alloc(byte_len, ptr_out, false);
    }

    static int host_free_pinned(void *ptr) {
        return PinnedHostAllocator::free_ptr(ptr);
    }

    static int dlpack_export(void *buf, const int64_t *shape, int32_t ndim, void **dl_managed_out) {
        auto *h = static_cast<WgBufHandle *>(buf);
        if (!h || !h->storage || ndim <= 0) return HE_INVALID;
        return dlpack_export_box(h->storage, static_cast<void *>(h->storage->buf), kDLWebGPU,
                                 h->storage->dev->ordinal, h->storage->dtype, h->storage->count,
                                 shape, ndim, true, dl_managed_out);
    }

    static int dlpack_import(int32_t dev_ord, void *dl_managed, void **buf_out,
                             uint64_t *count_out, uint32_t *dtype_out) {
        if (!dl_managed || !buf_out || !count_out || !dtype_out) return HE_INVALID;
        auto *mt = static_cast<DLManagedTensor *>(dl_managed);
        const DLTensor &t = mt->dl_tensor;
        if (!t.data || t.ndim <= 0) return HE_INVALID;
        uint32_t dt = HE_DTYPE_F32;
        uint64_t cnt = 0, bytes64 = 0;
        HE_TRY(dlpack_parse_import(mt, dt, cnt, bytes64, false));

        if (t.device.device_type == kDLWebGPU && t.byte_offset == 0) {
            std::shared_ptr<WgSharedDevice> sd;
            HE_TRY(WgDeviceRegistry::get().get_device(dev_ord, sd));
            auto *wbuf = static_cast<WGPUBuffer>(t.data);
            auto &wg = WgpuApi::get();
            wg.wgpuBufferAddRef(wbuf);
            const size_t alloc_sz = std::max<size_t>((static_cast<size_t>(bytes64) + 15u) & ~size_t(15u), 16u);
            auto st = std::make_shared<WgBufStorage>();
            st->dev = sd;
            st->buf = wbuf;
            st->va = WgDeviceRegistry::get().register_buf(sd, wbuf, static_cast<size_t>(bytes64), alloc_sz, true);
            st->count = cnt;
            st->dtype = dt;
            st->bytes = static_cast<size_t>(bytes64);
            st->alloc_bytes = alloc_sz;
            auto *h = new (std::nothrow) WgBufHandle{std::move(st)};
            if (!h) return HE_ALLOC;
            if (mt->deleter) mt->deleter(mt);
            *buf_out = h;
            *count_out = cnt;
            *dtype_out = dt;
            return HE_OK;
        }
        if (t.device.device_type == kDLCPU) {
            void *nb = nullptr;
            HE_TRY(buf_alloc(dev_ord, cnt, dt, &nb));
            const auto *src = static_cast<const uint8_t *>(t.data) + t.byte_offset;
            const int rc = buf_write(nb, src, static_cast<size_t>(bytes64));
            if (mt->deleter) mt->deleter(mt);
            if (rc != HE_OK) { buf_free(nb); return rc; }
            *buf_out = nb;
            *count_out = cnt;
            *dtype_out = dt;
            return HE_OK;
        }
        return HE_UNSUPPORTED;
    }

    static int ipc_export_handle(void *buf, uint8_t *handle_out, size_t *len_inout) {
        auto *h = static_cast<WgBufHandle *>(buf);
        if (!h || !h->storage || *len_inout < HEME_IPC_HANDLE_SIZE) return HE_INVALID;
        uint64_t tok = 0;
        {
            auto &ir = WgIpcRegistry::get();
            std::lock_guard<std::mutex> lock(ir.mu);
            tok = ir.next_tok++;
            ir.live[tok] = h->storage;
        }
        WgIpcPayload p{};
        p.magic = kWgIpcMagic;
        p.kind = 1u;
#if defined(_WIN32)
        p.pid = static_cast<int32_t>(GetCurrentProcessId());
#else
        p.pid = static_cast<int32_t>(getpid());
#endif
        p.dev = h->storage->dev->ordinal;
        p.token = tok;
        p.bytes = h->storage->bytes;
        std::memset(handle_out, 0, HEME_IPC_HANDLE_SIZE);
        std::memcpy(handle_out, &p, sizeof(p));
        *len_inout = HEME_IPC_HANDLE_SIZE;
        return HE_OK;
    }

    static int ipc_import_handle(int32_t dev_ord, const uint8_t *handle, size_t len,
                                 uint64_t count, uint32_t dtype, void **buf_out) {
        if (!handle || len < sizeof(WgIpcPayload) || !buf_out || !count || !is_valid_dtype(dtype)) {
            return HE_INVALID;
        }
        WgIpcPayload p{};
        std::memcpy(&p, handle, sizeof(p));
        if (p.magic != kWgIpcMagic) return HE_INVALID;
        std::shared_ptr<WgBufStorage> st;
        {
            auto &ir = WgIpcRegistry::get();
            std::lock_guard<std::mutex> lock(ir.mu);
            auto it = ir.live.find(p.token);
            if (it != ir.live.end()) st = it->second.lock();
        }
        if (!st || st->dev->ordinal != dev_ord) return HE_INVALID;
        auto *h = new (std::nothrow) WgBufHandle{std::move(st)};
        if (!h) return HE_ALLOC;
        *buf_out = h;
        return HE_OK;
    }
};

} // namespace
} // namespace heme

extern "C" HEME_API_EXPORT const HemeApi *heme_backend_v1(void) {
    return heme::Program<heme::WebGpuRuntime>::api();
}
