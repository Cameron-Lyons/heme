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

struct WgpuApi {
    void *lib = nullptr;
    bool loaded = false;

    WGPUInstance (*wgpuCreateInstance)(const WGPUInstanceDescriptor *) = nullptr;
    void (*wgpuInstanceRelease)(WGPUInstance) = nullptr;
    void (*wgpuInstanceRequestAdapter)(WGPUInstance, const WGPURequestAdapterOptions *,
                                       WGPURequestAdapterCallback, void *) = nullptr;
    void (*wgpuInstanceProcessEvents)(WGPUInstance) = nullptr;
    void (*wgpuAdapterRelease)(WGPUAdapter) = nullptr;
    void (*wgpuAdapterRequestDevice)(WGPUAdapter, const WGPUDeviceDescriptor *,
                                     WGPURequestDeviceCallback, void *) = nullptr;
    WGPUBool (*wgpuAdapterGetLimits)(WGPUAdapter, WGPUSupportedLimits *) = nullptr;
    void (*wgpuAdapterGetInfo)(WGPUAdapter, WGPUAdapterInfo *) = nullptr;
    void (*wgpuDeviceRelease)(WGPUDevice) = nullptr;
    WGPUQueue (*wgpuDeviceGetQueue)(WGPUDevice) = nullptr;
    WGPUBuffer (*wgpuDeviceCreateBuffer)(WGPUDevice, const WGPUBufferDescriptor *) = nullptr;
    WGPUShaderModule (*wgpuDeviceCreateShaderModule)(WGPUDevice, const WGPUShaderModuleDescriptor *) = nullptr;
    WGPUBindGroupLayout (*wgpuDeviceCreateBindGroupLayout)(WGPUDevice, const WGPUBindGroupLayoutDescriptor *) = nullptr;
    WGPUPipelineLayout (*wgpuDeviceCreatePipelineLayout)(WGPUDevice, const WGPUPipelineLayoutDescriptor *) = nullptr;
    WGPUComputePipeline (*wgpuDeviceCreateComputePipeline)(WGPUDevice, const WGPUComputePipelineDescriptor *) = nullptr;
    WGPUBindGroup (*wgpuDeviceCreateBindGroup)(WGPUDevice, const WGPUBindGroupDescriptor *) = nullptr;
    WGPUCommandEncoder (*wgpuDeviceCreateCommandEncoder)(WGPUDevice, const WGPUCommandEncoderDescriptor *) = nullptr;
    void (*wgpuDevicePoll)(WGPUDevice, WGPUBool, const void *) = nullptr;
    void (*wgpuQueueRelease)(WGPUQueue) = nullptr;
    void (*wgpuQueueSubmit)(WGPUQueue, size_t, const WGPUCommandBuffer *) = nullptr;
    void (*wgpuQueueWriteBuffer)(WGPUQueue, WGPUBuffer, uint64_t, const void *, size_t) = nullptr;
    void (*wgpuQueueOnSubmittedWorkDone)(WGPUQueue, WGPUQueueWorkDoneCallback, void *) = nullptr;
    void (*wgpuBufferDestroy)(WGPUBuffer) = nullptr;
    void (*wgpuBufferRelease)(WGPUBuffer) = nullptr;
    void (*wgpuBufferReference)(WGPUBuffer) = nullptr;
    void (*wgpuBufferMapAsync)(WGPUBuffer, WGPUFlags, size_t, size_t, WGPUBufferMapCallback, void *) = nullptr;
    const void *(*wgpuBufferGetConstMappedRange)(WGPUBuffer, size_t, size_t) = nullptr;
    void (*wgpuBufferUnmap)(WGPUBuffer) = nullptr;
    void (*wgpuShaderModuleRelease)(WGPUShaderModule) = nullptr;
    void (*wgpuBindGroupLayoutRelease)(WGPUBindGroupLayout) = nullptr;
    void (*wgpuPipelineLayoutRelease)(WGPUPipelineLayout) = nullptr;
    void (*wgpuComputePipelineRelease)(WGPUComputePipeline) = nullptr;
    void (*wgpuBindGroupRelease)(WGPUBindGroup) = nullptr;
    WGPUComputePassEncoder (*wgpuCommandEncoderBeginComputePass)(WGPUCommandEncoder, const WGPUComputePassDescriptor *) = nullptr;
    void (*wgpuCommandEncoderCopyBufferToBuffer)(WGPUCommandEncoder, WGPUBuffer, uint64_t, WGPUBuffer, uint64_t, uint64_t) = nullptr;
    WGPUCommandBuffer (*wgpuCommandEncoderFinish)(WGPUCommandEncoder, const WGPUCommandBufferDescriptor *) = nullptr;
    void (*wgpuCommandEncoderRelease)(WGPUCommandEncoder) = nullptr;
    void (*wgpuComputePassEncoderSetPipeline)(WGPUComputePassEncoder, WGPUComputePipeline) = nullptr;
    void (*wgpuComputePassEncoderSetBindGroup)(WGPUComputePassEncoder, uint32_t, WGPUBindGroup, size_t, const uint32_t *) = nullptr;
    void (*wgpuComputePassEncoderDispatchWorkgroups)(WGPUComputePassEncoder, uint32_t, uint32_t, uint32_t) = nullptr;
    void (*wgpuComputePassEncoderEnd)(WGPUComputePassEncoder) = nullptr;
    void (*wgpuComputePassEncoderRelease)(WGPUComputePassEncoder) = nullptr;
    void (*wgpuCommandBufferRelease)(WGPUCommandBuffer) = nullptr;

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
#if defined(HEME_WEBGPU_STATIC_LINK)
        // Direct link against standard WebGPU C API (<webgpu/webgpu.h> / Dawn / wgpu-native / Emscripten).
        lib = reinterpret_cast<void *>(1);
#define HEME_BIND_WG(fn) fn = &::fn;
        HEME_BIND_WG(wgpuCreateInstance)
        HEME_BIND_WG(wgpuInstanceRelease)
        HEME_BIND_WG(wgpuInstanceRequestAdapter)
        HEME_BIND_WG(wgpuInstanceProcessEvents)
        HEME_BIND_WG(wgpuAdapterRelease)
        HEME_BIND_WG(wgpuAdapterRequestDevice)
        HEME_BIND_WG(wgpuAdapterGetLimits)
        HEME_BIND_WG(wgpuDeviceRelease)
        HEME_BIND_WG(wgpuDeviceGetQueue)
        HEME_BIND_WG(wgpuDeviceCreateBuffer)
        HEME_BIND_WG(wgpuDeviceCreateShaderModule)
        HEME_BIND_WG(wgpuDeviceCreateBindGroupLayout)
        HEME_BIND_WG(wgpuDeviceCreatePipelineLayout)
        HEME_BIND_WG(wgpuDeviceCreateComputePipeline)
        HEME_BIND_WG(wgpuDeviceCreateBindGroup)
        HEME_BIND_WG(wgpuDeviceCreateCommandEncoder)
        HEME_BIND_WG(wgpuQueueRelease)
        HEME_BIND_WG(wgpuQueueSubmit)
        HEME_BIND_WG(wgpuQueueWriteBuffer)
        HEME_BIND_WG(wgpuQueueOnSubmittedWorkDone)
        HEME_BIND_WG(wgpuBufferDestroy)
        HEME_BIND_WG(wgpuBufferRelease)
        HEME_BIND_WG(wgpuBufferReference)
        HEME_BIND_WG(wgpuBufferMapAsync)
        HEME_BIND_WG(wgpuBufferGetConstMappedRange)
        HEME_BIND_WG(wgpuBufferUnmap)
        HEME_BIND_WG(wgpuShaderModuleRelease)
        HEME_BIND_WG(wgpuBindGroupLayoutRelease)
        HEME_BIND_WG(wgpuPipelineLayoutRelease)
        HEME_BIND_WG(wgpuComputePipelineRelease)
        HEME_BIND_WG(wgpuBindGroupRelease)
        HEME_BIND_WG(wgpuCommandEncoderBeginComputePass)
        HEME_BIND_WG(wgpuCommandEncoderCopyBufferToBuffer)
        HEME_BIND_WG(wgpuCommandEncoderFinish)
        HEME_BIND_WG(wgpuCommandEncoderRelease)
        HEME_BIND_WG(wgpuComputePassEncoderSetPipeline)
        HEME_BIND_WG(wgpuComputePassEncoderSetBindGroup)
        HEME_BIND_WG(wgpuComputePassEncoderDispatchWorkgroups)
        HEME_BIND_WG(wgpuComputePassEncoderEnd)
        HEME_BIND_WG(wgpuComputePassEncoderRelease)
        HEME_BIND_WG(wgpuCommandBufferRelease)
#undef HEME_BIND_WG
        return true;
#else
#if defined(_WIN32)
        const char *cands[] = {"wgpu_native.dll", "webgpu_dawn.dll", "dawn.dll"};
        for (const char *c : cands) {
            lib = static_cast<void *>(LoadLibraryA(c));
            if (lib) break;
        }
#elif defined(__APPLE__)
        const char *cands[] = {"libwgpu_native.dylib", "libwebgpu_dawn.dylib"};
        for (const char *c : cands) {
            lib = dlopen(c, RTLD_LAZY | RTLD_LOCAL);
            if (lib) break;
        }
#else
        const char *cands[] = {"libwgpu_native.so", "libwebgpu_dawn.so", "libwebgpu.so"};
        for (const char *c : cands) {
            lib = dlopen(c, RTLD_LAZY | RTLD_LOCAL);
            if (lib) break;
        }
#endif
        if (!lib) return false;
#define HEME_LOAD_WG(fn) \
    fn = reinterpret_cast<decltype(fn)>(sym(lib, #fn)); \
    if (!fn) { lib = nullptr; return false; }
        HEME_LOAD_WG(wgpuCreateInstance)
        HEME_LOAD_WG(wgpuInstanceRelease)
        HEME_LOAD_WG(wgpuInstanceRequestAdapter)
        HEME_LOAD_WG(wgpuAdapterRelease)
        HEME_LOAD_WG(wgpuAdapterRequestDevice)
        HEME_LOAD_WG(wgpuDeviceRelease)
        HEME_LOAD_WG(wgpuDeviceGetQueue)
        HEME_LOAD_WG(wgpuDeviceCreateBuffer)
        HEME_LOAD_WG(wgpuDeviceCreateShaderModule)
        HEME_LOAD_WG(wgpuDeviceCreateBindGroupLayout)
        HEME_LOAD_WG(wgpuDeviceCreatePipelineLayout)
        HEME_LOAD_WG(wgpuDeviceCreateComputePipeline)
        HEME_LOAD_WG(wgpuDeviceCreateBindGroup)
        HEME_LOAD_WG(wgpuDeviceCreateCommandEncoder)
        HEME_LOAD_WG(wgpuQueueRelease)
        HEME_LOAD_WG(wgpuQueueSubmit)
        HEME_LOAD_WG(wgpuQueueWriteBuffer)
        HEME_LOAD_WG(wgpuBufferDestroy)
        HEME_LOAD_WG(wgpuBufferRelease)
        HEME_LOAD_WG(wgpuBufferMapAsync)
        HEME_LOAD_WG(wgpuBufferGetConstMappedRange)
        HEME_LOAD_WG(wgpuBufferUnmap)
        HEME_LOAD_WG(wgpuShaderModuleRelease)
        HEME_LOAD_WG(wgpuBindGroupLayoutRelease)
        HEME_LOAD_WG(wgpuPipelineLayoutRelease)
        HEME_LOAD_WG(wgpuComputePipelineRelease)
        HEME_LOAD_WG(wgpuBindGroupRelease)
        HEME_LOAD_WG(wgpuCommandEncoderBeginComputePass)
        HEME_LOAD_WG(wgpuCommandEncoderCopyBufferToBuffer)
        HEME_LOAD_WG(wgpuCommandEncoderFinish)
        HEME_LOAD_WG(wgpuCommandEncoderRelease)
        HEME_LOAD_WG(wgpuComputePassEncoderSetPipeline)
        HEME_LOAD_WG(wgpuComputePassEncoderSetBindGroup)
        HEME_LOAD_WG(wgpuComputePassEncoderDispatchWorkgroups)
        HEME_LOAD_WG(wgpuComputePassEncoderEnd)
        HEME_LOAD_WG(wgpuComputePassEncoderRelease)
        HEME_LOAD_WG(wgpuCommandBufferRelease)
#undef HEME_LOAD_WG
        // Optional runtime-specific polling/introspection functions
        wgpuInstanceProcessEvents = reinterpret_cast<decltype(wgpuInstanceProcessEvents)>(sym(lib, "wgpuInstanceProcessEvents"));
        wgpuAdapterGetLimits = reinterpret_cast<decltype(wgpuAdapterGetLimits)>(sym(lib, "wgpuAdapterGetLimits"));
        wgpuAdapterGetInfo = reinterpret_cast<decltype(wgpuAdapterGetInfo)>(sym(lib, "wgpuAdapterGetInfo"));
        wgpuDevicePoll = reinterpret_cast<decltype(wgpuDevicePoll)>(sym(lib, "wgpuDevicePoll"));
        wgpuQueueOnSubmittedWorkDone = reinterpret_cast<decltype(wgpuQueueOnSubmittedWorkDone)>(sym(lib, "wgpuQueueOnSubmittedWorkDone"));
        wgpuBufferReference = reinterpret_cast<decltype(wgpuBufferReference)>(sym(lib, "wgpuBufferReference"));
        if (!wgpuBufferReference) {
            wgpuBufferReference = reinterpret_cast<decltype(wgpuBufferReference)>(sym(lib, "wgpuBufferAddRef"));
        }
        return true;
#endif
    }

    static WgpuApi &get() {
        static WgpuApi api;
        static std::once_flag once;
        std::call_once(once, [&]() { api.init(); });
        return api;
    }
};

// Matches `WgOpSpec` in `shaders.wgsl` exactly (4-byte aligned, 68 * u32 = 272 bytes).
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
    uint64_t mem_bytes = 256ULL * 1024ULL * 1024ULL;
    std::string name = "WebGPU Adapter";
    std::mutex exec_mu;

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
        rel_b(val_buf); rel_b(spec_buf); rel_b(dummy_buf);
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
        } else if (wg.wgpuInstanceProcessEvents && instance) {
            wg.wgpuInstanceProcessEvents(instance);
        }
    }

    int wait_queue_done() const {
        auto &wg = WgpuApi::get();
        if (!queue) return HE_OK;
        if (!wg.wgpuQueueOnSubmittedWorkDone) {
            poll_once();
            return HE_OK;
        }
        struct DoneState {
            std::atomic<bool> done{false};
            std::atomic<int> rc{HE_OK};
        } st;
        auto cb = [](WGPUQueueWorkDoneStatus status, void *ud) {
            auto *s = static_cast<DoneState *>(ud);
            s->rc.store(status == WGPUQueueWorkDoneStatus_Success ? HE_OK : HE_DEVICE, std::memory_order_release);
            s->done.store(true, std::memory_order_release);
        };
        wg.wgpuQueueOnSubmittedWorkDone(queue, cb, &st);
        while (!st.done.load(std::memory_order_acquire)) {
            poll_once();
            std::this_thread::yield();
        }
        return st.rc.load(std::memory_order_acquire);
    }

    int read_buffer_sync(WGPUBuffer src, uint64_t src_off, uint8_t *dst, size_t bytes) const {
        if (!bytes) return HE_OK;
        auto &wg = WgpuApi::get();
        const uint64_t aligned_sz = (static_cast<uint64_t>(bytes) + 3ULL) & ~3ULL;
        const uint64_t aligned_off = src_off & ~3ULL;
        const size_t lead = static_cast<size_t>(src_off - aligned_off);
        const uint64_t copy_sz = ((static_cast<uint64_t>(bytes) + lead) + 3ULL) & ~3ULL;

        WGPUBufferDescriptor bd{};
        bd.usage = WGPUBufferUsage_CopyDst | WGPUBufferUsage_MapRead;
        bd.size = std::max<uint64_t>(copy_sz, aligned_sz);
        WGPUBuffer staging = wg.wgpuDeviceCreateBuffer(device, &bd);
        if (!staging) return HE_ALLOC;

        WGPUCommandEncoder enc = wg.wgpuDeviceCreateCommandEncoder(device, nullptr);
        wg.wgpuCommandEncoderCopyBufferToBuffer(enc, src, aligned_off, staging, 0, bd.size);
        WGPUCommandBuffer cb = wg.wgpuCommandEncoderFinish(enc, nullptr);
        wg.wgpuQueueSubmit(queue, 1, &cb);
        wg.wgpuCommandBufferRelease(cb);
        wg.wgpuCommandEncoderRelease(enc);

        struct MapState {
            std::atomic<bool> done{false};
            std::atomic<int> rc{HE_OK};
        } ms;
        auto cb_map = [](WGPUBufferMapAsyncStatus status, void *ud) {
            auto *s = static_cast<MapState *>(ud);
            s->rc.store(status == WGPUBufferMapAsyncStatus_Success ? HE_OK : HE_DEVICE, std::memory_order_release);
            s->done.store(true, std::memory_order_release);
        };
        wg.wgpuBufferMapAsync(staging, WGPUMapMode_Read, 0, static_cast<size_t>(bd.size), cb_map, &ms);
        while (!ms.done.load(std::memory_order_acquire)) {
            poll_once();
            std::this_thread::yield();
        }
        int rc = ms.rc.load(std::memory_order_acquire);
        if (rc == HE_OK) {
            const void *mapped = wg.wgpuBufferGetConstMappedRange(staging, 0, static_cast<size_t>(bd.size));
            if (mapped) {
                std::memcpy(dst, static_cast<const uint8_t *>(mapped) + lead, bytes);
            } else {
                rc = HE_DEVICE;
            }
            wg.wgpuBufferUnmap(staging);
        }
        wg.wgpuBufferDestroy(staging);
        wg.wgpuBufferRelease(staging);
        return rc;
    }

    int write_buffer_sync(WGPUBuffer dst, uint64_t dst_off, const uint8_t *src, size_t bytes) const {
        if (!bytes) return HE_OK;
        auto &wg = WgpuApi::get();
        // WebGPU queueWriteBuffer requires 4-byte aligned offset & size!
        if ((dst_off & 3ULL) == 0ULL && (bytes & 3u) == 0u) {
            wg.wgpuQueueWriteBuffer(queue, dst, dst_off, src, bytes);
            return HE_OK;
        }
        const uint64_t aligned_off = dst_off & ~3ULL;
        const size_t lead = static_cast<size_t>(dst_off - aligned_off);
        const size_t total = ((bytes + lead) + 3u) & ~size_t(3u);
        std::vector<uint8_t> tmp(total, 0u);
        HE_TRY(read_buffer_sync(dst, aligned_off, tmp.data(), total));
        std::memcpy(tmp.data() + lead, src, bytes);
        wg.wgpuQueueWriteBuffer(queue, dst, aligned_off, tmp.data(), total);
        return HE_OK;
    }

    int init(int32_t ord, WGPUPowerPreference pref) {
        auto &wg = WgpuApi::get();
        if (!wg.lib) return HE_DEVICE;
        ordinal = ord;

        WGPUInstanceDescriptor idesc{};
        instance = wg.wgpuCreateInstance(&idesc);
        if (!instance) return HE_DEVICE;

        struct AdapterReq {
            std::atomic<bool> done{false};
            WGPUAdapter adapter = nullptr;
        } areq;
        WGPURequestAdapterOptions aopt{};
        aopt.powerPreference = pref;
        wg.wgpuInstanceRequestAdapter(
            instance, &aopt,
            [](WGPURequestAdapterStatus st, WGPUAdapter ad, const char *, void *ud) {
                auto *r = static_cast<AdapterReq *>(ud);
                if (st == WGPURequestAdapterStatus_Success) r->adapter = ad;
                r->done.store(true, std::memory_order_release);
            },
            &areq);
        while (!areq.done.load(std::memory_order_acquire)) {
            if (wg.wgpuInstanceProcessEvents) wg.wgpuInstanceProcessEvents(instance);
            std::this_thread::yield();
        }
        if (!areq.adapter) return HE_DEVICE;
        adapter = areq.adapter;

        if (wg.wgpuAdapterGetLimits) {
            WGPUSupportedLimits lim{};
            if (wg.wgpuAdapterGetLimits(adapter, &lim) && lim.limits.maxBufferSize > 0) {
                mem_bytes = lim.limits.maxBufferSize;
            }
        }
        if (wg.wgpuAdapterGetInfo) {
            WGPUAdapterInfo ai{};
            wg.wgpuAdapterGetInfo(adapter, &ai);
            if (ai.device && ai.device[0]) name = ai.device;
            else if (ai.description && ai.description[0]) name = ai.description;
        }

        struct DeviceReq {
            std::atomic<bool> done{false};
            WGPUDevice dev = nullptr;
        } dreq;
        WGPUDeviceDescriptor ddesc{};
        ddesc.label = "heme_webgpu_device";
        wg.wgpuAdapterRequestDevice(
            adapter, &ddesc,
            [](WGPURequestDeviceStatus st, WGPUDevice dv, const char *, void *ud) {
                auto *r = static_cast<DeviceReq *>(ud);
                if (st == WGPURequestDeviceStatus_Success) r->dev = dv;
                r->done.store(true, std::memory_order_release);
            },
            &dreq);
        while (!dreq.done.load(std::memory_order_acquire)) {
            if (wg.wgpuInstanceProcessEvents) wg.wgpuInstanceProcessEvents(instance);
            std::this_thread::yield();
        }
        if (!dreq.dev) return HE_DEVICE;
        device = dreq.dev;
        queue = wg.wgpuDeviceGetQueue(device);
        if (!queue) return HE_DEVICE;

        WGPUShaderModuleWGSLDescriptor wgsl{};
        wgsl.chain.sType = WGPUSType_ShaderModuleWGSLDescriptor;
        wgsl.code = kHemeWebGpuShaderSrc;
        WGPUShaderModuleDescriptor smd{};
        smd.nextInChain = &wgsl.chain;
        smd.label = "heme_wgsl";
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
            cpd.label = entry;
            cpd.layout = pl;
            cpd.compute.module = shader;
            cpd.compute.entryPoint = entry;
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

        auto mk_buf = [&](uint64_t sz, WGPUFlags usage) -> WGPUBuffer {
            WGPUBufferDescriptor bd{};
            bd.usage = usage;
            bd.size = sz;
            return wg.wgpuDeviceCreateBuffer(device, &bd);
        };
        const WGPUFlags st_usage = WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc | WGPUBufferUsage_CopyDst;
        dummy_buf = mk_buf(64, st_usage);
        spec_buf = mk_buf(sizeof(WgOpSpec), WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst);
        val_buf = mk_buf(16, st_usage);
        if (!dummy_buf || !spec_buf || !val_buf) return HE_ALLOC;
        return HE_OK;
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
        static WgDeviceRegistry r;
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
            if (wg.lib) {
                wg.wgpuBufferDestroy(entry.buf);
                wg.wgpuBufferRelease(entry.buf);
            }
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

struct WgDlpackMgr {
    std::shared_ptr<WgBufStorage> storage;
    int64_t shape[HEME_RANK]{};
    int64_t strides[HEME_RANK]{};
};

inline void wg_dlpack_deleter(DLManagedTensor *self) {
    if (!self) return;
    delete static_cast<WgDlpackMgr *>(self->manager_ctx);
    delete self;
}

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
    wg.wgpuComputePassEncoderDispatchWorkgroups(pass, std::max(gx, 1u), gy, gz);
    wg.wgpuComputePassEncoderEnd(pass);
    wg.wgpuComputePassEncoderRelease(pass);
    WGPUCommandBuffer cb = wg.wgpuCommandEncoderFinish(enc, nullptr);
    wg.wgpuQueueSubmit(sd.queue, 1, &cb);
    wg.wgpuCommandBufferRelease(cb);
    wg.wgpuCommandEncoderRelease(enc);
    wg.wgpuBindGroupRelease(bg);
    return HE_OK;
}

struct WebGpuRuntime {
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
    void close() { dev.reset(); }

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
        custom_ops.push_back(WgCustomOpEntry{std::string(name), fn, user_data});
        *op_id_out = static_cast<uint64_t>(custom_ops.size());
        return HE_OK;
    }

    int allocate_bytes(void **out, size_t bytes) {
        if (!dev || !out) return HE_INVALID;
        const size_t alloc_sz = std::max<size_t>((bytes + 15u) & ~size_t(15u), 16u);
        WGPUBufferDescriptor bd{};
        bd.usage = WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc | WGPUBufferUsage_CopyDst;
        bd.size = alloc_sz;
        WGPUBuffer buf = WgpuApi::get().wgpuDeviceCreateBuffer(dev->device, &bd);
        if (!buf) return HE_ALLOC;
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
            WGPUBindGroupDescriptor bgd{nullptr, nullptr, dev->bgl, 5, bge};
            WGPUBindGroup bg = wg.wgpuDeviceCreateBindGroup(dev->device, &bgd);
            if (!bg) return HE_DEVICE;
            WGPUCommandEncoder enc = wg.wgpuDeviceCreateCommandEncoder(dev->device, nullptr);
            WGPUComputePassEncoder pass = wg.wgpuCommandEncoderBeginComputePass(enc, nullptr);
            wg.wgpuComputePassEncoderSetPipeline(pass, dev->p_validate);
            wg.wgpuComputePassEncoderSetBindGroup(pass, 0, bg, 0, nullptr);
            wg.wgpuComputePassEncoderDispatchWorkgroups(pass, std::max<uint32_t>((sp.count + 255u) / 256u, 1u), 1, 1);
            wg.wgpuComputePassEncoderEnd(pass);
            wg.wgpuComputePassEncoderRelease(pass);
            WGPUCommandBuffer cb = wg.wgpuCommandEncoderFinish(enc, nullptr);
            wg.wgpuQueueSubmit(dev->queue, 1, &cb);
            wg.wgpuCommandBufferRelease(cb);
            wg.wgpuCommandEncoderRelease(enc);
            wg.wgpuBindGroupRelease(bg);
            return HE_OK;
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
            WGPUCommandBuffer cb = wg.wgpuCommandEncoderFinish(enc, nullptr);
            wg.wgpuQueueSubmit(dev->queue, 1, &cb);
            wg.wgpuCommandBufferRelease(cb);
            wg.wgpuCommandEncoderRelease(enc);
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

    int begin_validation() { train_finite = true; return HE_OK; }
    int check_slot(const Slot &) { return HE_OK; }
    int stage_validation_slot(const Slot &) { return HE_OK; }
    int finish_validation(float *loss) {
        if (loss) *loss = staged_loss;
        return train_finite ? HE_OK : HE_NONFINITE;
    }

    // --- Collectives (local + multi-rank via HostCommRegistry<HE_KIND_WEBGPU>) ---
    static int read_va(const void *va, uint8_t *dst, size_t bytes) {
        if (!bytes) return HE_OK;
        WGPUBuffer b = nullptr; uint64_t off = 0; size_t sz = 0;
        std::shared_ptr<WgSharedDevice> sd;
        if (!WgDeviceRegistry::get().resolve(va, b, off, sz, &sd) || off + bytes > sz) return HE_INVALID;
        std::lock_guard<std::mutex> lock(sd->exec_mu);
        return sd->read_buffer_sync(b, off, dst, bytes);
    }

    static int write_va(void *va, const uint8_t *src, size_t bytes) {
        if (!bytes) return HE_OK;
        WGPUBuffer b = nullptr; uint64_t off = 0; size_t sz = 0;
        std::shared_ptr<WgSharedDevice> sd;
        if (!WgDeviceRegistry::get().resolve(va, b, off, sz, &sd) || off + bytes > sz) return HE_INVALID;
        std::lock_guard<std::mutex> lock(sd->exec_mu);
        return sd->write_buffer_sync(b, off, src, bytes);
    }

    static int allreduce_mean(WebGpuRuntime **runtimes, float **buffers,
                              size_t world_size, uint64_t count) {
        std::vector<void *> raw(world_size);
        for (size_t r = 0; r < world_size; ++r) raw[r] = static_cast<void *>(buffers[r]);
        const uint32_t dt = HE_DTYPE_F32;
        return collective_allreduce(nullptr, runtimes, raw.data(), &count, &dt,
                                    world_size, 1, HE_REDUCE_OP_MEAN);
    }

    static int comm_unique_id(uint8_t *id_out, size_t *len_inout) {
        return WgCommRegistry::instance().create_unique_id(id_out, len_inout);
    }

    int comm_init_rank(int32_t world_size, int32_t rank, const uint8_t *unique_id,
                       size_t id_len, void **comm_out) {
        std::shared_ptr<HostCommGroup> grp;
        HE_TRY(WgCommRegistry::instance().join(world_size, rank, unique_id, id_len, grp));
        auto *c = new (std::nothrow) HostComm{std::move(grp), world_size, rank};
        if (!c) return HE_ALLOC;
        *comm_out = c;
        return HE_OK;
    }

    static int comm_destroy(void *comm) {
        auto *c = static_cast<HostComm *>(comm);
        if (c) {
            if (c->group) WgCommRegistry::instance().leave(c->group, c->rank);
            delete c;
        }
        return HE_OK;
    }

    static int collective_allreduce(void *comm, WebGpuRuntime **, void *const *buffers,
                                    const uint64_t *counts, const uint32_t *dtypes,
                                    size_t world_size, size_t slot_count, uint32_t reduce_op) {
        if (comm != nullptr) {
            auto *rc = static_cast<HostComm *>(comm);
            std::vector<std::vector<uint8_t>> hb(slot_count);
            std::vector<void *> ptrs(slot_count);
            for (size_t s = 0; s < slot_count; ++s) {
                uint64_t bytes = 0;
                if (!dtype_byte_size(dtypes[s], counts[s], bytes)) return HE_INVALID;
                hb[s].resize(static_cast<size_t>(bytes));
                HE_TRY(read_va(buffers[s], hb[s].data(), hb[s].size()));
                ptrs[s] = hb[s].data();
            }
            HE_TRY(rc->group->rendezvous(
                rc->rank, std::move(ptrs), nullptr,
                [&](const std::vector<std::vector<void *>> &as, const std::vector<void *> &) -> int {
                    const size_t ws = static_cast<size_t>(rc->world_size);
                    std::vector<void *> per_rank(ws);
                    for (size_t s = 0; s < slot_count; ++s) {
                        for (size_t r = 0; r < ws; ++r) per_rank[r] = as[r][s];
                        HE_TRY(host_reduce_in_place(per_rank.data(), ws, counts[s], dtypes[s], reduce_op));
                    }
                    return HE_OK;
                }));
            for (size_t s = 0; s < slot_count; ++s) HE_TRY(write_va(buffers[s], hb[s].data(), hb[s].size()));
            return HE_OK;
        }
        for (size_t s = 0; s < slot_count; ++s) {
            uint64_t bytes = 0;
            if (!dtype_byte_size(dtypes[s], counts[s], bytes)) return HE_INVALID;
            std::vector<std::vector<uint8_t>> st(world_size, std::vector<uint8_t>(static_cast<size_t>(bytes)));
            std::vector<void *> ptrs(world_size);
            for (size_t r = 0; r < world_size; ++r) {
                HE_TRY(read_va(buffers[r * slot_count + s], st[r].data(), st[r].size()));
                ptrs[r] = st[r].data();
            }
            HE_TRY(host_reduce_in_place(ptrs.data(), world_size, counts[s], dtypes[s], reduce_op));
            for (size_t r = 0; r < world_size; ++r) HE_TRY(write_va(buffers[r * slot_count + s], st[r].data(), st[r].size()));
        }
        return HE_OK;
    }

    static int collective_broadcast(void *comm, WebGpuRuntime **, void **buffers,
                                    size_t world_size, uint64_t count,
                                    uint32_t dtype, int32_t root) {
        uint64_t bytes = 0;
        if (!dtype_byte_size(dtype, count, bytes)) return HE_INVALID;
        if (comm != nullptr) {
            auto *rc = static_cast<HostComm *>(comm);
            if (root < 0 || root >= rc->world_size) return HE_INVALID;
            std::vector<uint8_t> hb(static_cast<size_t>(bytes));
            HE_TRY(read_va(buffers[0], hb.data(), hb.size()));
            HE_TRY(rc->group->rendezvous(
                rc->rank, {hb.data()}, nullptr,
                [&](const std::vector<std::vector<void *>> &as, const std::vector<void *> &) -> int {
                    const size_t ws = static_cast<size_t>(rc->world_size);
                    std::vector<void *> pr(ws);
                    for (size_t r = 0; r < ws; ++r) pr[r] = as[r][0];
                    return host_broadcast_bufs(pr.data(), ws, count, dtype, root);
                }));
            return write_va(buffers[0], hb.data(), hb.size());
        }
        std::vector<uint8_t> hb(static_cast<size_t>(bytes));
        HE_TRY(read_va(buffers[root], hb.data(), hb.size()));
        for (size_t r = 0; r < world_size; ++r) {
            if (static_cast<int32_t>(r) != root) HE_TRY(write_va(buffers[r], hb.data(), hb.size()));
        }
        return HE_OK;
    }

    static int collective_allgather(void *comm, WebGpuRuntime **, void *const *send_bufs,
                                    void **recv_bufs, size_t world_size,
                                    uint64_t send_count, uint64_t recv_count, uint32_t dtype) {
        uint64_t sbytes = 0, rbytes = 0;
        if (!dtype_byte_size(dtype, send_count, sbytes) || !dtype_byte_size(dtype, recv_count, rbytes)) return HE_INVALID;
        if (comm != nullptr) {
            auto *rc = static_cast<HostComm *>(comm);
            if (recv_count != send_count * static_cast<uint64_t>(rc->world_size)) return HE_INVALID;
            std::vector<uint8_t> sb(static_cast<size_t>(sbytes)), rb(static_cast<size_t>(rbytes));
            HE_TRY(read_va(send_bufs[0], sb.data(), sb.size()));
            HE_TRY(rc->group->rendezvous(
                rc->rank, {sb.data()}, rb.data(),
                [&](const std::vector<std::vector<void *>> &as, const std::vector<void *> &ar) -> int {
                    const size_t ws = static_cast<size_t>(rc->world_size);
                    std::vector<void *> sp(ws);
                    for (size_t r = 0; r < ws; ++r) sp[r] = as[r][0];
                    return host_allgather_bufs(sp.data(), ar.data(), ws, send_count, dtype);
                }));
            return write_va(recv_bufs[0], rb.data(), rb.size());
        }
        std::vector<std::vector<uint8_t>> sb(world_size, std::vector<uint8_t>(static_cast<size_t>(sbytes)));
        std::vector<std::vector<uint8_t>> rb(world_size, std::vector<uint8_t>(static_cast<size_t>(rbytes)));
        std::vector<void *> sp(world_size), rp(world_size);
        for (size_t r = 0; r < world_size; ++r) {
            HE_TRY(read_va(send_bufs[r], sb[r].data(), sb[r].size()));
            sp[r] = sb[r].data(); rp[r] = rb[r].data();
        }
        HE_TRY(host_allgather_bufs(sp.data(), rp.data(), world_size, send_count, dtype));
        for (size_t r = 0; r < world_size; ++r) HE_TRY(write_va(recv_bufs[r], rb[r].data(), rb[r].size()));
        return HE_OK;
    }

    static int collective_reduce_scatter(void *comm, WebGpuRuntime **, void *const *send_bufs,
                                         void **recv_bufs, size_t world_size,
                                         uint64_t send_count, uint64_t recv_count,
                                         uint32_t dtype, uint32_t reduce_op) {
        uint64_t sbytes = 0, rbytes = 0;
        if (!dtype_byte_size(dtype, send_count, sbytes) || !dtype_byte_size(dtype, recv_count, rbytes)) return HE_INVALID;
        if (comm != nullptr) {
            auto *rc = static_cast<HostComm *>(comm);
            if (send_count != recv_count * static_cast<uint64_t>(rc->world_size)) return HE_INVALID;
            std::vector<uint8_t> sb(static_cast<size_t>(sbytes)), rb(static_cast<size_t>(rbytes));
            HE_TRY(read_va(send_bufs[0], sb.data(), sb.size()));
            HE_TRY(rc->group->rendezvous(
                rc->rank, {sb.data()}, rb.data(),
                [&](const std::vector<std::vector<void *>> &as, const std::vector<void *> &ar) -> int {
                    const size_t ws = static_cast<size_t>(rc->world_size);
                    std::vector<void *> sp(ws);
                    for (size_t r = 0; r < ws; ++r) sp[r] = as[r][0];
                    return host_reduce_scatter_bufs(sp.data(), ar.data(), ws, recv_count, dtype, reduce_op);
                }));
            return write_va(recv_bufs[0], rb.data(), rb.size());
        }
        std::vector<std::vector<uint8_t>> sb(world_size, std::vector<uint8_t>(static_cast<size_t>(sbytes)));
        std::vector<std::vector<uint8_t>> rb(world_size, std::vector<uint8_t>(static_cast<size_t>(rbytes)));
        std::vector<void *> sp(world_size), rp(world_size);
        for (size_t r = 0; r < world_size; ++r) {
            HE_TRY(read_va(send_bufs[r], sb[r].data(), sb[r].size()));
            sp[r] = sb[r].data(); rp[r] = rb[r].data();
        }
        HE_TRY(host_reduce_scatter_bufs(sp.data(), rp.data(), world_size, recv_count, dtype, reduce_op));
        for (size_t r = 0; r < world_size; ++r) HE_TRY(write_va(recv_bufs[r], rb[r].data(), rb[r].size()));
        return HE_OK;
    }

    static int collective_alltoall(void *comm, WebGpuRuntime **, void *const *send_bufs,
                                   void **recv_bufs, size_t world_size,
                                   uint64_t total_count, uint32_t dtype) {
        uint64_t bytes = 0;
        if (!dtype_byte_size(dtype, total_count, bytes)) return HE_INVALID;
        if (comm != nullptr) {
            auto *rc = static_cast<HostComm *>(comm);
            if ((total_count % static_cast<uint64_t>(rc->world_size)) != 0) return HE_INVALID;
            std::vector<uint8_t> sb(static_cast<size_t>(bytes)), rb(static_cast<size_t>(bytes));
            HE_TRY(read_va(send_bufs[0], sb.data(), sb.size()));
            HE_TRY(rc->group->rendezvous(
                rc->rank, {sb.data()}, rb.data(),
                [&](const std::vector<std::vector<void *>> &as, const std::vector<void *> &ar) -> int {
                    const size_t ws = static_cast<size_t>(rc->world_size);
                    std::vector<void *> sp(ws);
                    for (size_t r = 0; r < ws; ++r) sp[r] = as[r][0];
                    return host_alltoall_bufs(sp.data(), ar.data(), ws, total_count, dtype);
                }));
            return write_va(recv_bufs[0], rb.data(), rb.size());
        }
        std::vector<std::vector<uint8_t>> sb(world_size, std::vector<uint8_t>(static_cast<size_t>(bytes)));
        std::vector<std::vector<uint8_t>> rb(world_size, std::vector<uint8_t>(static_cast<size_t>(bytes)));
        std::vector<void *> sp(world_size), rp(world_size);
        for (size_t r = 0; r < world_size; ++r) {
            HE_TRY(read_va(send_bufs[r], sb[r].data(), sb[r].size()));
            sp[r] = sb[r].data(); rp[r] = rb[r].data();
        }
        HE_TRY(host_alltoall_bufs(sp.data(), rp.data(), world_size, total_count, dtype));
        for (size_t r = 0; r < world_size; ++r) HE_TRY(write_va(recv_bufs[r], rb[r].data(), rb[r].size()));
        return HE_OK;
    }

    int collective_p2p_send(void *comm, const void *buf, uint64_t count,
                            uint32_t dtype, int32_t peer_rank) {
        auto *rc = static_cast<HostComm *>(comm);
        if (!rc || !rc->group || peer_rank < 0 || peer_rank >= rc->world_size) return HE_INVALID;
        uint64_t bytes = 0;
        if (!dtype_byte_size(dtype, count, bytes)) return HE_INVALID;
        std::vector<uint8_t> payload(static_cast<size_t>(bytes));
        HE_TRY(read_va(buf, payload.data(), payload.size()));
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
        return write_va(buf, payload.data(), payload.size());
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
        WGPUBufferDescriptor bd{};
        bd.usage = WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc | WGPUBufferUsage_CopyDst;
        bd.size = alloc_sz;
        WGPUBuffer buf = WgpuApi::get().wgpuDeviceCreateBuffer(sd->device, &bd);
        if (!buf) return HE_ALLOC;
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

    static int buf_copy_d2d(void *dst_buf, uint64_t dst_off,
                            void *src_buf, uint64_t src_off, size_t byte_len) {
        auto *dh = static_cast<WgBufHandle *>(dst_buf);
        auto *sh = static_cast<WgBufHandle *>(src_buf);
        if (!dh || !dh->storage || !sh || !sh->storage) return HE_INVALID;
        if (dst_off + byte_len > dh->storage->bytes || src_off + byte_len > sh->storage->bytes) return HE_INVALID;
        if (!byte_len) return HE_OK;
        auto &wg = WgpuApi::get();
        auto &sd = *dh->storage->dev;
        std::lock_guard<std::mutex> lock(sd.exec_mu);
        if ((dst_off & 3ULL) == 0ULL && (src_off & 3ULL) == 0ULL && (byte_len & 3u) == 0u) {
            WGPUCommandEncoder enc = wg.wgpuDeviceCreateCommandEncoder(sd.device, nullptr);
            wg.wgpuCommandEncoderCopyBufferToBuffer(enc, sh->storage->buf, src_off, dh->storage->buf, dst_off, byte_len);
            WGPUCommandBuffer cb = wg.wgpuCommandEncoderFinish(enc, nullptr);
            wg.wgpuQueueSubmit(sd.queue, 1, &cb);
            wg.wgpuCommandBufferRelease(cb);
            wg.wgpuCommandEncoderRelease(enc);
            return sd.wait_queue_done();
        }
        std::vector<uint8_t> tmp(byte_len);
        HE_TRY(sd.read_buffer_sync(sh->storage->buf, src_off, tmp.data(), byte_len));
        return sd.write_buffer_sync(dh->storage->buf, dst_off, tmp.data(), byte_len);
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
        auto &wg = WgpuApi::get();
        std::lock_guard<std::mutex> lock(sd->exec_mu);
        if ((od & 3ULL) == 0ULL && (os & 3ULL) == 0ULL && (bytes & 3u) == 0u) {
            WGPUCommandEncoder enc = wg.wgpuDeviceCreateCommandEncoder(sd->device, nullptr);
            wg.wgpuCommandEncoderCopyBufferToBuffer(enc, bs, os, bd, od, bytes);
            WGPUCommandBuffer cb = wg.wgpuCommandEncoderFinish(enc, nullptr);
            wg.wgpuQueueSubmit(sd->queue, 1, &cb);
            wg.wgpuCommandBufferRelease(cb);
            wg.wgpuCommandEncoderRelease(enc);
            return sd->wait_queue_done();
        }
        std::vector<uint8_t> tmp(bytes);
        HE_TRY(sd->read_buffer_sync(bs, os, tmp.data(), bytes));
        return sd->write_buffer_sync(bd, od, tmp.data(), bytes);
    }

    static int exec_eager_op(int32_t dev_ord, const HemeSpec *spec,
                             void *const *in_bufs, size_t in_count,
                             void *out_buf, uint32_t math_mode) {
        if (!spec || !out_buf) return HE_INVALID;
        auto *oh = static_cast<WgBufHandle *>(out_buf);
        if (!oh->storage || !oh->storage->dev) return HE_INVALID;
        std::shared_ptr<WgSharedDevice> sd;
        HE_TRY(WgDeviceRegistry::get().get_device(dev_ord, sd));
        auto get_in = [&](size_t idx, WGPUBuffer &b, size_t &sz, uint32_t &dt) -> bool {
            if (idx >= in_count || !in_bufs || !in_bufs[idx]) return false;
            auto *ih = static_cast<WgBufHandle *>(in_bufs[idx]);
            if (!ih->storage) return false;
            b = ih->storage->buf;
            sz = ih->storage->alloc_bytes;
            dt = ih->storage->dtype;
            return true;
        };
        WGPUBuffer ba = nullptr, bb = nullptr, bc = nullptr;
        size_t sza = 0, szb = 0, szc = 0;
        uint32_t dta = HE_DTYPE_F32, dtb = HE_DTYPE_F32, dtc = HE_DTYPE_F32;
        if (has_a_operand(*spec) && !get_in(0, ba, sza, dta)) return HE_INVALID;
        if (has_b_operand(*spec) && !get_in(1, bb, szb, dtb)) return HE_INVALID;
        if (has_c_operand(*spec) && !get_in(2, bc, szc, dtc)) return HE_INVALID;
        const uint32_t aux = (spec->op == HE_QMATMUL && spec->flags == HE_QUANT_W8A8 &&
                              in_count > 2 && in_bufs && in_bufs[2] &&
                              static_cast<WgBufHandle *>(in_bufs[2])->storage &&
                              static_cast<WgBufHandle *>(in_bufs[2])->storage->count == 2) ? 1u : 0u;
        std::lock_guard<std::mutex> lock(sd->exec_mu);
        HE_TRY(dispatch_wg_op(*sd, *spec, ba, 0, sza, dta, bb, 0, szb, dtb, bc, 0, szc, dtc,
                              oh->storage->buf, 0, oh->storage->alloc_bytes, oh->storage->dtype, math_mode, aux));
        return sd->wait_queue_done();
    }

    // --- ABI v4.1 Pinned Host Staging, DLPack kDLWebGPU, IPC Handles ---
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
        auto *h = static_cast<WgBufHandle *>(buf);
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

        auto *mgr = new (std::nothrow) WgDlpackMgr{};
        auto *mt = new (std::nothrow) DLManagedTensor{};
        if (!mgr || !mt) { delete mgr; delete mt; return HE_ALLOC; }
        mgr->storage = h->storage;
        int64_t st = 1;
        for (int32_t d = ndim - 1; d >= 0; --d) {
            mgr->shape[d] = shape[d];
            mgr->strides[d] = st;
            st *= shape[d];
        }
        mt->dl_tensor.data = static_cast<void *>(h->storage->buf);
        mt->dl_tensor.device = DLDevice{kDLWebGPU, h->storage->dev->ordinal};
        mt->dl_tensor.ndim = ndim;
        mt->dl_tensor.dtype = dldt;
        mt->dl_tensor.shape = mgr->shape;
        mt->dl_tensor.strides = mgr->strides;
        mt->dl_tensor.byte_offset = 0;
        mt->manager_ctx = mgr;
        mt->deleter = wg_dlpack_deleter;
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

        if (t.device.device_type == kDLWebGPU && t.byte_offset == 0) {
            std::shared_ptr<WgSharedDevice> sd;
            HE_TRY(WgDeviceRegistry::get().get_device(dev_ord, sd));
            auto *wbuf = static_cast<WGPUBuffer>(t.data);
            auto &wg = WgpuApi::get();
            if (wg.wgpuBufferReference) {
                wg.wgpuBufferReference(wbuf);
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
            // Fallback D2D copy into an owned WGPUBuffer when wgpuBufferReference isn't exported
            void *nb = nullptr;
            HE_TRY(buf_alloc(dev_ord, cnt, dt, &nb));
            auto *nh = static_cast<WgBufHandle *>(nb);
            const uint64_t copy_bytes = (bytes64 + 3ULL) & ~3ULL;
            {
                std::lock_guard<std::mutex> lock(sd->exec_mu);
                WGPUCommandEncoder enc = wg.wgpuDeviceCreateCommandEncoder(sd->device, nullptr);
                wg.wgpuCommandEncoderCopyBufferToBuffer(enc, wbuf, 0, nh->storage->buf, 0, copy_bytes);
                WGPUCommandBuffer cb = wg.wgpuCommandEncoderFinish(enc, nullptr);
                wg.wgpuQueueSubmit(sd->queue, 1, &cb);
                wg.wgpuCommandBufferRelease(cb);
                wg.wgpuCommandEncoderRelease(enc);
                const int rc = sd->wait_queue_done();
                if (mt->deleter) mt->deleter(mt);
                if (rc != HE_OK) { buf_free(nb); return rc; }
            }
            *buf_out = nb;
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
        if (!h || !h->storage || !len_inout) return HE_INVALID;
        if (!handle_out || *len_inout < sizeof(WgIpcPayload)) {
            *len_inout = sizeof(WgIpcPayload);
            return handle_out ? HE_INVALID : HE_OK;
        }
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
        std::memcpy(handle_out, &p, sizeof(p));
        *len_inout = sizeof(p);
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
